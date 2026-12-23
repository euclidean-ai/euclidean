import copy

import pytest

from euclidean.cli import main
from euclidean.dataset.manifest import Manifest, Split
from euclidean.diagnose.attribution import (APPROXIMATE_RULES, RELEVANCE_RULES, _relevance_rules,
                                            attribute_approximate, build_attribution, render_markdown)
from euclidean.experiments.ann import GridSpec, run_ann_grid
from euclidean.run import dumps_record

GRID = {
    "schema_version": 1, "name": "t", "model": "hash-test", "split": "dev", "k": 3, "repeats": 3,
    "fetch_multiplier": 2, "max_fetch_multiplier": 8, "iterative_scan": "off", "maintenance_work_mem": "64MB",
    "images": {"local": {"image": "pgserver", "digest": "sha256:" + "0" * 64, "pgvector_version": "0.0.0"}},
    "builds": [{"kind": "hnsw", "params": {"m": 4, "ef_construction": 16}, "query_values": [5, 40]},
               {"kind": "ivfflat", "params": {"lists": 2}, "query_values": [1, 2]}],
}


@pytest.mark.parametrize("present,truncated,vector,lexical,expected", [
    (False, [], None, None, ["data_integrity"]),
    (True, [True, True], 40, 3, ["chunking", "embedding"]),
    (True, [True, None], 40, 3, ["embedding"]),
    (True, [False], 15, 2, ["embedding", "near_miss"]),
    (True, [False], 15, 50, ["near_miss"]),
    (True, [False], 21, None, ["unexplained"]),
])
def test_relevance_rules_apply_in_order(present, truncated, vector, lexical, expected):
    assert _relevance_rules(present, truncated, vector, lexical, 10) == expected


def relabel(manifest: Manifest, label: str | None = None) -> Manifest:
    data = manifest.model_dump(mode="json")
    for case in data["cases"]:
        if label:
            case["relevant_symbols"] = [label]
    return Manifest.model_validate(data)


def test_relevance_misses_carry_ranks_and_follow_the_rules(ann_world):
    manifest = relabel(ann_world["manifest"])
    out = build_attribution(manifest, b"m", ann_world["store"], ann_world["cache"], Split.DEV, 1, [])
    relevance = out["relevance"]
    assert sorted(relevance["cases"]) == sorted(c.id for c in manifest.scored_cases(Split.DEV))
    assert relevance["misses"]
    missed = {m["case"] for m in relevance["misses"]}
    assert missed == {c for c, s in relevance["cases"].items() if s["found_in_top_k"] < s["labels"]}
    for m in relevance["misses"]:
        e = m["evidence"]
        assert e["vector_rank"] > 1 and e["vector_top_k"] != ["src/pkg/core.py::Command.main"]
        assert [m["cause"], *m["also_matched"]] == _relevance_rules(True, [False], e["vector_rank"],
                                                                    e["lexical_rank"], 1)
    assert sum(relevance["by_cause"].values()) == len(relevance["misses"])
    assert set(relevance["by_cause"]) == set(RELEVANCE_RULES)


def test_label_without_a_chunk_is_a_data_integrity_miss(ann_world):
    manifest = relabel(ann_world["manifest"], "src/pkg/core.py::removed_function")
    out = build_attribution(manifest, b"m", ann_world["store"], ann_world["cache"], Split.DEV, 10, [])
    assert {m["cause"] for m in out["relevance"]["misses"]} == {"data_integrity"}
    assert all(m["evidence"]["documents"] == 0 for m in out["relevance"]["misses"])


def test_attribution_record_is_deterministic(ann_world):
    manifest = relabel(ann_world["manifest"])
    texts = [dumps_record(build_attribution(manifest, b"m", ann_world["store"], ann_world["cache"], Split.DEV, 1,
                                            [])) for _ in range(2)]
    assert texts[0] == texts[1]


def cell(recalls, underfilled, plans=("Limit | Index Scan using ann_corpus_idx on ann_corpus",)):
    return {"plans": list(plans), "builds": [
        {"c": {"metrics": {"ann_recall_symbols": r, "recall": 1.0}, "rows": 10, "fetch": 40, "underfilled": u}}
        for r, u in zip(recalls, underfilled)]}


def grid_record(kind, cells, plan_misses=()):
    record = {"kind": kind, "grid": {"name": "g", "sha256": "s", "image": "img"},
              "engine": {"pgvector_version": "0.8.7"}, "exact": {"c": {"metrics": {"recall": 1.0}}},
              "plan_misses": list(plan_misses)}
    record["cells" if kind == "filtered-grid" else "settings"] = cells
    return record


def test_approximate_rules_plan_then_filter_then_index_and_minority_is_unstable():
    seq_scan = ("Limit | Sort | Seq Scan on ann_corpus",)
    out = attribute_approximate(grid_record("filtered-grid", {
        "planless": cell([0.5, 0.5, 0.5], [True, True, True], plans=seq_scan),
        "underfilled": cell([0.5, 0.4, 0.5], [True, True, False]),
        "lossy": cell([0.9, 0.8, 1.0], [False, False, False]),
        "noisy": cell([0.9, 1.0, 1.0], [False, False, False]),
        "clean": cell([1.0, 1.0, 1.0], [False, False, False]),
    }))
    causes = {m["setting"]: [m["cause"], *m["also_matched"]] for m in out["misses"]}
    assert causes == {"planless": ["plan", "filter", "index"], "underfilled": ["filter", "index"], "lossy": ["index"]}
    assert [u["setting"] for u in out["unstable"]] == ["noisy"]
    assert out["by_cause"] == {"plan": 1, "filter": 1, "index": 1} and set(out["by_cause"]) == set(APPROXIMATE_RULES)
    lossy = next(m for m in out["misses"] if m["setting"] == "lossy")
    assert lossy["evidence"]["label_recall_exact"] == 1.0 and lossy["evidence"]["builds_missing"] == 2


def test_ann_grid_plan_misses_are_matched_by_setting_key():
    record = grid_record("ann-grid", {"hnsw m=4 ef_search=10": cell([0.5, 0.5, 0.5], [False] * 3)},
                         plan_misses=["hnsw m=4 ef_search=10 at abc1234 build 1"])
    assert attribute_approximate(record)["misses"][0]["cause"] == "plan"
    record["plan_misses"] = ["hnsw m=4 ef_search=100 at abc1234 build 1"]
    assert attribute_approximate(record)["misses"][0]["cause"] == "index"


def test_other_record_kinds_are_refused():
    with pytest.raises(ValueError, match="ann-grid or filtered-grid"):
        attribute_approximate({"kind": "attribution"})


def test_attribution_of_a_real_ann_grid_record(ann_world):
    grid = GridSpec.model_validate(dict(GRID, images={"local": dict(GRID["images"]["local"],
                                                                     pgvector_version=ann_world["version"])}))
    record, _ = run_ann_grid(ann_world["manifest"], b"manifest", ann_world["store"], ann_world["spec"].key,
                             {"counts": ann_world["build"].counts}, ann_world["cache"], ann_world["pg"], grid, "sha",
                             "local")
    out = attribute_approximate(copy.deepcopy(record))
    for m in out["misses"]:
        builds = record["settings"][m["setting"]]["builds"]
        assert sum(b[m["case"]]["metrics"]["ann_recall_symbols"] < 1 for b in builds) > len(builds) // 2
    text = render_markdown({"dataset": {"name": "pkg", "split": "dev"}, "k": 3, "approximate": [out]})
    assert "## Approximate misses: t on local" in text
    assert sum(out["by_cause"].values()) == len(out["misses"])


def test_cli_requires_a_model_or_a_grid_record(capsys):
    assert main(["attribute"]) == 2
    assert "needs --model, --grid-record or both" in capsys.readouterr().err
    assert main(["attribute", "--model", "hash-test", "--split", "heldout"]) == 2
