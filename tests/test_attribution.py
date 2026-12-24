import copy
import hashlib
import json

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


def cell(recalls, underfilled):
    return {"plans": [], "builds": [
        {"c": {"metrics": {"ann_recall_symbols": r, "recall": 0.5}, "rows": 10, "fetch": 40, "underfilled": u}}
        for r, u in zip(recalls, underfilled)]}


def grid_record(kind, cells, plan_misses=()):
    exact = {"metrics": {"recall": 1.0}}
    record = {"kind": kind, "grid": {"name": "g", "sha256": "s", "image": "img"},
              "engine": {"pgvector_version": "0.8.7"}, "k": 3,
              "dataset": {"manifest_sha256": hashlib.sha256(b"m").hexdigest(), "split": "dev"},
              "cases": {"c": {"base_commit": "abc1234" + "0" * 33}},
              "exact": {"c": {"none": exact, "target": exact} if kind == "filtered-grid" else exact},
              "plan_misses": list(plan_misses)}
    record["cells" if kind == "filtered-grid" else "settings"] = cells
    return record


def test_approximate_rules_plan_then_filter_then_index_and_minority_is_unstable():
    out = attribute_approximate(grid_record("filtered-grid", {
        "planless filter=none iterative=off": cell([0.5, 0.5, 0.5], [True, True, True]),
        "underfilled filter=none iterative=off": cell([0.5, 0.4, 0.5], [True, True, False]),
        "lossy filter=none iterative=off": cell([0.9, 0.8, 1.0], [False, False, False]),
        "noisy filter=none iterative=off": cell([0.9, 1.0, 1.0], [False, False, False]),
        "clean filter=none iterative=off": cell([1.0, 1.0, 1.0], [False, False, False]),
    }, plan_misses=[f"planless filter=none iterative=off at abc1234 build {b}" for b in (1, 2, 3)]))
    causes = {m["setting"].split(" ")[0]: [m["cause"], *m["also_matched"]] for m in out["misses"]}
    assert causes == {"planless": ["plan", "filter", "index"], "underfilled": ["filter", "index"], "lossy": ["index"]}
    assert [u["setting"].split(" ")[0] for u in out["unstable"]] == ["noisy"]
    assert out["by_cause"] == {"plan": 1, "filter": 1, "index": 1} and set(out["by_cause"]) == set(APPROXIMATE_RULES)
    lossy = next(m for m in out["misses"] if m["setting"].startswith("lossy"))
    assert lossy["evidence"]["builds_missing"] == 2
    assert lossy["evidence"]["label_recall_exact"] == 1.0
    assert lossy["evidence"]["label_recall_approximate"] == 0.5


def test_filtered_exact_label_recall_is_omitted_for_filters_without_labels():
    record = grid_record("filtered-grid", {"s filter=bucket-50 iterative=off": cell([0.5, 0.5, 0.5], [False] * 3)})
    record["exact"]["c"]["bucket-50"] = {"top_symbols": []}
    evidence = attribute_approximate(record)["misses"][0]["evidence"]
    assert "label_recall_exact" not in evidence


def test_plan_misses_are_scoped_to_the_setting_commit_and_build():
    key = "hnsw m=4 ef_search=10"
    record = grid_record("ann-grid", {key: cell([0.5, 0.5, 0.5], [False] * 3)},
                         plan_misses=[f"{key} at abc1234 build 1"])
    assert attribute_approximate(record)["misses"][0]["cause"] == "plan"
    record["settings"][key] = cell([1.0, 0.5, 0.5], [False] * 3)
    assert attribute_approximate(record)["misses"][0]["cause"] == "index"
    record["plan_misses"] = [f"{key} at fffffff build {b}" for b in (1, 2, 3)]
    assert attribute_approximate(record)["misses"][0]["cause"] == "index"
    record["plan_misses"] = [f"{key.replace('10', '100')} at abc1234 build {b}" for b in (1, 2, 3)]
    assert attribute_approximate(record)["misses"][0]["cause"] == "index"


@pytest.mark.parametrize("change", [
    {"k": 5},
    {"dataset": {"manifest_sha256": "0" * 64, "split": "dev"}},
    {"dataset": {"manifest_sha256": hashlib.sha256(b"m").hexdigest(), "split": "heldout"}},
])
def test_grid_records_measured_under_other_conditions_are_refused(ann_world, change):
    record = dict(grid_record("ann-grid", {}), **change)
    with pytest.raises(ValueError, match="was measured with manifest"):
        build_attribution(ann_world["manifest"], b"m", ann_world["store"], None, Split.DEV, 3, [record])


@pytest.mark.parametrize("k", [0, -1])
def test_nonpositive_k_is_refused(ann_world, k):
    with pytest.raises(ValueError, match="k must be >= 1"):
        build_attribution(ann_world["manifest"], b"m", ann_world["store"], None, Split.DEV, k, [])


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


def test_cli_missing_files_print_an_error_instead_of_a_traceback(tmp_path, capsys):
    assert main(["attribute", "--grid-record", str(tmp_path / "missing.json")]) == 2
    assert main(["ann-diff", str(tmp_path / "a.json"), str(tmp_path / "b.json")]) == 2
    err = capsys.readouterr().err
    assert err.count("error: ") == 2 and "missing.json" in err


def test_cli_attribute_takes_k_from_the_grid_record(ann_world, tmp_path, capsys, monkeypatch):
    import euclidean.cli as cli

    seen = {}

    def fake_build(manifest, manifest_bytes, store, cache, split, k, records):
        seen["k"] = k
        raise ValueError("stop here")
    monkeypatch.setattr(cli, "build_attribution", fake_build)
    record = tmp_path / "grid.json"
    record.write_text(json.dumps({"kind": "ann-grid", "k": 3}), encoding="utf-8")
    assert main(["attribute", "--grid-record", str(record)]) == 2
    assert seen["k"] == 3
    assert main(["attribute", "--grid-record", str(record), "--k", "5"]) == 2
    assert seen["k"] == 5
