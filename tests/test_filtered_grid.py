import copy

import numpy as np
import pytest

from euclidean.engines.pg import PgError, bucket_of, filter_sql
from euclidean.experiments.diff import DiffError, diff_records, render_markdown
from euclidean.experiments.filtered import FilteredGridSpec, FilterSpec, load_filtered_grid, run_filtered_grid

GRID = {
    "schema_version": 1, "name": "f", "model": "hash-test", "split": "dev", "k": 3, "repeats": 2,
    "fetch_multiplier": 2, "max_fetch_multiplier": 8, "maintenance_work_mem": "64MB",
    "images": {"local": {"image": "pgserver", "digest": "sha256:" + "0" * 64, "pgvector_version": "0.0.0"}},
    "builds": [{"kind": "hnsw", "params": {"m": 4, "ef_construction": 16}, "query_values": [40]},
               {"kind": "ivfflat", "params": {"lists": 2}, "query_values": [2]}],
    "filters": [{"kind": "none"}, {"kind": "target"}, {"kind": "bucket", "percent": 50}],
    "iterative_modes": {"hnsw": ["default", "off", "strict_order"], "ivfflat": ["default", "off", "relaxed_order"]},
}


def test_filter_and_grid_validation():
    with pytest.raises(ValueError, match="percent is required"):
        FilterSpec.model_validate({"kind": "bucket"})
    with pytest.raises(ValueError, match="between 1 and 99"):
        FilterSpec.model_validate({"kind": "bucket", "percent": 100})
    with pytest.raises(ValueError, match="does not support"):
        FilteredGridSpec.model_validate(dict(GRID, iterative_modes={"hnsw": ["off"], "ivfflat": ["strict_order"]}))
    with pytest.raises(ValueError, match="no entry for ivfflat"):
        FilteredGridSpec.model_validate(dict(GRID, iterative_modes={"hnsw": ["off"]}))
    with pytest.raises(ValueError, match="filters must not repeat"):
        FilteredGridSpec.model_validate(dict(GRID, filters=[{"kind": "none"}, {"kind": "none"}]))


def test_registered_m3b_grid_loads():
    grid, sha = load_filtered_grid("experiments/m3b/grid.yaml")
    assert len(sha) == 64 and {f.label() for f in grid.filters} == {"none", "target", "bucket<50", "bucket<10",
                                                                    "bucket<1"}


def test_buckets_are_stable_and_spread():
    ids = [f"{i:064x}" for i in range(2000)]
    buckets = [bucket_of(d) for d in ids]
    assert buckets == [bucket_of(d) for d in ids]
    assert set(buckets) <= set(range(100)) and 0.4 < sum(b < 50 for b in buckets) / len(buckets) < 0.6


def test_filter_sql_accepts_only_known_shapes():
    assert filter_sql("none", None) == ""
    assert filter_sql("target", None) == "WHERE source = 'target'"
    assert filter_sql("bucket", 10) == "WHERE bucket < 10"
    for filter_kind, bucket_percent in (("bucket", None), ("bucket", 0), ("path", None)):
        with pytest.raises(PgError):
            filter_sql(filter_kind, bucket_percent)


@pytest.fixture
def filtered(ann_world):
    grid = FilteredGridSpec.model_validate(dict(GRID, images={"local": dict(GRID["images"]["local"],
                                                                             pgvector_version=ann_world["version"])}))
    return dict(ann_world, grid=grid)


def run(w):
    return run_filtered_grid(w["manifest"], b"manifest", w["store"], w["spec"].key, {"counts": w["build"].counts},
                             w["cache"], w["pg"], w["grid"], "sha", "local")


def test_filtered_run_records_cells_plans_and_selectivity(filtered):
    record, timings = run(filtered)
    assert record["kind"] == "filtered-grid"
    cells = record["cells"]
    target = cells["hnsw ef_construction=16 m=4 ef_search=40 filter=target iterative=off"]
    assert "recall" in target["summary"] and "ann_recall_symbols" in target["summary"]
    bucket = cells["ivfflat lists=2 probes=2 filter=bucket<50 iterative=default"]
    assert "recall" not in bucket["summary"]
    assert all(any("ann_corpus_idx" in p for p in c["plans"]) for c in cells.values())
    assert record["plan_misses"] == []
    (selectivity,) = record["corpus"]["selectivity"].values()
    assert selectivity["none"] == 1.0 and selectivity["target"] == pytest.approx(3 / 43, abs=1e-6)
    assert timings["builds_ms"] and timings["queries_ms"]
    if not filtered["pg"].supports_iterative_scan():
        assert "hnsw ef_construction=16 m=4 ef_search=40 filter=none iterative=strict_order" in record["unsupported_cells"]
        assert not any("strict_order" in key or "relaxed_order" in key for key in cells)


def test_filtered_exact_reference_is_deterministic(filtered):
    assert run(filtered)[0]["exact"] == run(filtered)[0]["exact"]


def test_unsupported_iterative_mode_is_refused_not_silently_skipped(filtered):
    pg = filtered["pg"]
    if pg.supports_iterative_scan():
        pytest.skip("this pgvector supports iterative scans")
    with pytest.raises(PgError, match="needs pgvector >= 0.8.0"):
        pg.ann_query("hnsw", 40, np.ones(filtered["cache"].spec.dim, dtype=np.float32), 3, "strict_order")


def test_diff_flags_only_changes_beyond_build_spread(filtered):
    a, _ = run(filtered)
    b = copy.deepcopy(a)
    b["grid"]["image"], b["engine"]["pgvector_version"] = "other", "9.9.9"
    same = diff_records(a, b)
    assert same["summary"]["cells_changed"] == 0 and same["exact_reference_identical"]
    key = "ivfflat lists=2 probes=2 filter=none iterative=off"
    b["cells"][key]["summary"]["ann_recall_symbols"] = {"mean": -1.0, "min": -1.0, "max": -1.0}
    changed = diff_records(a, b)
    assert [c["key"] for c in changed["cells"] if c["metrics"]["ann_recall_symbols"]["changed"]] == [key]
    assert "Upgrade diff: pgvector" in render_markdown(changed)


def test_diff_refuses_records_from_different_grids(filtered):
    a, _ = run(filtered)
    b = copy.deepcopy(a)
    b["grid"]["sha256"] = "different"
    with pytest.raises(DiffError, match="grid.sha256"):
        diff_records(a, b)


def test_diff_refuses_different_distractor_content(filtered):
    a, _ = run(filtered)
    b = copy.deepcopy(a)
    b["corpus"]["distractors_sha256"] = "different"
    with pytest.raises(DiffError, match="distractors_sha256"):
        diff_records(a, b)


def test_diff_refuses_unknown_metric(filtered):
    a, _ = run(filtered)
    with pytest.raises(DiffError, match="ann_recal_symbols"):
        diff_records(a, copy.deepcopy(a), metric="ann_recal_symbols")


def test_diff_of_a_label_metric_averages_only_cells_that_score_labels(filtered):
    a, _ = run(filtered)
    b = copy.deepcopy(a)
    b["grid"]["image"] = "other"
    diff = diff_records(a, b, metric="recall")
    scoring = [k for k, c in a["cells"].items() if "recall" in c["summary"]]
    assert 0 < len(scoring) < len(a["cells"])
    assert diff["summary"]["cells_compared"] == len(scoring) and diff["summary"]["mean_delta"] == 0.0


def test_a_filter_that_keeps_no_rows_reports_no_recall_instead_of_a_perfect_one(ann_world):
    from euclidean.diagnose.attribution import attribute_approximate

    grid = FilteredGridSpec.model_validate(dict(
        GRID, filters=[{"kind": "none"}, {"kind": "bucket", "percent": 1}],
        images={"local": dict(GRID["images"]["local"], pgvector_version=ann_world["version"])}))
    record, _ = run_filtered_grid(ann_world["manifest"], b"manifest", ann_world["store"], ann_world["spec"].key,
                                  {"counts": ann_world["build"].counts}, ann_world["cache"], ann_world["pg"], grid,
                                  "sha", "local")
    empty = {cid for cid, refs in record["exact"].items() if not refs["bucket<1"]["top_symbols"]}
    assert empty
    for key, cell in record["cells"].items():
        for build in cell["builds"]:
            for cid, result in build.items():
                assert result["reference_symbols"] == len(record["exact"][cid][key.split("filter=")[1].split()[0]]
                                                          ["top_symbols"])
                assert ("ann_recall_symbols" in result["metrics"]) == (result["reference_symbols"] > 0)
        if "filter=bucket<1" in key:
            assert cell["empty_reference_cases"] == len(empty)
            if len(empty) == len(record["exact"]):
                assert "ann_recall_symbols" not in cell["summary"]
        else:
            assert cell["empty_reference_cases"] == 0 and "ann_recall_symbols" in cell["summary"]
    attribution = attribute_approximate(record)
    assert not any("filter=bucket<1" in m["setting"] for m in attribution["misses"] + attribution["unstable"])
    b = copy.deepcopy(record)
    b["grid"]["image"] = "other"
    assert diff_records(record, b)["summary"]["cells_changed"] == 0


def test_changed_cases_are_listed_only_inside_changed_cells(filtered):
    a, _ = run(filtered)
    b = copy.deepcopy(a)
    b["grid"]["image"] = "other"
    key = "ivfflat lists=2 probes=2 filter=none iterative=off"
    case = next(iter(b["cells"][key]["builds"][0]))
    for build in b["cells"][key]["builds"]:
        build[case]["metrics"]["ann_recall_symbols"] = -1.0
    quiet = {c["key"]: c for c in diff_records(a, b)["cells"]}[key]
    assert not quiet["metrics"]["ann_recall_symbols"]["changed"] and quiet["changed_cases"] == []
    b["cells"][key]["summary"]["ann_recall_symbols"] = {"mean": -1.0, "min": -1.0, "max": -1.0}
    loud = {c["key"]: c for c in diff_records(a, b)["cells"]}[key]
    assert loud["metrics"]["ann_recall_symbols"]["changed"] and loud["changed_cases"] == [case]


def test_cli_cell_line_without_recall():
    from euclidean.cli import format_filtered_cell

    empty = {"summary": {}, "underfilled_cases": 0, "empty_reference_cases": 3}
    line = format_filtered_cell("k", empty)
    assert "ann_recall n/a" in line and "empty_reference 3" in line
    stats = {"mean": 0.5, "min": 0.25, "max": 1.0}
    full = {"summary": {"ann_recall_symbols": stats}, "underfilled_cases": 1, "empty_reference_cases": 0}
    assert "ann_recall 0.500 [0.250-1.000]" in format_filtered_cell("k", full)
