import copy

import numpy as np
import pytest

from euclidean.cli import format_hypothesis
from euclidean.corpus.store import Entry
from euclidean.experiments.ann import GridError
from euclidean.experiments.diff import diff_records
from euclidean.experiments.filtered import (FilteredGridSpec, HypothesisRun, cell_key, load_filtered_grid,
                                            run_filtered_grid)
from euclidean.experiments.hypothesis import decide, mean_bounds, sample_entries, t_quantile, without_self

BUILD = {"kind": "hnsw", "params": {"m": 4, "ef_construction": 16}, "query_values": [40]}
HYPOTHESIS = {
    "id": "H1", "image": "local", "commit": "0" * 40, "seed": 7, "corpus_queries": 2, "target_queries": 2,
    "build": BUILD, "mode": "default", "control_mode": "off", "reported_modes": ["relaxed_order"],
    "verdict_filters": [{"kind": "bucket", "percent": 50}], "max_loss": 0.05, "alpha": 0.05,
}
GRID = {
    "schema_version": 1, "name": "h", "model": "hash-test", "split": "dev", "k": 3, "repeats": 2,
    "fetch_multiplier": 2, "max_fetch_multiplier": 8, "maintenance_work_mem": "64MB",
    "images": {"local": {"image": "pgserver", "digest": "sha256:" + "0" * 64, "pgvector_version": "0.0.0"}},
    "builds": [BUILD], "filters": [{"kind": "none"}, {"kind": "target"}, {"kind": "bucket", "percent": 50}],
    "iterative_modes": {"hnsw": ["default", "off", "relaxed_order"]}, "hypothesis": HYPOTHESIS,
}


def cell(differences, control_short=None, index_used=(True, True, True), thin=0):
    n = len(differences)
    return {"differences": list(differences), "control_short": control_short or [n, n, n],
            "index_used": list(index_used), "thin_references": thin}


def spread_around(mean, n=200, width=0.1):
    return [mean + (width if i % 2 else -width) for i in range(n)]


@pytest.mark.parametrize(("p", "df", "expected"), [(0.95, 199, 1.652547), (0.975, 199, 1.971957),
                                                   (0.95, 29, 1.699127), (0.975, 29, 2.045230)])
def test_t_quantile_matches_published_values(p, df, expected):
    assert t_quantile(p, df) == pytest.approx(expected, abs=1e-4)


def test_bounds_surround_the_mean_and_widen_with_more_cells():
    one, two = mean_bounds(spread_around(-0.02), 0.05, 1), mean_bounds(spread_around(-0.02), 0.05, 2)
    assert one["lower"] < one["mean"] == -0.02 < one["upper"]
    assert one["lower"] == two["lower"] and one["upper"] < two["upper"]


@pytest.mark.parametrize(("losses", "verdict"), [
    ((0.0, -0.01), "supported"), ((0.0, -0.10), "rejected"), ((0.0, -0.05), "inconclusive"),
    ((-0.10, -0.05), "rejected"),
])
def test_verdict_follows_the_bounds(losses, verdict):
    cells = {f"c{i}": cell(spread_around(m)) for i, m in enumerate(losses)}
    assert decide(cells, 0.05, 0.05)["verdict"] == verdict


def test_one_lossy_query_among_identical_ones_does_not_reject():
    assert decide({"c": cell([0.0] * 199 + [-1.0])}, 0.05, 0.05)["verdict"] == "supported"


def test_verdict_is_withheld_when_the_measurement_is_unsound():
    good = spread_around(0.0)
    skipped = decide({"a": cell(good), "b": cell(good, index_used=(True, False, True))}, 0.05, 0.05)
    assert skipped["verdict"] == "not_measured" and "b" in skipped["reason"]
    assert decide({"a": cell(good, thin=1)}, 0.05, 0.05)["verdict"] == "not_measured"
    assert decide({"a": cell([0.0] * 7)}, 0.05, 0.05)["verdict"] == "not_measured"
    control = decide({"a": cell(good, control_short=[200, 100, 200])}, 0.05, 0.05)
    assert control["verdict"] == "invalid" and "control" in control["reason"]


def test_sampling_is_stable_takes_one_per_group_and_refuses_too_few():
    entries = [Entry(f"c{f}-{i}", f"f{f}.py", f"s{i}", i, i) for f in range(20) for i in range(f + 1)]
    picked = sample_entries(entries, 10, 1, lambda e: e.path)
    assert len({entries[i].path for i in picked}) == 10
    shuffled = entries[::-1]
    assert [shuffled[i] for i in sample_entries(shuffled, 10, 1, lambda e: e.path)] == [entries[i] for i in picked]
    assert picked != sample_entries(entries, 10, 2, lambda e: e.path)
    with pytest.raises(ValueError, match="only 20 groups"):
        sample_entries(entries, 21, 1, lambda e: e.path)


def test_without_self_still_leaves_k_results():
    assert without_self(["a", "own", "b", "c"], "own", 3) == ["a", "b", "c"]
    assert without_self(["a", "b", "c", "d"], "own", 3) == ["a", "b", "c"]


@pytest.mark.parametrize(("change", "message"), [
    ({"image": "other"}, "not in images"),
    ({"build": dict(BUILD, query_values=[80])}, "not in builds"),
    ({"reported_modes": ["strict_order"]}, "not in iterative_modes"),
    ({"control_mode": "default"}, "must not repeat"),
    ({"verdict_filters": [{"kind": "bucket", "percent": 1}]}, "needs filters"),
    ({"verdict_filters": [{"kind": "target"}]}, "only bucket filters"),
])
def test_inconsistent_hypotheses_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        FilteredGridSpec.model_validate(dict(GRID, hypothesis=dict(HYPOTHESIS, **change)))


def test_registered_hypothesis():
    h = load_filtered_grid("experiments/m3b/grid.yaml")[0].hypothesis
    assert (h.id, h.image, h.mode, h.control_mode) == ("H1", "pgvector-1.0.0", "default", "off")
    assert [f.label() for f in h.verdict_filters] == ["bucket<10", "bucket<1"]
    assert (h.corpus_queries, h.max_loss, h.alpha, h.build.query_values) == (200, 0.05, 0.05, [40])


@pytest.fixture
def world(ann_world):
    base = ann_world["manifest"].cases[0].base_commit
    grid = FilteredGridSpec.model_validate(dict(
        GRID, hypothesis=dict(HYPOTHESIS, commit=base),
        images={"local": dict(GRID["images"]["local"], pgvector_version=ann_world["version"])}))
    return dict(ann_world, grid=grid)


def run(w, grid=None):
    return run_filtered_grid(w["manifest"], b"manifest", w["store"], w["spec"].key, {"counts": w["build"].counts},
                             w["cache"], w["pg"], grid or w["grid"], "sha", "local")


def test_run_stores_chunk_queries_beside_unchanged_cells(world):
    record, timings = run(world)
    h = record["hypothesis"]
    plain, _ = run(world, world["grid"].model_copy(update={"hypothesis": None}))
    assert "hypothesis" not in plain
    assert set(plain["cells"]) == set(record["cells"]) and plain["exact"] == record["exact"]
    assert h["verdict"] == "not_measured" and "fewer than 30 queries" in h["reason"]
    assert set(h["queries"]) == {"corpus", "target"} and all(len(q) == 2 for q in h["queries"].values())
    assert all(q["in_target"] for q in h["queries"]["target"].values())
    for queries in h["queries"].values():
        for own, query in queries.items():
            assert all(own not in symbols and len(symbols) <= 3 for symbols in query["exact"].values())
    for cells in h["results"].values():
        for result in cells.values():
            assert len(result["index_used"]) == 2
            for own, q in result["queries"].items():
                assert len(q["recall"]) == len(q["returned"]) == 2
                assert not any(own in missed for missed in q["missed"])
    assert any(name.startswith("H1 corpus queries") for name in timings["queries_ms"])
    assert diff_records(record, copy.deepcopy(record))["summary"]["cells_changed"] == 0


def test_chunk_queries_and_their_exact_reference_are_deterministic(world):
    assert run(world)[0]["hypothesis"]["queries"] == run(world)[0]["hypothesis"]["queries"]


def test_other_images_measure_but_do_not_decide(world):
    images = dict(world["grid"].images, other=world["grid"].images["local"])
    grid = world["grid"].model_copy(update={"images": images, "hypothesis": world["grid"].hypothesis.model_copy(
        update={"image": "other"})})
    h = run(world, grid)[0]["hypothesis"]
    assert h["verdict"] == "comparison_only" and h["bounds"] == {} and h["reported"]


def test_a_commit_without_a_reviewed_case_and_too_many_queries_are_refused(world):
    for change, message in (({"commit": "f" * 40}, "not the parent"), ({"corpus_queries": 50}, "only 2 groups")):
        grid = world["grid"].model_copy(update={"hypothesis": world["grid"].hypothesis.model_copy(update=change)})
        with pytest.raises(GridError, match=message):
            run(world, grid)


def test_extra_symbol_does_not_change_the_first_fetch(world, monkeypatch):
    run(world)
    pg, limits = world["pg"], []
    original = pg.ann_query

    def spy(kind, value, query, limit, *rest):
        limits.append(limit)
        return original(kind, value, query, limit, *rest)

    monkeypatch.setattr(pg, "ann_query", spy)
    vector = np.ones(world["cache"].spec.dim, dtype=np.float32)
    rows, fetched = pg.ann_search("hnsw", 40, vector, 3, 2, 8, "off", "", 4)
    assert limits[0] == 6 and fetched <= 24 and len({e.symbol_id for e, _ in rows}) == 4
    rows, _ = pg.ann_search("hnsw", 40, vector, 3, 2, 8, "off", "")
    assert len({e.symbol_id for e, _ in rows}) == 3


@pytest.mark.parametrize(("verdict", "difference", "warns"), [
    ("supported", -0.2, True), ("supported", -0.01, False), ("rejected", -0.2, False)])
def test_cli_warns_only_when_support_does_not_carry_over(world, verdict, difference, warns):
    h = run(world)[0]["hypothesis"]
    assert format_hypothesis(h)[0].startswith("H1: not_measured")
    h.update(verdict=verdict, bounds={"bucket<50": {"mean": 0.0, "lower": -0.01, "upper": 0.01}})
    h["dev_queries"]["bucket<50"] = {"difference": difference, "within_max_loss": difference >= -0.05}
    h["dev_queries"]["target"] = {"difference": -0.9, "within_max_loss": False}
    lines = format_hypothesis(h)
    assert any("WARNING" in line for line in lines) is warns
    assert any(f"dev queries, bucket<50: recall change {difference:+.3f}" in line for line in lines)


def test_summary_leaves_out_builds_that_skipped_the_index():
    grid = FilteredGridSpec.model_validate(GRID)
    spec = grid.hypothesis
    flt = spec.verdict_filters[0]
    none = next(f for f in grid.filters if f.kind == "none")
    runner = object.__new__(HypothesisRun)
    runner.spec, runner.grid, runner.value = spec, grid, spec.build.query_values[0]
    runner.queries = {"corpus": {"q": {"exact": {flt.label(): ["a"], "none": ["a"]}}}}
    key = cell_key(spec.build, runner.value, flt, spec.mode)
    base_key = cell_key(spec.build, runner.value, none, spec.mode)

    def result(recall, used):
        return {"index_used": used, "queries": {"q": {"recall": recall, "returned": [3, 3]}}}

    runner.results = {"corpus": {key: result([0.0, 1.0], [True, False]), base_key: result([1.0, 1.0], [True, True])}}
    summary = runner._summary("corpus", flt, spec.mode, ["q"])
    assert (summary["recall"], summary["unfiltered_recall"], summary["difference"]) == (0.0, 1.0, -1.0)
    assert summary["index_used"] == [True, False]
    runner.results["corpus"][key]["index_used"] = [False, False]
    summary = runner._summary("corpus", flt, spec.mode, ["q"])
    assert summary["recall"] is None and summary["difference"] is None
