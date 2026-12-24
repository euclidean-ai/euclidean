import copy

import pytest

from euclidean.cli import format_ann_setting
from euclidean.diagnose.attribution import attribute_approximate
from euclidean.experiments.ann import GridSpec, run_ann_grid
from euclidean.experiments.diff import DiffError, diff_records, render_markdown
from euclidean.experiments.filtered import FilteredGridSpec, run_filtered_grid

HNSW = {"kind": "hnsw", "params": {"m": 4, "ef_construction": 16}}


def run_grid(world, kind, ef_search):
    pinned = {"image": "pgserver", "digest": "sha256:" + "0" * 64, "pgvector_version": world["version"]}
    common = {"schema_version": 1, "name": "causes", "model": "hash-test", "split": "dev", "k": 3, "repeats": 3,
              "fetch_multiplier": 2, "max_fetch_multiplier": 8, "maintenance_work_mem": "64MB",
              "images": {"local": pinned}, "builds": [dict(HNSW, query_values=[ef_search])]}
    if kind == "ann-grid":
        runner, grid = run_ann_grid, GridSpec.model_validate(dict(common, iterative_scan="off"))
    else:
        runner, grid = run_filtered_grid, FilteredGridSpec.model_validate(
            dict(common, filters=[{"kind": "none"}, {"kind": "target"}], iterative_modes={"hnsw": ["off"]}))
    record, _ = runner(world["manifest"], b"manifest", world["store"], world["spec"].key, {}, world["cache"],
                       world["pg"], grid, "sha", "local")
    return record


def case_results(record):
    cells = record["settings"] if record["kind"] == "ann-grid" else record["cells"]
    return [result for cell in cells.values() for build in cell["builds"] for result in build.values()]


@pytest.fixture
def world_without_index(ann_world, monkeypatch):
    pg = ann_world["pg"]
    build = pg.build_ann_index

    def build_then_drop(*args):
        build(*args)
        pg.conn.execute("DROP INDEX euclidean.ann_corpus_idx")
    monkeypatch.setattr(pg, "build_ann_index", build_then_drop)
    return ann_world


@pytest.mark.parametrize("kind", ["ann-grid", "filtered-grid"])
def test_a_query_that_skips_the_index_loses_no_recall(world_without_index, kind):
    record = run_grid(world_without_index, kind, 40)
    assert record["plan_misses"]
    assert {r["metrics"]["ann_recall_symbols"] for r in case_results(record)} == {1.0}


@pytest.mark.parametrize("kind", ["ann-grid", "filtered-grid"])
def test_skipped_index_is_reported_apart_from_recall_misses(world_without_index, kind):
    out = attribute_approximate(run_grid(world_without_index, kind, 40))
    assert out["misses"] == [] and "plan" not in out["by_cause"]
    assert out["plan_misses"] and not any(p["recall_measured"] for p in out["plan_misses"])


@pytest.mark.parametrize("kind", ["ann-grid", "filtered-grid"])
def test_summaries_leave_out_builds_that_skipped_the_index(ann_world, monkeypatch, kind):
    pg = ann_world["pg"]
    build = pg.build_ann_index
    calls = []

    def drop_first(*args):
        build(*args)
        calls.append(args)
        if len(calls) == 1:
            pg.conn.execute("DROP INDEX euclidean.ann_corpus_idx")
    monkeypatch.setattr(pg, "build_ann_index", drop_first)
    record = run_grid(ann_world, kind, 2)
    assert {p["build"] for p in record["plan_misses"]} == {1}
    for cell in (record["settings"] if kind == "ann-grid" else record["cells"]).values():
        cases = len(cell["builds"][0])
        assert cell["index_used_cases"] == [0, cases, cases]
        assert {r["metrics"]["ann_recall_symbols"] for r in cell["builds"][0].values()} == {1.0}
        assert cell["summary"]["ann_recall_symbols"]["max"] < 1.0


def test_diff_shows_a_cell_that_stopped_using_the_index(ann_world, monkeypatch):
    before = run_grid(ann_world, "filtered-grid", 40)
    pg = ann_world["pg"]
    build = pg.build_ann_index

    def build_then_drop(*args):
        build(*args)
        pg.conn.execute("DROP INDEX euclidean.ann_corpus_idx")
    monkeypatch.setattr(pg, "build_ann_index", build_then_drop)
    after = run_grid(ann_world, "filtered-grid", 40)
    diff = diff_records(before, after)
    assert all(c["index_skipped"] == {"a": False, "b": True} for c in diff["cells"])
    assert "## Cells where a build skipped the vector index" in render_markdown(diff)


def test_cli_line_says_when_every_build_skipped_the_index(world_without_index):
    record = run_grid(world_without_index, "ann-grid", 40)
    (line,) = [format_ann_setting(key, s, 3) for key, s in record["settings"].items()]
    assert "ann_recall n/a  every build skipped the index" in line


@pytest.mark.parametrize("kind", ["ann-grid", "filtered-grid"])
def test_a_small_ef_search_underfills_without_a_filter(ann_world, kind):
    record = run_grid(ann_world, kind, 2)
    assert record["plan_misses"] == []
    assert all(r["underfilled"] for r in case_results(record))


@pytest.mark.parametrize("kind", ["ann-grid", "filtered-grid"])
def test_underfill_without_a_filter_is_an_index_miss(ann_world, kind):
    misses = attribute_approximate(run_grid(ann_world, kind, 2))["misses"]
    unfiltered = [m for m in misses if " filter=" not in m["setting"] or " filter=none " in m["setting"]]
    assert unfiltered
    assert {c for m in unfiltered for c in [m["cause"], *m["also_matched"]]} == {"index"}


def test_underfill_with_a_filter_is_a_filter_miss(ann_world):
    misses = attribute_approximate(run_grid(ann_world, "filtered-grid", 2))["misses"]
    filtered = [m for m in misses if " filter=target " in m["setting"]]
    assert filtered and {m["cause"] for m in filtered} == {"filter"}


def test_diff_of_two_runs_that_skipped_every_index_compares_no_cells(world_without_index):
    a = run_grid(world_without_index, "ann-grid", 40)
    diff = diff_records(a, copy.deepcopy(a))
    assert diff["summary"]["cells_compared"] == 0 and diff["summary"]["mean_delta"] is None
    assert all(c["index_skipped"] == {"a": True, "b": True} for c in diff["cells"])
    assert "## Cells where a build skipped the vector index" in render_markdown(diff)
    with pytest.raises(DiffError, match="ann_recal_symbols"):
        diff_records(a, copy.deepcopy(a), metric="ann_recal_symbols")
