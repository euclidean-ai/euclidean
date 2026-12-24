import pytest

from euclidean.diagnose.attribution import attribute_approximate
from euclidean.experiments.ann import GridSpec, run_ann_grid
from euclidean.experiments.filtered import FilteredGridSpec, run_filtered_grid

ISSUE = "https://github.com/euclidean-ai/euclidean/issues/13"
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


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"plan is a miss cause, not its own section: {ISSUE}")
@pytest.mark.parametrize("kind", ["ann-grid", "filtered-grid"])
def test_skipped_index_is_reported_apart_from_recall_misses(world_without_index, kind):
    out = attribute_approximate(run_grid(world_without_index, kind, 40))
    assert out["misses"] == [] and "plan" not in out["by_cause"]
    assert out.get("plan_misses")


@pytest.mark.parametrize("kind", ["ann-grid", "filtered-grid"])
def test_a_small_ef_search_underfills_without_a_filter(ann_world, kind):
    record = run_grid(ann_world, kind, 2)
    assert record["plan_misses"] == []
    assert all(r["underfilled"] for r in case_results(record))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"underfill without a filter is called filter: {ISSUE}")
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
