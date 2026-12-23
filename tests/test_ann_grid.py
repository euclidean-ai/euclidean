import numpy as np
import pytest

from euclidean.experiments.ann import GridSpec, IndexBuild, load_grid, overlap, setting_key, spread

from euclidean.engines.pg import PgError
from euclidean.experiments.ann import run_ann_grid
from euclidean.search.methods import entry_document_id

GRID = {
    "schema_version": 1, "name": "t", "model": "hash-test", "split": "dev", "k": 3, "repeats": 2,
    "fetch_multiplier": 2, "max_fetch_multiplier": 8, "iterative_scan": "off", "maintenance_work_mem": "64MB",
    "images": {"local": {"image": "pgserver", "digest": "sha256:" + "0" * 64, "pgvector_version": "0.0.0"}},
    "builds": [{"kind": "hnsw", "params": {"m": 4, "ef_construction": 16}, "query_values": [5, 40]},
               {"kind": "ivfflat", "params": {"lists": 2}, "query_values": [1, 2]}],
}


def test_grid_validation():
    GridSpec.model_validate(GRID)
    with pytest.raises(ValueError, match="needs exactly"):
        IndexBuild.model_validate({"kind": "hnsw", "params": {"lists": 2}, "query_values": [1]})
    with pytest.raises(ValueError, match="must not repeat"):
        GridSpec.model_validate(dict(GRID, builds=[GRID["builds"][0], GRID["builds"][0]]))
    with pytest.raises(ValueError, match="max_fetch_multiplier"):
        GridSpec.model_validate(dict(GRID, max_fetch_multiplier=1))
    with pytest.raises(ValueError, match="digest"):
        GridSpec.model_validate(dict(GRID, images={"x": {"image": "i", "digest": "sha256:abc",
                                                          "pgvector_version": "1"}}))


def test_registered_grid_file_loads():
    grid, sha = load_grid("experiments/m3a/grid.yaml")
    assert len(sha) == 64 and {"pgvector-0.8.7", "pgvector-1.0.0"} == set(grid.images)


def test_setting_key_overlap_and_spread():
    hnsw = IndexBuild.model_validate(GRID["builds"][0])
    assert setting_key(hnsw, 40) == "hnsw ef_construction=16 m=4 ef_search=40"
    assert overlap(["a", "b"], ["b", "c"]) == 0.5
    assert overlap([], []) == 1.0
    assert spread([0.5, 1.0, 0.75]) == {"mean": 0.75, "min": 0.5, "max": 1.0}


def test_overlap_ignores_repeated_ids():
    assert overlap(["a", "a", "b"], ["a", "a", "b"]) == 1.0
    assert overlap(["a", "b"], ["a", "a", "b", "c"]) == pytest.approx(2 / 3)


@pytest.fixture
def world(ann_world):
    grid = GridSpec.model_validate(dict(GRID, images={"local": dict(GRID["images"]["local"],
                                                                     pgvector_version=ann_world["version"])}))
    return dict(ann_world, grid=grid)


def run(w):
    return run_ann_grid(w["manifest"], b"manifest", w["store"], w["spec"].key, {"counts": w["build"].counts},
                        w["cache"], w["pg"], w["grid"], "sha", "local")


def test_grid_run_reports_ann_recall_with_spread_and_uses_the_index(world):
    record, timings = run(world)
    assert record["kind"] == "ann-grid" and not record["plan_misses"]
    assert set(record["settings"]) == {"hnsw ef_construction=16 m=4 ef_search=5",
                                       "hnsw ef_construction=16 m=4 ef_search=40",
                                       "ivfflat lists=2 probes=1", "ivfflat lists=2 probes=2"}
    for setting in record["settings"].values():
        s = setting["summary"]["ann_recall_symbols"]
        assert 0.0 <= s["min"] <= s["mean"] <= s["max"] <= 1.0
        assert len(setting["builds"]) == 2
    assert record["corpus"]["rows"] and all(r == 43 for r in record["corpus"]["rows"].values())
    assert timings["builds_ms"] and timings["queries_ms"]


def test_exact_reference_is_deterministic_across_runs(world):
    assert run(world)[0]["exact"] == run(world)[0]["exact"]


def test_wrong_pgvector_version_is_refused(world):
    grid = GridSpec.model_validate(dict(GRID))
    with pytest.raises(PgError, match="pins 0.0.0"):
        run_ann_grid(world["manifest"], b"m", world["store"], world["spec"].key, {}, world["cache"], world["pg"],
                     grid, "sha", "local")


def test_index_builds_reject_unknown_settings(world):
    pg = world["pg"]
    with pytest.raises(PgError, match="needs exactly"):
        pg.build_ann_index("hnsw", {"lists": 2}, "64MB")
    with pytest.raises(PgError, match="maintenance_work_mem"):
        pg.build_ann_index("ivfflat", {"lists": 2}, "lots")


def test_ann_search_stops_at_k_distinct_symbols(world):
    pg, cache = world["pg"], world["cache"]
    entries = world["store"].version(world["build"].key)
    vectors = cache.documents.get([entry_document_id(e) for e in entries])
    pg.load_ann_corpus(cache.spec.dim, list(zip(entries, vectors)))
    pg.build_ann_index("ivfflat", {"lists": 1}, "64MB")
    rows, fetched = pg.ann_search("ivfflat", 1, np.asarray(vectors[0]), 5, 2, 8)
    assert len({e.symbol_id for e, _ in rows}) == 5 and fetched == 10
