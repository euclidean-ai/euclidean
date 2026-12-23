import subprocess

import numpy as np
import pytest

from euclidean.experiments.ann import GridSpec, IndexBuild, load_grid, overlap, setting_key, spread

from euclidean.corpus.distractors import DistractorSpec, build_distractors
from euclidean.corpus.store import ChunkStore, build_version
from euclidean.dataset.gitrepo import GitRepo
from euclidean.dataset.manifest import Manifest, assign_split
from euclidean.embed import MODELS, EmbeddingCache, HashEmbedder
from euclidean.engines.pg import PgEngine, PgError
from euclidean.experiments.ann import run_ann_grid
from euclidean.search.methods import entry_document, entry_document_id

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


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def commit(repo, files):
    for path, text in files.items():
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "c")
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    pgserver = pytest.importorskip("pgserver")
    pytest.importorskip("psycopg")
    return pgserver.get_server(str(tmp_path_factory.mktemp("pg")), cleanup_mode="stop")


@pytest.fixture
def world(tmp_path, server):
    click = tmp_path / "click"
    click.mkdir()
    git(click, "init", "-q")
    base = commit(click, {"src/pkg/core.py": "class Command:\n    def main(self):\n        return 1\n\n\n"
                                             "def prompt():\n    return input()\n"})
    fix = commit(click, {"src/pkg/core.py": "class Command:\n    def main(self):\n        return 2\n\n\n"
                                            "def prompt():\n    return input()\n"})
    dist = tmp_path / "repos" / "o__d"
    dist.mkdir(parents=True)
    git(dist, "init", "-q")
    lines = "".join(f"def helper_{i}(value):\n    return value + {i}\n\n\n" for i in range(40))
    dsha = commit(dist, {"lib/dist/many.py": lines})
    cases = []
    for i, q in enumerate(["main returns the wrong value", "prompt hangs", "command main", "helper value"]):
        cid = f"case-{i}"
        cases.append({"id": cid, "query": q + " in the command line tool", "query_source": "issue_closes",
                      "relevant_files": ["src/pkg/core.py"], "relevant_symbols": ["src/pkg/core.py::Command.main"],
                      "label_source": "fix_commit", "source_ref": f"i{i}", "fix_commit": fix, "base_commit": base,
                      "status": "reviewed", "split": assign_split(cid, 0.3).value})
    manifest = Manifest.model_validate({"schema_version": 1, "dataset": {
        "name": "pkg", "repo_url": "https://example.com/pkg.git", "commit_sha": fix,
        "corpus_globs": ["src/pkg/**/*.py"], "heldout_fraction": 0.3}, "cases": cases})
    store = ChunkStore(tmp_path / "store")
    build_version(GitRepo(click), base, ["src/pkg/**/*.py"], store)
    spec = DistractorSpec.model_validate({"schema_version": 1, "chunker": "symbol-v1", "python": "3.10",
                                          "distractors": [{"repo_url": "https://example.com/o/d.git",
                                                           "commit_sha": dsha, "paths": ["lib/dist"]}]})
    build = build_distractors(spec, tmp_path / "repos", store)
    cache = EmbeddingCache(store.root, MODELS["hash-test"])
    entries = store.version(base) + build.entries
    cache.ensure_documents({entry_document_id(e): entry_document(store, e) for e in entries}, HashEmbedder())
    cache.ensure_queries([c.query for c in manifest.cases], HashEmbedder())
    pg = PgEngine(server.get_uri())
    pg.conn.execute("DROP SCHEMA IF EXISTS euclidean CASCADE")
    pg._setup()
    version = pg.info()["pgvector_version"]
    grid = GridSpec.model_validate(dict(GRID, images={"local": dict(GRID["images"]["local"],
                                                                     pgvector_version=version)}))
    yield {"manifest": manifest, "store": store, "spec": spec, "build": build, "cache": cache, "pg": pg,
           "grid": grid}
    pg.close()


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
