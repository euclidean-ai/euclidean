import subprocess

import pytest

from euclidean.corpus.distractors import DistractorSpec, build_distractors
from euclidean.corpus.store import ChunkStore, build_version
from euclidean.dataset.gitrepo import GitRepo
from euclidean.dataset.manifest import Manifest, assign_split
from euclidean.embed import MODELS, EmbeddingCache, HashEmbedder
from euclidean.engines.pg import PgEngine
from euclidean.search.methods import entry_document, entry_document_id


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
def ann_world(tmp_path, server):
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
    yield {"manifest": manifest, "store": store, "spec": spec, "build": build, "cache": cache, "pg": pg,
           "version": pg.info()["pgvector_version"]}
    pg.close()
