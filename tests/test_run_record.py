import subprocess

import pytest
import yaml

from euclidean.cli import main
from euclidean.corpus.store import ChunkStore, StoreError, build_version
from euclidean.dataset.gitrepo import GitRepo
from euclidean.dataset.manifest import assign_split, load_manifest
from euclidean.search.baselines import LargestFileBaseline, RandomBaseline

V1 = {
    "src/pkg/core.py": "class Command:\n    def main(self):\n        return 1\n\n\ndef prompt():\n    return input()\n",
    "src/pkg/util.py": "def helper():\n    return 0\n",
}
V2 = dict(V1, **{"src/pkg/core.py": V1["src/pkg/core.py"].replace("return 1", "return 2")})


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def commit(repo, files, message):
    for path, text in files.items():
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def project(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    base = commit(repo, V1, "base")
    fix = commit(repo, V2, "fix")
    cases = []
    for i, query in enumerate(["Command main returns the wrong value", "prompt hangs waiting for input",
                               "the helper is broken somehow", "main exits with status one"]):
        cid = f"case-{i}"
        cases.append({
            "id": cid, "query": query, "query_source": "issue_closes",
            "relevant_files": ["src/pkg/core.py"], "relevant_symbols": ["src/pkg/core.py::Command.main"],
            "label_source": "fix_commit", "source_ref": f"issue {i}", "fix_commit": fix, "base_commit": base,
            "status": "reviewed", "split": assign_split(cid, 0.3).value,
        })
    manifest = {"schema_version": 1,
                "dataset": {"name": "pkg", "repo_url": "https://example.com/pkg.git", "commit_sha": fix,
                            "corpus_globs": ["src/pkg/**/*.py"], "heldout_fraction": 0.3},
                "cases": cases}
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return {"tmp": tmp_path, "repo": repo, "manifest": path, "store": tmp_path / "store", "base": base, "fix": fix}


def test_store_shares_unchanged_chunks_across_versions(project):
    store = ChunkStore(project["store"])
    repo = GitRepo(project["repo"])
    a = build_version(repo, project["base"], ["src/pkg/**/*.py"], store)
    b = build_version(repo, project["fix"], ["src/pkg/**/*.py"], store)
    assert len(a) == len(b) == 4
    assert len(store.texts()) == 5
    assert ChunkStore(project["store"]).version(project["base"]) == a


def test_missing_version_is_a_clear_error(project):
    with pytest.raises(StoreError, match="build-corpus"):
        ChunkStore(project["store"]).version("0" * 40)


def test_baselines_are_deterministic(project):
    store = ChunkStore(project["store"])
    entries = build_version(GitRepo(project["repo"]), project["base"], ["src/pkg/**/*.py"], store)
    case = load_manifest(project["manifest"]).cases[0]
    assert RandomBaseline().rank(case, entries) == RandomBaseline().rank(case, list(reversed(entries)))
    assert [e.path for e in LargestFileBaseline().rank(case, entries)][0] == "src/pkg/core.py"


def test_two_runs_give_byte_identical_records(project, capsys):
    common = ["--manifest", str(project["manifest"]), "--store", str(project["store"])]
    assert main(["build-corpus", "--repo", str(project["repo"]), *common]) == 0
    outs = []
    for name in ("a.json", "b.json"):
        out = project["tmp"] / name
        assert main(["run", *common, "--method", "random", "--method", "largest-file", "--k", "3",
                     "--out", str(out)]) == 0
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]
    assert b'"record_schema": 1' in outs[0]
    assert "flags: I label-incomplete" in capsys.readouterr().out


def test_heldout_needs_an_explicit_flag(project, capsys):
    rc = main(["run", "--manifest", str(project["manifest"]), "--store", str(project["store"]),
               "--method", "random", "--split", "heldout"])
    assert rc == 2
    assert "allow-heldout" in capsys.readouterr().err


def test_run_without_a_built_corpus_fails_cleanly(project, capsys):
    rc = main(["run", "--manifest", str(project["manifest"]), "--store", str(project["store"]),
               "--method", "random"])
    assert rc == 2
    assert "build-corpus" in capsys.readouterr().err


def test_embedded_methods_run_twice_identically(project, capsys):
    common = ["--manifest", str(project["manifest"]), "--store", str(project["store"])]
    assert main(["build-corpus", "--repo", str(project["repo"]), *common]) == 0
    assert main(["embed", *common, "--model", "hash-test"]) == 0
    outs = []
    for name in ("e1.json", "e2.json"):
        out = project["tmp"] / name
        assert main(["run", *common, "--method", "bm25", "--method", "exact", "--model", "hash-test",
                     "--k", "3", "--out", str(out), "--timings", str(project["tmp"] / "t.json")]) == 0
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]
    record = __import__("json").loads(outs[0])
    assert set(record["methods"]) == {"bm25", "exact:hash-test@numpy"}
    assert record["embeddings"]["hash-test"]["normalized"] is True
    assert "p50_ms" in (project["tmp"] / "t.json").read_text()


def test_exact_without_embeddings_fails_cleanly(project, capsys):
    common = ["--manifest", str(project["manifest"]), "--store", str(project["store"])]
    assert main(["build-corpus", "--repo", str(project["repo"]), *common]) == 0
    assert main(["run", *common, "--method", "exact", "--model", "hash-test"]) == 2
    assert "euclidean embed" in capsys.readouterr().err


def test_ts_rank_needs_the_pgvector_engine(project, capsys):
    assert main(["run", "--manifest", str(project["manifest"]), "--store", str(project["store"]),
                 "--method", "ts_rank:raw"]) == 2
    assert "--engine pgvector" in capsys.readouterr().err
