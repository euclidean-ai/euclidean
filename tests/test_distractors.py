import json
import subprocess

import pytest

from euclidean.corpus.distractors import (DistractorError, DistractorSpec, build_distractors, distractor_summary,
                                          select_files)
from euclidean.corpus.store import ChunkStore

FILES = {
    "src/pkg/a.py": "def alpha():\n    return 1\n",
    "src/pkg/b.py": "class Beta:\n    def run(self):\n        return 2\n",
    "src/pkg/broken.py": "def broken(:\n",
    "src/pkg/tests/test_a.py": "def test_alpha():\n    assert True\n",
    "src/pkg/_vendor/dep.py": "def dep():\n    return 3\n",
    "src/pkgx/c.py": "def gamma():\n    return 4\n",
    "README.md": "readme\n",
}


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def make_repo(root, files):
    root.mkdir(parents=True)
    git(root, "init", "-q")
    for path, text in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "init")
    return git(root, "rev-parse", "HEAD")


def spec(entries, exclude=("**/tests/**", "**/_vendor/**")):
    return DistractorSpec.model_validate({"schema_version": 1, "chunker": "symbol-v1", "python": "3.10",
                                          "exclude": list(exclude), "distractors": entries})


def test_select_files_keeps_package_python_only():
    chosen = select_files(set(FILES), ["src/pkg"], ["**/tests/**", "**/_vendor/**"])
    assert chosen == ["src/pkg/a.py", "src/pkg/b.py", "src/pkg/broken.py"]


@pytest.mark.parametrize(
    "change, message",
    [
        ({"commit_sha": "abc123"}, "40-character"),
        ({"repo_url": "git@github.com:o/r.git"}, "https URL"),
    ],
)
def test_bad_repo_entries_are_rejected(change, message):
    entry = {"repo_url": "https://example.com/o/r.git", "commit_sha": "a" * 40, "paths": ["src"]}
    entry.update(change)
    with pytest.raises(ValueError, match=message):
        spec([entry])


def test_spec_rejects_other_patterns_and_chunkers():
    entry = {"repo_url": "https://example.com/o/r.git", "commit_sha": "a" * 40, "paths": ["src"]}
    with pytest.raises(ValueError, match="must look like"):
        spec([entry], exclude=["tests/*.py"])
    with pytest.raises(ValueError, match="symbol-v1"):
        DistractorSpec.model_validate({"schema_version": 1, "chunker": "symbol-v9", "python": "3.10",
                                       "distractors": [entry]})


def test_build_skips_unparseable_files_and_records_counts(tmp_path):
    sha = make_repo(tmp_path / "repos" / "o__r", FILES)
    s = spec([{"repo_url": "https://example.com/o/r.git", "commit_sha": sha, "paths": ["src/pkg"]}])
    store = ChunkStore(tmp_path / "store")
    build = build_distractors(s, tmp_path / "repos", store)
    assert build.counts == {"o/r": 3}
    assert build.skipped == ["o/r:src/pkg/broken.py: SyntaxError"]
    assert {e.symbol for e in store.version(s.key)} == {"alpha", "Beta", "Beta.run"}
    assert distractor_summary(store, s.key)["total"] == 3
    assert json.loads((store.root / "distractors" / f"{s.key}.json").read_text())["key"] == s.key


def test_same_path_in_two_repos_is_an_error(tmp_path):
    sha1 = make_repo(tmp_path / "repos" / "o__one", {"src/pkg/a.py": "def a():\n    return 1\n"})
    sha2 = make_repo(tmp_path / "repos" / "o__two", {"src/pkg/a.py": "def b():\n    return 2\n"})
    s = spec([{"repo_url": "https://example.com/o/one.git", "commit_sha": sha1, "paths": ["src/pkg"]},
              {"repo_url": "https://example.com/o/two.git", "commit_sha": sha2, "paths": ["src/pkg"]}])
    with pytest.raises(DistractorError, match="both o/one and o/two"):
        build_distractors(s, tmp_path / "repos", ChunkStore(tmp_path / "store"))


def test_missing_build_is_a_clear_error(tmp_path):
    with pytest.raises(DistractorError, match="build-distractors"):
        distractor_summary(ChunkStore(tmp_path / "store"), "distractors-0")


def test_spec_key_changes_with_content():
    entry = {"repo_url": "https://example.com/o/r.git", "commit_sha": "a" * 40, "paths": ["src"]}
    other = dict(entry, commit_sha="b" * 40)
    assert spec([entry]).key == spec([entry]).key != spec([other]).key
