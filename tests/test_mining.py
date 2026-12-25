import io
import subprocess

import pytest
import yaml

from euclidean.cli import main
from euclidean.dataset.gitrepo import GitRepo
from euclidean.dataset.manifest import Manifest
from euclidean.dataset.mining import (CLICK_SKIP_WORDS, CommitMessageQueries, GitHubQueries, MineSpec, MiningError,
                                      candidate_commits, dataset_entry, mine_cases, pathspecs, write_manifest)
from euclidean.dataset.review import ReviewError, review_at_terminal

BEFORE = "def parse(value):\n    return value\n\n\ndef render(value):\n    return str(value)\n"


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
    repo = tmp_path / "proj"
    repo.mkdir()
    git(repo, "init", "-q")
    commit(repo, {"src/pkg/core.py": BEFORE, "docs/index.md": "x\n"}, "initial import")
    shas = {
        "bug": commit(repo, {"src/pkg/core.py": BEFORE.replace("return value", "return value.strip()")},
                      "fix: parse keeps surrounding whitespace\n\nparse() returned ' a ' for input ' a '."),
        "feat": commit(repo, {"src/pkg/extra.py": "def extra():\n    return 1\n"},
                       "feat: add extra\n\nThis also fixes #12 by accident."),
        "lint": commit(repo, {"src/pkg/core.py": BEFORE.replace("return value", "return value.strip()  ")
                              .replace("str(value)", "str( value )")}, "Fix mypy findings in core"),
        "docs_only": commit(repo, {"docs/index.md": "fix the docs\n"}, "fix docs wording"),
        "render": commit(repo, {"src/pkg/core.py": BEFORE.replace("return value", "return value.strip()  ")
                                .replace("str( value )", "repr(value)").replace("str(value)", "repr(value)")},
                         "Fix render of None values"),
        "short": commit(repo, {"src/pkg/core.py": BEFORE.replace("return value", "return value.strip(' ')")
                               .replace("str(value)", "repr(value)")}, "fix"),
    }
    return repo, shas


def spec(**kw):
    return MineSpec(name="proj", case_prefix="proj", corpus_globs=("src/pkg/**/*.py",), **kw)


def test_pathspecs_keep_the_fixed_prefix_of_each_glob():
    assert pathspecs(("src/click/**/*.py",)) == ["src/click"]
    assert pathspecs(("src/a/*.py", "lib/b/**/*.py")) == ["lib/b", "src/a"]
    assert pathspecs(("**/*.py",)) == []
    assert pathspecs(("src/a/*.py", "*.py")) == []


@pytest.mark.parametrize("kw,match", [({"case_prefix": "Proj"}, "case prefix"), ({"max_cases": 0}, "max_cases"),
                                      ({"grep": "fix("}, "regular expression"), ({"min_files": 4}, "min_files")])
def test_spec_validation(kw, match):
    with pytest.raises(MiningError, match=match):
        MineSpec(**{"name": "p", "case_prefix": "p", "corpus_globs": ("src/**/*.py",), **kw})


def test_strict_subject_keeps_only_fix_subjects_and_drops_lint(project):
    repo, shas = project
    strict = [sha for sha, _, _ in candidate_commits(GitRepo(repo), spec())]
    assert strict == [shas["short"], shas["render"], shas["bug"]]
    loose = [sha for sha, _, _ in candidate_commits(GitRepo(repo), spec(strict_subject=False,
                                                                       skip_words=CLICK_SKIP_WORDS))]
    assert loose == [shas["short"], shas["render"], shas["lint"], shas["feat"], shas["bug"]]


def test_commit_message_mining_labels_the_parent_and_flags_leakage(project):
    repo, shas = project
    result = mine_cases(GitRepo(repo), spec(), CommitMessageQueries(GitRepo(repo)))
    by_id = {c["id"]: c for c in result.cases}
    bug = by_id[f"proj-{shas['bug'][:7]}"]
    assert bug["query_source"] == "commit_message" and bug["query"].startswith("fix: parse keeps")
    assert bug["relevant_symbols"] == ["src/pkg/core.py::parse"] and bug["status"] == "candidate"
    assert bug["base_commit"] == git(repo, "rev-parse", f"{shas['bug']}^") and "LEAKAGE RISK" in bug["notes"]
    assert by_id[f"proj-{shas['render'][:7]}"]["relevant_symbols"] == ["src/pkg/core.py::render"]
    assert f"proj-{shas['short'][:7]}" in result.scanned and f"proj-{shas['short'][:7]}" not in by_id
    assert any("too short" in s for s in result.skipped)


def test_mining_skips_a_matching_root_commit_and_keeps_newer_cases(tmp_path):
    repo = tmp_path / "root"
    repo.mkdir()
    git(repo, "init", "-q")
    root = commit(repo, {"src/pkg/core.py": BEFORE}, "fix: initial parse behaviour\n\nparse() existed already.")
    newer = commit(repo, {"src/pkg/core.py": BEFORE.replace("return value", "return value.strip()")},
                   "fix: parse keeps surrounding whitespace\n\nparse() returned ' a ' for input ' a '.")
    result = mine_cases(GitRepo(repo), spec(), CommitMessageQueries(GitRepo(repo)))
    assert [c["id"] for c in result.cases] == [f"proj-{newer[:7]}"]
    assert any(s.startswith(root[:7]) and "no parent commit" in s for s in result.skipped)


def test_max_cases_bounds_mining(project):
    repo, _ = project
    assert len(mine_cases(GitRepo(repo), spec(max_cases=1), CommitMessageQueries(GitRepo(repo))).cases) == 1


def fake_github(responses):
    calls = []

    def fetch(path):
        calls.append(path)
        return responses.get(path)
    return fetch, calls


def test_github_queries_prefer_issues_skip_pr_references_and_cache(tmp_path):
    fetch, calls = fake_github({
        "/pulls/5": {"number": 5, "title": "Fix parse", "body": "closes #6, closes #7", "html_url": "u/5"},
        "/issues/6": {"pull_request": {}, "title": "another PR"},
        "/issues/7": {"title": "parse breaks", "body": "<!-- hidden -->symptom", "html_url": "u/7"},
    })
    queries = GitHubQueries("owner/proj", tmp_path, fetch)
    q = queries.find("a" * 40, "Fix parse (#5)")
    assert (q.text, q.source.value, q.source_ref) == ("parse breaks\n\nsymptom", "issue_closes", "u/7")
    queries.find("a" * 40, "Fix parse (#5)")
    assert calls == ["/pulls/5", "/issues/6", "/issues/7"]


def test_github_queries_fall_back_to_pr_text_and_skip_release_prs(tmp_path):
    fetch, _ = fake_github({
        "/pulls/8": {"number": 8, "title": "Fix render", "body": "no issue here", "html_url": "u/8"},
        "/pulls/9": {"number": 9, "title": "Release 8.1.0", "body": "", "html_url": "u/9"},
    })
    queries = GitHubQueries("owner/proj", tmp_path, fetch)
    assert queries.find("b" * 40, "Fix render (#8)").source.value == "pr_text"
    assert queries.find("c" * 40, "Release (#9)").text == ""
    assert queries.find("d" * 40, "no pr here").note == "no PR found"
    with pytest.raises(MiningError, match="owner/name"):
        GitHubQueries("https://github.com/owner/proj", tmp_path)


def test_write_manifest_is_idempotent_and_refuses_another_dataset(project, tmp_path):
    repo, _ = project
    result = mine_cases(GitRepo(repo), spec(), CommitMessageQueries(GitRepo(repo)))
    out = tmp_path / "data" / "manifest.yaml"
    dataset = dataset_entry(spec(), "https://example.test/proj.git", git(repo, "rev-parse", "HEAD"))
    write_manifest(out, dataset, result)
    first = out.read_bytes()
    merged = write_manifest(out, dataset, result)
    assert out.read_bytes() == first and not merged.added
    with pytest.raises(MiningError, match="refusing to merge"):
        write_manifest(out, dict(dataset, corpus_globs=["lib/**/*.py"]), result)


def test_cli_mine_needs_a_repo_url_without_origin(project, tmp_path, capsys):
    repo, _ = project
    out = tmp_path / "m.yaml"
    assert main(["mine", "--repo", str(repo), "--name", "proj", "--glob", "src/pkg/**/*.py", "--out", str(out)]) == 2
    assert "pass --repo-url" in capsys.readouterr().err
    git(repo, "remote", "add", "origin", "https://example.test/proj.git")
    assert main(["mine", "--repo", str(repo), "--name", "proj", "--glob", "src/pkg/**/*.py", "--out", str(out)]) == 0
    data = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert data["dataset"]["repo_url"] == "https://example.test/proj.git" and len(data["cases"]) == 2


def reviewable(project, tmp_path):
    repo, _ = project
    result = mine_cases(GitRepo(repo), spec(), CommitMessageQueries(GitRepo(repo)))
    out = tmp_path / "manifest.yaml"
    write_manifest(out, dataset_entry(spec(), "https://example.test/proj.git", git(repo, "rev-parse", "HEAD")), result)
    return yaml.safe_load(out.read_text(encoding="utf-8"))


def scripted(answers):
    it = iter(answers)
    return lambda _prompt: next(it)


def test_terminal_review_records_decisions_rewrites_and_saves_each_step(project, tmp_path):
    data = reviewable(project, tmp_path)
    first, second = [c["id"] for c in data["cases"]]
    saves, said = [], []
    result = review_at_terminal(
        data, "Han", "2026-12-23",
        scripted(["w", "short", "w", "parse() keeps spaces around the value", "a", "x", "r", "no", "r", "lint only"]),
        said.append, lambda d: saves.append(Manifest.model_validate(d)))
    assert result.reviewed == [first] and result.rejected == [second] and result.rewritten == [first]
    cases = {c["id"]: c for c in data["cases"]}
    assert cases[first]["status"] == "reviewed" and cases[first]["query_source"] == "author_rewrite"
    assert cases[first]["query"] == "parse() keeps spaces around the value"
    assert "query rewritten (was commit_message" in cases[first]["notes"]
    assert "REVIEW 2026-12-23 by Han: rejected: lint only" in cases[second]["notes"]
    assert len(saves) == 3
    assert any("at least 10 characters" in s for s in said) and any("type a, r, w, s or q" in s for s in said)


@pytest.mark.parametrize("source", ["pr_text", "commit_message"])
def test_terminal_review_stays_on_the_case_when_accepting_breaks_the_schema(project, tmp_path, source):
    data = reviewable(project, tmp_path)
    first, second = [c["id"] for c in data["cases"]]
    data["cases"][0]["query_source"] = source
    said = []
    result = review_at_terminal(
        data, "Han", "2026-12-23",
        scripted(["a", "w", "parse() keeps spaces around the value", "a", "s"]),
        said.append, lambda d: Manifest.model_validate(d))
    assert any(s.startswith("not saved:") and source in s for s in said)
    assert result.reviewed == [first] and result.rewritten == [first] and result.skipped == [second]
    assert data["cases"][0]["status"] == "reviewed" and data["cases"][0]["query_source"] == "author_rewrite"
    assert data["cases"][0]["notes"].count("reviewed at the terminal") == 1


def test_dataset_entry_drops_credentials_from_the_repo_url():
    sha = "a" * 40
    for url, expected in [("https://user:TOKEN@example.test/o/r.git", "https://example.test/o/r.git"),
                          ("https://TOKEN@example.test/o/r.git", "https://example.test/o/r.git"),
                          ("https://example.test/o/r.git", "https://example.test/o/r.git"),
                          ("git@example.test:o/r.git", "git@example.test:o/r.git")]:
        assert dataset_entry(spec(), url, sha)["repo_url"] == expected


def test_terminal_review_quit_skip_and_human_owned_cases(project, tmp_path):
    data = reviewable(project, tmp_path)
    first, second = [c["id"] for c in data["cases"]]
    result = review_at_terminal(data, "Han", "d", scripted(["q"]), lambda _: None, lambda _: None)
    assert result.stopped and not result.reviewed
    data["cases"][0]["status"] = "rejected"
    shown = []
    result = review_at_terminal(data, "Han", "d", scripted(["s"]), shown.append, lambda _: None)
    assert result.skipped == [second] and all(first not in s for s in shown)
    with pytest.raises(ReviewError, match="not in the manifest"):
        review_at_terminal(data, "Han", "d", scripted([]), lambda _: None, lambda _: None, {"proj-missing"})
    with pytest.raises(ReviewError, match="name a person"):
        review_at_terminal(data, " ", "d", scripted([]), lambda _: None, lambda _: None)


def test_cli_review_refuses_piped_input(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("a\n"))
    assert main(["review", "--reviewer", "Han"]) == 2
    assert "interactive terminal" in capsys.readouterr().err
