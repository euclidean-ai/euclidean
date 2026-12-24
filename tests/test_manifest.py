import copy

import pytest
import yaml

from euclidean.dataset.manifest import (
    ManifestError,
    Split,
    assign_split,
    check_against_repo,
    check_case,
    load_manifest,
)

SHA = "2247b35ea1c47c727d7a06e51fa280e12a863ff6"
FIX = "0551bf5" + "a" * 33
PARENT = "1234abc" + "b" * 33


def make_case(case_id, status="reviewed", **over):
    case = {
        "id": case_id,
        "query": "Help text is wrapped at the wrong width",
        "query_source": "issue_closes",
        "relevant_files": ["src/click/formatting.py"],
        "relevant_symbols": ["src/click/formatting.py::HelpFormatter.write_usage"],
        "label_source": "fix_commit",
        "source_ref": "0551bf5",
        "fix_commit": FIX,
        "base_commit": PARENT,
        "status": status,
        "split": assign_split(case_id, 0.3).value,
    }
    case.update(over)
    return case


BASE = {
    "schema_version": 1,
    "dataset": {
        "name": "click",
        "repo_url": "https://github.com/pallets/click.git",
        "commit_sha": SHA,
        "corpus_globs": ["src/**/*.py"],
        "heldout_fraction": 0.3,
    },
    "cases": [make_case("c1"), make_case("c2", status="candidate")],
}


def write(tmp_path, data):
    p = tmp_path / "manifest.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


def test_valid_manifest_loads(tmp_path):
    m = load_manifest(write(tmp_path, BASE))
    assert len(m.cases) == 2


def test_only_reviewed_cases_are_scored(tmp_path):
    m = load_manifest(write(tmp_path, BASE))
    scored = m.scored_cases(Split.DEV) + m.scored_cases(Split.HELDOUT)
    assert [c.id for c in scored] == ["c1"]


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d["dataset"].update(commit_sha="2247b35"), "40-character"),
        (lambda d: d["cases"].append(make_case("c1")), "duplicate case id"),
        (lambda d: d["cases"][0].update(relevant_files=[]), "relevant_files"),
        (lambda d: d["cases"][0].update(relevant_symbols=["src/click/core.py::Option"]), "not in relevant_files"),
        (lambda d: d["cases"][0].update(status="approved"), "status"),
        (lambda d: d["cases"][0].update(extra_field=1), "extra"),
        (lambda d: d["cases"][0].update(query_source="pr_text"), "pr_text query"),
        (lambda d: d["cases"][0].update(query_source="commit_message"), "commit_message query"),
        (lambda d: d["cases"][0].pop("query_source"), "query_source"),
        (lambda d: d["cases"][1].update(status="reviewed"), "share the query source"),
        (lambda d: d["cases"][0].update(split="heldout" if d["cases"][0]["split"] == "dev" else "dev"), "hash split"),
        (lambda d: d["cases"][0].pop("base_commit"), "needs fix_commit and base_commit"),
        (lambda d: d["cases"][0].update(fix_commit="0551bf5"), "40-character"),
        (lambda d: d["cases"][0].update(base_commit=FIX), "parent of fix_commit"),
        (lambda d: d["cases"][0].update(dropped_symbols=["src/click/formatting.py::HelpFormatter.write_usage"]),
         "both relevant and dropped"),
        (lambda d: d["cases"][0].update(dropped_symbols=["_HELP"]), "dropped symbol"),
    ],
)
def test_invalid_manifests_are_rejected(tmp_path, mutate, message):
    data = copy.deepcopy(BASE)
    mutate(data)
    with pytest.raises(ManifestError, match=message):
        load_manifest(write(tmp_path, data))


def test_candidates_may_share_a_query_source(tmp_path):
    # BASE already has c1 (reviewed) and c2 (candidate) with the same source_ref.
    data = copy.deepcopy(BASE)
    data["cases"].append(make_case("c3", status="rejected"))
    assert len(load_manifest(write(tmp_path, data)).cases) == 3


def test_split_is_stable():
    assert assign_split("click-0551bf5", 0.3) == assign_split("click-0551bf5", 0.3)


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(ManifestError, match="not found"):
        load_manifest(tmp_path / "nope.yaml")


def test_check_against_repo_reports_missing_labels(tmp_path):
    m = load_manifest(write(tmp_path, BASE))
    problems = check_against_repo(m, repo_files={"src/click/formatting.py"}, repo_symbols=set())
    assert any("HelpFormatter.write_usage" in p for p in problems)


def test_dropped_symbols_mark_a_case_label_incomplete(tmp_path):
    data = copy.deepcopy(BASE)
    data["cases"][0]["dropped_symbols"] = ["src/click/core.py::_HELP_OPTION_STORAGE_NAME"]
    m = load_manifest(write(tmp_path, data))
    assert m.cases[0].label_incomplete
    assert not m.cases[1].label_incomplete


def test_author_review_cases_need_no_commits(tmp_path):
    data = copy.deepcopy(BASE)
    case = make_case("c4", label_source="author_review", source_ref="reviewer note")
    del case["fix_commit"], case["base_commit"]
    data["cases"].append(case)
    assert load_manifest(write(tmp_path, data)).cases[-1].fix_commit is None


def test_check_case_names_the_base_commit(tmp_path):
    m = load_manifest(write(tmp_path, BASE))
    problems = check_case(m.cases[0], repo_files=set(), repo_symbols=set())
    assert problems and all("its base commit" in p for p in problems)


@pytest.mark.parametrize("source", ["pr_text", "commit_message"])
@pytest.mark.parametrize("status", ["candidate", "rejected"])
def test_fix_queries_can_be_retained_without_scoring(tmp_path, source, status):
    data = copy.deepcopy(BASE)
    data["cases"][1].update(query_source=source, status=status)
    assert load_manifest(write(tmp_path, data)).cases[1].query_source.value == source
