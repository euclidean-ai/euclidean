import copy

import pytest

from euclidean.cli import main
from euclidean.dataset.lint import lint_manifest
from euclidean.dataset.manifest import Manifest
from test_manifest import BASE, make_case, write


def test_lint_warns_on_label_mentions_duplicates_and_fix_sources():
    data = copy.deepcopy(BASE)
    data["cases"] = [
        make_case("c1", query="Broken formatting.py in HelpFormatter.write_usage"),
        make_case("c2", status="candidate", query_source="commit_message",
                  query="  broken   formatting.py in HelpFormatter.write_usage "),
        make_case("c3", status="candidate", query_source="pr_text",
                  query="Another problem with writes", source_ref="other"),
        make_case("c4", status="rejected", query_source="pr_text",
                  query="Broken formatting.py in HelpFormatter.write_usage"),
    ]
    manifest = Manifest.model_validate(data)
    before = manifest.model_dump()
    findings = lint_manifest(manifest)
    assert [(f.case_id, f.code) for f in findings] == [
        ("c1", "file_mention"), ("c1", "symbol_mention"),
        ("c2", "fix_query"), ("c2", "file_mention"), ("c2", "symbol_mention"),
        ("c2", "duplicate_query"), ("c3", "fix_query"),
    ]
    assert manifest.model_dump() == before
    assert lint_manifest(manifest) == findings


@pytest.mark.parametrize("query", [
    "Incorrect output from write_usage_extra and formatting.py_backup",
    "The command output wraps incorrectly",
])
def test_lint_does_not_match_partial_identifiers(query):
    data = copy.deepcopy(BASE)
    data["cases"] = [make_case("c1", query=query)]
    assert lint_manifest(Manifest.model_validate(data)) == []


def test_lint_matches_short_symbol_and_windows_path():
    data = copy.deepcopy(BASE)
    data["cases"] = [make_case("c1", query=r"write_usage fails in src\click\formatting.py")]
    assert [f.code for f in lint_manifest(Manifest.model_validate(data))] == [
        "file_mention", "symbol_mention",
    ]


def test_lint_cli_exit_codes_and_read_only(tmp_path, capsys):
    data = copy.deepcopy(BASE)
    path = write(tmp_path, data)
    before = path.read_bytes()
    args = ["lint", "--manifest", str(path)]
    assert main(args) == 0
    assert "duplicate_query" in capsys.readouterr().out
    assert main(args + ["--strict"]) == 1
    assert path.read_bytes() == before
    data["cases"][0].update(query_source="commit_message")
    assert main(["lint", "--manifest", str(write(tmp_path, data))]) == 2
    assert "commit_message query" in capsys.readouterr().err
    data["cases"] = [make_case("c1")]
    assert main(["lint", "--manifest", str(write(tmp_path, data)), "--strict"]) == 0
    assert "0 warnings" in capsys.readouterr().out
