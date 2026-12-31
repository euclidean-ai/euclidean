import json
from pathlib import Path

import pytest

from euclidean.cli import main

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "leave-policy"
CASE = {"id": "q1", "question": "When does leave expire?",
        "required_passages": [{"doc_id": "hr/leave.txt", "text": "Leave expires on 31 March."}]}
RESULT = {"case_id": "q1", "chunks": [{"doc_id": "hr/leave.txt", "text": "Leave expires"}]}


def example(results, k):
    return main(["evidence", "--cases", str(EXAMPLE / "cases.jsonl"), "--results", str(EXAMPLE / results),
                 "--documents", str(EXAMPLE / "documents"), "--k", str(k)])


@pytest.fixture
def run(tmp_path, capsys):
    (tmp_path / "docs" / "hr").mkdir(parents=True)
    (tmp_path / "docs" / "hr" / "leave.txt").write_text("Leave policy\n\nLeave expires on\n31 March.\n", encoding="utf-8")

    def command(cases, results, encoding="utf-8"):
        for name, records in (("cases", cases), ("results", results)):
            lines = [r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) for r in records]
            (tmp_path / name).write_text("\n".join(lines) + "\n", encoding=encoding)
        code = main(["evidence", "--cases", str(tmp_path / "cases"), "--results", str(tmp_path / "results"),
                     "--documents", str(tmp_path / "docs")])
        return code, capsys.readouterr()

    return command


def test_the_example_loses_the_exception_after_the_chunks_get_smaller(capsys):
    assert example("before.jsonl", 3) == 0
    assert "passage: complete, 106 of 106 characters" in capsys.readouterr().out
    assert example("after.jsonl", 3) == 0
    out = capsys.readouterr().out
    assert "right document returned: yes" in out
    assert "passage: partial, 69 of 106 characters" in out
    assert 'missing: "unless the employee was on protected leave."' in out
    assert example("after.jsonl", 4) == 0
    assert "passage: complete, 106 of 106 characters" in capsys.readouterr().out


def test_the_readme_shows_the_real_output(capsys):
    example("after.jsonl", 3)
    assert capsys.readouterr().out in (ROOT / "README.md").read_text(encoding="utf-8")


def test_an_answer_key_with_extra_fields_is_accepted(run):
    passage = {**CASE["required_passages"][0], "char_start": 14, "char_end": 40}
    case = {**CASE, "required_passages": [passage], "reference_answer": "31 March", "multi_hop": False, "strata": {}}
    code, output = run([case], [RESULT])
    assert code == 0
    assert "passage: partial, 12 of 22 characters" in output.out


def test_files_saved_with_a_byte_order_mark_are_read(run):
    code, output = run([CASE], [RESULT], encoding="utf-8-sig")
    assert (code, output.err) == (0, "")


def test_a_line_separator_inside_a_text_does_not_split_the_line(run):
    code, output = run([{**CASE, "question": "When\u2028exactly?"}], [RESULT])
    assert (code, output.err) == (0, "")


def test_an_empty_search_result_is_absent_and_not_an_error(run):
    code, output = run([CASE], [{"case_id": "q1", "chunks": []}])
    assert code == 0
    assert "right document returned: no" in output.out
    assert "passage: absent, 0 of 22 characters" in output.out


def test_every_required_passage_is_reported_on_its_own(run):
    passages = [*CASE["required_passages"], {"doc_id": "hr/leave.txt", "text": "Leave policy"}]
    code, output = run([{**CASE, "required_passages": passages}], [RESULT])
    assert code == 0
    assert [line.split(",")[0].strip() for line in output.out.splitlines() if "passage:" in line] == [
        "passage: partial", "passage: absent"]


@pytest.mark.parametrize("cases, results, message", [
    pytest.param([CASE], [{**RESULT, "case_id": "q2"}], "q1: no result line", id="case without a result"),
    pytest.param([CASE], [RESULT, {**RESULT, "case_id": "q2"}], "q2: a result line without a case", id="extra result"),
    pytest.param([CASE, CASE], [RESULT], "cases line 2: q1 is already used", id="case id used twice"),
    pytest.param([CASE], [RESULT, "{oops"], "results line 2: Invalid JSON", id="broken JSON"),
    pytest.param([{"id": "q1", "question": "?"}], [RESULT], "cases line 1: required_passages", id="missing field"),
    pytest.param([], [RESULT], "cases: no records", id="empty file"),
    pytest.param([{**CASE, "required_passages": [{"doc_id": "../cases", "text": "Leave"}]}], [RESULT],
                 "has no file named ../cases", id="file outside the folder"),
    pytest.param([{**CASE, "required_passages": [{"doc_id": "hr/leave.txt", "text": "Leave expires on 30 April"}]}],
                 [RESULT], "q1: the required passage was found 0 times", id="quote not in the document"),
    pytest.param([CASE], [{**RESULT, "chunks": [{"doc_id": "hr/leave.txt", "text": "Leave"}]}],
                 "q1: returned chunk 1 was found 2 times", id="chunk with two places"),
])
def test_bad_input_stops_with_a_reason(run, cases, results, message):
    code, output = run(cases, results)
    assert code == 2
    assert output.out == ""
    assert output.err.startswith("error: ")
    assert message in output.err


def test_a_document_that_is_not_text_is_named(tmp_path, run):
    (tmp_path / "docs" / "hr" / "leave.txt").write_bytes(b"\xff\xfe\x00")
    code, output = run([CASE], [RESULT])
    assert code == 2
    assert "leave.txt: not UTF-8 text" in output.err
