import math

import pytest

from euclidean.search.bm25 import BM25Index
from euclidean.search.tokenize import split_identifier, tokenize, tsquery_or_literal, tsvector_literal


@pytest.mark.parametrize(
    "token, parts",
    [
        ("KeyboardInterrupt", ["keyboard", "interrupt"]),
        ("get_help_option", ["get", "help", "option"]),
        ("Command.main", ["command", "main"]),
        ("click/core.py", ["click", "core", "py"]),
        ("HTTPServer", ["http", "server"]),
        ("_HELP_OPTION_STORAGE_NAME", ["help", "option", "storage", "name"]),
        ("utf8", ["utf"]),
    ],
)
def test_split_identifier(token, parts):
    assert split_identifier(token) == parts


def test_tokenize_keeps_the_whole_identifier_and_its_parts():
    assert tokenize("KeyboardInterrupt in Command.main") == [
        "keyboardinterrupt", "keyboard", "interrupt", "in", "command.main", "command", "main"]
    assert tokenize("the prompt") == ["the", "prompt"]


def test_tsvector_and_tsquery_literals():
    assert tsvector_literal(["main", "command", "main"]) == "'command':2 'main':1,3"
    assert tsquery_or_literal(["main", "command", "main"]) == "'command' | 'main'"
    assert tsquery_or_literal([]) == ""


def test_bm25_prefers_rare_terms_and_matches_the_formula():
    docs = {"a": ["click", "prompt", "abort"], "b": ["click", "prompt", "prompt"], "c": ["click", "echo"]}
    index = BM25Index.build(docs)
    scores = index.scores(["click", "abort"])
    assert max(scores, key=scores.get) == "a"
    idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    norm = 1.2 * (1 - 0.75 + 0.75 * 3 / (8 / 3))
    expected = idf * 1 * 2.2 / (1 + norm) + index.idf("click") * 1 * 2.2 / (1 + norm)
    assert scores["a"] == pytest.approx(expected)


def test_bm25_returns_only_matching_documents():
    index = BM25Index.build({"a": ["x"], "b": ["y"]})
    assert index.scores(["x"]).keys() == {"a"}
    assert index.scores(["zzz"]) == {}
