from euclidean.corpus.chunker import chunk_id, chunk_source, matches_corpus

SOURCE = '''import os

LIMIT = 3


class Option:
    """Doc."""

    name = "x"

    def get_default(self, ctx):
        def inner():
            return 2
        return inner()

    def other(self):
        return 1


def top():
    pass
'''


def by_symbol(chunks):
    return {c.symbol: c for c in chunks}


def test_class_chunk_holds_header_and_attributes_not_methods():
    chunks = by_symbol(chunk_source("src/pkg/a.py", SOURCE))
    text = chunks["Option"].text
    assert 'class Option:' in text and 'name = "x"' in text
    assert "def get_default" not in text and "def other" not in text


def test_nested_function_is_its_own_chunk():
    chunks = by_symbol(chunk_source("src/pkg/a.py", SOURCE))
    assert "def inner" not in chunks["Option.get_default"].text
    assert "return inner()" in chunks["Option.get_default"].text
    assert "return 2" in chunks["Option.get_default.inner"].text


def test_chunks_do_not_share_lines():
    chunks = chunk_source("src/pkg/a.py", SOURCE)
    lines = [line for c in chunks for line in c.text.splitlines() if line.strip()]
    assert len(lines) == len(set(lines))
    assert {c.symbol for c in chunks} == {"LIMIT", "Option", "Option.get_default", "Option.get_default.inner",
                                          "Option.other", "top"}


def test_chunk_id_depends_on_text_and_chunker_version():
    assert chunk_id("a") == chunk_id("a")
    assert chunk_id("a") != chunk_id("b")
    assert chunk_id("a", "symbol-v1") != chunk_id("a", "symbol-v2")


def test_corpus_globs_match_nested_paths():
    assert matches_corpus("src/click/core.py", ["src/click/**/*.py"])
    assert matches_corpus("src/click/sub/x.py", ["src/click/**/*.py"])
    assert not matches_corpus("tests/test_core.py", ["src/click/**/*.py"])
