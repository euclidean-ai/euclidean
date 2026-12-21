import numpy as np
import pytest

pgserver = pytest.importorskip("pgserver")
pytest.importorskip("psycopg")
pytest.importorskip("pgvector")

from euclidean.corpus.document import document_text
from euclidean.corpus.store import Entry
from euclidean.embed import MODELS, HashEmbedder, normalize
from euclidean.engines.pg import PgEngine, PgError
from euclidean.search.methods import numpy_exact
from euclidean.search.tokenize import tokenize

SPEC = MODELS["hash-test"]
COMMIT = "c" * 40
CHUNKS = {
    "k1": ("src/a.py", "Command.main", "def main(self):\n    except KeyboardInterrupt:\n        raise Abort()"),
    "k2": ("src/a.py", "prompt", "def prompt(text):\n    return input(text)"),
    "k3": ("src/b.py", "get_help_option", "def get_help_option(ctx):\n    return ctx.help_option"),
}


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    return pgserver.get_server(str(tmp_path_factory.mktemp("pg")), cleanup_mode="stop")


@pytest.fixture
def engine(server):
    pg = PgEngine(server.get_uri())
    pg.conn.execute("DROP SCHEMA IF EXISTS euclidean CASCADE")
    pg._setup()
    entries = [Entry(cid, p, s, i, i + 2) for i, (cid, (p, s, _)) in enumerate(sorted(CHUNKS.items()))]
    pg.load_version(COMMIT, entries)
    docs = {}
    for cid, (p, s, text) in CHUNKS.items():
        doc = document_text(p, s, text)
        docs[(cid, p, s)] = (doc, tokenize(doc))
    pg.load_docs("header-v1", docs)
    keys = sorted(docs)
    vectors = normalize(HashEmbedder().passages([docs[k][0] for k in keys]))
    pg.load_embeddings(SPEC, "header-v1", keys, vectors)
    yield pg, entries, keys, vectors
    pg.close()


def test_reloading_is_idempotent(engine):
    pg, entries, keys, vectors = engine
    assert pg.load_version(COMMIT, entries) is False
    assert pg.load_embeddings(SPEC, "header-v1", keys, vectors) == 0


def test_pgvector_exact_matches_numpy_exact(engine):
    pg, entries, keys, vectors = engine
    query = normalize(HashEmbedder().queries(["keyboard interrupt in prompt"]))[0]
    by_key = {(e.chunk_id, e.path, e.symbol): e for e in entries}
    expected = [e.chunk_id for e, _ in numpy_exact([by_key[k] for k in keys], vectors, query)]
    got = [e.chunk_id for e, _ in pg.exact(SPEC, "header-v1", COMMIT, query, 3)]
    assert got == expected


def test_split_tokens_find_camel_case_that_raw_text_misses(engine):
    pg = engine[0]
    query = "keyboard interrupt"
    raw = pg.ts_rank("raw", "header-v1", COMMIT, query, tokenize(query), 10)
    split = pg.ts_rank("split", "header-v1", COMMIT, query, tokenize(query), 10)
    assert raw == []
    assert [e.chunk_id for e, _ in split] == ["k1"]


def test_limit_counts_symbols_not_chunks(engine):
    pg, entries, keys, vectors = engine
    twin = ("k1b", "src/a.py", "Command.main")
    doc = document_text(twin[1], twin[2], "def main(self):\n    raise Abort()")
    pg.load_version(COMMIT, entries + [Entry(*twin, 9, 11)])
    pg.load_docs("header-v1", {twin: (doc, tokenize(doc))})
    pg.load_embeddings(SPEC, "header-v1", [twin], normalize(HashEmbedder().passages([doc])))
    query = normalize(HashEmbedder().queries(["main abort"]))[0]
    full = pg.exact(SPEC, "header-v1", COMMIT, query, 4)
    assert len({e.symbol_id for e, _ in full}) == 3
    for k in (1, 2, 3):
        got = pg.exact(SPEC, "header-v1", COMMIT, query, k)
        assert len({e.symbol_id for e, _ in got}) == k
        assert got == full[:len(got)]
    ranked = pg.ts_rank("split", "header-v1", COMMIT, "main abort", tokenize("main abort"), 1)
    assert len(ranked) == 2 and len({e.symbol_id for e, _ in ranked}) == 1


def test_exact_refuses_a_table_with_a_vector_index(engine):
    pg = engine[0]
    pg.conn.execute("CREATE INDEX ON euclidean.emb_hash_test USING hnsw (embedding vector_cosine_ops)")
    with pytest.raises(PgError, match="sequential scan"):
        pg.exact(SPEC, "header-v1", COMMIT, np.ones(SPEC.dim, dtype=np.float32) / np.sqrt(SPEC.dim), 3)
