from __future__ import annotations

import re

import numpy as np

from euclidean.corpus.store import Entry
from euclidean.embed import ModelSpec
from euclidean.search.tokenize import tsquery_or_literal, tsvector_literal

SCHEMA = "euclidean"
TSRANK_NORMALIZATION = 0
_VECTOR_INDEX = re.compile(r"\busing\s+(hnsw|ivfflat)\b", re.I)


class PgError(RuntimeError):
    pass


def _table(spec: ModelSpec) -> str:
    return f"{SCHEMA}.emb_{re.sub(r'[^a-z0-9]', '_', spec.name)}"


def _until_k_symbols(ranked: list[tuple[Entry, float]], k: int) -> list[tuple[Entry, float]]:
    seen: set[str] = set()
    for i, (entry, _) in enumerate(ranked):
        if entry.symbol_id not in seen and len(seen) == k:
            return ranked[:i]
        seen.add(entry.symbol_id)
    return ranked


class PgEngine:
    def __init__(self, dsn: str, statement_timeout_ms: int = 30000):
        try:
            import psycopg
            from pgvector.psycopg import register_vector
        except ImportError as exc:
            raise PgError("pgvector support is not installed; run `uv sync --extra pg`") from exc
        try:
            self.conn = psycopg.connect(dsn, autocommit=True, connect_timeout=10)
        except psycopg.OperationalError as exc:
            raise PgError(f"cannot connect to Postgres: {exc}") from exc
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.conn.execute(f"SET statement_timeout = {int(statement_timeout_ms)}")
        self._setup()

    def close(self) -> None:
        self.conn.close()

    def _setup(self) -> None:
        c = self.conn
        c.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
        c.execute(f"""CREATE TABLE IF NOT EXISTS {SCHEMA}.entries (
            commit text NOT NULL, chunk_id text NOT NULL, path text NOT NULL, symbol text NOT NULL,
            start_line int NOT NULL, end_line int NOT NULL,
            PRIMARY KEY (commit, path, start_line, symbol))""")
        c.execute(f"""CREATE TABLE IF NOT EXISTS {SCHEMA}.versions (
            commit text PRIMARY KEY, n_entries int NOT NULL)""")
        c.execute(f"""CREATE TABLE IF NOT EXISTS {SCHEMA}.docs (
            chunk_id text NOT NULL, path text NOT NULL, symbol text NOT NULL, template text NOT NULL,
            raw_tsv tsvector NOT NULL, split_tsv tsvector NOT NULL,
            PRIMARY KEY (chunk_id, path, symbol, template))""")

    def info(self) -> dict:
        server = self.conn.execute("SHOW server_version").fetchone()[0]
        ext = self.conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
        return {"engine": "pgvector", "server_version": server, "pgvector_version": ext,
                "operator": "<=> (cosine distance)", "tsrank_normalization": TSRANK_NORMALIZATION,
                "text_search_config": "simple"}

    def load_version(self, commit: str, entries: list[Entry]) -> bool:
        row = self.conn.execute(f"SELECT n_entries FROM {SCHEMA}.versions WHERE commit = %s", (commit,)).fetchone()
        if row and row[0] == len(entries):
            return False
        with self.conn.transaction():
            self.conn.execute(f"DELETE FROM {SCHEMA}.entries WHERE commit = %s", (commit,))
            with self.conn.cursor().copy(
                    f"COPY {SCHEMA}.entries (commit, chunk_id, path, symbol, start_line, end_line) FROM STDIN") as cp:
                for e in entries:
                    cp.write_row((commit, e.chunk_id, e.path, e.symbol, e.start, e.end))
            self.conn.execute(f"""INSERT INTO {SCHEMA}.versions VALUES (%s, %s)
                ON CONFLICT (commit) DO UPDATE SET n_entries = EXCLUDED.n_entries""", (commit, len(entries)))
        return True

    def load_docs(self, template: str, docs: dict[tuple[str, str, str], tuple[str, list[str]]]) -> int:
        have = {tuple(r) for r in self.conn.execute(
            f"SELECT chunk_id, path, symbol FROM {SCHEMA}.docs WHERE template = %s", (template,))}
        todo = sorted(set(docs) - have)
        with self.conn.transaction(), self.conn.cursor() as cur:
            for key in todo:
                text, tokens = docs[key]
                cur.execute(f"""INSERT INTO {SCHEMA}.docs VALUES
                    (%s, %s, %s, %s, to_tsvector('simple', %s), %s::tsvector) ON CONFLICT DO NOTHING""",
                            (*key, template, text, tsvector_literal(tokens)))
        return len(todo)

    def load_embeddings(self, spec: ModelSpec, template: str, keys: list[tuple[str, str, str]],
                        vectors: np.ndarray) -> int:
        table = _table(spec)
        self.conn.execute(f"""CREATE TABLE IF NOT EXISTS {table} (
            chunk_id text NOT NULL, path text NOT NULL, symbol text NOT NULL, template text NOT NULL,
            embedding vector({spec.dim}) NOT NULL, PRIMARY KEY (chunk_id, path, symbol, template))""")
        have = {tuple(r) for r in self.conn.execute(
            f"SELECT chunk_id, path, symbol FROM {table} WHERE template = %s", (template,))}
        todo = [(key, v) for key, v in zip(keys, vectors) if tuple(key) not in have]
        with self.conn.transaction(), self.conn.cursor() as cur:
            for key, vec in todo:
                cur.execute(f"INSERT INTO {table} VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                            (*key, template, np.asarray(vec, dtype=np.float32)))
        return len(todo)

    def vector_indexes(self, spec: ModelSpec) -> list[str]:
        schema, name = _table(spec).split(".")
        rows = self.conn.execute("SELECT indexdef FROM pg_indexes WHERE schemaname = %s AND tablename = %s",
                                 (schema, name)).fetchall()
        return [r[0] for r in rows if _VECTOR_INDEX.search(r[0])]

    def _rows(self, rows) -> list[tuple[Entry, float]]:
        return [(Entry(r[0], r[1], r[2], r[3], r[4]), float(r[5])) for r in rows]

    def exact(self, spec: ModelSpec, template: str, commit: str, query: np.ndarray, k: int) -> list[tuple[Entry, float]]:
        indexes = self.vector_indexes(spec)
        if indexes:
            raise PgError(f"exact search needs a sequential scan, but {_table(spec)} has vector indexes: {indexes}")
        rows = self.conn.execute(f"""
            SELECT e.chunk_id, e.path, e.symbol, e.start_line, e.end_line, x.embedding <=> %s AS distance
            FROM {SCHEMA}.entries e JOIN {_table(spec)} x
              ON x.chunk_id = e.chunk_id AND x.path = e.path AND x.symbol = e.symbol AND x.template = %s
            WHERE e.commit = %s
            ORDER BY distance, e.chunk_id, e.path, e.start_line""",
            (np.asarray(query, dtype=np.float32), template, commit)).fetchall()
        return _until_k_symbols(self._rows(rows), k)

    def ts_rank(self, variant: str, template: str, commit: str, query_text: str, query_tokens: list[str],
                k: int) -> list[tuple[Entry, float]]:
        if variant == "raw":
            column = "raw_tsv"
            query_sql = """(SELECT string_agg(quote_literal(l), ' | ' ORDER BY l)::tsquery
                            FROM unnest(tsvector_to_array(to_tsvector('simple', %s))) AS l)"""
            param = query_text
        elif variant == "split":
            column = "split_tsv"
            query_sql = "%s::tsquery"
            param = tsquery_or_literal(query_tokens)
            if not param:
                return []
        else:
            raise PgError(f"unknown ts_rank variant {variant!r}")
        rows = self.conn.execute(f"""
            WITH q AS (SELECT {query_sql} AS query)
            SELECT e.chunk_id, e.path, e.symbol, e.start_line, e.end_line,
                   ts_rank(d.{column}, q.query, {TSRANK_NORMALIZATION}) AS score
            FROM q, {SCHEMA}.entries e JOIN {SCHEMA}.docs d
              ON d.chunk_id = e.chunk_id AND d.path = e.path AND d.symbol = e.symbol AND d.template = %s
            WHERE e.commit = %s AND q.query IS NOT NULL AND d.{column} @@ q.query
            ORDER BY score DESC, e.chunk_id, e.path, e.start_line""",
            (param, template, commit)).fetchall()
        return _until_k_symbols(self._rows(rows), k)
