from __future__ import annotations

import hashlib
import re

import numpy as np

from euclidean.corpus.store import Entry
from euclidean.embed import ModelSpec
from euclidean.search.tokenize import tsquery_or_literal, tsvector_literal

SCHEMA = "euclidean"
TSRANK_NORMALIZATION = 0
ANN_TABLE = f"{SCHEMA}.ann_corpus"
ANN_INDEX = "ann_corpus_idx"
INDEX_PARAMS = {"hnsw": ("ef_construction", "m"), "ivfflat": ("lists",)}
QUERY_SETTING = {"hnsw": "hnsw.ef_search", "ivfflat": "ivfflat.probes"}
ITERATIVE_MODES = {"hnsw": ("off", "strict_order", "relaxed_order"), "ivfflat": ("off", "relaxed_order")}
SCAN_SETTINGS = {"hnsw": ("hnsw.ef_search", "hnsw.iterative_scan", "hnsw.max_scan_tuples",
                          "hnsw.scan_mem_multiplier", "work_mem"),
                 "ivfflat": ("ivfflat.probes", "ivfflat.iterative_scan", "ivfflat.max_probes", "work_mem")}
FILTER_KINDS = ("none", "target", "bucket")


def bucket_of(document_id: str) -> int:
    return int(hashlib.sha256(document_id.encode("utf-8")).hexdigest()[:8], 16) % 100


def filter_sql(filter_kind: str, bucket_percent: int | None) -> str:
    if filter_kind == "none":
        return ""
    if filter_kind == "target":
        return "WHERE source = 'target'"
    if filter_kind == "bucket" and bucket_percent is not None and 1 <= int(bucket_percent) <= 99:
        return f"WHERE bucket < {int(bucket_percent)}"
    raise PgError(f"unknown filter {filter_kind!r} with bucket percent {bucket_percent!r}")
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

    def pgvector_version(self) -> tuple[int, ...]:
        raw = self.conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
        return tuple(int(x) for x in raw.split("."))

    def load_ann_corpus(self, dim: int, rows: list[tuple[Entry, np.ndarray]], target_paths: frozenset[str] = frozenset(),
                        buckets: list[int] | None = None) -> int:
        if buckets is not None and len(buckets) != len(rows):
            raise PgError(f"{len(buckets)} buckets for {len(rows)} rows")
        self.conn.execute(f"DROP TABLE IF EXISTS {ANN_TABLE}")
        self.conn.execute(f"""CREATE TABLE {ANN_TABLE} (
            chunk_id text NOT NULL, path text NOT NULL, symbol text NOT NULL,
            start_line int NOT NULL, end_line int NOT NULL, source text NOT NULL, bucket int NOT NULL,
            embedding vector({int(dim)}) NOT NULL)""")
        with self.conn.cursor().copy(f"""COPY {ANN_TABLE}
                (chunk_id, path, symbol, start_line, end_line, source, bucket, embedding)
                FROM STDIN WITH (FORMAT BINARY)""") as cp:
            cp.set_types(["text", "text", "text", "int4", "int4", "text", "int4", "vector"])
            for i, (e, vec) in enumerate(rows):
                source = "target" if e.path in target_paths else "distractor"
                cp.write_row((e.chunk_id, e.path, e.symbol, e.start, e.end, source,
                              buckets[i] if buckets is not None else 0, np.asarray(vec, dtype=np.float32)))
        self.conn.execute(f"ANALYZE {ANN_TABLE}")
        return len(rows)

    def build_ann_index(self, kind: str, params: dict[str, int], maintenance_work_mem: str) -> None:
        if kind not in INDEX_PARAMS or tuple(sorted(params)) != INDEX_PARAMS[kind]:
            raise PgError(f"{kind} index needs exactly {INDEX_PARAMS.get(kind)}, got {sorted(params)}")
        if not re.fullmatch(r"\d+(kB|MB|GB)", maintenance_work_mem):
            raise PgError(f"maintenance_work_mem {maintenance_work_mem!r} must look like 512MB")
        options = ", ".join(f"{k} = {int(v)}" for k, v in sorted(params.items()))
        self.conn.execute(f"DROP INDEX IF EXISTS {SCHEMA}.{ANN_INDEX}")
        self.conn.execute(f"SET maintenance_work_mem = '{maintenance_work_mem}'")
        self.conn.execute(f"CREATE INDEX {ANN_INDEX} ON {ANN_TABLE} USING {kind} (embedding vector_cosine_ops) "
                          f"WITH ({options})")

    def supports_iterative_scan(self) -> bool:
        return self.pgvector_version() >= (0, 8, 0)

    def _ann_settings(self, kind: str, value: int, iterative: str | None) -> None:
        self.conn.execute(f"SET LOCAL {QUERY_SETTING[kind]} = {int(value)}")
        self.conn.execute("SET LOCAL enable_seqscan = off")
        if iterative is not None:
            if iterative not in ITERATIVE_MODES[kind]:
                raise PgError(f"{kind} does not support iterative scan mode {iterative!r}")
            if self.supports_iterative_scan():
                self.conn.execute(f"SET LOCAL {kind}.iterative_scan = {iterative}")
            elif iterative != "off":
                raise PgError(f"iterative scan mode {iterative!r} needs pgvector >= 0.8.0")

    def effective_settings(self, kind: str, value: int, iterative: str | None) -> dict[str, str | None]:
        with self.conn.transaction():
            self._ann_settings(kind, value, iterative)
            return {name: self.conn.execute("SELECT current_setting(%s, true)", (name,)).fetchone()[0]
                    for name in SCAN_SETTINGS[kind]}

    def ann_query(self, kind: str, value: int, query: np.ndarray, limit: int,
                  iterative: str | None = "off", where: str = "") -> list[tuple[Entry, float]]:
        q = np.asarray(query, dtype=np.float32)
        with self.conn.transaction():
            self._ann_settings(kind, value, iterative)
            rows = self.conn.execute(f"""
                SELECT chunk_id, path, symbol, start_line, end_line, embedding <=> %s AS distance
                FROM {ANN_TABLE} {where} ORDER BY embedding <=> %s LIMIT %s""", (q, q, int(limit))).fetchall()
        ranked = self._rows(rows)
        return sorted(ranked, key=lambda r: (round(r[1], 6), r[0].chunk_id, r[0].path, r[0].start))

    def ann_plan(self, kind: str, value: int, query: np.ndarray, limit: int, iterative: str | None = "off",
                 where: str = "") -> str:
        q = np.asarray(query, dtype=np.float32)
        with self.conn.transaction():
            self._ann_settings(kind, value, iterative)
            return " | ".join(r[0].strip() for r in self.conn.execute(
                f"EXPLAIN (COSTS OFF) SELECT chunk_id FROM {ANN_TABLE} {where} ORDER BY embedding <=> %s LIMIT %s",
                (q, int(limit))))

    def ann_plan_uses_index(self, kind: str, value: int, query: np.ndarray, limit: int,
                            iterative: str | None = "off", where: str = "") -> bool:
        return ANN_INDEX in self.ann_plan(kind, value, query, limit, iterative, where)

    def ann_search(self, kind: str, value: int, query: np.ndarray, k: int, multiplier: int, max_multiplier: int,
                   iterative: str | None = "off", where: str = "",
                   symbols_needed: int | None = None) -> tuple[list[tuple[Entry, float]], int]:
        needed = k if symbols_needed is None else symbols_needed
        limit = k * multiplier
        while True:
            rows = self.ann_query(kind, value, query, limit, iterative, where)
            symbols = {e.symbol_id for e, _ in rows}
            if len(symbols) >= needed or len(rows) < limit or limit >= k * max_multiplier:
                return _until_k_symbols(rows, needed), limit
            limit = min(limit * 2, k * max_multiplier)
