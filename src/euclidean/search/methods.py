from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from euclidean.corpus.document import DOCUMENT_TEMPLATE, document_id, document_text
from euclidean.corpus.store import ChunkStore, Entry
from euclidean.dataset.manifest import BenchmarkCase
from euclidean.embed import EmbeddingCache
from euclidean.engines.pg import PgEngine
from euclidean.search.bm25 import B, K1, BM25Index
from euclidean.search.tokenize import TOKENIZER_VERSION, tokenize

SCORE_DECIMALS = 6


def entry_document(store: ChunkStore, e: Entry) -> str:
    return document_text(e.path, e.symbol, store.text(e.chunk_id))


def entry_document_id(e: Entry, template: str = DOCUMENT_TEMPLATE) -> str:
    return document_id(e.chunk_id, e.path, e.symbol, template)


def _entry_key(e: Entry) -> str:
    return f"{e.path}\0{e.start}\0{e.symbol}"


@dataclass
class BM25Method:
    store: ChunkStore
    name: str = field(default="bm25", init=False)
    _indexes: dict = field(default_factory=dict, init=False, repr=False)

    @property
    def settings(self) -> dict:
        return {"engine": "python", "role": "reference", "k1": K1, "b": B, "tokenizer": TOKENIZER_VERSION,
                "template": DOCUMENT_TEMPLATE}

    def _index(self, case: BenchmarkCase, entries: list[Entry]) -> tuple[BM25Index, dict[str, Entry]]:
        if case.base_commit not in self._indexes:
            by_key = {_entry_key(e): e for e in entries}
            docs = {k: tokenize(entry_document(self.store, e)) for k, e in by_key.items()}
            self._indexes[case.base_commit] = (BM25Index.build(docs), by_key)
        return self._indexes[case.base_commit]

    def rank(self, case: BenchmarkCase, entries: list[Entry]) -> list[Entry]:
        index, by_key = self._index(case, entries)
        scores = index.scores(tokenize(case.query))
        order = sorted(scores, key=lambda k: (-round(scores[k], SCORE_DECIMALS), by_key[k].chunk_id, k))
        return [by_key[k] for k in order]


def numpy_exact(entries: list[Entry], vectors: np.ndarray, query: np.ndarray) -> list[tuple[Entry, float]]:
    scores = vectors.astype(np.float64) @ query.astype(np.float64)
    order = sorted(range(len(entries)),
                   key=lambda i: (-round(float(scores[i]), SCORE_DECIMALS), entries[i].chunk_id, entries[i].path,
                                  entries[i].start))
    return [(entries[i], float(scores[i])) for i in order]


@dataclass
class ExactNumpy:
    cache: EmbeddingCache
    name: str = field(init=False)
    last_scores: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.name = f"exact:{self.cache.spec.name}@numpy"

    @property
    def settings(self) -> dict:
        return {"engine": "numpy", "role": "record", "model": self.cache.spec.name, "similarity": "inner product of unit vectors",
                "template": self.cache.template}

    def rank(self, case: BenchmarkCase, entries: list[Entry]) -> list[Entry]:
        vectors = self.cache.documents.get([entry_document_id(e, self.cache.template) for e in entries])
        ranked = numpy_exact(entries, vectors, self.cache.query_vector(case.query))
        self.last_scores[case.id] = [(e.chunk_id, s) for e, s in ranked]
        return [e for e, _ in ranked]


@dataclass
class ExactPg:
    cache: EmbeddingCache
    engine: PgEngine
    k: int
    default_commit: str
    name: str = field(init=False)
    last_scores: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.name = f"exact:{self.cache.spec.name}@pgvector"

    @property
    def settings(self) -> dict:
        return {"engine": "pgvector", "role": "record", "model": self.cache.spec.name,
                "query": "ORDER BY embedding <=> q, chunk_id; no vector index", "template": self.cache.template}

    def rank(self, case: BenchmarkCase, entries: list[Entry]) -> list[Entry]:
        rows = self.engine.exact(self.cache.spec, self.cache.template, case.base_commit or self.default_commit,
                                 self.cache.query_vector(case.query), self.k)
        self.last_scores[case.id] = [(e.chunk_id, 1.0 - d) for e, d in rows]
        return [e for e, _ in rows]


@dataclass
class TsRankPg:
    engine: PgEngine
    variant: str
    k: int
    default_commit: str
    name: str = field(init=False)

    def __post_init__(self) -> None:
        self.name = f"ts_rank:{self.variant}@pgvector"

    @property
    def settings(self) -> dict:
        tokenizer = "postgres simple parser" if self.variant == "raw" else TOKENIZER_VERSION
        return {"engine": "pgvector", "role": "record", "tokenizer": tokenizer, "query": "terms joined with OR",
                "normalization": 0, "template": DOCUMENT_TEMPLATE}

    def rank(self, case: BenchmarkCase, entries: list[Entry]) -> list[Entry]:
        rows = self.engine.ts_rank(self.variant, DOCUMENT_TEMPLATE, case.base_commit or self.default_commit, case.query,
                                   tokenize(case.query), self.k)
        return [e for e, _ in rows]


def exact_agreement(a: dict, b: dict, k: int, tolerance: float = 1e-5) -> dict:
    agree, disagreements = 0, []
    for cid in sorted(set(a) & set(b)):
        top_a, top_b = a[cid][:k], b[cid][:k]
        ids_a, ids_b = {c for c, _ in top_a}, {c for c, _ in top_b}
        if ids_a == ids_b:
            agree += 1
            continue
        boundary = min(top_a[-1][1], top_b[-1][1]) if top_a and top_b else 0.0
        scores = dict(top_a + top_b)
        if all(abs(scores[c] - boundary) <= tolerance for c in ids_a ^ ids_b):
            agree += 1
        else:
            disagreements.append(cid)
    return {"cases": len(set(a) & set(b)), "agree": agree, "disagreements": disagreements, "tolerance": tolerance}
