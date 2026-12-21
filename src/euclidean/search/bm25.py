from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

K1 = 1.2
B = 0.75


@dataclass(frozen=True)
class BM25Index:
    doc_ids: list[str]
    term_freqs: list[Counter]
    doc_lengths: list[int]
    doc_freq: dict[str, int]
    avg_length: float
    k1: float = K1
    b: float = B

    @classmethod
    def build(cls, docs: dict[str, list[str]], k1: float = K1, b: float = B) -> "BM25Index":
        ids = sorted(docs)
        tfs = [Counter(docs[i]) for i in ids]
        lengths = [len(docs[i]) for i in ids]
        df: Counter = Counter()
        for tf in tfs:
            df.update(tf.keys())
        avg = sum(lengths) / len(lengths) if lengths else 0.0
        return cls(ids, tfs, lengths, dict(df), avg, k1, b)

    def idf(self, term: str) -> float:
        n = len(self.doc_ids)
        df = self.doc_freq.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def scores(self, query_tokens: list[str]) -> dict[str, float]:
        terms = sorted(set(query_tokens) & self.doc_freq.keys())
        weights = {t: self.idf(t) for t in terms}
        out: dict[str, float] = {}
        for doc_id, tf, length in zip(self.doc_ids, self.term_freqs, self.doc_lengths):
            norm = self.k1 * (1.0 - self.b + self.b * length / self.avg_length) if self.avg_length else self.k1
            score = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    score += weights[t] * f * (self.k1 + 1.0) / (f + norm)
            if score > 0.0:
                out[doc_id] = score
        return out
