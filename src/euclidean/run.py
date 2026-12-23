from __future__ import annotations

import hashlib
import json
import re
import statistics
import time
from typing import Protocol

from euclidean.corpus.store import ChunkStore, Entry
from euclidean.dataset.manifest import BenchmarkCase, Manifest, Split, symbol_file
from euclidean.eval.metrics import METRICS, dedupe_ranked, evaluate

RECORD_SCHEMA = 1
CHUNK_ID_CHARS = 16
CONVENTIONS = {
    "unit": "symbol id; chunks map to their symbol, first position kept",
    "precision": "divides by k",
    "mrr": "MRR@k; a first hit after rank k scores 0",
    "ndcg": "binary gains; ideal puts min(|labels|, k) hits first",
    "scored_cases": "reviewed cases of the chosen split",
    "corpus": "each case is searched at its base_commit (parent of the fix)",
    "labels": "relevant_symbols only; dropped_symbols are not scored",
    "mean_clean": "mean over cases whose query names no label symbol or file",
}


class Method(Protocol):
    name: str

    @property
    def settings(self) -> dict: ...

    def rank(self, case: BenchmarkCase, entries: list[Entry]) -> list[Entry]: ...


def identifier_overlap(case: BenchmarkCase) -> bool:
    names = {s.split("::", 1)[1].split(".")[-1] for s in case.relevant_symbols}
    names |= {symbol_file(s).rsplit("/", 1)[-1] for s in case.relevant_symbols}
    names |= {f.rsplit("/", 1)[-1] for f in case.relevant_files}
    return any(re.search(rf"(?<![\w]){re.escape(n)}(?![\w])", case.query) for n in names if len(n) >= 3)


def _rounded(values: dict[str, float]) -> dict[str, float]:
    return {k: round(v, 6) for k, v in sorted(values.items())}


def _mean(per_query: dict[str, dict[str, float]], ids: list[str]) -> dict[str, float] | None:
    if not ids:
        return None
    return _rounded({m: sum(per_query[i][m] for i in ids) / len(ids) for m in METRICS})


def _timing(ms: list[float]) -> dict:
    ordered = sorted(ms)
    p95 = ordered[min(len(ordered) - 1, max(0, round(0.95 * len(ordered)) - 1))]
    return {"n": len(ordered), "p50_ms": round(statistics.median(ordered), 3), "p95_ms": round(p95, 3),
            "max_ms": round(ordered[-1], 3)}


def build_record(manifest: Manifest, manifest_bytes: bytes, store: ChunkStore, methods: list[Method],
                 split: Split, k: int, extra: dict | None = None) -> tuple[dict, dict]:
    cases = manifest.scored_cases(split)
    if not cases:
        raise ValueError(f"no reviewed cases in split {split.value}; "
                         "a person reviews candidates with `euclidean review`")
    versions: dict[str, list[Entry]] = {}
    case_info: dict[str, dict] = {}
    for case in cases:
        commit = case.base_commit or manifest.dataset.commit_sha
        if commit not in versions:
            versions[commit] = store.version(commit)
        present = {e.symbol_id for e in versions[commit]}
        case_info[case.id] = {
            "base_commit": commit,
            "identifier_overlap": identifier_overlap(case),
            "label_incomplete": case.label_incomplete,
            "labels": sorted(case.relevant_symbols),
            "labels_without_chunk": sorted(set(case.relevant_symbols) - present),
        }
    clean = [c.id for c in cases if not case_info[c.id]["identifier_overlap"]]
    out_methods: dict[str, dict] = {}
    timings: dict[str, dict] = {}
    for method in methods:
        results: dict[str, list[str]] = {}
        chunks: dict[str, list[str]] = {}
        elapsed: list[float] = []
        for case in cases:
            started = time.perf_counter()
            ranked = method.rank(case, versions[case_info[case.id]["base_commit"]])
            elapsed.append((time.perf_counter() - started) * 1000.0)
            results[case.id] = dedupe_ranked(e.symbol_id for e in ranked)
            chunks[case.id] = [e.chunk_id[:CHUNK_ID_CHARS] for e in ranked[:k]]
        report = evaluate(results, {c.id: set(c.relevant_symbols) for c in cases}, k)
        timings[method.name] = _timing(elapsed)
        out_methods[method.name] = {
            "settings": method.settings,
            "mean": _rounded(report.mean),
            "mean_clean": _mean(report.per_query, clean),
            "per_query": {
                cid: {"top_symbols": results[cid][:k], "top_chunks": chunks[cid],
                      "metrics": _rounded(report.per_query[cid])}
                for cid in sorted(results)
            },
        }
    record = {
        "record_schema": RECORD_SCHEMA,
        "dataset": {
            "name": manifest.dataset.name,
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "split": split.value,
            "n_cases": len(cases),
            "n_clean": len(clean),
        },
        "corpus": {"chunker": store.chunker,
                   "versions": {c: store.version_sha256(c) for c in sorted(versions)}},
        "k": k,
        "conventions": CONVENTIONS,
        "cases": dict(sorted(case_info.items())),
        "methods": out_methods,
    }
    record.update(extra or {})
    return record, timings


def dumps_record(record: dict) -> str:
    return json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
