from __future__ import annotations

import hashlib
import statistics
import time
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from euclidean.corpus.store import ChunkStore, Entry
from euclidean.dataset.manifest import BenchmarkCase, Manifest, Split
from euclidean.embed import EmbeddingCache
from euclidean.engines.pg import INDEX_PARAMS, PgEngine, PgError
from euclidean.eval.metrics import METRICS, dedupe_ranked
from euclidean.run import RECORD_SCHEMA, _rounded, identifier_overlap
from euclidean.search.methods import entry_document_id, numpy_exact

DIGEST_RE = r"^sha256:[0-9a-f]{64}$"


class GridError(ValueError):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ImagePin(_Strict):
    image: str
    digest: str = Field(pattern=DIGEST_RE)
    pgvector_version: str


class IndexBuild(_Strict):
    kind: Literal["hnsw", "ivfflat"]
    params: dict[str, int]
    query_values: list[int] = Field(min_length=1)

    @model_validator(mode="after")
    def _known_params(self) -> "IndexBuild":
        if tuple(sorted(self.params)) != INDEX_PARAMS[self.kind]:
            raise ValueError(f"{self.kind} build needs exactly {INDEX_PARAMS[self.kind]}, got {sorted(self.params)}")
        if any(v < 1 for v in [*self.params.values(), *self.query_values]):
            raise ValueError("index parameters and query values must be positive")
        return self

    def label(self) -> str:
        return f"{self.kind} " + " ".join(f"{k}={v}" for k, v in sorted(self.params.items()))


class GridSpec(_Strict):
    schema_version: Literal[1]
    name: str
    model: str
    split: Literal["dev"]
    k: int = Field(ge=1)
    repeats: int = Field(ge=1)
    fetch_multiplier: int = Field(ge=1)
    max_fetch_multiplier: int = Field(ge=1)
    iterative_scan: Literal["off"]
    maintenance_work_mem: str
    images: dict[str, ImagePin] = Field(min_length=1)
    builds: list[IndexBuild] = Field(min_length=1)

    @field_validator("builds")
    @classmethod
    def _unique_builds(cls, v: list[IndexBuild]) -> list[IndexBuild]:
        labels = [b.label() for b in v]
        if len(labels) != len(set(labels)):
            raise ValueError("builds must not repeat")
        return v

    @model_validator(mode="after")
    def _fetch_range(self) -> "GridSpec":
        if self.max_fetch_multiplier < self.fetch_multiplier:
            raise ValueError("max_fetch_multiplier must be at least fetch_multiplier")
        return self


def load_grid(path: str | Path) -> tuple[GridSpec, str]:
    try:
        raw = Path(path).read_bytes()
        return GridSpec.model_validate(yaml.safe_load(raw)), hashlib.sha256(raw).hexdigest()
    except FileNotFoundError as exc:
        raise GridError(f"grid not found: {path}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise GridError(f"grid {path} is invalid:\n{exc}") from exc


def setting_key(build: IndexBuild, value: int) -> str:
    knob = "ef_search" if build.kind == "hnsw" else "probes"
    return f"{build.label()} {knob}={value}"


def overlap(found: list[str], reference: list[str]) -> float:
    wanted = set(reference)
    return len(set(found) & wanted) / len(wanted) if wanted else 1.0


def spread(values: list[float]) -> dict[str, float]:
    return {"mean": round(statistics.fmean(values), 6), "min": round(min(values), 6), "max": round(max(values), 6)}


def summarize_index_builds(builds: list[dict[str, dict]]) -> dict[str, dict[str, float]]:
    measured = [[c["metrics"] for c in b.values() if c["index_used"]] for b in builds]
    names = sorted({m for b in measured for metrics in b for m in metrics})
    means = {m: [statistics.fmean(c[m] for c in b if m in c) for b in measured if any(m in c for c in b)]
             for m in names}
    return {m: spread(values) for m, values in means.items()}


def index_used_cases(builds: list[dict[str, dict]]) -> list[int]:
    return [sum(c["index_used"] for c in b.values()) for b in builds]


def _timing(ms: list[float]) -> dict:
    ordered = sorted(ms)
    p95 = ordered[min(len(ordered) - 1, max(0, round(0.95 * len(ordered)) - 1))]
    return {"n": len(ordered), "p50_ms": round(statistics.median(ordered), 3), "p95_ms": round(p95, 3),
            "max_ms": round(ordered[-1], 3)}


def _case_corpus(store: ChunkStore, commit: str, distractors: list[Entry]) -> list[Entry]:
    click = store.version(commit)
    clash = {e.path for e in click} & {e.path for e in distractors}
    if clash:
        raise GridError(f"distractor paths collide with the corpus at {commit[:7]}: {sorted(clash)[:3]}")
    return click + distractors


def _label_metrics(symbols: list[str], case: BenchmarkCase, k: int) -> dict[str, float]:
    labels = set(case.relevant_symbols)
    return {name: fn(symbols, labels, k) for name, fn in METRICS.items()}


def run_ann_grid(manifest: Manifest, manifest_bytes: bytes, store: ChunkStore, distractor_key: str,
                 distractor_info: dict, cache: EmbeddingCache, pg: PgEngine, grid: GridSpec, grid_sha: str,
                 image: str) -> tuple[dict, dict]:
    if image not in grid.images:
        raise GridError(f"image {image!r} is not in the grid; choose one of {sorted(grid.images)}")
    pin = grid.images[image]
    info = pg.info()
    if info["pgvector_version"] != pin.pgvector_version:
        raise PgError(f"database reports pgvector {info['pgvector_version']}, but {image} pins {pin.pgvector_version}")
    cases = manifest.scored_cases(Split(grid.split))
    if not cases:
        raise GridError(f"no reviewed cases in split {grid.split}")
    k = grid.k
    distractors = store.version(distractor_key)
    by_commit: dict[str, list[BenchmarkCase]] = {}
    for case in cases:
        by_commit.setdefault(case.base_commit or manifest.dataset.commit_sha, []).append(case)

    exact: dict[str, dict] = {}
    runs: dict[str, list[dict[str, dict]]] = {}
    plan_misses: list[dict] = []
    build_ms: dict[str, list[float]] = {}
    query_ms: dict[str, list[float]] = {}
    corpus_rows: dict[str, int] = {}
    searched: set[str] = set()

    for commit in sorted(by_commit):
        entries = _case_corpus(store, commit, distractors)
        doc_ids = [entry_document_id(e, cache.template) for e in entries]
        searched.update(doc_ids)
        vectors = cache.documents.get(doc_ids)
        corpus_rows[commit] = pg.load_ann_corpus(cache.spec.dim, list(zip(entries, vectors)))
        queries = {}
        for case in by_commit[commit]:
            queries[case.id] = cache.query_vector(case.query)
            ranked = numpy_exact(entries, vectors, queries[case.id])
            symbols = dedupe_ranked(e.symbol_id for e, _ in ranked)[:k]
            chunk_keys = [entry_document_id(e, cache.template) for e, _ in ranked[:k]]
            exact[case.id] = {"top_symbols": symbols, "top_chunks": chunk_keys,
                              "metrics": _rounded(_label_metrics(symbols, case, k))}
        for build in grid.builds:
            for r in range(grid.repeats):
                started = time.perf_counter()
                pg.build_ann_index(build.kind, build.params, grid.maintenance_work_mem)
                build_ms.setdefault(build.label(), []).append((time.perf_counter() - started) * 1000.0)
                for value in build.query_values:
                    key = setting_key(build, value)
                    per_build = runs.setdefault(key, [{} for _ in range(grid.repeats)])[r]
                    first = queries[by_commit[commit][0].id]
                    index_used = pg.ann_plan_uses_index(build.kind, value, first, k * grid.fetch_multiplier,
                                                        grid.iterative_scan)
                    if not index_used:
                        plan_misses.append({"setting": key, "commit": commit, "build": r + 1})
                    for case in by_commit[commit]:
                        started = time.perf_counter()
                        rows, fetched = pg.ann_search(build.kind, value, queries[case.id], k, grid.fetch_multiplier,
                                                      grid.max_fetch_multiplier, grid.iterative_scan)
                        query_ms.setdefault(key, []).append((time.perf_counter() - started) * 1000.0)
                        symbols = dedupe_ranked(e.symbol_id for e, _ in rows)[:k]
                        chunk_keys = [entry_document_id(e, cache.template) for e, _ in rows[:k]]
                        metrics = _label_metrics(symbols, case, k)
                        metrics["ann_recall_symbols"] = overlap(symbols, exact[case.id]["top_symbols"])
                        metrics["ann_recall_chunks"] = overlap(chunk_keys, exact[case.id]["top_chunks"])
                        per_build[case.id] = {"metrics": _rounded(metrics), "rows": len(rows), "fetch": fetched,
                                              "underfilled": len(symbols) < k, "index_used": index_used}

    settings: dict[str, dict] = {}
    for key, builds in sorted(runs.items()):
        settings[key] = {
            "summary": summarize_index_builds(builds),
            "index_used_cases": index_used_cases(builds),
            "underfilled_cases": [sum(c["underfilled"] for c in b.values()) for b in builds],
            "builds": [dict(sorted(b.items())) for b in builds],
        }
    record = {
        "record_schema": RECORD_SCHEMA,
        "kind": "ann-grid",
        "grid": {"name": grid.name, "sha256": grid_sha, "image": image, "digest": pin.digest},
        "dataset": {"name": manifest.dataset.name, "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                    "split": grid.split, "n_cases": len(cases)},
        "corpus": {"chunker": store.chunker, "distractors": distractor_key,
                   "distractors_sha256": store.version_sha256(distractor_key),
                   "distractor_counts": distractor_info.get("counts", {}),
                   "distractor_skipped": distractor_info.get("skipped", []),
                   "click_versions": {c: store.version_sha256(c) for c in sorted(by_commit)},
                   "rows": dict(sorted(corpus_rows.items()))},
        "engine": info,
        "embedding": cache.summary(sorted(searched), [c.query for c in cases]),
        "k": k,
        "conventions": {
            "exact": "numpy inner product over the same rows as the index; deterministic",
            "approximate": "ORDER BY embedding <=> q LIMIT n, enable_seqscan off, ties broken after fetch",
            "ann_recall": "share of the exact top-k (symbols or chunks) that approximate search returned",
            "repeats": "each index is rebuilt per repeat; builds are not deterministic, so results vary",
            "iterative_scan": grid.iterative_scan,
            "plan_misses": "builds whose plan skipped the vector index; exact, so left out of every summary",
        },
        "cases": {c.id: {"base_commit": c.base_commit or manifest.dataset.commit_sha,
                         "identifier_overlap": identifier_overlap(c), "label_incomplete": c.label_incomplete}
                  for c in sorted(cases, key=lambda c: c.id)},
        "exact": dict(sorted(exact.items())),
        "settings": settings,
        "plan_misses": plan_misses,
    }
    timings = {"builds_ms": {b: _timing(v) for b, v in sorted(build_ms.items())},
               "queries_ms": {s: _timing(v) for s, v in sorted(query_ms.items())}}
    return record, timings
