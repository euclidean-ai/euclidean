from __future__ import annotations

import hashlib
import statistics
import time
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from euclidean.corpus.store import ChunkStore, Entry
from euclidean.dataset.manifest import BenchmarkCase, Manifest, Split
from euclidean.embed import EmbeddingCache
from euclidean.engines.pg import ANN_INDEX, ITERATIVE_MODES, PgEngine, PgError, bucket_of, filter_sql
from euclidean.eval.metrics import dedupe_ranked
from euclidean.experiments.ann import (GridError, ImagePin, IndexBuild, _case_corpus, _label_metrics, _timing,
                                       index_used_cases, overlap, setting_key, summarize_index_builds)
from euclidean.experiments.hypothesis import decide, sample_entries, without_self
from euclidean.run import RECORD_SCHEMA, _rounded, identifier_overlap
from euclidean.search.methods import entry_document_id, numpy_exact

Mode = Literal["default", "off", "strict_order", "relaxed_order"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FilterSpec(_Strict):
    kind: Literal["none", "target", "bucket"]
    percent: int | None = None

    @model_validator(mode="after")
    def _percent(self) -> "FilterSpec":
        if (self.kind == "bucket") != (self.percent is not None):
            raise ValueError("percent is required for a bucket filter and only for it")
        if self.percent is not None and not 1 <= self.percent <= 99:
            raise ValueError("bucket percent must be between 1 and 99")
        return self

    def label(self) -> str:
        return f"bucket<{self.percent}" if self.kind == "bucket" else self.kind

    @property
    def keeps_labels(self) -> bool:
        return self.kind in ("none", "target")


class HypothesisSpec(_Strict):
    id: str
    image: str
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    seed: int
    corpus_queries: int = Field(ge=2)
    target_queries: int = Field(ge=2)
    build: IndexBuild
    mode: Mode
    control_mode: Mode
    reported_modes: list[Mode]
    verdict_filters: list[FilterSpec] = Field(min_length=1)
    max_loss: float = Field(gt=0, lt=1)
    alpha: float = Field(gt=0, lt=0.5)

    @model_validator(mode="after")
    def _consistent(self) -> "HypothesisSpec":
        if len(self.build.query_values) != 1:
            raise ValueError("a hypothesis fixes exactly one query value")
        if len(set(self.modes)) != len(self.modes):
            raise ValueError("hypothesis modes must not repeat")
        if any(f.kind != "bucket" for f in self.verdict_filters):
            raise ValueError("only bucket filters can decide a hypothesis")
        if len({f.label() for f in self.verdict_filters}) != len(self.verdict_filters):
            raise ValueError("verdict filters must not repeat")
        return self

    @property
    def modes(self) -> list[Mode]:
        return [self.mode, self.control_mode, *self.reported_modes]


class FilteredGridSpec(_Strict):
    schema_version: Literal[1]
    name: str
    model: str
    split: Literal["dev"]
    k: int = Field(ge=1)
    repeats: int = Field(ge=1)
    fetch_multiplier: int = Field(ge=1)
    max_fetch_multiplier: int = Field(ge=1)
    maintenance_work_mem: str
    images: dict[str, ImagePin] = Field(min_length=1)
    builds: list[IndexBuild] = Field(min_length=1)
    filters: list[FilterSpec] = Field(min_length=1)
    iterative_modes: dict[Literal["hnsw", "ivfflat"], list[Mode]]
    hypothesis: HypothesisSpec | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "FilteredGridSpec":
        if self.max_fetch_multiplier < self.fetch_multiplier:
            raise ValueError("max_fetch_multiplier must be at least fetch_multiplier")
        labels = [b.label() for b in self.builds]
        if len(labels) != len(set(labels)):
            raise ValueError("builds must not repeat")
        if len({f.label() for f in self.filters}) != len(self.filters):
            raise ValueError("filters must not repeat")
        for kind in {b.kind for b in self.builds}:
            modes = self.iterative_modes.get(kind)
            if not modes:
                raise ValueError(f"iterative_modes has no entry for {kind}")
            bad = [m for m in modes if m != "default" and m not in ITERATIVE_MODES[kind]]
            if bad:
                raise ValueError(f"{kind} does not support iterative scan modes {bad}")
        if self.hypothesis:
            self._check_hypothesis(self.hypothesis)
        return self

    def _check_hypothesis(self, h: HypothesisSpec) -> None:
        if h.image not in self.images:
            raise ValueError(f"hypothesis image {h.image!r} is not in images")
        build = next((b for b in self.builds if b.label() == h.build.label()), None)
        if build is None or h.build.query_values[0] not in build.query_values:
            raise ValueError("the hypothesis index setting is not in builds")
        if not set(h.modes) <= set(self.iterative_modes[build.kind]):
            raise ValueError("a hypothesis mode is not in iterative_modes")
        if not {"none", "target", *(f.label() for f in h.verdict_filters)} <= {f.label() for f in self.filters}:
            raise ValueError("the hypothesis needs filters none, target and its verdict filters")


def load_filtered_grid(path: str | Path) -> tuple[FilteredGridSpec, str]:
    try:
        raw = Path(path).read_bytes()
        return FilteredGridSpec.model_validate(yaml.safe_load(raw)), hashlib.sha256(raw).hexdigest()
    except FileNotFoundError as exc:
        raise GridError(f"grid not found: {path}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise GridError(f"grid {path} is invalid:\n{exc}") from exc


def cell_key(build: IndexBuild, value: int, flt: FilterSpec, mode: str) -> str:
    return f"{setting_key(build, value)} filter={flt.label()} iterative={mode}"


def _passes(flt: FilterSpec, is_target: bool, bucket: int) -> bool:
    if flt.kind == "none":
        return True
    if flt.kind == "target":
        return is_target
    return bucket < flt.percent


class HypothesisRun:
    def __init__(self, spec: HypothesisSpec, grid: FilteredGridSpec, entries: list[Entry], is_target: list[bool],
                 vectors: np.ndarray, masks: dict[str, np.ndarray], template: str):
        self.spec, self.grid = spec, grid
        self.value = spec.build.query_values[0]
        self.verdict = [f.label() for f in spec.verdict_filters]
        target_rows = [i for i, t in enumerate(is_target) if t]
        try:
            corpus = sample_entries(entries, spec.corpus_queries, spec.seed, lambda e: e.path)
            target = [target_rows[i] for i in sample_entries([entries[i] for i in target_rows], spec.target_queries,
                                                             spec.seed, lambda e: e.symbol_id)]
        except ValueError as exc:
            raise GridError(f"hypothesis {spec.id}: {exc}") from exc
        self.filters = {"corpus": [f for f in grid.filters if f.label() in ("none", "target", *self.verdict)],
                        "target": [f for f in grid.filters if f.label() in ("none", "target")]}
        self.vectors: dict[str, dict[str, np.ndarray]] = {}
        self.queries: dict[str, dict[str, dict]] = {}
        for name, rows in (("corpus", corpus), ("target", target)):
            self.vectors[name] = {entries[i].symbol_id: vectors[i] for i in rows}
            self.queries[name] = {}
            for i in rows:
                own = entries[i].symbol_id
                exact = {}
                for flt in self.filters[name]:
                    mask = masks[flt.label()]
                    ranked = numpy_exact([e for e, m in zip(entries, mask) if m], vectors[mask], vectors[i])
                    exact[flt.label()] = without_self(dedupe_ranked(e.symbol_id for e, _ in ranked), own, grid.k)
                self.queries[name][own] = {"document_id": entry_document_id(entries[i], template),
                                           "in_target": is_target[i], "exact": exact}
        self.results: dict[str, dict[str, dict]] = {name: {} for name in self.queries}

    def measure(self, pg: PgEngine, query_ms: dict[str, list[float]]) -> None:
        spec, grid = self.spec, self.grid
        for mode in spec.modes:
            iterative = None if mode == "default" else mode
            if mode not in ("default", "off") and not pg.supports_iterative_scan():
                continue
            for name, filters in self.filters.items():
                for flt in filters:
                    key = cell_key(spec.build, self.value, flt, mode)
                    where = filter_sql(flt.kind, flt.percent)
                    first = next(iter(self.vectors[name].values()))
                    plan = pg.ann_plan(spec.build.kind, self.value, first, grid.k * grid.fetch_multiplier, iterative,
                                       where)
                    cell = self.results[name].setdefault(key, {"index_used": [], "queries": {}})
                    cell["index_used"].append(ANN_INDEX in plan)
                    for own, vector in self.vectors[name].items():
                        started = time.perf_counter()
                        rows, _ = pg.ann_search(spec.build.kind, self.value, vector, grid.k, grid.fetch_multiplier,
                                                grid.max_fetch_multiplier, iterative, where, grid.k + 1)
                        query_ms.setdefault(f"{spec.id} {name} queries: {key}", []).append(
                            (time.perf_counter() - started) * 1000.0)
                        found = without_self(dedupe_ranked(e.symbol_id for e, _ in rows), own, grid.k)
                        reference = self.queries[name][own]["exact"][flt.label()]
                        result = cell["queries"].setdefault(own, {"recall": [], "returned": [], "missed": []})
                        result["recall"].append(round(overlap(found, reference), 6) if reference else None)
                        result["returned"].append(len(found))
                        result["missed"].append(sorted(set(reference) - set(found)))

    def _cell(self, name: str, flt: FilterSpec, mode: str) -> dict | None:
        return self.results[name].get(cell_key(self.spec.build, self.value, flt, mode))

    def _summary(self, name: str, flt: FilterSpec, mode: str, ids: list[str]) -> dict:
        none = next(f for f in self.grid.filters if f.kind == "none")
        cell, base = self._cell(name, flt, mode), self._cell(name, none, mode)
        scored = [q for q in ids if self.queries[name][q]["exact"][flt.label()]
                  and self.queries[name][q]["exact"]["none"]]
        used = [a and b for a, b in zip(cell["index_used"], base["index_used"])]
        builds = [r for r, ok in enumerate(used) if ok]
        scored = scored if builds else []
        filtered = {q: statistics.fmean(cell["queries"][q]["recall"][r] for r in builds) for q in scored}
        unfiltered = {q: statistics.fmean(base["queries"][q]["recall"][r] for r in builds) for q in scored}
        returned = [[cell["queries"][q]["returned"][r] for q in ids] for r in range(self.grid.repeats)]
        return {"queries": len(ids),
                "recall": round(statistics.fmean(filtered.values()), 6) if scored else None,
                "unfiltered_recall": round(statistics.fmean(unfiltered.values()), 6) if scored else None,
                "difference": round(statistics.fmean(filtered[q] - unfiltered[q] for q in scored), 6)
                if scored else None,
                "queries_short": [sum(n < self.grid.k for n in build) for build in returned],
                "queries_empty": [sum(n == 0 for n in build) for build in returned],
                "index_used": used}

    def _decision_cell(self, flt: FilterSpec) -> dict:
        none = next(f for f in self.grid.filters if f.kind == "none")
        cell, base = self._cell("corpus", flt, self.spec.mode), self._cell("corpus", none, self.spec.mode)
        ids = list(self.queries["corpus"])
        thin = [q for q in ids if min(len(self.queries["corpus"][q]["exact"][f]) for f in (flt.label(), "none"))
                < self.grid.k]
        differences = [statistics.fmean(cell["queries"][q]["recall"]) - statistics.fmean(base["queries"][q]["recall"])
                       for q in ids if q not in thin]
        control = self._cell("corpus", flt, self.spec.control_mode)
        return {"differences": differences, "thin_references": len(thin),
                "index_used": [a and b for a, b in zip(cell["index_used"], base["index_used"])],
                "control_short": [sum(control["queries"][q]["returned"][r] < self.grid.k for q in ids)
                                  for r in range(self.grid.repeats)]}

    def record(self, image: str, dev: dict[str, float | None]) -> dict:
        spec = self.spec
        corpus_ids = list(self.queries["corpus"])
        outside = [q for q in corpus_ids if not self.queries["corpus"][q]["in_target"]]
        target = next(f for f in self.grid.filters if f.kind == "target")
        reported, exploratory = {}, {}
        for mode in spec.modes:
            if self._cell("corpus", target, mode) is None:
                continue
            for flt in spec.verdict_filters:
                reported[f"{flt.label()} iterative={mode}"] = self._summary("corpus", flt, mode, corpus_ids)
            exploratory[f"target iterative={mode} queries=outside"] = self._summary("corpus", target, mode, outside)
            exploratory[f"target iterative={mode} queries=inside"] = self._summary(
                "target", target, mode, list(self.queries["target"]))
        if image == spec.image:
            decision = decide({f.label(): self._decision_cell(f) for f in spec.verdict_filters}, spec.max_loss,
                              spec.alpha)
        else:
            decision = {"verdict": "comparison_only", "reason": f"{spec.id} is decided on {spec.image}", "bounds": {}}
        return {"id": spec.id, "spec": spec.model_dump(mode="json"), **decision, "reported": reported,
                "exploratory": exploratory,
                "dev_queries": {name: {"difference": d, "within_max_loss": None if d is None else d >= -spec.max_loss}
                                for name, d in sorted(dev.items())},
                "queries": self.queries, "results": self.results}


def _dev_differences(spec: HypothesisSpec, runs: dict[str, list[dict[str, dict]]]) -> dict[str, float | None]:
    value = spec.build.query_values[0]
    none = runs[cell_key(spec.build, value, FilterSpec(kind="none"), spec.mode)]
    out: dict[str, float | None] = {}
    for flt in [*spec.verdict_filters, FilterSpec(kind="target")]:
        cell = runs[cell_key(spec.build, value, flt, spec.mode)]
        pairs = [(f[cid]["metrics"].get("ann_recall_symbols"), n[cid]["metrics"].get("ann_recall_symbols"))
                 for f, n in zip(cell, none) for cid in f if f[cid]["index_used"] and n[cid]["index_used"]]
        differences = [f - n for f, n in pairs if f is not None and n is not None]
        out[flt.label()] = round(statistics.fmean(differences), 6) if differences else None
    return out


def run_filtered_grid(manifest: Manifest, manifest_bytes: bytes, store: ChunkStore, distractor_key: str,
                      distractor_info: dict, cache: EmbeddingCache, pg: PgEngine, grid: FilteredGridSpec,
                      grid_sha: str, image: str) -> tuple[dict, dict]:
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
    iterative_ok = pg.supports_iterative_scan()
    distractors = store.version(distractor_key)
    by_commit: dict[str, list[BenchmarkCase]] = {}
    for case in cases:
        by_commit.setdefault(case.base_commit or manifest.dataset.commit_sha, []).append(case)

    if grid.hypothesis and grid.hypothesis.commit not in by_commit:
        raise GridError(f"hypothesis commit {grid.hypothesis.commit[:9]} is not the parent of a reviewed "
                        f"{grid.split} case")

    hypothesis: HypothesisRun | None = None
    exact: dict[str, dict[str, dict]] = {}
    runs: dict[str, list[dict[str, dict]]] = {}
    plans: dict[str, set[str]] = {}
    plan_misses: list[dict] = []
    effective: dict[str, dict] = {}
    unsupported: set[str] = set()
    selectivity: dict[str, dict[str, float]] = {}
    query_ms: dict[str, list[float]] = {}
    build_ms: dict[str, list[float]] = {}

    for commit in sorted(by_commit):
        entries = _case_corpus(store, commit, distractors)
        targets = frozenset(e.path for e in store.version(commit))
        doc_ids = [entry_document_id(e, cache.template) for e in entries]
        buckets = [bucket_of(d) for d in doc_ids]
        is_target = [e.path in targets for e in entries]
        vectors = cache.documents.get(doc_ids)
        pg.load_ann_corpus(cache.spec.dim, list(zip(entries, vectors)), targets, buckets)
        masks = {f.label(): np.array([_passes(f, t, b) for t, b in zip(is_target, buckets)]) for f in grid.filters}
        selectivity[commit] = {name: round(float(m.mean()), 6) for name, m in sorted(masks.items())}
        queries = {c.id: cache.query_vector(c.query) for c in by_commit[commit]}
        for case in by_commit[commit]:
            exact[case.id] = {}
            for flt in grid.filters:
                mask = masks[flt.label()]
                kept = [e for e, m in zip(entries, mask) if m]
                ranked = numpy_exact(kept, vectors[mask], queries[case.id])
                symbols = dedupe_ranked(e.symbol_id for e, _ in ranked)[:k]
                cell = {"top_symbols": symbols,
                        "top_chunks": [entry_document_id(e, cache.template) for e, _ in ranked[:k]]}
                if flt.keeps_labels:
                    cell["metrics"] = _rounded(_label_metrics(symbols, case, k))
                exact[case.id][flt.label()] = cell
        here = grid.hypothesis if grid.hypothesis and grid.hypothesis.commit == commit else None
        if here:
            hypothesis = HypothesisRun(here, grid, entries, is_target, vectors, masks, cache.template)
        for build in grid.builds:
            modes = grid.iterative_modes[build.kind]
            for r in range(grid.repeats):
                started = time.perf_counter()
                pg.build_ann_index(build.kind, build.params, grid.maintenance_work_mem)
                build_ms.setdefault(build.label(), []).append((time.perf_counter() - started) * 1000.0)
                for value in build.query_values:
                    for mode in modes:
                        iterative = None if mode == "default" else mode
                        if mode not in ("default", "off") and not iterative_ok:
                            unsupported.update(cell_key(build, value, f, mode) for f in grid.filters)
                            continue
                        effective.setdefault(f"{setting_key(build, value)} iterative={mode}",
                                             pg.effective_settings(build.kind, value, iterative))
                        for flt in grid.filters:
                            key = cell_key(build, value, flt, mode)
                            where = filter_sql(flt.kind, flt.percent)
                            per_build = runs.setdefault(key, [{} for _ in range(grid.repeats)])[r]
                            first = queries[by_commit[commit][0].id]
                            plan = pg.ann_plan(build.kind, value, first, k * grid.fetch_multiplier, iterative, where)
                            plans.setdefault(key, set()).add(plan)
                            index_used = ANN_INDEX in plan
                            if not index_used:
                                plan_misses.append({"setting": key, "commit": commit, "build": r + 1})
                            for case in by_commit[commit]:
                                started = time.perf_counter()
                                rows, fetched = pg.ann_search(build.kind, value, queries[case.id], k,
                                                              grid.fetch_multiplier, grid.max_fetch_multiplier,
                                                              iterative, where)
                                query_ms.setdefault(key, []).append((time.perf_counter() - started) * 1000.0)
                                symbols = dedupe_ranked(e.symbol_id for e, _ in rows)[:k]
                                reference = exact[case.id][flt.label()]
                                metrics = {}
                                if reference["top_symbols"]:
                                    metrics["ann_recall_symbols"] = overlap(symbols, reference["top_symbols"])
                                    metrics["ann_recall_chunks"] = overlap(
                                        [entry_document_id(e, cache.template) for e, _ in rows[:k]],
                                        reference["top_chunks"])
                                if flt.keeps_labels:
                                    metrics.update(_label_metrics(symbols, case, k))
                                per_build[case.id] = {"metrics": _rounded(metrics), "rows": len(rows),
                                                      "fetch": fetched,
                                                      "reference_symbols": len(reference["top_symbols"]),
                                                      "underfilled": len(symbols) < min(k, len(reference["top_symbols"])),
                                                      "index_used": index_used}
                if here and build.label() == here.build.label():
                    hypothesis.measure(pg, query_ms)

    cells: dict[str, dict] = {}
    for key, builds in sorted(runs.items()):
        cells[key] = {
            "summary": summarize_index_builds(builds),
            "index_used_cases": index_used_cases(builds),
            "empty_reference_cases": sum(c["reference_symbols"] == 0 for c in builds[0].values()),
            "underfilled_cases": [sum(c["underfilled"] for c in b.values()) for b in builds],
            "plans": sorted(plans[key]),
            "builds": [dict(sorted(b.items())) for b in builds],
        }
    record = {
        "record_schema": RECORD_SCHEMA,
        "kind": "filtered-grid",
        "grid": {"name": grid.name, "sha256": grid_sha, "image": image, "digest": pin.digest},
        "dataset": {"name": manifest.dataset.name, "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                    "split": grid.split, "n_cases": len(cases)},
        "corpus": {"chunker": store.chunker, "distractors": distractor_key,
                   "distractors_sha256": store.version_sha256(distractor_key),
                   "distractor_counts": distractor_info.get("counts", {}),
                   "click_versions": {c: store.version_sha256(c) for c in sorted(by_commit)},
                   "selectivity": selectivity},
        "engine": info,
        "k": k,
        "conventions": {
            "exact": "numpy inner product over the rows that pass the same filter; deterministic",
            "approximate": "ORDER BY embedding <=> q LIMIT n with the filter in WHERE, enable_seqscan off",
            "ann_recall": "share of the filtered exact top-k that filtered approximate search returned",
            "empty_reference": "a case whose filter keeps no rows has no ann_recall; empty_reference_cases counts them",
            "plan_misses": "builds whose plan skipped the vector index; exact, so left out of every summary",
            "underfilled": "fewer distinct symbols than k (or than the filtered exact result, if smaller)",
            "label_metrics": "only for filters that keep every Click chunk (none, target)",
            "iterative_default": "the 'default' mode sets nothing; effective_settings shows what the server used",
        },
        "cases": {c.id: {"base_commit": c.base_commit or manifest.dataset.commit_sha,
                         "identifier_overlap": identifier_overlap(c)} for c in sorted(cases, key=lambda c: c.id)},
        "exact": dict(sorted(exact.items())),
        "effective_settings": dict(sorted(effective.items())),
        "unsupported_cells": sorted(unsupported),
        "cells": cells,
        "plan_misses": plan_misses,
    }
    if hypothesis:
        record["hypothesis"] = hypothesis.record(image, _dev_differences(grid.hypothesis, runs))
    timings = {"builds_ms": {b: _timing(v) for b, v in sorted(build_ms.items())},
               "queries_ms": {s: _timing(v) for s, v in sorted(query_ms.items())}}
    return record, timings
