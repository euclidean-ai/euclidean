from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

from euclidean.corpus.distractors import (DistractorError, build_distractors, distractor_summary, fetch_distractors,
                                          load_distractor_spec)
from euclidean.corpus.document import DOCUMENT_TEMPLATE
from euclidean.corpus.store import ChunkStore, Entry, StoreError, build_version
from euclidean.dataset.gitrepo import GitRepo
from euclidean.dataset.manifest import Manifest, ManifestError, ReviewStatus, Split, load_manifest
from euclidean.diagnose.attribution import build_attribution
from euclidean.diagnose.attribution import render_markdown as render_attribution
from euclidean.documents.check import PassageCheck, check_passages
from euclidean.documents.files import load_cases, load_documents, load_results
from euclidean.embed import MODELS, EmbeddingCache, EmbeddingError, make_embedder
from euclidean.engines.pg import PgEngine, PgError
from euclidean.experiments.ann import GridError, load_grid, run_ann_grid
from euclidean.experiments.diff import DiffError, diff_records, render_markdown
from euclidean.experiments.filtered import load_filtered_grid, run_filtered_grid
from euclidean.run import build_record, dumps_record
from euclidean.search.baselines import BASELINES
from euclidean.search.methods import (BM25Method, ExactNumpy, ExactPg, TsRankPg, entry_document,
                                      entry_document_id, exact_agreement)
from euclidean.search.tokenize import tokenize

DEFAULT_MANIFEST = "data/click/manifest.yaml"
DEFAULT_STORE = ".cache/store"
METHOD_CHOICES = sorted(BASELINES) + ["bm25", "exact", "ts_rank:raw", "ts_rank:split"]
ENGINES = ["numpy", "pgvector"]


def _active_cases(manifest: Manifest):
    return [c for c in manifest.cases if c.status != ReviewStatus.REJECTED]


def _commits(manifest: Manifest) -> list[str]:
    commits = {manifest.dataset.commit_sha} | {c.base_commit for c in _active_cases(manifest) if c.base_commit}
    return sorted(commits)


def cmd_build_corpus(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    store = ChunkStore(args.store)
    repo = GitRepo(args.repo)
    built = total = 0
    commits = _commits(manifest)
    for commit in commits:
        if store.has_version(commit) and not args.rebuild:
            entries = store.version(commit)
        else:
            entries = build_version(repo, commit, manifest.dataset.corpus_globs, store)
            built += 1
        total += len(entries)
    print(f"{len(commits)} corpus versions ({built} built), {total} chunk entries, "
          f"{len(store.texts())} unique chunks in {store.root}")
    return 0


def _documents(store: ChunkStore, commits: list[str]) -> dict[str, Entry]:
    docs: dict[str, Entry] = {}
    for commit in commits:
        for e in store.version(commit):
            docs.setdefault(entry_document_id(e), e)
    return docs


def cmd_build_distractors(args: argparse.Namespace) -> int:
    spec = load_distractor_spec(args.spec)
    fetched = fetch_distractors(spec, args.repos) if not args.no_fetch else []
    build = build_distractors(spec, args.repos, ChunkStore(args.store))
    for name, n in build.counts.items():
        print(f"{name}: {n} chunks")
    print(f"{build.key}: {len(build.entries)} chunks from {len(build.counts)} repos "
          f"({len(fetched)} fetched), {len(build.skipped)} files skipped")
    for line in build.skipped:
        print(f"  skipped {line}")
    return 0


def cmd_embed(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    store = ChunkStore(args.store)
    commits = _commits(manifest)
    if args.distractors:
        commits.append(load_distractor_spec(args.distractors).key)
    docs = _documents(store, commits)
    queries = [c.query for c in _active_cases(manifest)]
    for name in dict.fromkeys(args.model):
        cache = EmbeddingCache(store.root, MODELS[name])
        embedder = make_embedder(name)
        started = time.perf_counter()

        def progress(done: int, total: int) -> None:
            rate = done / max(time.perf_counter() - started, 1e-9)
            print(f"{name}: embedded {done}/{total} new documents ({rate:.1f} per second)", flush=True)

        added = cache.ensure_documents({k: entry_document(store, e) for k, e in docs.items()}, embedder,
                                       progress=progress)
        added_q = cache.ensure_queries(queries, embedder)
        s = cache.summary(list(docs), queries)
        print(f"{name}: {len(docs)} documents ({added} new), {len(set(queries))} queries ({added_q} new); "
              f"truncated: {s['truncated_documents']} documents, {s['truncated_queries']} queries")
    return 0


def _prepare_pg(pg: PgEngine, store: ChunkStore, commits: list[str], caches: list[EmbeddingCache]) -> None:
    docs: dict[tuple[str, str, str], tuple[str, list[str]]] = {}
    for commit in commits:
        entries = store.version(commit)
        pg.load_version(commit, entries)
        for e in entries:
            key = (e.chunk_id, e.path, e.symbol)
            if key not in docs:
                text = entry_document(store, e)
                docs[key] = (text, tokenize(text))
    pg.load_docs(DOCUMENT_TEMPLATE, docs)
    keys = sorted(docs)
    for cache in caches:
        ids = [entry_document_id(Entry(c, p, s, 0, 0), cache.template) for c, p, s in keys]
        pg.load_embeddings(cache.spec, cache.template, keys, cache.documents.get(ids))


def _legend_table(record: dict, k: int) -> str:
    names = list(record["methods"])
    head = f"{'case':<16}{'flags':<6}" + "".join(f"{f'M{i + 1} r@{k} mrr':>16}" for i in range(len(names)))
    rows = [head]
    for cid, info in record["cases"].items():
        flags = ("I" if info["label_incomplete"] else "-") + ("O" if info["identifier_overlap"] else "-")
        flags += "C" if info["labels_without_chunk"] else "-"
        cells = "".join(
            f"{m['per_query'][cid]['metrics']['recall']:>10.2f}{m['per_query'][cid]['metrics']['mrr']:>6.2f}"
            for m in record["methods"].values())
        rows.append(f"{cid:<16}{flags:<6}{cells}")
    for label, key in (("mean", "mean"), ("mean clean", "mean_clean")):
        cells = "".join(f"{m[key]['recall']:>10.2f}{m[key]['mrr']:>6.2f}" if m[key] else f"{'n/a':>16}"
                        for m in record["methods"].values())
        rows.append(f"{label:<22}{cells}")
    rows += [f"M{i + 1} = {n} ({record['methods'][n]['settings'].get('role', 'baseline')})"
             for i, n in enumerate(names)]
    rows.append("flags: I label-incomplete, O query names a label, C a label has no chunk")
    for model, check in record.get("checks", {}).get("exact_agreement", {}).items():
        rows.append(f"check {model}: pgvector exact agrees with numpy exact on {check['agree']}/{check['cases']} cases")
    return "\n".join(rows)


def cmd_run(args: argparse.Namespace) -> int:
    split = Split(args.split)
    if split is Split.HELDOUT and not args.allow_heldout:
        print("refusing to score heldout without --allow-heldout", file=sys.stderr)
        return 2
    manifest_bytes = Path(args.manifest).read_bytes()
    manifest = load_manifest(args.manifest)
    store = ChunkStore(args.store)
    wanted = list(dict.fromkeys(args.method))
    engines = list(dict.fromkeys(args.engine or ["numpy"]))
    models = list(dict.fromkeys(args.model or ["bge-small"]))
    needs_pg = "pgvector" in engines or any(m.startswith("ts_rank:") for m in wanted)
    if any(m.startswith("ts_rank:") for m in wanted) and "pgvector" not in engines:
        print("ts_rank methods run in Postgres; add --engine pgvector", file=sys.stderr)
        return 2
    caches = [EmbeddingCache(store.root, MODELS[m]) for m in models] if "exact" in wanted else []
    pg = None
    if needs_pg:
        dsn = args.dsn or os.environ.get("EUCLIDEAN_DSN")
        if not dsn:
            print("pgvector engine needs --dsn or EUCLIDEAN_DSN", file=sys.stderr)
            return 2
        pg = PgEngine(dsn)
        scored = manifest.scored_cases(split)
        _prepare_pg(pg, store, sorted({c.base_commit or manifest.dataset.commit_sha for c in scored}), caches if "pgvector" in engines else [])
    methods = []
    for name in wanted:
        if name in BASELINES:
            methods.append(BASELINES[name]())
        elif name == "bm25":
            methods.append(BM25Method(store))
        elif name == "exact":
            for cache in caches:
                if "numpy" in engines:
                    methods.append(ExactNumpy(cache))
                if "pgvector" in engines:
                    methods.append(ExactPg(cache, pg, args.k, manifest.dataset.commit_sha))
        else:
            methods.append(TsRankPg(pg, name.split(":", 1)[1], args.k, manifest.dataset.commit_sha))
    scored = manifest.scored_cases(split)
    commits = sorted({c.base_commit or manifest.dataset.commit_sha for c in scored})
    engine_info: dict = {"python": {"python": platform.python_version()}}
    if "numpy" in engines and caches:
        engine_info["numpy"] = {"numpy": np.__version__}
    if pg is not None:
        engine_info["pgvector"] = pg.info()
    doc_ids = list(_documents(store, commits))
    extra = {"engines": engine_info,
             "embeddings": {c.spec.name: c.summary(doc_ids, [s.query for s in scored]) for c in caches}}
    record, timings = build_record(manifest, manifest_bytes, store, methods, split, args.k, extra)
    agreement = {}
    for cache in caches:
        a = next((m for m in methods if isinstance(m, ExactNumpy) and m.cache is cache), None)
        b = next((m for m in methods if isinstance(m, ExactPg) and m.cache is cache), None)
        if a and b:
            agreement[cache.spec.name] = exact_agreement(a.last_scores, b.last_scores, args.k)
    if agreement:
        record["checks"] = {"exact_agreement": agreement}
    if pg is not None:
        pg.close()
    text = dumps_record(record)
    print(_legend_table(record, args.k))
    print(f"conventions: precision/k, MRR@{args.k}, binary nDCG, symbol-level, scored at each "
          f"case's parent commit; {record['dataset']['n_cases']} reviewed {split.value} cases")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8", newline="\n")
        print(f"run record {out} sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()}")
    if args.timings:
        conditions = {"platform": platform.platform(), "engines": engine_info, "k": args.k,
                      "cases": record["dataset"]["n_cases"], "note": "wall time per query, one process, warm caches"}
        Path(args.timings).write_text(json.dumps({"conditions": conditions, "methods": timings}, indent=1,
                                                 sort_keys=True) + "\n", encoding="utf-8")
    return 0


def format_ann_setting(key: str, setting: dict, k: int) -> str:
    s = setting["summary"]
    if not s:
        return f"{key:<44} ann_recall n/a  every build skipped the index"
    return (f"{key:<44} ann_recall {s['ann_recall_symbols']['mean']:.3f} "
            f"[{s['ann_recall_symbols']['min']:.3f}-{s['ann_recall_symbols']['max']:.3f}]  "
            f"recall@{k} {s['recall']['mean']:.3f}  underfilled {setting['underfilled_cases']}")


def cmd_ann_grid(args: argparse.Namespace) -> int:
    grid, grid_sha = load_grid(args.grid)
    spec = load_distractor_spec(args.distractors)
    manifest_bytes = Path(args.manifest).read_bytes()
    manifest = load_manifest(args.manifest)
    store = ChunkStore(args.store)
    info = distractor_summary(store, spec.key)
    dsn = args.dsn or os.environ.get("EUCLIDEAN_DSN")
    if not dsn:
        print("ann-grid needs --dsn or EUCLIDEAN_DSN", file=sys.stderr)
        return 2
    pg = PgEngine(dsn, statement_timeout_ms=args.statement_timeout_ms)
    try:
        record, timings = run_ann_grid(manifest, manifest_bytes, store, spec.key, info,
                                       EmbeddingCache(store.root, MODELS[grid.model]), pg, grid, grid_sha, args.image)
    finally:
        pg.close()
    text = dumps_record(record)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    for key, setting in record["settings"].items():
        print(format_ann_setting(key, setting, grid.k))
    if record["plan_misses"]:
        print(f"builds that skipped the index, left out of the numbers above: {len(record['plan_misses'])}")
    print(f"run record {out} sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()}")
    if args.timings:
        conditions = {"platform": platform.platform(), "engine": record["engine"], "image": args.image,
                      "note": "shared runner unless stated; wall time per query and per index build"}
        Path(args.timings).write_text(json.dumps({"conditions": conditions, **timings}, indent=1, sort_keys=True)
                                      + "\n", encoding="utf-8")
    return 0


def format_filtered_cell(key: str, cell: dict) -> str:
    s = cell["summary"].get("ann_recall_symbols")
    recall = "ann_recall n/a" if s is None else f"ann_recall {s['mean']:.3f} [{s['min']:.3f}-{s['max']:.3f}]"
    return (f"{key:<72} {recall}  underfilled {cell['underfilled_cases']}  "
            f"empty_reference {cell['empty_reference_cases']}")


def format_hypothesis(h: dict) -> list[str]:
    lines = [f"{h['id']}: {h['verdict']} ({h['reason']})"]
    for name, b in h["bounds"].items():
        lines.append(f"  {name}: recall change {b['mean']:+.3f}, lower bound {b['lower']:+.3f}, "
                     f"upper bound {b['upper']:+.3f}")
    for name, c in [*h["reported"].items(), *h["exploratory"].items()]:
        recall = "n/a" if c["recall"] is None else f"{c['recall']:.3f} (unfiltered {c['unfiltered_recall']:.3f})"
        lines.append(f"  {name}: recall {recall}, short {c['queries_short']}, empty {c['queries_empty']} "
                     f"of {c['queries']} queries per build")
    for name, d in h["dev_queries"].items():
        if d["difference"] is not None:
            lines.append(f"  dev queries, {name}: recall change {d['difference']:+.3f}")
    disagree = [n for n in h["bounds"] if h["dev_queries"][n]["within_max_loss"] is False]
    if h["verdict"] == "supported" and disagree:
        lines.append(f"  WARNING: the result did not carry over to the dev queries: {', '.join(disagree)}")
    return lines


def cmd_filtered_grid(args: argparse.Namespace) -> int:
    grid, grid_sha = load_filtered_grid(args.grid)
    spec = load_distractor_spec(args.distractors)
    manifest_bytes = Path(args.manifest).read_bytes()
    manifest = load_manifest(args.manifest)
    store = ChunkStore(args.store)
    info = distractor_summary(store, spec.key)
    dsn = args.dsn or os.environ.get("EUCLIDEAN_DSN")
    if not dsn:
        print("filtered-grid needs --dsn or EUCLIDEAN_DSN", file=sys.stderr)
        return 2
    pg = PgEngine(dsn, statement_timeout_ms=args.statement_timeout_ms)
    try:
        record, timings = run_filtered_grid(manifest, manifest_bytes, store, spec.key, info,
                                            EmbeddingCache(store.root, MODELS[grid.model]), pg, grid, grid_sha,
                                            args.image)
    finally:
        pg.close()
    text = dumps_record(record)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    for key, cell in record["cells"].items():
        print(format_filtered_cell(key, cell))
    if record["plan_misses"]:
        print(f"builds that skipped the index, left out of the numbers above: {len(record['plan_misses'])}")
    if record["unsupported_cells"]:
        print(f"unsupported on this pgvector: {len(record['unsupported_cells'])} cells")
    if "hypothesis" in record:
        print("\n".join(format_hypothesis(record["hypothesis"])))
    print(f"run record {out} sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()}")
    if args.timings:
        conditions = {"platform": platform.platform(), "engine": record["engine"], "image": args.image,
                      "note": "shared runner unless stated; wall time per query and per index build"}
        Path(args.timings).write_text(json.dumps({"conditions": conditions, **timings}, indent=1, sort_keys=True)
                                      + "\n", encoding="utf-8")
    return 0


def cmd_ann_diff(args: argparse.Namespace) -> int:
    a = json.loads(Path(args.a).read_text(encoding="utf-8"))
    b = json.loads(Path(args.b).read_text(encoding="utf-8"))
    diff = diff_records(a, b, args.metric)
    text = render_markdown(diff)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    if args.json:
        Path(args.json).write_text(json.dumps(diff, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(text)
    return 0


def cmd_attribute(args: argparse.Namespace) -> int:
    split = Split(args.split)
    if split is Split.HELDOUT and not args.allow_heldout:
        print("refusing to attribute heldout misses without --allow-heldout", file=sys.stderr)
        return 2
    if not args.model and not args.grid_record:
        print("attribute needs --model, --grid-record or both", file=sys.stderr)
        return 2
    manifest_bytes = Path(args.manifest).read_bytes()
    manifest = load_manifest(args.manifest)
    store = ChunkStore(args.store)
    cache = EmbeddingCache(store.root, MODELS[args.model]) if args.model else None
    records = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.grid_record or []]
    try:
        k = args.k if args.k is not None else (records[0].get("k", 10) if records else 10)
        attribution = build_attribution(manifest, manifest_bytes, store, cache, split, k, records)
    except ValueError as exc:
        print(f"attribute: {exc}", file=sys.stderr)
        return 2
    text = dumps_record(attribution)
    report = render_attribution(attribution)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8", newline="\n")
        print(f"attribution record {args.out} sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()}")
    if args.markdown:
        Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown).write_text(report, encoding="utf-8", newline="\n")
    print(report)
    return 0


def format_passage_check(check: PassageCheck) -> list[str]:
    c = check.coverage
    lines = [f"{check.case_id}  {check.question}",
             f"  right document returned: {'yes' if c.document_returned else 'no'} ({check.doc_id})",
             f"  passage: {c.status}, {c.covered} of {c.required} characters"]
    return lines + [f'  missing: "{" ".join(text.split())}"' for text in check.missing_text]


def cmd_evidence(args: argparse.Namespace) -> int:
    cases = load_cases(args.cases)
    checks = check_passages(cases, load_results(args.results), load_documents(args.documents, cases.values()), args.k)
    for check in checks:
        print("\n".join(format_passage_check(check)))
    print(f"k = {args.k}. Spaces and letter case are ignored. A passage may be spread over several chunks.")
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="euclidean")
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build-corpus")
    b.add_argument("--repo", default=".cache/repos/click")
    b.add_argument("--manifest", default=DEFAULT_MANIFEST)
    b.add_argument("--store", default=DEFAULT_STORE)
    b.add_argument("--rebuild", action="store_true")
    b.set_defaults(func=cmd_build_corpus)
    e = sub.add_parser("embed")
    e.add_argument("--manifest", default=DEFAULT_MANIFEST)
    e.add_argument("--store", default=DEFAULT_STORE)
    e.add_argument("--model", action="append", choices=sorted(MODELS), required=True)
    e.add_argument("--distractors", help="distractor spec whose chunks are embedded too")
    e.set_defaults(func=cmd_embed)
    d = sub.add_parser("build-distractors")
    d.add_argument("--spec", default="experiments/m3a/corpus.yaml")
    d.add_argument("--repos", default=".cache/distractors")
    d.add_argument("--store", default=DEFAULT_STORE)
    d.add_argument("--no-fetch", action="store_true")
    d.set_defaults(func=cmd_build_distractors)
    a = sub.add_parser("ann-grid")
    a.add_argument("--grid", default="experiments/m3a/grid.yaml")
    a.add_argument("--distractors", default="experiments/m3a/corpus.yaml")
    a.add_argument("--image", required=True)
    a.add_argument("--manifest", default=DEFAULT_MANIFEST)
    a.add_argument("--store", default=DEFAULT_STORE)
    a.add_argument("--dsn")
    a.add_argument("--statement-timeout-ms", type=int, default=600000)
    a.add_argument("--out", required=True)
    a.add_argument("--timings")
    a.set_defaults(func=cmd_ann_grid)
    f = sub.add_parser("filtered-grid")
    f.add_argument("--grid", default="experiments/m3b/grid.yaml")
    f.add_argument("--distractors", default="experiments/m3a/corpus.yaml")
    f.add_argument("--image", required=True)
    f.add_argument("--manifest", default=DEFAULT_MANIFEST)
    f.add_argument("--store", default=DEFAULT_STORE)
    f.add_argument("--dsn")
    f.add_argument("--statement-timeout-ms", type=int, default=600000)
    f.add_argument("--out", required=True)
    f.add_argument("--timings")
    f.set_defaults(func=cmd_filtered_grid)
    g = sub.add_parser("ann-diff")
    g.add_argument("a")
    g.add_argument("b")
    g.add_argument("--metric", default="ann_recall_symbols")
    g.add_argument("--out")
    g.add_argument("--json")
    g.set_defaults(func=cmd_ann_diff)
    t = sub.add_parser("attribute")
    t.add_argument("--manifest", default=DEFAULT_MANIFEST)
    t.add_argument("--store", default=DEFAULT_STORE)
    t.add_argument("--model", choices=sorted(MODELS))
    t.add_argument("--grid-record", action="append")
    t.add_argument("--split", choices=[s.value for s in Split], default=Split.DEV.value)
    t.add_argument("--allow-heldout", action="store_true")
    t.add_argument("--k", type=int)
    t.add_argument("--out")
    t.add_argument("--markdown")
    t.set_defaults(func=cmd_attribute)
    v = sub.add_parser("evidence", help="check whether required passages came back complete")
    v.add_argument("--cases", required=True, help="JSON Lines file of questions and their required passages")
    v.add_argument("--results", required=True, help="JSON Lines file of the chunks your search returned, best first")
    v.add_argument("--documents", required=True, help="folder of source texts; a document id is a file path inside it")
    v.add_argument("--k", type=int, default=10, help="how many returned chunks to count")
    v.set_defaults(func=cmd_evidence)
    r = sub.add_parser("run")
    r.add_argument("--manifest", default=DEFAULT_MANIFEST)
    r.add_argument("--store", default=DEFAULT_STORE)
    r.add_argument("--method", action="append", choices=METHOD_CHOICES, required=True)
    r.add_argument("--model", action="append", choices=sorted(MODELS))
    r.add_argument("--engine", action="append", choices=ENGINES)
    r.add_argument("--dsn")
    r.add_argument("--split", choices=[s.value for s in Split], default=Split.DEV.value)
    r.add_argument("--allow-heldout", action="store_true")
    r.add_argument("--k", type=int, default=10)
    r.add_argument("--out")
    r.add_argument("--timings")
    r.set_defaults(func=cmd_run)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.func(args)
    except (ManifestError, StoreError, EmbeddingError, PgError, DistractorError, GridError, DiffError,
            ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
