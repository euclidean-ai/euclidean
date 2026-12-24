from __future__ import annotations

import hashlib
import re
import statistics

from euclidean.corpus.store import ChunkStore
from euclidean.dataset.manifest import Manifest, Split
from euclidean.embed import EmbeddingCache
from euclidean.eval.metrics import dedupe_ranked
from euclidean.run import RECORD_SCHEMA, identifier_overlap
from euclidean.search.methods import BM25Method, entry_document_id, numpy_exact

RELEVANCE_RULES = ("data_integrity", "chunking", "embedding", "near_miss", "unexplained")
APPROXIMATE_RULES = ("filter", "index")

REMEDIES = {
    "data_integrity": "the label names a symbol with no chunk at the case's parent commit; fix the label or the chunker",
    "chunking": "every chunk of the label was cut by the model's token limit; try smaller chunks or a longer-context model",
    "embedding": "lexical search finds the label in the top k and vector search does not; try hybrid search or another model",
    "near_miss": "the label ranks just below k in exact search; a larger k or a reranker may recover it",
    "unexplained": "no rule matched; a person should check whether the query and label belong together",
    "filter": "approximate search returned fewer results than k under the filter; try iterative scans or a larger ef_search or probes",
    "index": "the index missed part of the exact top k in most builds; raise ef_search or probes, or rebuild with larger parameters",
}

CONVENTIONS = {
    "relevance": "labels missed by exact numpy vector search in the top k, over Click chunks at the case's parent commit",
    "approximate": "cases whose approximate results missed part of the exact top k in most builds that used the index",
    "plan_misses": "builds whose plan skipped the vector index; they read every row, so they are slow but exact and "
                   "are left out of the miss rules; check the operator class, WHERE clause and planner settings",
    "filter": "assigned only when the setting has a filter; a short result without one is an index miss",
    "rule_order": "the first matching rule is the cause; later matches are listed as also_matched",
    "ranks": "1-based position among distinct symbols; null when the method did not rank the symbol",
    "lexical_evidence": "BM25 reference (ident-v1 tokens) over the same chunks",
}


def _rank(symbols: list[str], symbol: str) -> int | None:
    return symbols.index(symbol) + 1 if symbol in symbols else None


def _relevance_rules(present: bool, truncated: list[bool | None], vector_rank: int | None,
                     lexical_rank: int | None, k: int) -> list[str]:
    if not present:
        return ["data_integrity"]
    matched = []
    if truncated and all(t is True for t in truncated):
        matched.append("chunking")
    if lexical_rank is not None and lexical_rank <= k:
        matched.append("embedding")
    if vector_rank is not None and k < vector_rank <= 2 * k:
        matched.append("near_miss")
    return matched or ["unexplained"]


def attribute_relevance(manifest: Manifest, store: ChunkStore, cache: EmbeddingCache, split: Split,
                        k: int) -> dict:
    cases = manifest.scored_cases(split)
    if not cases:
        raise ValueError(f"no reviewed cases in split {split.value}")
    lexical = BM25Method(store)
    misses = []
    scored = {}
    for case in sorted(cases, key=lambda c: c.id):
        commit = case.base_commit or manifest.dataset.commit_sha
        entries = store.version(commit)
        doc_ids = [entry_document_id(e, cache.template) for e in entries]
        ranked = numpy_exact(entries, cache.documents.get(doc_ids), cache.query_vector(case.query))
        vector = dedupe_ranked(e.symbol_id for e, _ in ranked)
        lexical_symbols = dedupe_ranked(e.symbol_id for e in lexical.rank(case, entries))
        found = sorted(set(case.relevant_symbols) & set(vector[:k]))
        scored[case.id] = {"labels": len(case.relevant_symbols), "found_in_top_k": len(found)}
        for label in sorted(set(case.relevant_symbols) - set(vector[:k])):
            label_docs = sorted({d for e, d in zip(entries, doc_ids) if e.symbol_id == label})
            truncated = [cache.documents.truncated.get(d) for d in label_docs]
            evidence = {
                "base_commit": commit,
                "vector_rank": _rank(vector, label),
                "lexical_rank": _rank(lexical_symbols, label),
                "documents": len(label_docs),
                "truncated_documents": sum(1 for t in truncated if t is True),
                "truncation_unknown": sum(1 for t in truncated if t is None),
                "identifier_overlap": identifier_overlap(case),
                "label_incomplete": case.label_incomplete,
                "vector_top_k": vector[:k],
            }
            matched = _relevance_rules(bool(label_docs), truncated, evidence["vector_rank"],
                                       evidence["lexical_rank"], k)
            misses.append({"case": case.id, "label": label, "cause": matched[0], "also_matched": matched[1:],
                           "evidence": evidence, "remedy": REMEDIES[matched[0]]})
    return {"model": cache.spec.name, "split": split.value, "cases": scored, "misses": misses,
            "by_cause": {r: sum(1 for m in misses if m["cause"] == r) for r in RELEVANCE_RULES}}


def _settings(record: dict) -> dict[str, dict]:
    if record.get("kind") == "ann-grid":
        return record["settings"]
    if record.get("kind") == "filtered-grid":
        return record["cells"]
    raise ValueError(f"expected an ann-grid or filtered-grid record, got {record.get('kind')!r}")


def _plan_misses(record: dict, settings: dict[str, dict]) -> list[dict]:
    skipped: dict[tuple[str, str], list[int]] = {}
    for miss in record["plan_misses"]:
        skipped.setdefault((miss["setting"], miss["commit"]), []).append(miss["build"])
    return [{"setting": setting, "commit": commit, "skipped_builds": sorted(numbers),
             "builds": len(settings[setting]["builds"]),
             "recall_measured": len(numbers) < len(settings[setting]["builds"])}
            for (setting, commit), numbers in sorted(skipped.items())]


def _filter_label(record: dict, key: str) -> str:
    if record["kind"] == "ann-grid":
        return "none"
    match = re.search(r" filter=(.*) iterative=", key)
    if match is None:
        raise ValueError(f"filtered-grid setting {key!r} does not name its filter")
    return match.group(1)


def _exact_metrics(record: dict, filter_label: str, case_id: str) -> dict | None:
    exact = record["exact"].get(case_id, {})
    if record["kind"] == "filtered-grid":
        exact = exact.get(filter_label, {})
    return exact.get("metrics")


def attribute_approximate(record: dict) -> dict:
    settings = _settings(record)
    misses = []
    unstable = []
    for key, cell in sorted(settings.items()):
        builds = cell["builds"]
        filter_label = _filter_label(record, key)
        for case_id in sorted(builds[0]):
            scored = [b[case_id] for b in builds
                      if case_id in b and "ann_recall_symbols" in b[case_id]["metrics"]]
            per_build = [b for b in scored if b["index_used"]]
            if not per_build:
                continue
            majority = len(per_build) // 2 + 1
            recalls = [b["metrics"]["ann_recall_symbols"] for b in per_build]
            missed = sum(1 for r in recalls if r < 1.0)
            if missed == 0:
                continue
            evidence = {
                "builds_missing": missed,
                "builds": len(per_build),
                "skipped_builds": len(scored) - len(per_build),
                "ann_recall_symbols": recalls,
                "underfilled_builds": sum(1 for b in per_build if b["underfilled"]),
                "rows": [b["rows"] for b in per_build],
                "fetch": [b["fetch"] for b in per_build],
            }
            exact_metrics = _exact_metrics(record, filter_label, case_id)
            if exact_metrics and "recall" in per_build[0]["metrics"]:
                evidence["label_recall_exact"] = exact_metrics["recall"]
                evidence["label_recall_approximate"] = round(
                    statistics.fmean(b["metrics"]["recall"] for b in per_build), 6)
            if missed < majority:
                unstable.append({"setting": key, "case": case_id, "evidence": evidence})
                continue
            matched = []
            if filter_label != "none" and evidence["underfilled_builds"] >= majority:
                matched.append("filter")
            matched.append("index")
            misses.append({"setting": key, "case": case_id, "cause": matched[0], "also_matched": matched[1:],
                           "evidence": evidence, "remedy": REMEDIES[matched[0]]})
    return {
        "source": {"kind": record["kind"], "grid": record["grid"]["name"], "grid_sha256": record["grid"]["sha256"],
                   "image": record["grid"]["image"], "pgvector_version": record.get("engine", {}).get("pgvector_version")},
        "misses": misses,
        "unstable": unstable,
        "plan_misses": _plan_misses(record, settings),
        "by_cause": {r: sum(1 for m in misses if m["cause"] == r) for r in APPROXIMATE_RULES},
    }


def _check_grid_records(manifest_bytes: bytes, split: Split, k: int, grid_records: list[dict]) -> None:
    sha = hashlib.sha256(manifest_bytes).hexdigest()
    for record in grid_records:
        dataset = record.get("dataset", {})
        found = (dataset.get("manifest_sha256"), dataset.get("split"), record.get("k"))
        if found != (sha, split.value, k):
            raise ValueError(f"grid record {record.get('grid', {}).get('name')!r} was measured with manifest "
                             f"{found[0]}, split {found[1]}, k={found[2]}; attribution asked for manifest {sha}, "
                             f"split {split.value}, k={k}")


def build_attribution(manifest: Manifest, manifest_bytes: bytes, store: ChunkStore, cache: EmbeddingCache | None,
                      split: Split, k: int, grid_records: list[dict]) -> dict:
    if k < 1:
        raise ValueError("k must be >= 1")
    _check_grid_records(manifest_bytes, split, k, grid_records)
    out: dict = {
        "record_schema": RECORD_SCHEMA,
        "kind": "attribution",
        "dataset": {"name": manifest.dataset.name, "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                    "split": split.value},
        "k": k,
        "conventions": CONVENTIONS,
        "remedies": REMEDIES,
    }
    if cache is not None:
        out["relevance"] = attribute_relevance(manifest, store, cache, split, k)
    if grid_records:
        out["approximate"] = [attribute_approximate(r) for r in grid_records]
    return out


def render_markdown(attribution: dict, limit: int = 20) -> str:
    lines = [f"# Miss attribution ({attribution['dataset']['name']}, {attribution['dataset']['split']}, "
             f"k={attribution['k']})", ""]
    relevance = attribution.get("relevance")
    if relevance:
        lines += [f"## Relevance misses: exact {relevance['model']} vs labels", "",
                  "| cause | labels missed |", "|---|---|"]
        lines += [f"| {r} | {n} |" for r, n in relevance["by_cause"].items()]
        lines += ["", "| case | label | cause | vector rank | lexical rank | also |", "|---|---|---|---|---|---|"]
        for m in relevance["misses"]:
            e = m["evidence"]
            lines.append(f"| {m['case']} | `{m['label']}` | {m['cause']} | {e['vector_rank']} | "
                         f"{e['lexical_rank']} | {', '.join(m['also_matched'])} |")
        lines.append("")
    for block in attribution.get("approximate", []):
        src = block["source"]
        lines += [f"## Approximate misses: {src['grid']} on {src['image']} (pgvector {src['pgvector_version']})", "",
                  "| cause | case-settings |", "|---|---|"]
        lines += [f"| {r} | {n} |" for r, n in block["by_cause"].items()]
        lines += [f"| build variance (missed in a minority of builds) | {len(block['unstable'])} |", ""]
        worst = sorted(block["misses"], key=lambda m: (min(m["evidence"]["ann_recall_symbols"]), m["setting"], m["case"]))
        lines += ["| setting | case | cause | ann recall per build | underfilled builds |", "|---|---|---|---|---|"]
        for m in worst[:limit]:
            e = m["evidence"]
            lines.append(f"| {m['setting']} | {m['case']} | {m['cause']} | "
                         f"{', '.join(f'{r:.2f}' for r in e['ann_recall_symbols'])} | {e['underfilled_builds']} |")
        if len(worst) > limit:
            lines.append(f"| ... {len(worst) - limit} more in the JSON record | | | | |")
        lines.append("")
        if block["plan_misses"]:
            lines += ["### Plan misses: builds that skipped the vector index", "",
                      "These searches read every row: slow, but exact. They do not count as recall misses and say "
                      "nothing about the index.", "",
                      "| setting | commit | skipped builds | index recall measured |", "|---|---|---|---|"]
            for p in block["plan_misses"][:limit]:
                lines.append(f"| {p['setting']} | {p['commit'][:7]} | {len(p['skipped_builds'])} of {p['builds']} | "
                             f"{'yes' if p['recall_measured'] else 'NO'} |")
            if len(block["plan_misses"]) > limit:
                lines.append(f"| ... {len(block['plan_misses']) - limit} more in the JSON record | | | |")
            lines.append("")
    return "\n".join(lines)
