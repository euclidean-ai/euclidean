from __future__ import annotations

import re
from dataclasses import dataclass

from euclidean.dataset.manifest import LEAKAGE_RISK_SOURCES, Manifest, ReviewStatus


@dataclass(frozen=True)
class LintFinding:
    code: str
    case_id: str
    message: str


def _mentions(query: str, name: str) -> bool:
    return bool(name and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", query))


def lint_manifest(manifest: Manifest) -> list[LintFinding]:
    findings: list[LintFinding] = []
    query_owner: dict[str, str] = {}
    for case in sorted(manifest.cases, key=lambda c: c.id):
        if case.status == ReviewStatus.REJECTED:
            continue
        if case.query_source in LEAKAGE_RISK_SOURCES:
            findings.append(LintFinding("fix_query", case.id,
                                        f"{case.query_source.value} must be rewritten before acceptance"))
        query = case.query.replace("\\", "/")
        for path in sorted(case.relevant_files):
            if _mentions(query, path) or _mentions(query, path.rsplit("/", 1)[-1]):
                findings.append(LintFinding("file_mention", case.id, f"query names relevant file {path!r}"))
        for symbol in sorted(case.relevant_symbols):
            name = symbol.split("::", 1)[1]
            if _mentions(query, name) or _mentions(query, name.rsplit(".", 1)[-1]):
                findings.append(LintFinding("symbol_mention", case.id, f"query names relevant symbol {symbol!r}"))
        key = " ".join(case.query.casefold().split())
        owner = query_owner.setdefault(key, case.id)
        if owner != case.id:
            findings.append(LintFinding("duplicate_query", case.id, f"normalized query matches {owner!r}"))
    return findings
