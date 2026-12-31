from __future__ import annotations

from dataclasses import dataclass

from euclidean.documents.files import Case, InputError, Result
from euclidean.eval.evidence import Chunk, Coverage, Document, EvidenceError, locate_once, score


@dataclass(frozen=True)
class PassageCheck:
    case_id: str
    question: str
    doc_id: str
    coverage: Coverage
    missing_text: tuple[str, ...]


def check_passages(cases: dict[str, Case], results: dict[str, Result], documents: dict[str, Document],
                   k: int) -> list[PassageCheck]:
    for case_id in cases:
        if case_id not in results:
            raise InputError(f"{case_id}: no result line; a search that returned nothing needs a line with no chunks")
    for case_id in results:
        if case_id not in cases:
            raise InputError(f"{case_id}: a result line without a case")
    checks = []
    for case_id, case in cases.items():
        chunks = [Chunk(chunk.doc_id, chunk.text) for chunk in results[case_id].chunks]
        for passage in case.required_passages:
            document = documents[passage.doc_id]
            try:
                required = locate_once(document, passage.text, "the required passage")
                coverage = score(document, required, chunks, k)
            except EvidenceError as exc:
                raise EvidenceError(f"{case_id}: {exc}") from exc
            missing_text = tuple(document.text[span.start:span.end] for span in coverage.missing)
            checks.append(PassageCheck(case_id, case.question, passage.doc_id, coverage, missing_text))
    return checks
