from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import groupby
from typing import Literal

Status = Literal["complete", "partial", "absent"]


class EvidenceError(ValueError):
    pass


@dataclass(frozen=True)
class Span:
    start: int
    end: int


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str

    @cached_property
    def compact(self) -> tuple[str, list[int]]:
        return _compact(self.text)


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    text: str


@dataclass(frozen=True)
class Coverage:
    status: Status
    document_returned: bool
    covered: int
    required: int
    missing: tuple[Span, ...]


def _lower(char: str) -> str:
    lowered = char.lower()
    return lowered if len(lowered) == 1 else char


def _compact(text: str) -> tuple[str, list[int]]:
    positions = [i for i, char in enumerate(text) if not char.isspace()]
    return "".join(_lower(text[i]) for i in positions), positions


def locate(document: Document, quote: str) -> list[Span]:
    text, positions = document.compact
    wanted, _ = _compact(quote)
    spans = []
    at = text.find(wanted) if wanted else -1
    while at >= 0:
        spans.append(Span(positions[at], positions[at + len(wanted) - 1] + 1))
        at = text.find(wanted, at + 1)
    return spans


def locate_once(document: Document, quote: str, name: str) -> Span:
    spans = locate(document, quote)
    if len(spans) != 1:
        raise EvidenceError(f"{name} was found {len(spans)} times in {document.doc_id}; it must be there exactly once")
    return spans[0]


def score(document: Document, required: Span, chunks: Sequence[Chunk], k: int) -> Coverage:
    if k < 1:
        raise EvidenceError("k must be >= 1")
    needed = [i for i in range(required.start, required.end) if not document.text[i].isspace()]
    if not needed:
        raise EvidenceError("the required passage is empty")
    spans = [locate_once(document, chunk.text, f"returned chunk {rank}")
             for rank, chunk in enumerate(chunks[:k], start=1) if chunk.doc_id == document.doc_id]
    covered = {i for i in needed if any(span.start <= i < span.end for span in spans)}
    gaps = [list(run) for is_covered, run in groupby(needed, key=covered.__contains__) if not is_covered]
    status: Status = "complete" if not gaps else "partial" if covered else "absent"
    return Coverage(status, bool(spans), len(covered), len(needed), tuple(Span(gap[0], gap[-1] + 1) for gap in gaps))
