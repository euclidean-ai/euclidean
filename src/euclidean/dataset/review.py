from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from euclidean.dataset.manifest import QuerySource


class Proposal(str, Enum):
    REVIEWED = "reviewed"
    REJECTED = "rejected"
    CHECK = "check"


class ReviewProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    proposal: Proposal
    reason: str = Field(min_length=5)
    tags: list[str] = Field(default_factory=list)


class ProposalFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    proposed_by: str
    proposed_on: str
    proposals: list[ReviewProposal]


class ReviewError(ValueError):
    pass


def apply_proposals(cases: list[dict], proposals: ProposalFile, accept: set[str], reviewer: str,
                    on: str) -> tuple[list[dict], list[str]]:
    by_id = {p.id: p for p in proposals.proposals}
    unknown = sorted(accept - by_id.keys())
    if unknown:
        raise ReviewError(f"no proposal for {unknown}")
    undecidable = sorted(i for i in accept if by_id[i].proposal is Proposal.CHECK)
    if undecidable:
        raise ReviewError(f"{undecidable} need a decision by hand; set their status in the manifest")
    out = copy.deepcopy(cases)
    applied: list[str] = []
    for case in out:
        if case["id"] not in accept:
            continue
        if case["status"] != "candidate":
            raise ReviewError(f"{case['id']} is {case['status']}, not a candidate")
        p = by_id[case["id"]]
        case["status"] = p.proposal.value
        note = f"REVIEW {on} by {reviewer}: accepted proposal ({p.proposal.value}): {p.reason}"
        case["notes"] = f"{case['notes']} | {note}" if case.get("notes") else note
        applied.append(case["id"])
    missing = sorted(accept - set(applied))
    if missing:
        raise ReviewError(f"{missing} are not in the manifest")
    return out, applied


MIN_REASON_CHARS = 5
MIN_QUERY_CHARS = 10
PROMPT = "[a]ccept  [r]eject  [w]rite a symptom-only query  [s]kip  [q]uit > "


@dataclass
class TerminalReview:
    reviewed: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    rewritten: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    stopped: bool = False


def describe(case: dict) -> str:
    lines = [f"== {case['id']}  ({case['split']}, query from {case['query_source']})",
             f"source: {case['source_ref']}", f"fix commit: {case.get('fix_commit')}", "query:"]
    lines += [f"  {line}" for line in case["query"].splitlines()]
    lines.append("relevant symbols:")
    lines += [f"  {s}" for s in case.get("relevant_symbols", [])]
    if case.get("dropped_symbols"):
        lines.append(f"dropped (added by the fix at module level): {', '.join(case['dropped_symbols'])}")
    if case.get("notes"):
        lines.append(f"notes: {case['notes']}")
    return "\n".join(lines)


def _note(case: dict, text: str) -> None:
    case["notes"] = f"{case['notes']} | {text}" if case.get("notes") else text


def review_at_terminal(data: dict, reviewer: str, on: str, ask: Callable[[str], str], say: Callable[[str], None],
                       save: Callable[[dict], None], case_ids: set[str] | None = None) -> TerminalReview:
    if len(reviewer.strip()) < 2:
        raise ReviewError("reviewer must name a person")
    known = {c["id"] for c in data["cases"]}
    if case_ids and case_ids - known:
        raise ReviewError(f"not in the manifest: {sorted(case_ids - known)}")
    out = TerminalReview()
    for case in data["cases"]:
        if case["status"] != "candidate" or (case_ids and case["id"] not in case_ids):
            continue
        say(describe(case))
        while True:
            choice = ask(PROMPT).strip().lower()
            before = copy.deepcopy(case)
            if choice == "a":
                case["status"] = "reviewed"
                _note(case, f"REVIEW {on} by {reviewer}: reviewed at the terminal")
                bucket = out.reviewed
            elif choice == "r":
                reason = ask("reason > ").strip()
                if len(reason) < MIN_REASON_CHARS:
                    say(f"a reason needs at least {MIN_REASON_CHARS} characters")
                    continue
                case["status"] = "rejected"
                _note(case, f"REVIEW {on} by {reviewer}: rejected: {reason}")
                bucket = out.rejected
            elif choice == "w":
                text = ask("symptom-only query (one line) > ").strip()
                if len(text) < MIN_QUERY_CHARS:
                    say(f"a query needs at least {MIN_QUERY_CHARS} characters")
                    continue
                _note(case, f"REVIEW {on} by {reviewer}: query rewritten "
                            f"(was {case['query_source']} from {case['source_ref']})")
                case["query"], case["query_source"] = text, QuerySource.AUTHOR_REWRITE.value
                bucket = out.rewritten
            elif choice == "s":
                out.skipped.append(case["id"])
                break
            elif choice == "q":
                out.stopped = True
                return out
            else:
                say("type a, r, w, s or q")
                continue
            try:
                save(data)
            except ValueError as error:
                case.clear()
                case.update(before)
                say(f"not saved: {error}")
                continue
            bucket.append(case["id"])
            if choice == "w":
                say(describe(case))
                continue
            break
    return out
