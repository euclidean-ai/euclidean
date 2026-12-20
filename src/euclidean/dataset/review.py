from __future__ import annotations

import copy
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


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
