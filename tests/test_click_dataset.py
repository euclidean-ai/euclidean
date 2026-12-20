from pathlib import Path

import yaml

from euclidean.dataset.manifest import Manifest, ReviewStatus, load_manifest
from euclidean.dataset.review import Proposal, ProposalFile, apply_proposals

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "click" / "manifest.yaml"
PROPOSALS = ROOT / "data" / "click" / "review_proposals.yaml"


def load_proposals() -> ProposalFile:
    return ProposalFile.model_validate(yaml.safe_load(PROPOSALS.read_text(encoding="utf-8")))


def test_click_manifest_loads_and_every_fix_case_has_commits():
    manifest = load_manifest(MANIFEST)
    assert manifest.cases
    assert all(c.fix_commit and c.base_commit for c in manifest.cases)


def test_proposals_cover_only_candidates():
    status = {c.id: c.status for c in load_manifest(MANIFEST).cases}
    ids = [p.id for p in load_proposals().proposals]
    assert len(ids) == len(set(ids))
    assert all(status.get(i) == ReviewStatus.CANDIDATE for i in ids)


def test_accepting_every_decided_proposal_keeps_the_manifest_valid():
    data = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    proposals = load_proposals()
    decided = {p.id for p in proposals.proposals if p.proposal is not Proposal.CHECK}
    data["cases"], applied = apply_proposals(data["cases"], proposals, decided, "test", "2026-12-20")
    assert len(applied) == len(decided)
    Manifest.model_validate(data)
