from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path

import yaml

from euclidean.dataset.manifest import Manifest
from euclidean.dataset.review import Proposal, ProposalFile, ReviewError, apply_proposals


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/click/manifest.yaml")
    ap.add_argument("--proposals", default="data/click/review_proposals.yaml")
    ap.add_argument("--reviewer", required=True)
    ap.add_argument("--on", default=datetime.date.today().isoformat())
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--accept", nargs="+", metavar="CASE_ID")
    group.add_argument("--accept-all-decided", action="store_true")
    args = ap.parse_args()

    proposals = ProposalFile.model_validate(yaml.safe_load(Path(args.proposals).read_text(encoding="utf-8")))
    path = Path(args.manifest)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    status = {c["id"]: c["status"] for c in data["cases"]}
    if args.accept_all_decided:
        accept = {p.id for p in proposals.proposals
                  if p.proposal is not Proposal.CHECK and status.get(p.id) == "candidate"}
    else:
        accept = set(args.accept)
    try:
        data["cases"], applied = apply_proposals(data["cases"], proposals, accept, args.reviewer, args.on)
        Manifest.model_validate(data)
    except (ReviewError, ValueError) as exc:
        print(f"nothing written: {exc}", file=sys.stderr)
        return 1
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100), encoding="utf-8")
    print(f"applied {len(applied)} proposals: {applied}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
