"""Mine candidate benchmark cases from Click fix commits.

Output cases have status 'candidate'. A person must review each one and set
status to 'reviewed' (or 'rejected') before it counts in any score.

Label rules:
- Each case is scored at the parent of its fix commit (base_commit).
- relevant_files: files under src/click/ that the fix changed and that exist
  at the parent.
- relevant_symbols: the innermost def/class around each changed line, taken
  from the post-fix version and mapped to the parent. A symbol the fix added
  inside a function or class becomes that enclosing scope; one it added at
  module level goes to dropped_symbols.
Query rule:
- Prefer the linked GitHub issue (it describes the problem, not the fix).
- Follow backport PRs to the original PR. Skip release PRs.
- Try closing references ("fixes #N") first, then plain mentions. The note
  records which one, because a mention can be a related issue only.
- Fall back to PR text, and flag it: PR text often names the fixed code.
- A changed import, blank or comment line outside every symbol is not a label. A file with no label left is dropped.
GitHub responses are cached in .cache/github/, so a re-run is cheap and
gives the same links.

The mining code lives in src/euclidean/dataset/mining.py; `euclidean mine` runs it
on any repository. This script keeps Click's settings.

Usage:
  uv run python scripts/mine_click_cases.py --max-cases 15
Set GITHUB_TOKEN to raise the GitHub API rate limit (60/hour without it).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from euclidean.dataset.gitrepo import GitRepo
from euclidean.dataset.mining import (CLICK_SKIP_WORDS, GitHubQueries, MineSpec, MiningError, dataset_entry,
                                      mine_cases, write_manifest)

REPO_URL = "https://github.com/pallets/click.git"
CACHE_DIR = Path(".cache/github")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".cache/repos/click")
    ap.add_argument("--pin", default="2247b35ea1c47c727d7a06e51fa280e12a863ff6")
    ap.add_argument("--since", default="2024-01-01")
    ap.add_argument("--max-cases", type=int, default=15)
    ap.add_argument("--heldout-fraction", type=float, default=0.3)
    ap.add_argument("--out", default="data/click/manifest.yaml")
    args = ap.parse_args()

    repo = GitRepo(args.repo)
    pin = repo.resolve(args.pin)
    spec = MineSpec(name="click", case_prefix="click", corpus_globs=("src/click/**/*.py",), since=args.since,
                    max_cases=args.max_cases, skip_words=CLICK_SKIP_WORDS,
                    strict_subject=False, heldout_fraction=args.heldout_fraction)
    result = mine_cases(repo, spec, GitHubQueries("pallets/click", CACHE_DIR),
                        log=lambda line: print(line, file=sys.stderr))
    try:
        merged = write_manifest(Path(args.out), dataset_entry(spec, REPO_URL, pin), result)
    except MiningError as exc:
        print(exc, file=sys.stderr)
        return 2
    for s in result.skipped:
        print(f"[skip] {s}", file=sys.stderr)
    for label, ids in (("added", merged.added), ("refreshed", merged.refreshed),
                       ("kept (human-owned)", merged.kept), ("dropped candidates", merged.dropped),
                       ("candidates not rescanned (kept)", merged.unscanned),
                       ("kept but no longer mined", merged.orphaned)):
        print(f"{label}: {len(ids)} {ids if ids and label != 'refreshed' else ''}", file=sys.stderr)
    print(f"wrote {len(merged.cases)} cases to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
