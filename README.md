# euclidean

Find out why code search misses the code an AI coding agent needs. Euclidean scores
pgvector retrieval (exact, approximate, lexical) and, later, Claude Code's own search
against labels taken from real fix commits.

Status: Module 1 (benchmark labels and metrics) is done. Module 2 (baselines and run
record) is next. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Dataset

`data/click/manifest.yaml` holds Click cases. Each case has a query (usually the issue
text), labels (the symbols its fix changed), and two pinned commits: the fix and its
parent. A case is scored at the parent, so the corpus never contains the fix. A symbol the
fix created at module level has no pre-fix code to find, so it is listed in
`dropped_symbols` and the case counts as label-incomplete.

Only `reviewed` cases are scored. Mined cases stay `candidate` until a person reviews them.

## Commands

```
uv run pytest
uv run python scripts/rebase_labels.py --check
uv run python scripts/apply_review.py --reviewer NAME --accept click-a09c1c6 click-1241aba
uv run python scripts/mine_click_cases.py --max-cases 50
```

`rebase_labels.py --check` verifies that every label exists at its case's parent commit.
`apply_review.py` applies proposals from `data/click/review_proposals.yaml` that a person
accepts; `--accept-all-decided` accepts every proposal except those marked `check`.

The scripts need a clone of Click at `.cache/repos/click` (or pass `--repo PATH`). A full
clone is much faster than a blobless one:
`git clone https://github.com/pallets/click.git .cache/repos/click`
