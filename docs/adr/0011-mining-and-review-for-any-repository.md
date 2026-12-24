# 0011 Mining and review for any repository

Status: proposed, 2026-12-23

## Context
Module 5's goal is that a stranger runs Euclidean on their own repository in under 30
minutes. The Click miner (`scripts/mine_click_cases.py`) was Click-specific (API URL, paths,
case prefix, pin) and needed the GitHub API to find any query. Review existed only as
proposals that a named person applies with `scripts/apply_review.py`.

## Decision
- **Shared mining code** in `src/euclidean/dataset/mining.py`, configured by `MineSpec`
  (repository, corpus globs, case prefix, revision, since, grep, file limits, skip words,
  heldout fraction). `euclidean mine` runs it; the Click script is a thin wrapper.
- **Same file selection as the corpus builder:** candidate files must match the corpus
  globs through `matches_corpus`, so mined labels and built corpus versions agree. The
  `git log` path restriction is the fixed prefix of each glob (`src/click/**/*.py` →
  `src/click`).
- **Mining starts from the pinned revision** (`--pin`, default HEAD resolved to a SHA), so
  the candidate list depends only on the pin, not on when the miner runs.
- **Two query sources:**
  - GitHub (`--github owner/name`): the existing issue-first logic, moved unchanged.
    Responses are cached per repository under `.cache/github/owner__name/`.
  - Commit messages (default, offline): `query_source: commit_message`, flagged as a
    leakage risk, because a commit message describes the fix. Both commit-message and
    PR-text queries must be rewritten before a case can be reviewed.
- **Stricter candidate rules for new repositories** (`strict_subject`, on by default): the
  grep must match the subject line (not only the body), and Conventional Commit types that
  are not fixes (`feat`, `refactor`, `perf`, `docs`, `chore`, ...) are skipped. The default
  skip words add linters, formatters and typos. Click keeps its original rules
  (`CLICK_SKIP_WORDS`, `strict_subject=False`) so its manifest does not change.
- **`euclidean review`:** a person accepts, rejects (with a reason) or rewrites the query of
  each candidate at a terminal. A rewrite sets `query_source: author_rewrite` and keeps the
  old source in the notes. Only candidates are shown; human-owned cases are never touched.
  The command refuses piped input, so a script or agent cannot feed it decisions. Each
  decision is validated and saved immediately (temp file, then rename), so quitting or a
  crash loses at most the current answer.

- **Dataset lint:** `euclidean lint` checks the manifest schema, warns about fix-derived
  candidate queries, exact relevant file/symbol mentions and duplicate normalized queries
  (including across splits). Rejected cases are excluded. Warnings never prove leakage
  or change a case; `--strict` fails on warnings. Use this for dataset quality checks,
  never to tune retrieval on heldout cases.

## Evidence (2026-12-23)
- Click: the old script and the wrapper wrote byte-identical manifests (sha256 `2b2bbe51…`)
  on 15 real Click fix commits, with GitHub responses from a deterministic fake (the
  workspace cannot reach the GitHub API).
- pallets/itsdangerous: 5 source commits mention "fix"; 2 are lint fixes, 2 are typos, 1
  touches 4 files. Before the stricter rules, one lint fix became a candidate; after, none.
  Small, mature libraries may yield few cases.
- pypa/packaging (commit messages): the first version accepted `feat:`, `refactor:`, `perf:`
  and `docs:` commits whose bodies mentioned "fix". With strict subjects, all 15 candidates
  are `fix:` commits. Mining took 4.4 s; their 16 corpus versions hold 11,317 chunk entries
  and 892 unique chunks.
- Reruns of `euclidean mine` on an unchanged repository rewrite the same bytes.

## Not in this change
- Tree-sitter chunker for other languages (a new chunker version next to `symbol-v1`).
- Import of an external dataset (ContextBench or LocBench); needs license and format checks.
- The 30-minute stranger test itself: it needs a person to review cases.
