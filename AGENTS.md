# AGENTS.md

Instructions for contributors and coding agents. Apply to the entire repository. Read
[SECURITY.md](SECURITY.md) before changing trust boundaries, and `docs/adr/` before changing
a method, metric or dataset rule. [docs/PLAN.md](docs/PLAN.md) says what to build next.

## Architecture

Euclidean is an evaluation tool for code retrieval. It scores pgvector exact and approximate
search, Postgres full-text search and BM25 against labels taken from real fix commits.

- `src/euclidean/eval/evidence.py`: whether a required document passage came back (ADR 0015).
  `src/euclidean/documents/`: reads the answer key, results and documents, and runs that check.
- `src/euclidean/dataset/`: manifest schema and validation, symbol extraction, label rules
  (`labels.py`), review proposals (`review.py`), miner merge rules.
- `src/euclidean/corpus/`: symbol chunker, content-addressed chunk store, document template.
- `src/euclidean/search/`: tokenizer, BM25, baselines, retrieval methods.
- `src/euclidean/engines/pg.py`: the Postgres and pgvector adapter. `src/euclidean/embed.py`:
  embedding models and cache.
- `src/euclidean/experiments/`: approximate-search grids (`ann.py`), filtered grids
  (`filtered.py`), the registered M3b hypothesis (`hypothesis.py`, ADR 0013) and the upgrade
  diff (`diff.py`). `src/euclidean/diagnose/attribution.py`:
  miss attribution rules (ADR 0010).
- `src/euclidean/eval/metrics.py`: ranking metrics. `src/euclidean/run.py`: run records.
  `src/euclidean/cli.py`: the `euclidean` command.
- `data/click/`: the Click benchmark manifest and review proposals. `scripts/`: dataset tools.
- `tests/`: unit and integration tests; Postgres tests use pgserver when installed.

## Engineering principles

- Labels come only from fix commits or a person's review. Never derive labels from search
  results or agent output, never set a case to `reviewed` in code, never move a case between
  dev and heldout, and never tune on heldout.
- Run records must stay byte-identical across reruns: no timestamps or latencies, sorted
  keys, rounded scores, ties broken by chunk id. Timing data goes in the timings file.
- Bump the version string (`symbol-v1`, `header-v1`, `ident-v1`) whenever chunking, document
  text or tokenization changes, so old and new ids never mix.
- Exact search must not use a vector index. Check pgvector exact search against the numpy
  reference.
- Never invent measurements or name a failure cause without per-case evidence. Every number
  states its conditions; reported pgvector numbers come only from a digest-pinned container.
- Keep retrieval, metrics and experiment logic separate from adapters (CLI, Postgres, future
  MCP or agent harnesses). Prefer small pure functions and explicit interfaces.
- Validate input at the boundaries (manifest YAML, CLI arguments, database rows, model
  output) and raise structured errors. Fix the producer of invalid state instead of hiding
  it with defaults or retries.
- Keep the design simple. Remove obsolete code before adding abstractions; avoid speculative
  refactors and unrelated formatting.
- No comments that explain code. Put explanations in docs, ADRs and commit messages. Allowed
  comments: linter or type-checker directives, formatter directives, shebangs, encoding lines.
- Commit messages name the functions, files and cases they change, with no AI attribution or
  Co-Authored-By lines.

## Verification

From the root:

```sh
uv sync --extra pg --group pgtest
uv run pytest
```

With a full Click clone at `.cache/repos/click`, also run:

```sh
uv run python scripts/rebase_labels.py --check
uv run euclidean build-corpus
uv run euclidean run --method random --method largest-file --method bm25 --out runs/a.json
uv run euclidean run --method random --method largest-file --method bm25 --out runs/b.json
```

The two run records must have the same SHA-256. `.github/workflows/tests.yml` runs the
test suite on every pull request and on pushes to `main`. Test observable behavior, including invalid
input, missing services and failure paths. Never claim a check passed unless it ran
successfully; state skipped checks and why. Do not run against a database you were not
given permission to use.

## Code review guidelines

Prioritize actionable regressions introduced by the diff. Trace callers and affected
invariants before reporting. Report the triggering condition, the impact and a minimal fix,
with file and line references.

- P0/P1: labels derived from search results or agent output, heldout leakage or tuning, code
  that sets `reviewed` or changes human-owned cases, wrong metric arithmetic, non-deterministic
  run records, exact search that is silently approximate, secret or connection-string
  leakage, SQL built from untrusted input.
- P2: reproducible incorrect behavior, a missing version bump for changed chunking or
  tokenization, untested failure paths, broken CLI flows, meaningful performance regressions.

Do not flag style preferences or hypothetical issues without evidence. Group duplicate
findings. Do not suppress a real defect because an existing test passes.

## Automated review

Codex reviews pull requests. `.github/workflows/claude-review.yml` lets Claude answer each
review: it fixes valid findings on the PR branch with a test, runs the checks, pushes, and
replies in the thread, or replies with the reason it made no change. It never merges,
approves, force-pushes or edits workflows or secrets, and it does not run on pull requests
from forks.

Keep changes scoped, inspect the final diff, and report verification results. Do not publish
secrets, change repository settings or merge a pull request without authorization.
