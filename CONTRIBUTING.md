# Contributing to Euclidean

Thanks for helping. Euclidean is a measurement tool, so the bar is honest numbers first.

## Set up

```
uv sync --extra pg --group pgtest
uv run pytest
```

The `pgtest` group installs pgserver, which runs a throwaway Postgres with pgvector for the
database tests. Without it those tests are skipped.

## Ground rules

- **Labels never come from search results.** They come from fix commits or a person's
  review. An agent or a script may propose a review status; only a named person sets
  `reviewed`.
- **Never tune on heldout.** Develop on dev cases. Heldout runs need `--allow-heldout`.
- **Keep run records deterministic.** No timestamps or latencies in them; break ties by
  chunk id. Timing data goes in the timings file.
- **Do not invent measurements or claim a cause without evidence.** If a change affects
  scores, include the before and after run records.
- **Record decisions.** A change to a method, metric or dataset rule gets a short ADR in
  `docs/adr/`.

## Adding a retrieval method

1. Implement `name`, `settings` and `rank(case, entries)` in `src/euclidean/search/`.
   `settings` must hold every parameter that changes the ranking, and a `role`
   (`record`, `reference` or `baseline`).
2. Break score ties by chunk id so the run record stays byte-identical.
3. Add it to the `run` command and add tests, including a failure path.
4. Run it twice on the dev split and include both SHA-256 values in the pull request.
5. Write an ADR if it changes what counts as the method of record.

## Adding benchmark cases or a dataset

1. Mine cases as `candidate`. Every case needs `fix_commit` and `base_commit`, and its labels
   must pass `scripts/rebase_labels.py --check`.
2. Prefer issue text or a symptom rewritten by a person. PR text usually names the fix and
   cannot be reviewed.
3. A person reviews each case and applies the decision with `scripts/apply_review.py`.
4. Never move a case between dev and heldout; the split is a hash of the case id.

## Style

- Keep explanations in docs, ADRs and commit messages, not in code comments.
- Write commit messages that name the functions, files and cases they change, so
  `git log --grep` finds them later.
- Add tests for failure paths as well as the happy path.
