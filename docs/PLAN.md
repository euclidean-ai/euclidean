# Plan

Active since 2026-12-27. This replaces [ROADMAP.md](ROADMAP.md), except for its sections 3
(invariants), 10 (non-goals) and 11 (known traps), which still apply.

## What we are building

Euclidean answers one question for developers who run document search on Postgres with pgvector:
**search should have returned this passage, so why didn't it?** The same inputs always give the same
result, and no AI model acts as a judge.

This continues the earlier work: known answers, several search methods, and finding where a result
was lost. The Click benchmark and the index experiments are finished and stay as they are.

## Milestones

Each one is small enough to build, run and discuss before the next one starts.

| Step | What a developer can do afterwards | Done when | State |
|---|---|---|---|
| **D1.1 First call** | See whether a passage came back complete, partial or absent, and read what is missing | Tests pass, Click results are unchanged, and the example prints the missing sentence | Built |
| **D1.2 Refuse one question, not the run** | Check a whole file even when some chunks cannot be placed. Those questions say "cannot score" and why. Positions are used when the files have them. | A full run over 510 public contracts (the CUAD dataset) finishes with no wrong answer | Next |
| **D2.1 Row and filter** | Ask whether one missing passage is in the table, and whether their own filter lets it through | Planted deleted rows and wrong filter values are named correctly on the pinned containers | |
| **D2.2 Vector, rank and index** | Also learn whether the stored vector is outdated, where the passage ranks in an exact search, and whether the index skipped it | Planted wrong vectors and index misses are named correctly on the pinned containers | |
| **D2.3 First outside run** | Save a lookup as a test case | One outside developer has run it on their own table. Target: 31 January 2027 | |
| **D3.1 Several passages** | Say whether a question needs all of its passages or any one of them | Both rules are tested, including overlapping passages | |
| **D3.2 Compare two runs** | List the passages lost and regained between two runs, including runs saved by rag-ci | Repeat runs give identical files, and a loss is listed even when the average does not move | |
| **D3.3 Contract results** | Read a recorded result on the same contracts, with its conditions | The run is repeatable from the repository and stored under `docs/results/` | |
| **D4 Does it matter?** | Know whether incomplete passages lead to wrong answers | A pass mark set before the run is met or missed | |

**Why this order.** Scoring passages is close to what rag-ci already does. The lookup (D2) is the part
we did not find elsewhere for pgvector, so only one small step comes before it. Comparing runs waits,
because saved lookups become the questions it needs.

**The lookup is read-only.** It must not reuse `PgEngine`, which creates an extension, a schema and
tables as soon as it connects.

## Stop rule

By 28 February 2027, three outside developers have run the lookup on their own tables, two have fixed
something because of it, and one has used it again. If not, publish what we learned and stop treating
this as a product. Until then the direction does not change.

## Rules for document cases

- A document case names its source by id, including the edition. Saved results also record a hash of
  the exact text (from D3.2). Code cases still pin commits.
- Say "incomplete", never "failed" or "regression", until D4 shows that it matters.
