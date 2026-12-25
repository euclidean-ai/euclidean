# 0013 The M3b hypothesis: does a filter cost recall on pgvector 1.0.0 defaults?

Status: proposed, 2026-12-25. Registered before any M3b run.

## Context
ADR 0009's grid measures filtered search but states no prediction. The earlier draft hypothesis
said filtered recall stays at or above 0.95 with `relaxed_order`. That was the wrong test:
- `hnsw.iterative_scan` defaults to `off` in 0.8.7 and `strict_order` in 1.0.0 (pgvector
  `src/hnsw.c` at both tags). `relaxed_order` is the default in neither.
- Unfiltered HNSW recall at `ef_search=40` was already 0.957 on 1.0.0 in M3a, so an absolute bar
  of 0.95 can fail without the filter doing any harm.
- The 7 dev queries are too few to decide anything about an average.

## Decision
**H1:** on pgvector 1.0.0 with no iterative-scan setting (HNSW `m=16, ef_construction=64`,
`ef_search=40`, first `LIMIT` 40), a random filter that keeps 10% or 1% of rows lowers mean
recall@10 against exact search by less than 0.05, compared with unfiltered search on the same
index builds.

- **Queries:** 200 chunk vectors from the whole corpus at `08a7bc6d`, at most one per file, chosen
  by hashing a fixed seed. That commit is the newest parent of a reviewed dev case. The corpus has
  3,308 files there, and the 1% filter keeps 1,059 rows.
- **Self-matches:** a query's own symbol is removed from both the exact and approximate lists. The
  search needs 11 distinct symbols for this, but still starts at `LIMIT 40`.
- **Unit:** the query. Its recall is averaged over 3 builds, then filtered minus unfiltered.
- **Bounds:** Student's t on those differences: a one-sided 95% lower bound, and an upper bound at
  97.5% because either of two cells can reject.

The verdict is the first of these that applies:

| Verdict | Condition |
|---|---|
| `not_measured` | a build skipped the index, fewer than 30 queries, or exact search has fewer than 10 results |
| `invalid` | in some build, `off` gave a full 10 results for half or more of the queries in a cell |
| `rejected` | the upper bound is below -0.05 in either cell |
| `supported` | the lower bound is above -0.05 in both cells |
| `inconclusive` | anything else; no queries are added afterwards |

`off` is the positive control: it filters one batch of candidates and stops, so it must run short.
If it does not, the experiment is not exercising the problem it claims to test.

**Reported beside the verdict, deciding nothing:** absolute recall, queries returning fewer than 10
and zero results, `relaxed_order`, `work_mem`, and the 7 dev queries. If H1 is
supported but the dev queries lose more than 0.05 in one of its cells, the CLI warns that the result
did not carry over to them.

**Exploratory:** the `target` filter, split by queries from outside Click (the main sample) and
inside it (100 Click chunks). A large loss there becomes a new hypothesis, tested on new queries.
IVFFlat's upgrade question is different, because 1.0.0 changed its default probes from 1 to
`sqrt(lists)`. Compare `probes=1` on 0.8.7 with `probes=10` on 1.0.0 by hand; `ann-diff` only pairs
identical settings.

## Consequences
- No new index builds or embeddings: the queries reuse the grid's builds at one commit. They add
  9,000 searches on each image, plus 1,000 exact rankings.
- Both images run the chunk queries. Only 1.0.0 gets a verdict.
- Results sit in a separate `hypothesis` section, so `ann-diff` and `attribute` read the same cells
  as before.
- **Limits.** Chunk vectors are not user questions, so H1 is about index behavior, not search
  quality. The bounds cover variation between queries, given these 3 builds. Random filters are the
  easy case, so support does not extend to searching one repository or tenant.
