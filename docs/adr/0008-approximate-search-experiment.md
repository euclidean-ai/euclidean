# 0008 Approximate-search experiment design

Status: accepted, 2026-12-22

## Context
M3a measures how much HNSW and IVFFlat lose compared with exact search on the ~99k-chunk
corpus (ADR 0007). Each case must still be searched at its fix's parent commit (ADR 0001).
On pgvector 0.6.2, two builds of the same index on the same rows returned different top-10
lists for all 50 test queries (overlap 0.10 to 0.12 between builds, recall similar per
build), even with parallel builds off and `setseed` fixed.

## Decision
- **One index per parent commit.** For each commit used by a scored case, load Click at that
  commit plus the distractors into `euclidean.ann_corpus`, build the index, run that commit's
  cases, then drop it. No filters, so M3a does not mix in filtered-search effects (M3b).
- **Exact reference on the same rows.** numpy inner product over exactly the rows in the
  table. Approximate recall = the share of the exact top-k (symbols, and separately chunks)
  that approximate search returned. Exact search is never treated as relevance.
- **Index-friendly query.** `ORDER BY embedding <=> q LIMIT n`, with no extra sort key,
  because pgvector uses the index only for that shape. Ties are broken after the fetch.
  `enable_seqscan` is off inside the query's transaction, and a plan check records any case
  where the index was not used. M3a measures the index, not the planner's choice, so those
  results stay in the record but are left out of the summaries (ADR 0010).
- **Over-fetch to k distinct symbols.** Fetch `k × fetch_multiplier` rows, doubling up to
  `k × max_fetch_multiplier` until k distinct symbols appear. Without iterative scans, HNSW
  returns at most `ef_search` rows, so a short result is recorded as underfill.
- **Iterative scans off** in M3a, set explicitly where the pgvector version supports them.
- **Repeated builds.** Builds are not deterministic, so each build setting is rebuilt
  `repeats` times; every metric is reported as mean, min and max across builds.
- **Determinism contract.** Inputs, corpus versions and the exact reference are
  byte-identical across runs. Approximate results are reported with their spread, never
  compared byte for byte.
- **Grid registered in advance.** `experiments/m3a/grid.yaml` (build settings small, query
  settings wide) is committed before any run, and its SHA-256 is in every run record.

## Consequences
- Run time is dominated by index builds: commits × images × builds × repeats. A smoke run on
  the real corpus with 32-dimensional test vectors took ~16 s per HNSW build and ~0.4 s per
  IVFFlat build on the development machine; 384-dimensional builds will be slower.
- Latency comes from shared GitHub runners and is labeled as such (ADR 0006).
