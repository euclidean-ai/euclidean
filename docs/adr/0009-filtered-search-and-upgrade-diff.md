# 0009 Filtered approximate search and the 0.8.7 → 1.0.0 upgrade diff

Status: proposed, 2026-12-23

## Context
Without iterative scans, an approximate index finds its candidates first and applies the
WHERE clause afterwards, so a selective filter can leave fewer than k rows. pgvector 0.8.0
added iterative scans, and 1.0.0 changed their defaults. Users upgrading need to know
whether their filtered searches changed, and why.

## Decision
- **Filters**, each a fixed SQL shape built only from validated integers:
  - `none`;
  - `target`: `source = 'target'`, only Click's chunks (under 1% of rows), like a real
    "search only this repository" query;
  - `bucket < p` for p = 50, 10, 1, where `bucket` is a hash of the document id modulo 100,
    so the same rows pass on every run and every image.
- **Iterative-scan modes, set explicitly per cell:** `off`, `strict_order`,
  `relaxed_order` (HNSW) and `off`, `relaxed_order` (IVFFlat), plus `default`, which sets
  nothing. Every cell records the server's effective settings (`iterative_scan`,
  `max_scan_tuples`, `scan_mem_multiplier`, `max_probes`), so the diff shows what each
  version uses by default instead of assuming it.
- **Reference:** exact numpy search over the rows that pass the same filter. Filtered
  approximate recall is measured against that, so it isolates index loss under filtering.
- **Label metrics** only for filters that keep every Click chunk (`none`, `target`); random
  buckets can drop the label itself.
- **Underfill:** fewer distinct symbols than k (or than the filtered exact result, when that
  is smaller).
- **Plans:** each cell records the shape of `EXPLAIN (COSTS OFF)` for its query. Builds that
  skipped the vector index are left out of the summaries (ADR 0010), and the diff lists the
  cells where that happened on either image.
- **Modes the server lacks** (iterative modes before pgvector 0.8.0) are refused by the
  engine and listed as unsupported in the record, never silently run as something else.
- **Upgrade diff** (`euclidean ann-diff`): only records from the same grid, manifest and
  corpus can be compared. A cell is "changed" only when the two images' min–max ranges
  across builds do not overlap. The diff also checks that the exact reference is identical,
  lists changed cases, plans and effective settings.
- Changed cases are listed only inside cells that changed. Two runs on the same image (test
  fixture, 2 builds each) flagged no cells but 2 cases whose per-build ranges did not overlap:
  with few builds, case-level ranges are narrow enough for rebuild noise alone to separate
  them. Judging case-level changes needs a same-image run as a noise baseline.
- Same corpus, per-commit indexes, repeated builds and query shape as ADR 0008. Build
  settings are pgvector's defaults only (HNSW `m=16, ef_construction=64`; IVFFlat
  `lists=100`); the grid is `experiments/m3b/grid.yaml`.

## Consequences
- 70 cells per index build on each image; queries are cheap, builds dominate run time.
- No B-tree index on `source` or `bucket`: M3b measures the vector index under filtering.
  A planner choosing a B-tree plan instead is a separate question (plan misses, M3c).
