# 0004 Two exact-search engines: numpy reference and pgvector

Status: accepted, 2026-12-21

## Context
Exact search is the reference for approximate-search recall in Module 3 and must be
trustworthy. A stranger should get a first report without installing Postgres.

## Decision
- `numpy`: brute-force inner product over the case's corpus version, ties by chunk id.
- `pgvector`: the same query in Postgres, `ORDER BY embedding <=> q, chunk_id`, with a
  check that no vector index exists on the table, so the plan is a sequential scan.
- A run with both engines reports whether their top-k agree (equal sets, allowing order
  changes among scores within 1e-6).

## Consequences
- Two code paths. The numpy path doubles as the test oracle.
- Reported pgvector numbers still come only from a digest-pinned container (invariant 7).
