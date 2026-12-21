# 0005 Lexical search: ts_rank of record, two tokenizations, BM25 reference

Status: accepted, 2026-12-21

## Context
Lexical search is the retrieval stand-in for an agent's grep and the comparison that
separates a vocabulary gap from an embedding miss. Postgres's `simple` parser splits
`get_help_option` on underscores but keeps `KeyboardInterrupt`, `helpOption`,
`Command.main` and `click/core.py` as single tokens (checked on Postgres with pgvector,
2026-12-21). `ts_rank` uses no corpus-wide statistics, and `plainto_tsquery` joins words
with AND, which matches almost nothing for a long issue.

## Decision
- Method of record: Postgres full-text search with `ts_rank`, `simple` configuration,
  query terms joined with OR, ties by chunk id. Two variants:
  - `ts_rank:raw`: Postgres's own parser on chunk and query (zero-setup behavior).
  - `ts_rank:split`: our identifier tokenizer on both sides (camelCase, snake_case,
    dotted and path names split, original token kept).
- Reference: BM25 in Python (k1 = 1.2, b = 0.75) over the split tokens, labeled as a
  reference, not as a pgvector result.

## Consequences
- raw vs split shows whether identifier splitting would help a user's full-text search.
- BM25 hit with a ts_rank miss points at the ranking function (a BM25 extension such as
  pg_textsearch, pg_search or pgx-bm25), not at the words.
