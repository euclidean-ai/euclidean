# 0002 Content-addressed chunk store and byte-identical run records

Status: accepted, 2026-12-20

## Context
Per-case parent commits mean dozens of corpus versions that are mostly identical.
A result can only be compared with a baseline if a rerun gives the same output.

## Decision
- Chunks are non-overlapping symbol chunks (`symbol-v1`): a class chunk holds its header
  and attributes, methods are their own chunks.
- A chunk is stored once under `sha256(chunker version, text)`. A corpus version is a
  list of entries (chunk id, path, symbol, lines) for one commit.
- The run record holds no timestamps or latencies, sorts keys, rounds metrics to 6
  decimals, and breaks score ties by chunk id. Latencies go to a separate timings file.

## Consequences
- Click: 36 versions, 24,884 entries, 1,716 unique chunks; the pin has 767 chunks.
- Determinism is checked by comparing the SHA-256 of two run records.
