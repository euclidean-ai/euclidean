# 0006 Pinned Postgres images, run in GitHub Actions

Status: accepted, 2026-12-22

## Context
Reported pgvector numbers must come from known, unchanging software. pgvector 1.0.0
(2026-12-08) changed defaults, so an unnoticed upgrade between two runs would look like a
regression. Docker tags can be moved to new builds; hosted databases install current
extension versions. The maintainer's Windows machine has no Docker.

## Decision
- Experiments use `pgvector/pgvector` images referenced by digest, never by tag:
  - `0.8.7-pg17` at `sha256:b513c48566e4777cd3370451400000c78eda6a08131d68f4c31d4a76f27bd8fd`
  - `1.0.0-pg17` at `sha256:5b07d56d9dff59b4dcfa6bb385f1870c9c4a2f30389bab4444e8d361e0739061`
  Both are multi-architecture index digests. Postgres 17 is the same in both, so a
  difference between them comes from pgvector.
- Experiments run in GitHub Actions with the image as a service container, started by hand
  (`workflow_dispatch`), with run records and timings uploaded as artifacts.
- `docker-compose.yml` holds the same digests, so anyone can rerun locally or in another
  CI system. The experiment itself is a plain `euclidean` command; no CI-specific logic.
- Every run records the server version and the pgvector version reported by the database,
  and fails if the pgvector version differs from the pinned one.

## Consequences
- A wrong or garbled digest fails the image pull loudly instead of running other software.
- Latency on shared GitHub runners is noisy: timings are labeled "shared runner" and are
  not compared across runs. Recall does not depend on hardware.
- Supabase stays a development sandbox (invariant 7).
