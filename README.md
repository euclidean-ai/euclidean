# Euclidean

**Find out why code search misses the code your coding agent needs.**

[Roadmap](docs/ROADMAP.md) · [Design decisions](docs/adr) · [Glossary](docs/GLOSSARY.md) · [Contributing](CONTRIBUTING.md) · [Issues](https://github.com/euclideanlabs/euclidean/issues)

![status](https://img.shields.io/badge/status-alpha-orange)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Euclidean is an open-source evaluation tool for code retrieval. It replays real bug reports
against a search setup (pgvector exact and approximate search, Postgres full-text search,
BM25) and scores the results against the code each real fix touched. When a search misses,
the report shows the evidence needed to say why.

> **Note:** Alpha. The Click benchmark has 7 reviewed dev cases. That is enough to test the
> tool, not enough to claim that one retriever beats another.

## Why Euclidean?

- **Ground truth from real fixes.** Labels come from fix commits, never from search results,
  so no retriever grades itself.
- **No answer in the corpus.** Each case is searched at the parent of its fix commit, so the
  code the fix wrote is never there to be found.
- **Leakage is flagged, not hidden.** Queries that name the answer are marked, and every
  report has a separate mean over clean cases.
- **Reproducible by default.** Two runs with the same inputs write byte-identical run
  records. Latencies go in a separate file with the conditions they were measured under.
- **Diagnoses, not just scores.** Methods come in pairs that point at a cause: BM25 next to
  `ts_rank` separates "the words were missing" from "the ranking buried them", and numpy
  exact search checks pgvector's exact search.
- **Runs on a laptop.** Local CPU embeddings with no API key, and a first report without any
  database.

## Features

**Retrieval methods**
- *Baselines:* random and largest-file-first, which set the floor.
- *Lexical:* Postgres `ts_rank` on raw text and on code-split identifiers (`KeyboardInterrupt`
  becomes `keyboard` and `interrupt`), plus BM25 as a reference.
- *Vector:* exact search in numpy and in pgvector, checked against each other. Approximate
  search (HNSW, IVFFlat) is next.

**Metrics:** recall@k, precision@k, MRR@k and nDCG@k at symbol level, per case and averaged,
with the conventions printed in every report.

**Evidence per case:** each method's top symbols and chunks, plus flags for label-incomplete
cases, queries that name a label, and labels with no chunk.

**Versioned components:** chunker `symbol-v1`, document template `header-v1`, tokenizer
`ident-v1`. A version change produces new chunk and document ids, so old and new results
never mix silently.

## Quickstart

```
git clone https://github.com/euclideanlabs/euclidean.git
cd euclidean
git clone https://github.com/pallets/click.git .cache/repos/click
uv sync
uv run euclidean build-corpus
```

The first report needs no model and no database, so it doubles as a smoke test:

```
uv run euclidean run --method random --method largest-file --method bm25
```

```
case            flags      M1 r@10 mrr     M2 r@10 mrr     M3 r@10 mrr
click-0551bf5   -O-         0.00  0.00      0.00  0.00      1.00  0.50
click-32ae2ac   ---         0.00  0.00      0.00  0.00      0.00  0.00
click-3495fba   I--         0.00  0.00      0.00  0.00      0.00  0.00
click-7d05a59   ---         0.00  0.00      0.00  0.00      1.00  0.11
click-bec5928   -O-         0.00  0.00      0.00  0.00      1.00  1.00
click-c6bf75f   ---         0.00  0.00      0.00  0.00      1.00  0.12
click-fc518e4   IO-         0.00  0.00      0.00  0.00      1.00  0.50
mean                        0.00  0.00      0.00  0.00      0.71  0.32
mean clean                  0.00  0.00      0.00  0.00      0.50  0.06
M1 = random (baseline)
M2 = largest-file (baseline)
M3 = bm25 (reference)
flags: I label-incomplete, O query names a label, C a label has no chunk
```

Add vector search. The first `embed` downloads BAAI/bge-small-en-v1.5 from Hugging Face:

```
uv run euclidean embed --model bge-small
uv run euclidean run --method bm25 --method exact --out runs/dev.json --timings runs/timings.json
```

Run the same search in Postgres, using any database with the pgvector extension:

```
uv sync --extra pg
uv run euclidean run --method exact --method ts_rank:raw --method ts_rank:split \
    --engine numpy --engine pgvector --dsn postgresql://user:pass@host:5432/db
```

With both engines, the last line of the report checks that pgvector's exact search agrees
with numpy's.

### Approximate search (Module 3a)

The approximate-search experiment adds about 98k chunks of never-relevant Python code from 13
pinned repositories (`experiments/m3a/corpus.yaml`) and runs a registered grid of HNSW and
IVFFlat settings (`experiments/m3a/grid.yaml`) on pinned pgvector images:

```
docker compose up -d pgvector-1.0.0
uv run euclidean build-distractors
uv run euclidean embed --model bge-small --distractors experiments/m3a/corpus.yaml
uv run euclidean ann-grid --image pgvector-1.0.0 \
    --dsn postgresql://postgres:euclidean@127.0.0.1:54310/euclidean --out runs/m3a.json
```

Index builds are not deterministic, so each setting is rebuilt several times and reported
as mean and min–max. The same grid runs in GitHub Actions through the manual
`M3a approximate search grid` workflow. Embedding runs once in its own job and is cached
even when it fails or times out, so a rerun resumes where it stopped.

`ann-grid` and `filtered-grid` drop and recreate a table named `ann_corpus`, and build and
drop indexes on it, in the database the DSN points at. Point them at a throwaway database,
such as the pinned containers in `docker-compose.yml`, never at one that holds your data.

### Filtered search and the upgrade diff (Module 3b)

`euclidean filtered-grid` runs the same corpus with filters (only Click's files, or random
buckets keeping 50%, 10% or 1% of rows) and each iterative-scan mode, recording effective
settings, underfill and query plans. `euclidean ann-diff` compares two run records from the
same grid on different pgvector versions:

```
uv run euclidean filtered-grid --image pgvector-0.8.7 --dsn ... --out runs/m3b-0.8.7.json
uv run euclidean filtered-grid --image pgvector-1.0.0 --dsn ... --out runs/m3b-1.0.0.json
uv run euclidean ann-diff runs/m3b-0.8.7.json runs/m3b-1.0.0.json --out runs/m3b-diff.md
```

The grid also registers one hypothesis (ADR 0013): on pgvector 1.0.0 defaults, a random filter
keeping 10% or 1% of rows costs less than 0.05 recall@10. 200 code chunks used as queries decide
it, and `filtered-grid` prints the verdict: supported, rejected, inconclusive, invalid or not
measured.

### Miss attribution (Module 3c)

`euclidean attribute` gives each miss a cause from fixed rules, with the evidence behind it
and a suggested remedy. Relevance misses (labels exact search ranks below k) and approximate
misses (cases where an index lost part of the exact top k) are reported separately:

```
uv run euclidean attribute --model bge-small --grid-record runs/m3a-pgvector-0.8.7.json \
  --out runs/attribution.json --markdown runs/attribution.md
```

Misses no rule explains are marked `unexplained` for a person to review; the tool never
changes a label.

### Your own repository (Module 5)

Mine candidate cases from fix commits, review them yourself, then run the same methods:

```
uv run euclidean mine --repo ../yourproject --name yourproject --glob 'src/yourpkg/**/*.py'
uv run euclidean review --manifest data/yourproject/manifest.yaml --reviewer "Your Name"
uv run euclidean lint --manifest data/yourproject/manifest.yaml
uv run euclidean build-corpus --repo ../yourproject --manifest data/yourproject/manifest.yaml
uv run euclidean run --manifest data/yourproject/manifest.yaml --method bm25 --method random
```

Without `--github owner/name`, queries come from commit messages. They describe the fix and
risk leaking the answer. Both commit-message and PR-text queries must be rewritten as
symptom-only queries before acceptance. Only cases a person accepts are scored. Mining starts at `--pin` (default HEAD), skips lint, typo and
non-fix Conventional Commits, and keeps changes of 1–3 matching files.

The read-only `lint` command validates the schema and warns about fix-derived candidate
queries, exact label-name mentions (file paths, file names, and symbols), and duplicate
query text after case and whitespace normalization. These warnings are evidence for human
review, not proof of leakage. Rejected cases are excluded. Use lint during dataset
preparation, not to tune retrieval against heldout cases. Exit codes: 0 for a valid
manifest, 1 for warnings with `--strict`, 2 for an invalid manifest or input error.
Lint never changes a label, query, status, or split.

## Principles

1. **Labels are independent of every retriever.** They come from fix commits or a person's
   review. A script may propose a review; only a named person sets `reviewed`.
2. **Dev and heldout are split by a hash of the case id.** Nobody moves a case by hand, and
   heldout runs need `--allow-heldout`.
3. **Exact search is the reference for approximate-search recall, not for relevance.**
   Relevance comes only from labels.
4. **Every number states its conditions.** Reports print metric conventions; timings record
   platform, engine versions, k and case count.
5. **Reported pgvector numbers come from a digest-pinned Postgres container.** Hosted
   databases are fine for development, but they can upgrade extensions underneath you.
6. **No claim without evidence.** A cause is named only when the per-case records show it.

## The Click benchmark

| | |
|---|---|
| Corpus | [pallets/click](https://github.com/pallets/click), `src/click/**/*.py` |
| Cases | 42 mined from fix commits: 10 reviewed, 27 candidate, 5 rejected |
| Scored | reviewed only: 7 dev, 3 heldout |
| Corpus versions | 36 parent commits plus the pin: 24,884 chunk entries, 1,716 unique chunks |
| Pinned commit | `2247b35` (767 chunks) |

Dataset tools:

```
uv run python scripts/rebase_labels.py --check
uv run python scripts/apply_review.py --reviewer NAME --accept click-a09c1c6
uv run python scripts/mine_click_cases.py --max-cases 50
```

`rebase_labels.py --check` verifies that every label exists at its case's parent commit.
`apply_review.py` applies review proposals from `data/click/review_proposals.yaml` that a
named person accepts. The Click script uses the shared mining code behind `euclidean mine`.

## Configuration

| Setting | Default | Purpose |
|---|---|---|
| `--store` | `.cache/store` | Chunk store, corpus versions and embedding cache |
| `--manifest` | `data/click/manifest.yaml` | Benchmark cases |
| `--k` | `10` | Cutoff for every metric |
| `--dsn` or `EUCLIDEAN_DSN` | none | Postgres connection for `--engine pgvector` and `ts_rank` |
| `EUCLIDEAN_MODEL_CACHE` | fastembed default | Where downloaded models are kept |

> **Note:** with Supabase, use the direct connection or the session-mode pooler. The
> transaction-mode pooler can drop session settings between statements.

## Troubleshooting

**`error: corpus version ... is not built; run euclidean build-corpus`**
Run `uv run euclidean build-corpus`. It needs the Click clone at `.cache/repos/click`, or
pass `--repo PATH`.

**`error: no embedding for ...; run euclidean embed`**
The run asked for `exact` with a model whose embeddings are not cached. Run
`uv run euclidean embed --model bge-small`.

**`error: could not load BAAI/bge-small-en-v1.5`**
The model download failed. Check access to `huggingface.co`, or set
`EUCLIDEAN_MODEL_CACHE` to a folder that already holds the model.

**`error: exact search needs a sequential scan, but ... has vector indexes`**
An HNSW or IVFFlat index on the embedding table would make "exact" search approximate.
Drop the index or use a separate database for exact runs.

**`pgvector engine needs --dsn or EUCLIDEAN_DSN`**
Pass a connection string, or run with `--engine numpy` only.

**Label tools are slow**
A blobless clone fetches file contents from GitHub on demand. Use a full clone of Click.

## Roadmap

- [x] Benchmark labels and metrics, scored at each fix's parent commit
- [x] Chunk store, baselines, BM25, `ts_rank`, exact search in numpy and pgvector
- [ ] bge-small baseline verified byte-identical; pgvector agreement on a real database
- [ ] pgvector 1.0 filtered search, 0.8.7 → 1.0 upgrade diff, miss attribution (v0.1)
- [ ] Code-trained embedding model comparison (Jina code) against the bge-small baseline
- [ ] Claude Code diagnostics: how the agent's own search reaches the fix (v0.2)
- [ ] Run Euclidean on your own repository (mining and review built; tree-sitter and an external
  dataset pending)
- [ ] Public comparison: agent search alone vs agent plus retrieval

Details, invariants and decision gates are in [docs/ROADMAP.md](docs/ROADMAP.md).

## Contributing

Issues and pull requests are welcome, especially new benchmark cases and new retrieval
methods. [CONTRIBUTING.md](CONTRIBUTING.md) covers setup, ground rules and checklists for
adding a method or a dataset.

## Contact

- **Bugs and feature requests:** [GitHub Issues](https://github.com/euclideanlabs/euclidean/issues)
- **Security problems:** a private report through GitHub's security advisories for this
  repository, not a public issue

## License

MIT.
