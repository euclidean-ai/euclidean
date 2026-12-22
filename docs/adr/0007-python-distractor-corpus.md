# 0007 Python distractor corpus for approximate-search experiments

Status: accepted, 2026-12-22

## Context
Click has 767 chunks at the pin. At that size an IVFFlat index has about one list and HNSW
loses nothing, so approximate-search loss cannot show. The corpus needs about 100k chunks
of code that is never relevant, without changing the labels.

## Decision
- Add 13 Python repositories, each pinned by full commit SHA, as distractors. Only Click
  cases are labeled; a distractor chunk is never relevant.
- Python only. The chunker parses with Python's `ast` (`symbol-v1`), and Python code with
  similar vocabulary (options, commands, requests, prompts) is the harder test for an
  approximate index. Other languages wait for a language-agnostic chunker (Module 5).
- Package source only: test directories and vendored code (`_vendor`) are excluded, so
  pip's copies of rich and requests do not duplicate those distractors.
- CPython is pinned to the `v3.10.22` tag, whose standard library parses under the pinned
  interpreter (Python 3.10). Files that still fail to parse are skipped and listed in the
  corpus record; the pinned interpreter keeps that list stable.

Measured with `symbol-v1` on 2026-12-22 (chunks):

| Repository | Path | Commit | Chunks |
|---|---|---|---|
| pallets/flask | src/flask | 49943b5a | 528 |
| pallets/werkzeug | src/werkzeug | 44be63c2 | 1,489 |
| pallets/jinja | src/jinja2 | b09c8735 | 1,066 |
| psf/requests | src/requests | 76dfda3d | 420 |
| encode/httpx | httpx | e347fb5e | 620 |
| Textualize/rich | rich | 7d148339 | 1,401 |
| fastapi/typer | typer | 22c3b597 | 783 (2 files skipped) |
| pypa/pip | src/pip, without _vendor | 4a585675 | 2,231 |
| django/django | django | bb4be85f | 13,359 (1 file skipped) |
| sqlalchemy/sqlalchemy | lib/sqlalchemy | ee6b3f96 | 14,953 |
| sympy/sympy | sympy | 09cb5a9c | 28,412 |
| python/cpython | Lib at v3.10.22 | acb4dc12 | 24,378 |
| pandas-dev/pandas | pandas | 618119b7 | 8,758 (10 files skipped) |

Distractors total 98,398 chunks; with Click's 767, about 99k.

## Consequences
- Distractors change the index, not the labels, so label recall stays comparable with
  Module 2 runs on Click alone.
- Click's dependants (typer) and siblings (flask, werkzeug) add realistic near-misses.
- The full commit SHAs live in `experiments/m3a/corpus.yaml`.
