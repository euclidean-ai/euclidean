# 0003 Embedding models and what gets embedded

Status: accepted, 2026-12-21; amended 2026-12-21 (one model in M2)

## Context
Queries are English bug reports; documents are Python code. Retrieval quality depends
mostly on training data and sequence length, not on vector dimension. Strangers must be
able to embed without an API key or a GPU.

## Decision
- Embed with fastembed (ONNX, no PyTorch).
- M2 uses one model, `bge-small` (BAAI/bge-small-en-v1.5, 384 dimensions): low CPU and
  memory cost, simple for local development and CI, and a general-purpose retrieval
  baseline. The goal of M2 is diagnostic correctness, not maximum retrieval quality.
- `jina-code` (jinaai/jina-embeddings-v2-base-code, 768 dimensions, trained on code) is
  added later as a comparison model, after the baseline is reproducible. See the
  roadmap's "Model comparison: Jina code" item.
- Documents use the model's passage mode, queries its query mode.
- Input template `header-v1`: a first line `# <path>::<symbol>`, then the chunk text.
  An agent always sees paths, and issue text often names modules.
- Vectors are normalized to unit length, so cosine, inner product and L2 rank the same.
  pgvector uses the cosine operator `<=>`.
- Embeddings are cached by (model, template, chunk id). The run record states model id,
  dimension, template, normalization, and how many inputs hit the token limit.

## Consequences
- The Jina comparison keeps the chunker version fixed, so a difference in scores is a
  difference between models, not between chunk boundaries.
- The header makes leaky queries slightly easier; the report keeps a separate mean over
  clean cases.
- The models download from Hugging Face on first use.
