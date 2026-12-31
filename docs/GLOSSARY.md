# Glossary

## Document passages

- **Passage:** the exact text in a document that a person marked as needed to answer a question.
- **Chunk:** a piece the user's system cut from a document. Chunks may overlap.
- **Complete, partial, absent:** all, some or none of a passage's characters are in the first k chunks,
  not counting spaces (ADR 0015).
- **Edition:** one version of a document. It is part of the document id, so text from another edition
  does not count.

## Click benchmark

- **Case:** one query with its labels, fix commit and base commit.
- **Label:** a symbol (`path::Qualified.name`) the fix changed, mapped to the base commit.
  Labels come from fix commits, never from search results.
- **Base commit:** the parent of the fix commit. The case is searched there.
- **Dropped symbol:** a label the fix created at module level. It has no pre-fix chunk, so
  it is not scored; the case is label-incomplete.
- **Chunk:** a non-overlapping piece of one symbol's code. Stored once by content hash.
- **Corpus version:** the list of chunks (with path, symbol, lines) for one commit.
- **Hit:** a label among the top k results. **Miss:** a label not in the top k.
- **Clean case:** a case whose query names no label symbol or label file.
- **Method:** one way of ranking chunks (random, largest-file, BM25, exact vector, ts_rank).
- **Engine:** where a method runs (python, numpy, pgvector).
- **Method of record:** the method whose numbers describe what a pgvector setup does.
  A **reference** method shows what a better tool would do.
- **Run record:** the JSON output of a run, byte-identical when rerun with the same inputs.
- **Relevance miss:** a label that exact vector search does not put in the top k.
- **Approximate miss:** a case whose approximate results missed part of the exact top k in
  most builds of one setting that used the index. Missing in only a minority of those builds
  is **build variance**.
- **Plan miss:** a query whose plan skipped the vector index. It reads every row, so it is
  slow but exact. It is reported separately and is not a cause of lost recall.
- **Cause:** the first rule (ADR 0010) that matches a miss; later matches are listed too.
