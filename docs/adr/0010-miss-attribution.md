# 0010 Deterministic miss attribution

Status: proposed, 2026-12-23

## Context
Aggregate recall says how often search fails, not why. The roadmap's miss taxonomy
(ROADMAP section 6) lists causes in rule order. Each cause must rest on evidence recorded
for that case, never on a guess, and the tool must not decide that a label is wrong.

## Decision
Attribution has two separate reports, because they compare against different references:

- **Relevance misses:** labels that exact vector search does not put in the top k. Rankings
  are recomputed from the pinned inputs (manifest, chunk store, embedding cache), because run
  records keep only the top k and the rules need ranks below k. Rules, first match is the
  cause, later matches are kept as `also_matched`:
  1. `data_integrity`: the label has no chunk at the case's parent commit;
  2. `chunking`: every chunk of the label was cut by the model's token limit (unknown
     truncation never matches);
  3. `embedding`: the BM25 reference ranks the label in the top k (a lexical win);
  4. `near_miss`: exact rank between k+1 and 2k;
  5. `unexplained`: nothing above matched.
- **Approximate misses:** for each setting in an `ann-grid` or `filtered-grid` record, cases
  whose approximate results missed part of the exact top k in a majority of the builds that
  used the index. Rules:
  1. `filter`: the setting has a filter and the result was underfilled in a majority of those
     builds;
  2. `index`: otherwise. This includes underfill without a filter, which comes from a small
     `ef_search` or `probes` (issue #13).
  Cases that missed in a minority of builds are listed as build variance, not as misses,
  because index builds are not deterministic (ADR 0008).
- **Plan misses are not a cause** (issue #13). A query whose plan skips the vector index reads
  and sorts every row, so it is slow but exact and has no recall loss to explain. Builds that
  skipped the index are left out of the miss rules and of the grid summaries, and are listed
  in their own section by setting and commit. When every build skipped it, the section says
  that index recall was not measured. The plan is checked once per setting, commit and build,
  with the commit's first query, not for every query.
- Every miss carries its evidence (ranks, builds missing, underfill, rows fetched, label
  recall exact vs approximate) and the remedy for its cause.
- The attribution record is byte-identical on rerun, like run records.

## Not covered yet (named so nobody reads them as checked)
- Data integrity: zero or malformed vectors and model or dimension mismatch are not checked
  here.
- Filter: an exhausted iterative-scan budget (`max_scan_tuples`) is not recorded, so it cannot
  be told apart from other underfill.
- Chunking: badly split or merged chunks are not detected; only truncation is.
- Embedding: the taxonomy's *vocabulary gap* (nothing finds the label) and *label suspect*
  (results look relevant but are unlabeled) cannot be told apart mechanically. Both land
  in `unexplained`; a person decides, and the tool never changes a label.
- Lexical-method misses (ts_rank) have no rules yet.
- Graded labels (roadmap M3c option) are not part of this change.

## Consequences
- When a setting has a filter and its `ef_search` is also too small to return k rows without
  one, the cause is still `filter`. Both explain the short result and the rule does not
  separate them.
- Settings with skipped builds are judged on fewer builds. The evidence shows how many
  (`builds`, `skipped_builds`), and each summary shows `index_used_cases` per build. When a
  build skipped the index for some commits only, its mean covers fewer cases than the others.
- `euclidean attribute --model bge-small [--grid-record RECORD ...]` writes JSON and Markdown.
- The M3c exit check (a person agrees with the cause for a majority of 10 sampled misses)
  needs a real bge-small run, which happens on the owner's machine or in CI.
