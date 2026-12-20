# Learning log

## Module 1 — Benchmark labels and metrics (2026-11-04 to 2026-12-20)

**Built and verified**
- Manifest schema with strict validation (`src/euclidean/dataset/manifest.py`): hash
  split, no pr_text query in a reviewed case, no two reviewed cases with one query source,
  full SHAs for the fix commit and its parent.
- Symbol-level labels from fix commits; Python symbol extraction with `ast`
  (defs and classes inside if/try/with, module-level assignments).
- recall@k, precision@k, MRR@k, nDCG@k with hand-computed unit tests.
- Miner that makes candidate cases from Click fix commits plus linked GitHub issues, and a
  merge that never changes human-owned cases.
- Per-case parent commits (`src/euclidean/dataset/labels.py`, `scripts/rebase_labels.py`):
  each case is scored at the parent of its fix commit. All 42 cases pass the check that
  every label exists at its parent.
- Review proposals (`data/click/review_proposals.yaml`) and `scripts/apply_review.py`,
  which applies only the proposals a named person accepts.
- 64 tests pass.

**Concepts**
- Labels must come from a source independent of search results.
- Pin the corpus per case. A post-fix snapshot contains the fix, so a query can match code
  the fix wrote. In Click, 2 of 7 reviewed dev labels (`_echo_aborted`,
  `_HELP_OPTION_STORAGE_NAME`) do not exist before their fix.
- A hash-based dev/heldout split stops anyone moving hard cases by hand.
- Granularity matters: 17 source files is too few to rank; symbols are not.
- Metric conventions change numbers: chunk dedupe, precision divides by k, MRR cutoff,
  binary nDCG. A report must state them.
- Proposals and decisions are different records. An agent can propose a review status;
  only a person sets `reviewed`, and the note records who and when.

**Trade-offs and failure modes**
- Patch labels are incomplete: recall against them is a lower bound on usefulness, and
  precision is pessimistic.
- PR text often names the fixed code and leaks the answer into the query.
- `commits/{sha}/pulls` can return backport or release PRs, not the fix PR.
- Import edits create `<module>` labels, which are noise; they are now dropped.
- Mapping labels to the parent: a symbol the fix added inside a function or class becomes
  that scope, which is correct for "where should the agent look". A symbol added at module
  level is dropped, so those cases are label-incomplete. A rename is also seen as a drop.
- Scoring at the parent costs one corpus version per case. A content-addressed chunk store
  (Module 2) keeps that cheap because most chunks repeat across versions.
- A blobless clone makes `git show` fetch from the network; use a full clone for label work.

**Interview explanation**
"I built the evaluation before the search system. Labels come from real fix commits, so
they are independent of any retriever. Each case is scored at the parent of its fix,
because otherwise the corpus already contains the answer; in my data two of seven dev
labels only exist after the fix. Mined cases are candidates until a person reviews them,
and the split is a hash of the case id, so I cannot tune on held-out cases."

**Gaps / next checkpoint**
- A person decides the 27 candidate proposals (22 decided, 5 need a look by hand) and
  case 051bb0f's `KeepOpenFile` label, which exists at its parent.
- Module 2: chunker, content-addressed chunk store, exact and lexical search in pgvector,
  trivial baselines, run record, `euclidean run`.

## Reflection: Module 1 close (2026-12-20)
- What changed: labels moved to each case's parent commit. Two reviewed dev cases lost a
  module-level label; one reviewed heldout case would gain a label the pin had renamed.
- Thesis still supported? Unsure. Nothing is measured yet. A landscape check found
  research benchmarks that score agent context retrieval on public repos (ContextBench,
  SWE-Explore, Agent Retrieval Bench) and several CLAUDE.md A/B tools. None scores an
  agent's search against fix-commit labels on a team's own repo.
- Invariant closest to breaking: "agents never set reviewed". Handled by keeping proposals
  in a separate file and requiring a named reviewer to apply them.
- Biggest remaining risk: 10 reviewed cases support no quality claim.
- Next module: proceed to Module 2.
