# Roadmap

Snapshot written 2026-12-20. Lines marked [VERIFY] may be out of date.

## 0. How to use this file

- Read sections 1–3 before planning work. They hold the thesis and the invariants.
- Use section 5 to choose the next task. A module starts only after the previous
  module's "Done when" conditions are met, unless the owner says otherwise.
- At every checkpoint in section 8, run the reflection protocol and append the result to
  the maintainer's private learning log (not part of the repository).
- This file is guidance, not orders. If it conflicts with a direct instruction from the
  owner, follow the owner and note the conflict in the learning log.
- When reality no longer matches this file, propose an edit to it. Do not quietly work
  around it.

## 1. Current state

- Euclidean diagnoses why code search misses the code an AI coding agent needs. It has
  two adapters over one evaluation core: pgvector retrieval (exact, approximate, lexical)
  and Claude Code's own search (grep, glob, read).
- Module 1 (benchmark labels and metrics) is done: strict manifest schema, symbol-level
  labels from fix commits, each case pinned to the parent of its fix commit, a hash-based
  dev/heldout split, and recall/precision/MRR/nDCG@k with hand-checked tests.
- Dataset `data/click/manifest.yaml`: 42 Click cases (10 reviewed, 27 candidate,
  5 rejected). A first review pass on the 27 candidates is recorded in
  `data/click/review_proposals.yaml` and waits for a person.
- Module 2 (baselines and run record) is done: symbol chunks in a content-addressed store,
  random and largest-file baselines, BM25, `ts_rank` raw and split, exact search in numpy
  and pgvector with an agreement check, bge-small embeddings, byte-identical run records.
- Next: M3a, approximate search on a pinned Postgres with a distractor corpus.

## 2. Thesis and positioning

**One evaluation core with two adapters.**

- **Core:** labels that do not depend on any retriever, a pinned corpus per case,
  a hash-based split, ranking metrics with stated conventions, and a per-miss cause.
- **Adapter A, pgvector:** for teams that build their own code retrieval. It explains why a
  vector or lexical search missed (filter, plan, index, chunking, embedding, lexical).
- **Adapter B, Claude Code diagnostics:** for teams that use Claude Code on their own repo.
  It scores how efficiently the agent's own search reaches the code a real fix touched,
  and why it missed when it did.

**Market check (2026-12-20).**

- Research benchmarks already instrument agent trajectories and score context retrieval
  on public repos: ContextBench (arXiv 2602.05892), SWE-Explore (arXiv 2606.07297),
  Agent Retrieval Bench (arXiv 2607.24882). The method is established; reuse their metric
  definitions so numbers are comparable.
- A/B testing of CLAUDE.md and skills is crowded: promptfoo, Inspect SWE, `claude plugin
  eval`, ablate, mdredd, claude-test-bench. They grade with tests passing, tokens, or an LLM
  judge. Do not build another CLAUDE.md A/B runner.
- Observability (Claude Code OpenTelemetry, Langfuse, Braintrust) counts tool calls, tokens
  and cost. Nothing scores search against ground truth.
- **The gap we target:** "On my repo, with my Claude Code setup, how fast does the agent find
  the code a fix needs, where does it get lost, and would a retrieval tool help?" That needs
  labels mined from the team's own git history, which Module 1 already does for Click.
  This is a hypothesis to test in Module 6, not a fact.

**Why the pgvector adapter ships first.** pgvector 1.0.0 (2026-12-08) turned on HNSW
iterative scans by default and changed IVFFlat's default probes, and Supabase installs the
current version without asking. "Did 1.0 change my filtered search?" is a question teams
have this month. It is also the cheaper module: most of its design is done.

**Why not compete elsewhere:** RAG answer evaluation is crowded, and recall measurement
alone is a built-in cloud feature (AlloyDB `evaluate_query_recall`) or a small tool
(pgvector-filterbench). Lead with what they lack: relevance labels, lexical search, and
the code a patch needs.

## 3. Invariants (do not break without owner sign-off)

1. Labels come from a source that does not depend on any retriever or agent being
   evaluated (fix commits, curated benchmarks). Never derive labels from an agent's output
   and then score that agent with them.
2. Every case pins full commit SHAs: its fix commit and the parent it is scored at.
   Runs must be repeatable.
3. Dev and heldout are assigned by a hash of the case id. Never move cases by hand. Never
   tune on heldout.
4. Core metrics are deterministic and use ground truth. No LLM judge for core metrics.
   An LLM judge, if ever added, lives in a separate, labeled layer.
5. Every report states its conventions: chunk dedupe, precision divides by k, MRR@k
   cutoff, binary nDCG gains, distance operator, vector normalization.
6. Mined cases stay `candidate` until a person reviews them. Agents may propose a status
   (`review_proposals.yaml`) but never set `reviewed` themselves.
7. Reported numbers come only from a digest-pinned Postgres container. Supabase is a
   development sandbox; its numbers are never reported.
8. Model-run evaluations (Claude Code runs) are repeated, at least 3 runs per case and
   configuration, and report the spread, calls, tokens and cost.

## 4. Landscape

| Area | Examples | Implication |
|---|---|---|
| Agent context-retrieval benchmarks | ContextBench, SWE-Explore, Agent Retrieval Bench, SWE Context Bench | Same idea as Adapter B, offline on public repos. Reuse metric definitions; import one as an external dataset. |
| CLAUDE.md / skill A/B harnesses | promptfoo, Inspect SWE, `claude plugin eval`, ablate, mdredd | Crowded. Our guidance comparison is a feature of the search score, not the product. Export results to these tools rather than replace them. |
| Code localization benchmarks | SWE-bench Lite, LocBench, MULocBench | Same labeling as Module 1. Import for comparability and size. |
| RAG eval frameworks | Ragas, DeepEval, Arize Phoenix, TruLens | Mostly LLM-as-judge. Do not rebuild answer-quality metrics. |
| pgvector recall tools | AlloyDB `evaluate_query_recall`, pgvector-filterbench | Recall alone is a commodity. Go further: attribute each miss to a cause on labeled queries. |
| Claude Code observability | Native OpenTelemetry; Langfuse, Braintrust, Dynatrace integrations | Counts cost, tokens and tool use. Does not score search. |

## 5. Roadmap

### Module 2: baselines and run record (done)
- **Goal:** score every reviewed dev case with exact vector search and lexical search in
  pgvector, plus trivial baselines (random, largest-file-first), and write a run record.
- **Deliverables:**
  - Chunker: non-overlapping symbol chunks (a class chunk holds its header and attributes,
    not its methods), chunker version recorded.
  - Content-addressed chunk store: chunk id = SHA-256 of chunker version and text; each
    corpus version (a commit) maps to a list of chunk ids, so per-case parents share
    unchanged chunks.
  - Embedding job with model id, dimension and normalization recorded. One model in M2:
    BAAI/bge-small-en-v1.5, a small local CPU model, so a stranger can run it without an
    API key and CI can run it. The goal is a reproducible, correct baseline, not the best
    retrieval score.
  - Lexical search: identifier-split text (camelCase, snake_case, dotted names, plus the
    original token), Postgres `simple` text-search configuration, OR query.
  - Run record: JSON with no timestamps or latencies, so two identical runs are
    byte-identical. Idempotency key per result: sha256(fingerprint, case, method, settings).
  - `euclidean run` CLI that prints a per-case table and writes the run record.
- **Done when:** two runs on one engine give byte-identical run records, and one command
  produces a report on the dev split with conventions stated.
- **Risk:** Click is small (about 767 chunks), so index effects do not show here. IVFFlat
  waits for Module 3: at this size pgvector's starting rule (lists ≈ rows/1000) gives about
  one list, which makes IVFFlat the same as exact search.

### Module 3: approximate search, filters, upgrade diff, miss attribution → v0.1
Split into three short modules. Each runs on Postgres 17 with pgvector 0.8.7 and 1.0.0, both
pinned by image digest (ADR 0006), in GitHub Actions service containers. A Docker Compose
file with the same digests lets anyone rerun locally or in another CI system.

#### M3a: approximate search on a pinned Postgres (built; first grid run 2026-12-23)
- **Goal:** measure how much HNSW and IVFFlat lose against exact search, and against the
  labels, on a corpus large enough for indexes to matter.
- **Corpus:** Click plus 13 pinned Python distractor repos, about 99k chunks (ADR 0007).
  Only Click is ever labeled. Unparseable files are skipped and recorded.
- **Deliverables:**
  - Corpus build for distractors, with per-repo chunk counts and skipped files recorded.
  - HNSW and IVFFlat index builds; approximate queries keep `ORDER BY distance LIMIT n`
    (HNSW is used only with a LIMIT) and fetch extra rows until k distinct symbols, with
    the fetch size recorded.
  - A parameter grid committed before any run (`ef_search`, `m`, `ef_construction`,
    `lists`, `probes`); no grid change after results are seen.
  - Metrics: recall against exact search (chunk and symbol level), recall against labels,
    rows returned; latency in the timings file, labeled "shared runner".
  - A manual GitHub Actions workflow that runs the grid on both pinned images and uploads
    run records and timings as artifacts.
- **Done when:** the registered grid has run once on both images, both images report the
  pinned pgvector version, the exact reference is byte-identical on rerun, and approximate
  results are reported as mean and min–max across repeated builds (ADR 0008).

#### M3b: filtered search and the 1.0 upgrade diff (built, waiting for its first run)
- Path and random-bucket filters at 50%, 10% and 1% selectivity; `hnsw.iterative_scan`
  set explicitly to off, strict_order or relaxed_order in every cell; underfill counted.
- Upgrade diff: same corpus and queries on 0.8.7 and 1.0.0; ranked-list, recall and
  plan-node differences. For IVFFlat misses, the probed lists, the label's list and its
  centroid rank.
- Built: `euclidean filtered-grid`, `euclidean ann-diff`, `experiments/m3b/grid.yaml`, and
  the manual workflow `M3b filtered search grid and upgrade diff` (ADR 0009).
- Registered hypothesis H1 (ADR 0013): on 1.0.0 defaults, a random 10% or 1% filter costs less
  than 0.05 recall@10. Decided on 200 chunk queries.
- **Done when:** the registered filter grid has run on both images and the diff report
  lists every case whose results changed, and H1 has a recorded verdict.

#### M3c: miss attribution → v0.1 (attribution built; graded labels and v0.1 pending)
- Deterministic cause for every miss (section 6), with evidence and one suggested remedy.
  Built: `euclidean attribute` (ADR 0010), with relevance and approximate misses reported
  separately; ADR 0010 lists the taxonomy signals not covered yet.
- Optional graded labels for reviewed cases: the fix site counts 2, supporting context
  (symptom site, callers) counts 1, labeled by a person before seeing results; nDCG uses
  the grades, recall keeps binary labels.
- Pull-request job: determinism snapshot, never a quality gate. Tagged v0.1 release, README
  quick start, a short public note on the result.
- **Done when:** every miss on dev has a cause, a person agrees with the majority of a
  random sample of 10, and v0.1 is tagged.

### Model comparison: Jina code (after Module 3)
- **Goal:** decide whether a code-trained model is worth its cost, once the bge-small
  baseline is reproducible and approximate search exists.
- **Model:** jinaai/jina-embeddings-v2-base-code (768 dimensions) against bge-small.
- **Control:** same chunker version and document template for both models, so differences
  come from the model, not from chunk boundaries.
- **Measure for each model:** recall@k, MRR, nDCG; ANN recall against exact search;
  embedding generation time; truncation rate; index size; search latency.
- **Needs:** embedding time and index size written to the timings file (never the run
  record, which must stay byte-identical).
- **Done when:** one report shows both models on the same cases with all measures above,
  and the per-case differences are inspected, not only the means.

### Module 4: Claude Code diagnostics on Click → v0.2
- **Goal:** score how Claude Code searches, with the same labels.
- **Run harness:** headless `claude -p` with `--output-format stream-json`, one fresh
  checkout per case at its parent commit with `.git` removed (git history names the fix).
  Read-only tool allowlist. Per-run budget (turns, tokens, wall time) and a global cost cap.
- **Capture:** the stream-json transcript plus a PostToolUse hook log. Hooks receive
  `session_id`, `transcript_path`, `tool_name`, `tool_input` and `tool_use_id`
  [VERIFY the PostToolUse response field]. OpenTelemetry `claude_code.tool_result` gives
  timings, and tool inputs only with `OTEL_LOG_TOOL_DETAILS=1`.
- **Metrics:** section 7.
- **Contamination probe:** before scoring, ask the model without tools where the fix for
  the case lives. A case it answers closed-book is flagged and reported separately.
- **Repeats:** at least 3 runs per case and configuration; report median and spread.
- **Done when:** the Click dev split produces per-case traces and metrics for one
  configuration, with spread, tokens and cost per case.

### Module 5: bring your own repo (mining and review built, ADR 0011)
- **Goal:** a stranger runs Euclidean on their repo in under 30 minutes.
- Built: `euclidean mine` (GitHub issues or commit messages as queries) and
  `euclidean review`. Pending: tree-sitter chunker, external dataset import.
- **Deliverables:** `euclidean mine --repo PATH` (fix commits, linked issues or commit
  messages as queries, labels at the parent), a local review command that writes human
  decisions, and import of one external dataset (ContextBench or LocBench) for size and
  comparability. Per-case parent commits reuse the content-addressed chunk store.
  A language-agnostic chunker (tree-sitter) so polyglot repositories work, as a new
  chunker version next to `symbol-v1`.
- **Done when:** one outside repo and one external dataset run through Modules 2–4
  unchanged.

### Module 6: comparison write-up (the demand test)
- **Goal:** on a 1,000+ file repo, compare (a) Claude Code with its own search only,
  (b) Claude Code plus a retrieval MCP server backed by Euclidean's search, and (c) the
  full relevant context given up front.
- **Why the MCP server is built here:** condition (b) needs it. Keep it a thin adapter over
  the same search functions.
- **Deliverable:** a write-up with per-case numbers (steps, tokens and cost to first
  relevant read), posted where practitioners gather.
- **Done when:** the post is published and section 9's signals are recorded for 2–4 weeks.

### Later, if Gate B says continue
- GitHub Action that comments on pull requests that change retrieval, CLAUDE.md, or MCP
  configuration.
- OpenTelemetry export of scored retrieval attributes (the `gen_ai.retrieval` span has
  top_k but nothing about index, plan or recall).
- Export to promptfoo or Inspect so teams keep their existing eval runner.
- Hybrid fusion (RRF), graph expansion over call and containment edges, tool-retrieval
  benchmark, other engines (Qdrant first).

## 6. Miss taxonomy (pgvector adapter; rules applied in order)

1. **Data integrity:** the label is not in this corpus version, a vector is zero or
   malformed, or the model or dimension does not match.
2. **Plan miss:** EXPLAIN shows a plan other than the one under test (for example an
   operator/opclass mismatch). If that plan reads every row, the result is exact, so this is
   a speed problem: it is reported apart from recall misses and is not a cause.
3. **Filter miss:** underfill (fewer than k rows) in a search that has a filter, or scan
   budget exhausted (on 1.0, the iterative scan reached `max_scan_tuples`).
4. **Index miss:** the label is in the exact top k but not the approximate top k.
5. **Chunking miss:** the label's chunk was cut at the embedding model's token limit, or
   split or merged badly.
6. **Embedding miss:** exact search also misses. Sub-causes: lexical win (lexical search
   finds it) or vocabulary gap (nothing finds it; the query describes a symptom, the label
   is where the fix lives).
7. **Near miss:** the label ranks between k+1 and 2k.
8. **Label suspect:** retrieved items look relevant to a person but are not labeled.
   Flag for review; do not count as a system failure.

ADR 0010 maps these rules to what is implemented: 1 (missing chunk only), 2, 3 (underfill
only), 4, 5 (truncation only), 6 (lexical win only), 7; vocabulary gap and label suspect
both land in `unexplained` for a person to decide.

Lexical misses get their own causes, chiefly identifier tokenization; check the Postgres
text-search parser's behavior before writing those rules.

## 7. Claude Code diagnostics metrics

- **Steps to first relevant read:** tool calls before the first Read of a labeled file or
  symbol range. The agent version of MRR.
- **Tokens and cost to first relevant read.**
- **Context recall and precision:** labeled symbols the agent read, and the share of read
  lines inside labeled symbols. Follow ContextBench's definitions where they apply.
- **Wasted reads:** unlabeled files read. Patch labels are incomplete, so report it, but
  do not treat it as precision.
- **Agent miss causes:** never searched a term that matches the label; search hit the label
  but it was never read; read the label but edited elsewhere; ran out of budget.
- **Search mix:** shares of Glob, Grep, Read, Bash search and MCP retrieval calls.
- **Configuration delta:** the change in each metric between two configurations
  (CLAUDE.md line, MCP server on or off), with spread across repeats.

## 8. Checkpoints and reflection protocol

Run it at the end of every module, before any public post, and whenever a week passes
without progress. Append to the maintainer's private learning log:

```
## Reflection: <module/checkpoint> (<date>)
- What changed in the numbers, and what surprised me:
- Does the evidence still support the thesis (section 2)? Yes / No / Unsure, and why:
- Landscape check: has anyone shipped ground-truth agent-search diagnostics for a team's
  own repo? Searches run and what they found:
- Which invariant came closest to breaking:
- Biggest remaining risk:
- Next module: proceed / adjust / stop, and why:
```

Questions to ask every time:
- Am I building something an existing tool already does (section 4)? Then integrate.
- Would a reader of the report know what to change, or only that a number is low?
- Am I tuning on heldout, or reading heldout results too often?
- Is the dataset big enough for this claim? 10 reviewed cases support none.

## 9. Decision gates (the owner sets thresholds; defaults are proposals)

- **Gate A, after Module 3:** if miss attribution does not give clear, actionable causes,
  rethink the taxonomy before Module 4.
- **Gate B, after Module 6:** record for 2–4 weeks: stars, issues from strangers, requests to
  run it on someone's repo, inbound messages from teams. Default: three or more unsolicited
  "can I run this on my repo" requests means invest in it as a community open-source tool
  (releases, docs, more datasets, outside contributors); fewer means keep it as a research
  and portfolio project and stop promoting. There is no hosted service or paid tier in
  either case.
- **Gate C, any time:** if an agent vendor, eval platform or cloud provider ships
  ground-truth search diagnostics for a team's own repo, integrate with it instead.

## 10. Non-goals

- Answer-quality or faithfulness scoring with an LLM judge.
- A general vector-database speed benchmark.
- Another CLAUDE.md A/B runner.
- Building a RAG product or memory layer. We diagnose retrieval; we do not sell it.
- Dashboards before the diagnosis is trustworthy.
- Token-cost claims from Click, which fits in a model's context.

## 11. Known traps

- PR text often names the fix and leaks the answer. Prefer issue text or an author rewrite.
- `commits/{sha}/pulls` can return backport or release PRs instead of the fix PR.
- Edits to import lines create `<module>` labels, which are noise.
- A post-fix snapshot contains the fix, so queries can match new code. Score each case at
  its parent commit; a symbol the fix added at module level has no chunk and is dropped.
- File level is too coarse (one Click file holds 31% of the code). Score at symbol level.
- IVFFlat centroids are learned at build time and drift as data grows. Track the gap
  between exact and approximate recall over time.
- L2 and cosine rank the same only for normalized vectors.
- Without iterative scans, approximate search filters after the index scan and can return
  fewer than k rows. On pgvector 1.0 iterative scans are on by default, so set
  `hnsw.iterative_scan` explicitly in every run.
- Supabase's transaction-mode pooler can drop `SET hnsw.ef_search` between statements.
- Public repos like Click are probably in model training data. Probe for contamination.
- Vendor-run benchmark numbers (memory layers, RAG products) are not independent.

## 12. Facts to re-verify before relying on them [VERIFY]

- pgvector 1.0.0 defaults and upgrade notes: https://github.com/pgvector/pgvector
- Claude Code hooks: https://code.claude.com/docs/en/hooks
- Claude Code OpenTelemetry: https://code.claude.com/docs/en/monitoring-usage
- ContextBench arXiv 2602.05892; SWE-Explore arXiv 2606.07297; Agent Retrieval Bench
  arXiv 2607.24882; LocBench arXiv 2503.09089; MULocBench arXiv 2509.25242.
