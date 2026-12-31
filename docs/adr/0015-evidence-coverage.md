# 0015 Evidence coverage: did the whole passage come back?

Status: proposed, 2026-12-27

## Context
Document search returns chunks: pieces the user's system cut from its documents. Checking only
whether the right document came back can stay perfect while the sentence the reader needed is cut
off. In `examples/leave-policy/`, smaller chunks still return the right policy and most of the
answer, but lose "unless the employee was on protected leave".

A **passage** is the exact text a person marked as needed to answer a question. Unlike a chunk, it
does not change when the chunk size changes, so one answer key can compare two search setups.

## Decision
`score` in `src/euclidean/eval/evidence.py` calls a passage `complete`, `partial` or `absent`, and
lists the missing ranges. Its rules:

1. Take the first k chunks before anything else. A duplicate uses up a place.
2. Count only chunks with the passage's document id. The edition is part of the id
   (`leave-policy-2024.txt`), so the same sentence in another edition does not count.
3. Find each quote and chunk in the source text, ignoring spaces and letter case. Overlapping and
   neighboring chunks are joined, and no text counts twice.
4. Do not count spaces. Splitters often trim them, and a trimmed line break is not lost text.
5. If a quote or a chunk has no place in the source, or several, stop with an error. Never report a
   miss that is not proven.
6. Report "right document returned" separately from the passage.

There is no pass mark and no average. A partial result prints the missing text, and a person decides
whether it matters.

**Input files.** The answer key uses rag-ci's field names (`id`, `question`, `required_passages` with
`doc_id` and `text`) and its document ids (the file path inside the documents folder), so one key
works in both tools. Other fields, including `char_start` and `char_end`, are ignored for now. The
results file has one line per question: `case_id` and `chunks`, best first.

## Alternatives
- **Count a passage as found when one chunk holds half of it.** In the example, one chunk holds 69 of
  106 characters, so this rule hides the lost exception.
- **Require one chunk to hold all of it.** This raises false alarms when a passage is split across
  two chunks that both came back.

## Consequences
- One missing word makes a passage partial. That is deliberate, because a threshold would hide it.
- "Partial" does not mean the final answer was wrong. Nobody has tested that yet (D4 in
  [PLAN.md](../PLAN.md)), so reports say "incomplete", not "failed" or "regression".
- One chunk that cannot be placed stops the whole run. This happens when text repeats in a document,
  or when the application adds a title to its chunks. D1.2 will refuse only the affected question.
- The check needs the text the chunks were cut from, not the original PDF.
- Each required passage is reported on its own. Questions that need all of several passages, or any
  one of them, wait for D3.1.
