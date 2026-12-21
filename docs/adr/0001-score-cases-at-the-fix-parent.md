# 0001 Score each case at the parent of its fix commit

Status: accepted, 2026-12-20

## Context
A single pinned snapshot already contains every fix. Queries can then match code the
fix wrote, and some labels name symbols that did not exist when the bug was reported.
In Click, 2 of 7 reviewed dev labels (`_echo_aborted`, `_HELP_OPTION_STORAGE_NAME`)
exist only after their fix.

## Decision
Each case records `fix_commit` and `base_commit` (its first parent) and is searched at
`base_commit`. Labels are the post-fix enclosing symbols mapped to the parent: a symbol
added inside a function or class becomes that scope; one added at module level, and any
`<module>` label, goes to `dropped_symbols`, and the case is label-incomplete.

## Consequences
- One corpus version per case; the content-addressed chunk store (0002) keeps it cheap.
- A rename looks like a drop. Reviewed labels change only by this rule; other
  differences are written as notes for a person.
