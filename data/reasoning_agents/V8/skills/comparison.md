---
when: When the recording has earlier sessions or a live slot changed.
tools:
  - compare_sessions
---

# Comparison

`compare_sessions` reads earlier reasoning runs on this recording. `range` selects which sessions, in slot order (`all`, a beat span such as `0-8`, or `windows:0-1`).

The result is what moved: ledger status, feature summaries, and evaluability. A finding that itself changed belongs in Findings, next to the claim, with a `changed` embed from the report skill. Rows whose decision differs from the math or from a pre-close appear in the run's Progress panel; they describe how this run worked.

When a later slot changed inputs, the state message names the reopened rows and the one-line reason. Work those open rows the same way as any other open row: read, then `decide`. Unchanged rows stay as they were seeded.

Example: `{"range": "all"}`
