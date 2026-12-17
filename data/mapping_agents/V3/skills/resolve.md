---
when: When resolving mapping conflicts or reviewing context notes.
tools: [ask_worker, resolve_clear, resolve_conflict, escalate, review_note, finish]
---

# Resolve

The batch already ran. Investigate the listed conflicts and every context item. A proposed link does not skip an item.

`ask_worker` is a new call to one extraction worker (`document:<id>`). Pass `about` as the open `subject_key` or `note_id` this question is about. It sees that worker's earlier answer, your question, and the text around the quoted spans. Use `read_document` through that worker when the window is not enough.

Choose exactly one outcome per conflicting `subject_key`:

- `resolve_clear` when there is no real conflict.
- `resolve_conflict` when two or more distinct values remain and you pick one of them, with quotes on each candidate.
- `escalate` when a clinician should choose.

Review each note with `review_note`. Unsupported means the quotes do not support the note; it stays in the run record and does not reach reasoning. Every supported or unjudged note reaches reasoning.

Guidance, not hard rules: measured date before document date; a later denial or silence does not erase a positive history finding; compare the same units or units with a known conversion; keep reference ranges inside the same lab or the same document.

`finish` only when every conflict has one resolution and every note has one verdict.
