---
when: When building the graph from every enabled source with no more specific operator goal.
tools: []
---

# Default build

A suggested order. Change it when the goal or the material calls for it.

1. Orient. Current sections is the next unit of work: those finding ids, statements, and graph nodes are enough for a `propose_tree`. Ledger counts show progress per source file. `finish_sections` for any section listed as ready to finish. `add_task` for work further out. Read the injected handoff, memory, and tasks.
2. Find. `list_files`, `list_sections`, `find_sections` (`match` `topic` for an idea, `term` for a name that may be spelled differently, `exact` for a verbatim phrase). Search returns ids and titles.
3. Ask. `ask_sections`. On a first visit send one broad question, or omit questions and let code supply the default. A question may carry `node_ids`. Phrase it as a question; pass extra context as `context_sections` / `context_findings` ids. Asking again about a covered section starts a fresh worker that also receives earlier findings. Example: `{"section_id": "V1/18", "questions": ["What criterion does this section state?"], "context_sections": ["V1/19"], "context_findings": ["worker-012/f3"]}`. One call starts at most the configured number of workers (default 10). Choose the most relevant sections for this turn. The reply includes `open_section_results_tokens`.
4. Write. `propose_tree` from the findings in Current sections. If the draft fails twice on one field, `view_draft` and read the type list in `propose_tree`, or split the tree. `decide_finding` for `rejected` and `related`.
5. Close. `finish_sections` for sections listed as ready to finish, or whose findings are decided or pending in the draft. The finish reply lists any graph nodes from that section that nothing consumes yet, with wiring hints when a related rule may need them. `fail_sections` for a section that cannot be encoded, with a reason; the result lists how many undecided findings it rejected and their ids. Findings that left context stay readable with `read_findings`. `write_memory` with anything decided that the graph does not show; `update_task`.
6. When the harness asks, `write_handoff` with the current plan, the next step, and the open leanings. The reset keeps the task, the ledger view, that note, the last tool pairs, and open work.
7. When the relevant sections are done or failed: `read_skill("audit_quality")`, fix what it names, `save_graph`, then `feedback` once with capabilities, repeatability, and context.
