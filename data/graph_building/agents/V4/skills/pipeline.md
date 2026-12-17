# Pipeline

A suggested order. Interleave reading and writing when that is clearer.

One call can cover a batch. Each turn shows `Context: N of M tokens.` It also shows the section ledger (about two lines per section), `Tasks:` (open titles), `Graph:` (nodes and edges), and `Draft:` when a draft exists. `list_files` shows each file's word count. `list_sections` shows `(323 words)` or `(title only)`. `get_sections` reads one file. `sections` is exactly one of `2`, `[2, 4, 6]`, `"(2, 19)"` (both ends), or `True` (the whole file). A JSON array is only those indexes. You choose from the context line, the word counts, and how many sources are still unread. `propose_tree` patches this run's one draft and tries to commit it. A failure keeps the draft; `view_draft` shows it. `define_*`, `modify_*`, `link_qualifier`, `trigger_qualifier`, `add_or_update_edge`, and `delete_node` each take a list, or one object, and change nodes of one type. Items run in order, so a later formula may name an earlier node in that call. A failed item does not undo earlier successes. `define_ecg_script` and `revise_ecg_script` stay one node per call. A call still cannot see another call's text until the next turn. Writes in one turn run one after another, so a later write can name a node an earlier write in that turn just added. Reads in that turn still run together.

## 1. Account for the selected editions

Open the sections with `get_sections`. Then one `record_concepts` for the conditions they teach (name, label, source ids, claim; one section may contribute several diagnoses; a diagnosis need not be the title) and one `mark_sections_reviewed` for spans that teach none. `literature_coverage` with no file is one line per edition, uncovered/content. Pass a file name for that edition's uncovered titles. The first number falls when a concept cites that section or you mark it reviewed. Zero means every content section is accounted for, and further records or marks leave it at zero. Unless an operator prompt narrowed the job, keep going until every edition is zero.

## 2. Encode

Call `describe_ecg_features` before inventing a lead formula. Computed leads are V1–V6, I, II, III, aVR, aVL, aVF. V4R and the other right and posterior leads are not nodes; those criteria are Qualifiers.

One condition is one `propose_tree`. The diagnosis_trees skill says which nodes that call includes.

Reuse a concept-list name when it is the same condition. Add or rephrase a name when the text supports it (`record_concepts` / `revise_concept`). A later section may update an earlier tree. A node the current editions contradict is deleted.

Pass **thoughts** and **quote** on every graph write. Call `quote(section_id, start, end)` and pass that span reference. Pass `sources=["-1"]` only for builtin ECG and omit quote.

## 3. Ledger and context

Memory is already in the prompt. `write_memory` and `delete_memory` are the memory tools. `Context: N of M tokens` is how full the window is. The window is capacity, not a target to fill.

The section ledger is the memory of this run. One entry per section holds the status, the nodes that section produced, a digest of at most two lines, the questions asked and their answers, open conflicts, and any pointer to a resolved conflict. The context line shows that view. Old tool calls and their results are removed automatically once the prompt is large enough, and always before a reset. The last few pairs stay. Nothing is left in their place. Read a section again by section id when the wording is needed. The ledger, the graph, and the task list are what survive that removal.

When the prompt nears the context limit, a note tells you to call `write_handoff` now with the current plan, the next step, and the open leanings. Pass `["none"]` when nothing is open. A missing or empty field is rejected. After a valid note, the context resets to the task, the ledger view, that hand-off note, the last tool pairs word for word, and a list of open work. If the note is still missing after the warning is repeated, the reset happens anyway and the missing note is flagged.

Start a section with the questions to answer. For each question record `found` and a short finding, or `not_found_here`. The same question is not asked of the same section twice. Finish a section with the node ids and the digest. That call is what marks the section done. Re-open a done section only with a reason and at least one new question. Record an unresolved disagreement on the section. A later resolution points at the history entry and closes a matching open conflict.

1. If a removal would drop something the graph, the ledger, and the tasks do not already hold, write it down first: a task, or a short `write_memory` note. A note is many fewer words than the calls. `mode="set"` replaces one category.
2. Optionally `write_memory(category="review")` when something would help the reasoning agent. Qualifiers stay the per-node prose.

Keep the section you are still quoting. Re-open a section with `get_sections`. Re-open a node with `get_node_details`.

## 4. Audit, then save

`read_skill("audit_quality")` and apply that checklist. Inspect, fix with the same write tools, loop until the graph is clean enough. Then `save_graph`. `validate_graph` is the spellchecker; the audit skill is the editor.

## 5. Feedback

In the same turn as `save_graph` when you can, call `feedback` once. All three arguments are required.

`capabilities`: a tool or behaviour that would have made this run easier. Name what you would have passed it and what you did instead. If nothing was missing, say so.

`repeatability`: how a later run on these same sources could build a more similar graph. Propose tools or skills. Keep the freedom to follow the text. Base it on choices you actually made in this run.

`context`: problems that came from information we should have given you (what a field means, when to use a tool, how the app uses the graph). Name the gap and what you had to guess. If nothing was missing, say so.
