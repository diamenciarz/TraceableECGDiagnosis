# Pipeline

A suggested order. Interleave reading and writing when that is clearer.

One call can cover a batch. Each turn shows `Context: N of M tokens.` `list_files` shows each file's word count. `list_sections` shows `(323 words)` or `(title only)`. `get_sections` reads one file. `sections` is exactly one of `2`, `[2, 4, 6]`, `"(2, 19)"` (both ends), or `True` (the whole file). A JSON array is only those indexes. You choose from the context line, the word counts, and how many sources are still unread. `propose_tree` writes one connected subtree. Several calls are several trees. `define_*`, `modify_*`, `link_qualifier`, `trigger_qualifier`, `add_or_update_edge`, and `delete_node` each take a list, or one object, and change nodes of one type. Items run in order, so a later formula may name an earlier node in that call. A failed item does not undo earlier successes. `define_ecg_script` and `revise_ecg_script` stay one node per call. Calls of different tools in the same turn still cannot depend on each other.

## 1. Account for the selected editions

Open the sections with `get_sections`. Then one `record_concepts` for the conditions they teach (name, label, source ids, claim; one section may contribute several diagnoses; a diagnosis need not be the title) and one `mark_sections_reviewed` for spans that teach none. `literature_coverage` with no file is one line per edition, uncovered/content. Pass a file name for that edition's uncovered titles. The first number falls when a concept cites that section or you mark it reviewed. Zero means every content section is accounted for, and further records or marks leave it at zero. Unless an operator prompt narrowed the job, keep going until every edition is zero.

## 2. Encode

Call `describe_ecg_features` before inventing a lead formula. Computed leads are V1–V6, I, II, III, aVR, aVL, aVF. V4R and the other right and posterior leads are not nodes; those criteria are Qualifiers.

For a condition, one `propose_tree`:

1. ECG parents. Expressions over existing ECG labels. `define_ecg_script` when the value needs the waveform or fiducials (read `ecg_scripts`).
2. Patient leaves (id = subject key) and Patient parents.
3. A Rule that mixes those parents and `results_in` the Diagnosis.
4. Qualifiers for leftover prose. `activation` is `always` or `triggered`. Use `triggered` when the comment applies only after a Rule fires or another Qualifier is active. The qualifiers skill has the choice.

Three diagnosis trees are three `propose_tree` calls. Each call patches the same draft and tries to commit it. A failure keeps the draft; `view_draft` shows it. `define_*` and `modify_*` are a small change of one type on nodes already written.

Reuse a concept-list name when it is the same condition. Add or rephrase a name when the text supports it (`record_concepts` / `revise_concept`). A later section may update an earlier tree. A node the current editions contradict is deleted.

Pass **thoughts** and **quote** on every graph write. Call `quote(section_id, start, end)` and pass that span reference. Pass `sources=["-1"]` only for builtin ECG and omit quote.

## 3. Offload spent context

Memory is already in the prompt. `write_memory` and `delete_memory` are the memory tools. `Context: N of M tokens` is how full the window is. The window is capacity, not a target to fill.

Keep a section open while you still need its wording for a quote. When the current task no longer needs a result, and the ledger, the graph, or a task already holds that work, offload it. A task is how extraction you have not finished survives the drop. Open the section again when that task needs the passage.

1. If the drop would remove something the graph, the ledger, and the tasks do not already hold, write it down first: a task, or a short `write_memory` note. A note is many fewer words than the calls. `mode="set"` replaces one category.
2. Optionally `write_memory(category="review")` when something would help the reasoning agent. Qualifiers stay the per-node prose.
3. `offload_context` the spent `get_sections`, `list_sections`, `list_nodes`, `list_formulas`, `get_node_details`, `concept_list`, and `literature_coverage` results, and the `propose_tree`, `define_*`, `modify_*`, `link_qualifier`, and `add_or_update_edge` calls and results whose nodes are already saved. Pass `indexes`, and/or `tool_names` with optional `keep_last`, and `exclude` for ids you still need. `list_context` shows argument size on assistant rows, so a 0-character row can still be a large call.

Keep the section you are still quoting, and an early `list_files` (exclude its index). Re-open a section with `get_sections`. Re-open a node with `get_node_details`.

## 4. Audit, then save

`read_skill("audit_quality")` and apply that checklist. Inspect, fix with the same write tools, loop until the graph is clean enough, then `save_graph`. `validate_graph` is the spellchecker; the audit skill is the editor.

## 5. Feedback

In the same turn as `save_graph` when you can, call `feedback` once. All three arguments are required.

`capabilities`: a tool or behaviour that would have made this run easier. Name what you would have passed it and what you did instead. If nothing was missing, say so.

`repeatability`: how a later run on these same sources could build a more similar graph. Propose tools or skills. Keep the freedom to follow the text. Base it on choices you actually made in this run.

`context`: problems that came from information we should have given you (what a field means, when to use a tool, how the app uses the graph). Name the gap and what you had to guess. If nothing was missing, say so.
