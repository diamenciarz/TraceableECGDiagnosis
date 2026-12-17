# Grounding

Every node and edge must cite literature.

1. Identify the citation id (`list_files`, `get_sections`, `find_sections_about`, `find_sections_mentioning`, `find_exact_text`).
2. Pass **thoughts** and **quote** on every item of `propose_tree` / `define_*` / `modify_*` / `link_qualifier` / `trigger_qualifier` / `add_or_update_edge`. Call `quote(section_id, start, end)` and pass that span reference unchanged. Do not pass `{source_id: substring}`. `span_kind` is set by `quote()`; pass it back unchanged. A quote that is not that span is rejected. Stored in `node_history.json`, not GraphML.
3. Pass `sources=["-1"]` only for builtin ECG. Do not repeat literature ids in `sources` when they are already quote keys.
4. Call several independent tools in the same turn when the next call does not need the previous result.
5. Every node has two identities, both **unique**:
   - `node_name` / `label` — snake_case id used in formulas and edges (`proximal_rca_occlusion`, `rule_inferior_stemi`). No spaces or hyphens.
   - `Name` — canvas title. Diagnosis names use book-title capitals (`"RCA Occlusion"`, `"Criteria for Type 1 MI"`). Other examples: `"ST-deviation J-point lead-I"`, `"Rule Inferior ST and Older Female"`. Required on every `define_*`.
   `description` is the short human comment, not the title. Edges have relationship and quotes only.
6. Never reuse builtin ECG feature names for literature nodes. Do not `modify_*` or `delete_node` builtins, even if a lead or interval is unused — the evaluation engine needs the full feature set. A Patient leaf id is the subject key (`age`); its `Name` can be `"Age"`. A Patient parent id names the formula (`older_female`). Edit with the matching tool: `modify_ecg_node`, `modify_patient_node`, `modify_rule_node`, `modify_diagnosis_node`, `modify_qualifier_node`.

Literature `.docx` page markers are `===== PAGE n =====` only. There is no `--- PAGE BREAK ---`. Section metadata `start_page` is that PDF page number.

`find_sections_about` is for a topic or idea. `find_sections_mentioning` is for a name or term that may be spelled differently. `find_exact_text` is for a verbatim phrase. Each returns ids and titles — `get_sections` for the body. `current_version` is the operator-selected edition; other stored editions are readable.

On a fork, extract `new` / `updated` files by default. Existing files stay browseable. An operator prompt may ask to reopen or re-encode existing files. Delete inherited nodes the current editions contradict.
