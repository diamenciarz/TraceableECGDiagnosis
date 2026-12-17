---
when: When proof-reading the graph before save_graph.
tools: []
---

# Audit quality requirements

Proof-read the whole graph, then fix it with the same write tools. Call this skill before `save_graph`.

Check:

1. Age, sex, BP, chest pain, troponin values and kinetics, symptom timing, procedure context, prior history, symptoms and vitals used as criterion inputs are Patient nodes, not Qualifiers.
2. An ECG formula names ECG nodes. An ECG script (`feature_script`) is the leaf when the value needs the waveform or fiducials; it has no formula. A Patient formula names Patient nodes. A Rule that fires a Diagnosis mixes those parents (boolean or numeric). Several facts of one kind read clearly as one parent.
3. Triggered Qualifiers have a `triggers` edge from a Rule or Qualifier. always Qualifiers qualify a host that can actually be in play.
4. Edges are only `derived_from`, `triggers`, `results_in`, `qualifies`, `subtype_of`.
5. Node **labels** are unique snake_case; **Name** is a unique capitalised canvas title on every node. A Patient leaf label is the subject key. A Patient parent label names its formula. Node history stores the quote spans code expanded from finding ids.
6. Disconnected **literature** ECG/Patient/Diagnosis/Qualifier/Rule nodes: delete or expand. Builtin ECG features stay on the graph.
7. Qualifiers that belong on the math engine instead (computable formulas) should be recoded.
8. Formulas that can be written more clearly without changing meaning.
9. A listed condition has a diagnosis tree. When a Qualifier named `*_definition*`, `*_criteria*` or `*_context` defines a condition with no Diagnosis, `condition_without_tree` flags it. Resolve it by adding the diagnosis tree, or with outcome `not_a_diagnosis` and a reason that quotes at least 20 characters of the source saying so.

`validate_graph` is the spellchecker. You are the editor.
Run `validate_graph`, then record an outcome for every listed flag in one `resolve_flags` call.
