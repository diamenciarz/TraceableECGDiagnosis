---
when: When judging whether a text-condition Qualifier applies to this case.
tools: []
---

# Qualifier condition

Decide whether this Qualifier's condition applies, from graph values and the patient's context documents. Graph reads (`inspect_feature`, `inspect_rule`, `inspect_diagnosis`, `read_patient`) give measured and patient-node values. `search_context` finds passages in those documents: `exact` for a known term or drug name, `fuzzy` for spelling variants and abbreviations, `meaning` for a described situation. `read_span` returns one passage. Then `return_condition` with whether it applies and a short reason.
