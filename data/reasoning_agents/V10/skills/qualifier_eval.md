---
when: When judging whether a text-condition Qualifier applies to this case.
tools: []
---

# Qualifier condition

Decide whether this Qualifier's condition applies, from graph values and the mapped notes in this message. Every supported or unjudged note reaches reasoning; an unsupported note does not. Graph reads (`inspect_feature`, `inspect_rule`, `inspect_diagnosis`, `read_patient`) give measured and patient-node values. Unlinked mapped notes are in this message in full. `read_context_note` returns any other mapped note by id. Then `return_condition` with whether it applies and a short reason. Prefer rule and patient evidence, and use a note ref when that is the evidence you have.
