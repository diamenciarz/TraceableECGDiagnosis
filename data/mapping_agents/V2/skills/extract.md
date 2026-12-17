---
when: When paging a document and recording Patient-node values, labs, medications, visits, or a context note.
tools: [read_document, submit_value, record_lab, record_med, record_visit, submit_context_note]
---

# Extract

One worker reads one document. Call `read_document` with the document name and a 1-based page. Submit each fact with `submit_value` as you find it, including a second dated value when a later page mentions the same node again.

`submit_value` stores the value under the node's `subject_key`. The node id is the display label. polarity is `asserted`, `explicitly_negative`, or `not_mentioned`. Quotes are verbatim spans from this document. The node list includes each node's description. Procedure-conditioned nodes stay `not_mentioned` until the document states that described fact.

Enum nodes require a value from the allowed list. Bool and number are typed. `submit_context_note` is a first-class output for hedged or suspected findings, values from before the procedure, plans and pending tests, past episodes, and missing records. Link the note to the Patient nodes it concerns. `why_relevant` is optional. When `submit_value` says a quote is hedged or pre-procedure, file that quote as a note linked to the named node.
