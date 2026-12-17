---
when: When paging a document and recording Patient-node values, labs, medications, visits, or a context note.
tools: [read_document, submit_value, record_lab, record_med, record_visit, submit_context_note, search_nodes]
---

# Extract

One worker reads one document. Call `read_document` with the document name and a 1-based page. Submit each fact with `submit_value` as you find it, including a second dated value when a later page mentions the same node again.

`submit_value` stores the value under the node's `subject_key`. The node id is the display label. polarity is `asserted`, `explicitly_negative`, or `not_mentioned`. Quotes are verbatim spans from this document. The node list includes each node's description. Procedure-conditioned nodes stay `not_mentioned` until the document states that described fact.

Enum nodes require a value from the allowed list. Bool and number are typed. Anything that fits a Patient node is a value. Everything else diagnosis-relevant is a free-text item via `submit_context_note`, with quotes and `why_relevant`. There is no fixed label list. `search_nodes` proposes knowledge-base ids of any type. An unknown id is stored as unresolved and the item is kept. When `submit_value` says a quote is hedged or pre-procedure, file that quote as an item linked to the named node.
