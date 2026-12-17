---
when: When reading what the math engine, the walk and the KB already decided.
tools: []
---

# Case inputs

The trailing state message opens with case facts (analysable beats in the window, inputs unavailable for this case), then the ledger. Everything else is behind tools. The walk's candidate list is complete for this graph; every row starts from that list.

**Beats and slots.** A slot is a fixed time window from the start of the recording. A heartbeat belongs to the slot that contains its R-peak. Analysable beats are the beats in this slot on which the engine could compute the inputs a rule needs. A window with 0 analysable beats is reported as such; rules that need that ECG input are not evaluable.

**Features.** Per-beat and per-lead measurements from the math engine (intervals, amplitudes, durations, axes). Code checks every value against plausibility ranges, the limb-lead identity and the delineation before any model runs, and the signal-check agent reviews only what code flagged. A run with no flags has not had its values reviewed against the tracing by a model; this phase reads the numbers as measured, or as the agent fixed them when it ran. `inspect_feature` summarises one feature over a beat range and leads.

**Rules.** Formulas over ECG, Patient, and other Rule nodes. The engine evaluates them per beat. `inspect_rule` returns the formula, input summaries (min, median, max, threshold, margin) and output as runs (for example "beats 0-7 true, 8 false" or "recording true"). `detail="beats"` adds the per-beat table.

**Qualifiers.** Cited prose attached to this diagnosis or its rules. The math engine scores ECG, Patient, and Rule nodes only; qualifiers are read here. `inspect_diagnosis` returns the full text of each activated qualifier — that text is what to use to refine the decision.

**Patient fields.** Subject values on the recording (`age`, `sex`, and the other keys `read_patient` lists). An empty `fields` list returns available and missing keys. `missing_info` returns only the missing rule inputs that would change that diagnosis. `request_context_tab` when a lab, medication, or cited passage would change a candidate's qualifier or missing input and no tab exists yet. `kb_attributes` returns what the KB node stores. `standard_statement` looks up catalogue wording by id, alias, or text.

**Documents.** The case stores document names and links. The model does not receive document text.

**Context notes.** Mapping notes live on `case.reads.mapping`. Every supported or unjudged note reaches reasoning; an unsupported note does not. The worker start message includes, in full, the mapped notes routed to this diagnosis. Other mapped notes are one id per line. Context editing can still shorten a long message; `read_context_note(id)` returns that item as id, text, why it is relevant, and resolved links. Cite a note as `note:<id>`. A note is not a rule input until a clinician confirms it. `why_relevant`, when present, stays its own field.

**Earlier sessions.** Prior reasoning runs on this recording. The `comparison` skill covers how to read them. When this run follows a previous one, `changes_since_last_run` lists what the math changed; those trees are already open.

**Run range.** Case reads and the long-signal tools use the sample ranges recorded when the run started. Delineation that arrives later is for the next run.

**Ledger row.** Each candidate has math status, current status (open / present / absent / undetermined), who decided it (code or agent), evidence ids, missing fields, and a pre-close reason when code already settled it. Open rows are listed first. Pre-closed rows are grouped. Code pre-closes present, absent, and not-evaluable rows that the math already settles. An activated qualifier on a candidate leaves that row open for a worker, then `decide`. `wait_for_workers` returns worker reasoning and code-inferred refs for the workers that just finished. `decide` can replace any row, including a pre-closed one.
