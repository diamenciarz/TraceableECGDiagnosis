# One lead, one diagnostic ECG report

V9 builds on the V8 lead-worker loop and adds generic report-writing
instructions: order by importance, less
important detail takes more clicks, and seriousness is read from KB node
attributes named in `config.yaml` rather than from a hard-coded list.

Findings may use a standard ECG statement from `data/standard_statements.json`
(PTB-XL SCP-ECG, CC BY 4.0) when `standard_statement` returns one that clearly
describes the finding. Otherwise the KB name is used. See that file's README
for attribution.

The report agent can request one more patient-context tab through
`request_context_tab`, capped by `context_tab_requests.max`.

Start it from **Diagnosis Reasoning**. Watch **Progress** for the history by
turn, decision changes, and cost. **Stop** saves the run so you can
**Continue** later.

An optional operator goal replaces the default review. With no operator goal,
the lead loads `default_review` and follows that order, changing it when the
case calls for it.

---

## How a run unfolds

1. **Signal check.** Code checks the measured values and the delineation first (plausibility ranges, the limb-lead identity, delineation failures). The signal-check worker runs only when code flagged something, and receives every flag with the inputs it depends on. It inspects a beat, moves a fiducial, overrides a feature, or flags a beat as artifact, each with a reason. Math reruns once from those edits and the checks run again. With no flags the worker does not run; the lead can still call it with `ask_worker`. Later phases read the fixed values.
2. **Qualifier conditions.** Code evaluates boolean triggers from the fixed graph state. Each text-condition Qualifier whose targets sit in a candidate diagnosis tree gets one condition-judge model call (all patient values and context statements are in the prompt; no tools), run in parallel through the shared pool (`qualifier_judge.max_in_flight`). The answer is `applies`, `does_not_apply`, or `undetermined` (inputs missing, or the judge failed: never `does_not_apply`). Facts go on the run. Pre-close keeps a row open when a fact applies to its tree or is undetermined, and when a text-condition that still needs judgement targets that tree. A child triggered by a text-condition parent fires once the parent's fact applies. Inspect lists applying Qualifiers with targets, effect, condition, and the fact.
3. **Case facts.** The state message opens with analysable beats in the window, inputs unavailable for this case, and the ledger. Open rows are listed first; pre-closed rows are grouped.
4. **Workers.** Every diagnosis tree is considered. A tree with applying qualifier facts, an open row, or a concern gets a worker; a tree with none of these keeps the math result with no model call. Workers may override a rule on their own tree and propagate the math upward. `wait_for_workers` blocks inside one call until every worker the lead started is settled (a result, an error, a cancel, `worker_wall_clock_timeout_s` reached so the worker is marked `timed_out`, or a question for the lead), then returns all of them in one delta with their reasoning, refs, and state. It does not return on the first finish and has no timer or silence check of its own; a model call that overruns is ended by its own per-call deadline (`WORKER_CALL_DEADLINE_S`) inside the worker. A worker that asked a question is settled; once resumed it joins the next wait. Answer a question with `ask_worker` or `wait_for`. `reopen` starts a worker for a code-closed pre-close row. `accept_verdicts` writes uncontested proposals. A doubt about an input goes in a worker's concerns; the lead sends it to the signal check with `ask_worker`. `inspect_diagnosis` still returns everything that decides one or more candidates; `kb_attributes` returns what the KB node stores (description, quotes, and any configured fields). Narrower reads cover a rule, a feature, patient fields, a document, or missing inputs.
5. **Decide.** The lead calls `decide` itself for contested rows, citing worker refs. `decide` writes one ledger row: present, absent, or undetermined, with evidence items. Deciding again replaces the row. Absent needs evidence that the criterion was evaluated and not met. A criterion that could not be evaluated is undetermined. `freeze_values` snapshots case values, overrides, facts, and the ledger for the report once every candidate is decided and re-evaluation has settled.
6. **Write.** `write_report` replaces Findings or Conclusion. Markdown uses `[E#]` evidence refs, `[[Id]]` diagnosis links, and `{{name key=value}}` widget embeds. Code fills measured values and returns a preview. `view_report` shows the whole draft.
7. **Submit.** `submit_report` runs the code checks and commits. Then `feedback` once.

The run ends when the report is submitted, the operator stops it, or the per-run cost limit is reached. There is no lead turn cap. An operator stop at end of turn finishes the current turn; stop immediately aborts now and keeps every finished turn. Hitting the cost limit writes a ledger-only report flagged as incomplete, naming the diagnosis branches still open.

---

## Report

The outline follows SBC 2022 §1.2 (Samesima et al. 2022). Code owns Header note, Technical quality, Measurements, Not assessed, and Considered and excluded, and every fold. The lead writes Findings and Conclusion. Items are ranked by importance inside each category. Code marks a row `[serious]` only when a configured KB field is present and truthy.

Widgets sit inline next to the claim they support. A gauge shows a value against its cut-off. A strip shows morphology. Diagnosis links render as plain text.

---

## Skills

Prefix skills sit in the system prompt: `case_inputs`, `workers`, `ecg_report`. On demand, `read_skill` loads `default_review`, `comparison` (`compare_sessions`), and `figures` (`describe_figure`). Context notes are in the worker prompt and `case_inputs`. `prompts/sta369_addendum.txt` is not loaded.
