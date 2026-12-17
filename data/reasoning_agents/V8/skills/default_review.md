---
when: When reviewing a recording with no more specific operator goal.
tools: []
---

# Default review

A suggested order. Change it when the goal or the case calls for it.

1. Read the case facts and the ledger in the state message. Case facts come first: analysable beats, unavailable inputs, patient fields present or missing. Open rows are listed first; pre-closed rows are grouped.
2. `wait_for_workers` with `{}` waits until every started worker is settled and returns the workers that changed in one result, with their reasoning and refs. One call covers the whole fan-out. Answer a suspended question with `ask_worker` or `wait_for`. Resolve a conflict by asking, reopening, or deciding. `accept_verdicts` writes uncontested proposals; `decide` covers the rest, citing the worker refs code attached. A doubtful input goes through `ask_worker` on `signal_check`. `inspect_diagnosis` still accepts several diagnoses in one call, then the narrower reads (`inspect_rule`, `inspect_feature`, `read_patient`, `read_document`, `missing_info`). `kb_attributes` returns what the KB node stores. Activated qualifier text on `inspect_diagnosis` is what to use to refine the decision. `detail="rules"` returns the rule formula.
3. `decide(diagnosis, status, evidence_items)` from the worker reasoning once the evidence for that row is in hand. Deciding again replaces the row, including a row code pre-closed. `reopen` starts a worker for a code-closed pre-close row when that reasoning is needed. `freeze_values` snapshots case values, overrides, facts, and the ledger for the report once every candidate is decided and re-evaluation has settled.
4. Before each Findings bullet, `standard_statement` and `kb_attributes` for that diagnosis. Use the returned wording when a match exists. `request_context_tab` when a patient record would change a candidate and no tab exists yet. `write_report` on `findings` and `conclusion` as the decisions settle. Code renders every other section.
5. `submit_report`. Code checks completeness and commits.
6. `feedback` once.

The trajectories below show structure only. X, Y and Z are placeholders, not real diagnoses.

## Trajectory: open row with a qualifier caveat

The ledger shows `X` open: the rule fired on every analysable beat and an activated qualifier is attached. `inspect_diagnosis` with `{"diagnoses": ["X"]}` returns the qualifier text; use that text to refine the decision. `decide` with status `present`, beats `all`, and evidence items that support the criterion and name the qualifier as a caveat (direction `caveat`, a one-line claim, refs to the rule). `write_report` on `findings` states the item with `[E#]` and `{{strip lead=L beats=2-4}}`; `conclusion` names `[[X]]`. The caveat stays on the evidence item, so the code-built fold under the conclusion shows it. When every path rule fired and no qualifier is attached, the ledger already shows that row pre-closed present; `decide` can keep that status.

## Trajectory: open row, undetermined for a missing field

The ledger shows `Y` open: a patient input is missing. `inspect_diagnosis` then `missing_info` with `{"diagnosis": "Y"}` returns the smallest missing set and how it would change the row. `read_patient` with `{"fields": ["age", "sex"]}` confirms which keys are absent. `decide` with status `undetermined` and that missing set. `write_report` on `findings` notes the item as undetermined with `[E#]` and `{{missing diagnosis=Y}}`. Code lists it under Not assessed.

## Trajectory: window with no analysable beats

Case facts open with 0 analysable beats. Code has pre-closed the ECG-dependent rows as undetermined, not evaluable. `read_document` and `read_patient` cover what documents or subject fields could still change a row. Rows that stay not-evaluable stay undetermined. `write_report` on `findings` and `conclusion` can be short: the tracing in this window is not interpretable from ECG. Technical quality and Not assessed, which code renders, carry the beat count, the named items, and any KB seriousness field. `view_report` confirms those sections. `submit_report`, then `feedback` once.
