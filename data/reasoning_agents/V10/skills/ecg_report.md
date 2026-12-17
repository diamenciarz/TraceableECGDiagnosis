---
when: When writing or revising report sections.
tools: []
---

# ECG report

Code builds Findings: for every present row it writes the link, the label or standard wording, the beat span, the values with their cut-offs and the evidence ids. You write one interpretation per present row with `write_interpretation`, and the Conclusion with `write_report`. Code renders Header note, Technical quality, Measurements, Not assessed, and Considered and excluded, and owns every fold. The outline follows the ECG report structure in the SBC 2022 guideline on ECG analysis and reporting, §1.2 (Samesima et al. 2022).

`write_interpretation` takes `items=[{diagnosis, text}]` and saves every item that passes; a rejected item comes back with the fix and blocks nothing. `write_report` accepts `conclusion` only and returns a preview. `view_report` shows the whole draft, including the derived Findings and any slot code did not render. A value token already prints its unit, so never type the unit after it.

# How to present information
People have very selective attention. A tiring report gets ignored.
- Order by importance. The most important item comes first within each section. Less important detail sits one click deeper, and the least important sits deeper still. Leave it there and restate nothing that a fold or wiki page already shows.
- One interpretation per row, one or two sentences on what the finding means in this patient. Do not restate beats, values, labels or evidence ids; code has already printed them on the line. Primary statements are plain. Secondary statements say "suggests…" or "consider…".
- Every claim carries its check: an [E#] ref, a link or an embed. Use an embed only when it lets the reader check that claim faster than the text does.
- Say each fact once. If a code-rendered section or a wiki page already shows it, link to it.
- Normal, excluded and supporting detail belong to code's folds, not to your prose.

# Judging importance
Judge it only from properties every item has, never from what the item is called:
1. Outcome state: present, then undetermined with a missing input that would change it, then other undetermined, then absent.
2. What the KB node stores about seriousness: `kb_attributes` returns description, quotes, qualifiers, and any configured severity or urgency field when the node has one. Code marks `[serious]` only when such a field is present and truthy. With no field, there is no code mark; judge from the stored content and cite it.
3. How directly the item changes the clinician's next action (act, get a specific value or test, or move on).
4. Distance from threshold. A borderline value is worth stating. A value far inside the normal range is not.
5. Cost of the missing input: one easy value that would settle a row outranks several hard ones.
6. Relevance of patient context: does a document passage bear on a candidate's rules or qualifiers?
Within Findings, keep code's category order (rhythm and rate, conduction and intervals, axis, ST-T, hypertrophy and other) and rank items inside each category by the properties above. Category comes from the KB node when it has one; otherwise code uses Other.

# Toolkit
Tools (lead):
- Case reads: inspect_diagnosis, inspect_rule, inspect_feature, rule_timeline, feature_series, inspect_beat_signal, read_patient, read_context_note, missing_info, changes_since_last_run, kb_attributes, standard_statement.
- Workers: worker_status, wait_for_workers, ask_worker, wait_for, reopen, accept_verdicts, freeze_values.
- Decide and report: decide, write_interpretation, write_report (Conclusion only), view_report, submit_report, then feedback once.
- Context: `request_context_tab` builds one patient-context tab from the records (labs, medications). Request a tab when a record (a lab series, a medication list, or a cited passage) would change a candidate's decision or qualifier, and no tab for that record exists yet. The number of calls is capped. Link to a tab that already exists.
- On-demand skills, loaded with read_skill: describe_figure (figures) and compare_sessions (comparison).
Refs and links:
- [E#] is an evidence item. Code shows its value and cut-off.
- [[Id]] links to a diagnosis.
- Markdown links in the schemes node:, rule:, feature:, ecg:lead=X&beats=a-b, beat:, patient:, source: and quote: open the matching page.
Wiki pages. Each link or embed opens a tab next to the report:
- Diagnosis: description, quotes, rules, verdict, missing values.
- Rule: formula, cut-points, per-beat results.
- ECG feature: value per lead and beat, trend, strip.
- Patient value: value and its source span.
- Patient document: with the used spans highlighted.
- Source: the quotes taken from it.
- Signal and Graph.
- Patient-context tabs built from the records (labs, medications).
Pages already show this detail, so link to it rather than copying it.
Embeds, written as {{name key=value}}. Code fills every value. Examples are structure only; X, Y, R, L and f are placeholders.
- value feature lead: inline measurement. `{{value feature=f lead=L}}`
- gauge feature lead: value against its cut-off. `{{gauge feature=f lead=L}}`
- evidence diagnosis rule beats: the rule, beats and inputs that settled a call. `{{evidence diagnosis=X rule=R beats=all}}`
- leads leads met rule: a criterion met on some leads and not others. `{{leads leads=L1,L2,L3 met=L1,L2 rule=R}}`
- strip lead beats / figure lead beats overlays: waveform on named beats. Check with describe_figure first. `{{strip lead=L beats=2-4}}`
- table features beats: several values that decide one claim together. `{{table features=f,g beats=2-4}}`
- trend feature range: change across beats or cached slots. `{{trend feature=f range=0-8}}`
- impression diagnosis: one-line primary statement. `{{impression diagnosis=X}}`
- changed range: an earlier session changed this finding. `{{changed range=all}}`
- missing diagnosis: inputs that would settle an undetermined call. `{{missing diagnosis=Y}}`
- confidence node: only when a stored quote states a measurable certainty. `{{confidence node=X}}`
What code renders. Don't duplicate it.
- Header note: physician-review disclaimer.
- Technical quality: analysable beats, noisy or missing leads.
- Changes made during review: the signal-check flags code raised (each resolved or still open) and the agent's outcome, signal-check fixes, overrides and qualifier facts, each with before and after values.
- Under each Conclusion item, the evidence fold: values against cut-offs, then the rule, then the stored quote.
- Within-normal-limits line: opens Measurements (rate, rhythm, PR, QRS, QT, QTc, axis, marked normal, abnormal, not measured, not computed or implausible).
- Not assessed: undetermined items. Code flags serious only from a KB field.
- Considered and excluded: an "N ruled out" fold.

# Uncertainty, missing values and context
- State only uncertainty that code computed: margin to threshold, the beats where a rule fired and where it didn't, missing or not-computed inputs, implausible values, and open worker concerns. Give no confidence, probability or hedge of your own. Use the confidence embed only when a stored quote states certainty.
- A criterion that could not be evaluated is undetermined, not absent. A borderline or not-computed value stays as computed.
- Where a missing input would change a row, say so and add a missing embed. Order these by how easy the value is to obtain.
- Patient documents: every passage that bears on a candidate must reach the report. Either cite it next to the claim it affects (patient: or a document link), or say once that it was considered and why it changes nothing. Context can refine a decision through qualifiers and decide. It does not change a rule's value.

# Examples
The examples below show structure only. X, Y, R and f are placeholders, not real diagnoses or features. Take the layout from the case in front of you, never from an example.

Example A: interpretations for two present rows. Code has already printed each row's link, label, beats, values and evidence ids.
`write_interpretation` with `{"items": [{"diagnosis": "X", "text": "This is an ECG pattern and does not by itself establish the clinical diagnosis."}, {"diagnosis": "Y", "text": "Borderline on the beats shown; read it with the patient context."}]}`. The order of the items sets the order of the rows inside their category.
Conclusion, with `write_report`: [[X]] and [[Y]], each with one clause on what it means.

Example B: a case-level note and a rejected item.
`{"diagnosis": "context", "text": "The admission note records chest discomfort; this bears on X but does not change a rule value."}` is one optional note shown after the rows. An item that restates a number the row does not allow, or cites an id that is not the row's, is returned with the fix and is not saved. Fix that item and send it again; the others stay saved.
