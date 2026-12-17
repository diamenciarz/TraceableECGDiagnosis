---
when: When writing Qualifier nodes and their edges.
tools: []
---

# Qualifier extraction

A Qualifier is cited prose for the reasoning agent. It is not scored. Confidence numbers are not invented.

The math engine evaluates ECG formulas, Patient leaves and Patient formulas, and Rule formulas. Anything the book says that cannot be those formulas belongs on a Qualifier, so the reviewer can keep, enable, disable, or restrict a diagnosis after the engine finishes. The application skill says what that review is allowed to do.

## When to use which node

- **ECG** — formula over ECG names in `propose_tree`, or `write_ecg_script` when the value needs the waveform or fiducials (read `ecg_scripts`). Several tracing facts become one ECG parent.
- **Patient** — a subject leaf (`age`, `sex`, `chest_pain`, `systolic_blood_pressure`; id = JSON key) or a formula over Patient names. Age, sex, pain, and blood pressure used as criterion inputs are Patient nodes.
- **Diagnosis** — named condition or occlusion site.
- **Rule** — formula that mixes ECG parents, Patient parents, and other rules (boolean or numeric).
- **Qualifier** — caveats, anatomy, treatment, guideline fights, delineation-mistrust, document-matching conditions, labs **not** in subject.

A cutoff the book writes as a number goes in the formula as that number. A range, an approximation, or no cutoff stays in Qualifier text, in the book's wording. A tautology ECG formula (true on every tracing) is not a criterion; encode the actual test, or put the prose on a Qualifier.

## Formula first

Add a Qualifier only when the information cannot be a formula. When another section restates a rule that is already on the graph, cite that rule with `add_citation` instead of adding a Qualifier.

**Rule formula.** An age- and sex-dependent ST cut-off (for example men over 40 with at least 2 mm ST elevation in V2–V3) belongs in the Rule formula: Patient nodes for `age` and `sex`, the ECG feature for the lead, and the numeric cut-off in the expression. Build that Rule once.

**Restatement.** If a later section repeats the same cut-off in prose, call `add_citation` on that Rule with the new finding ids. Do not add a second Qualifier for the same threshold.

**Still a Qualifier.** "With a paced rhythm, ST-T findings cannot be read reliably" stays a Qualifier: paced rhythm can be a Rule trigger, but limiting how ST-T is interpreted is reviewer judgement (`interpret` / disable on the ST-T diagnoses), not a formula.

A Qualifier qualifies the node the sentence is about. A comment on a measurement qualifies that ECG or Patient node. A comment on whether the condition holds qualifies the Diagnosis.

A caveat the passage applies to several nodes (for example one limitation that holds for both branches of a comparison, or for every rule in a group) is one Qualifier whose `targets` lists each of them. Read the sibling rules and diagnoses the sentence covers before you write it; a Qualifier that names only one branch leaves the others unqualified.

When the passage states a different shape, write that shape.

## Targets, effect, and condition

Every Qualifier states what it changes and how it switches on. Code infers `activation` from `condition` (`triggered` for boolean, `text` for text).

### targets

Node ids the Qualifier affects: an ECG feature, a Rule, or a Diagnosis. Pass `targets` on `propose_tree`. Code writes `qualifies` edges from that list. If you pass outgoing `qualifies` edges instead, code fills `targets` from those edges. The two stay in sync.

### effect

`{"kind": "...", "how": "<one prose line>"}`. The line is for the reasoning worker; code does not apply it.

- `adjust_input` — change how an ECG or Patient input is read
- `override_result` — change a Rule result
- `enable_dx` — allow a diagnosis the engine did not fire
- `disable_dx` — leave a diagnosis undetermined
- `interpret` — mention a cause or reading without changing scored truth

### condition

**boolean** — `{"type": "boolean", "trigger": ["Node_Id"]}`. The comment applies when those nodes are true in graph state: an ECG feature, a Patient node, a Rule result, or a Diagnosis status. Code writes `triggers` edges from that list.

**text** — `{"type": "text", "text": "<prose>"}`. The condition needs judgement or patient-context documents that are not stored on a Patient node.

A child Qualifier may trigger on a parent's judged text fact: `{"type": "boolean", "trigger": ["Q_parent"]}` when the child matters solely after that parent applies. Otherwise write one Qualifier.

Examples:

- Paced rhythm already encoded as a Rule, limiting ST-T reading: boolean trigger `Paced_Rhythm_Rule`, effect `disable_dx` on the ST-T diagnoses.
- Low voltage that may be body habitus or effusion: text condition, effect `interpret` on `Low_QRS_Voltage`.
- "If inferior ST is present, also watch for AV block": boolean trigger from the inferior-ST Rule, effect on the AV-block diagnosis.
- "When the shock rule is true, do not use this ST cutoff": boolean trigger from the shock Rule.

## Edges

In `propose_tree`:

- Qualifier `-qualifies->` ECG, Patient, Rule, Diagnosis, or Qualifier: `targets`, or `outgoing: [{to, relationship: "qualifies"}]`
- ECG, Patient, Rule, Diagnosis, or a text-condition Qualifier `-triggers->` a boolean Qualifier: `condition.trigger`, or `incoming: [{from, relationship: "triggers"}]`

## Fields

| Field | Who reads it | How to write it |
|---|---|---|
| `text` | Reasoning agent | Caveat, exclusion, or the condition under which to enable or disable a node. |
| `targets` | Graph + reasoning agent | ECG, Rule, or Diagnosis ids this Qualifier affects. |
| `effect` | Reasoning agent | `{kind, how}` as above. |
| `condition` | Graph walk + reasoning agent | boolean `{type, trigger}` or text `{type, text}`. |
| `description` | Human | Simpler wording than `text`. |
| `findings` | Node history | Finding ids from `ask_sections`. Code expands to quote spans. |
