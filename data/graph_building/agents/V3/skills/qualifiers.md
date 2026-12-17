# Qualifier extraction

A Qualifier is cited prose for the reasoning agent. It is not scored. Do not invent confidence numbers.

The math engine evaluates ECG formulas, Patient leaves and Patient formulas, and Rule formulas. Anything the book says that cannot be those formulas belongs on a Qualifier, so the reviewer can keep, enable, disable, or restrict a diagnosis after the engine finishes. The application skill says what that review is allowed to do.

## When to use which node

- **ECG** — formula over ECG names, or `define_ecg_script` when the value needs the waveform or fiducials (read `ecg_scripts`). Several tracing facts become one ECG parent.
- **Patient** — a subject leaf (`age`, `sex`, `chest_pain`, `systolic_blood_pressure`; id = JSON key) or a formula over Patient names.
- **Diagnosis** — named condition or occlusion site.
- **Rule** — formula that mixes ECG parents, Patient parents, and other rules (boolean or numeric).
- **Qualifier** — caveats, anatomy, treatment, guideline fights, delineation-mistrust, document-matching conditions, labs **not** in subject.

A cutoff the book writes as a number goes in the formula as that number. A range, an approximation, or no cutoff stays in Qualifier text, in the book's wording.

A Qualifier qualifies the node the sentence is about. A comment on a measurement qualifies that ECG or Patient node. A comment on whether the condition holds qualifies the Diagnosis. A comment that applies only after a rule is `triggered` by that rule.

When the passage states a different shape, write that shape.

Never invent a tautology ECG formula. Never put age, sex, pain, or blood pressure on a Qualifier when they are criterion inputs. Those are Patient nodes.

## Activation

`activation` is required on every Qualifier. It is `always` or `triggered`. The reviewer does not turn a Qualifier on. A fixed walk does, before the reviewer sees the case.

Do not leave every Qualifier as `always`. A conditional sentence stored as always is shown on every review of that node, including recordings where the condition is false.

### always

Show this text whenever a node it qualifies is already in the case.

In the case: every Diagnosis, fired or not, and that diagnosis's Rules and their ECG and Patient inputs; ECG nodes the engine found true; Patient nodes that have a value; Rules the engine fired; and Qualifiers already active.

Use always for a comment that should travel with that node whenever the reviewer is looking at it. That includes a diagnosis that did not fire, so the reviewer can still enable it. Standing anatomy, a delineation warning on a feature, and a document-matching hint are always.

Call `link_qualifier` to that node. An always Qualifier with no qualifies edge is never shown.

### triggered

Show this text only after a condition the engine, or another Qualifier, has already established.

The condition is a triggers edge from a Rule the engine fired, or from a Qualifier that is already active. Define the node with `activation` `triggered`, then call `trigger_qualifier`. The tool rejects a triggers edge onto an always Qualifier.

Use triggered when the book states the comment only under a condition:

- "If inferior ST is present, also watch for AV block." The AV-block comment is triggered by the inferior-ST Rule. It should not appear on a tracing where that rule did not fire.
- "Only after the proximal-RCA caveat: consider pacing if output is low." The pacing comment is triggered by the proximal-RCA Qualifier, which is itself triggered by the RCA Rule. Follow the chain. Do not flatten it into one always Qualifier.
- "When the shock rule is true, do not use this ST cutoff." Trigger the comment from the shock Rule.

Also `link_qualifier` the comment to the node the reviewer may change. The triggers edge says when the text appears. The qualifies edge says what it is about. One Qualifier can have both.

A triggered Qualifier with no triggers edge is never shown. `validate_graph` flags it. Do not switch it to always just to silence the flag.

### What cannot be a trigger

A trigger source is only a Rule or a Qualifier. An ECG node, a Patient node, or a Diagnosis cannot trigger a Qualifier.

If the condition is something the engine cannot compute (a clinical impression, a scanned note, a doubt about one delineation), do not invent a trigger. Write an always Qualifier on the diagnosis or feature, and put the condition in `text`. A triggered Qualifier cannot fire from a fact that is not a Rule result or an active Qualifier.

If the condition can be a formula, encode that Rule and use triggered. That is the case agents skip when they mark every comment always.

## Edges

- `link_qualifier` → Qualifier `-qualifies->` ECG, Patient, Rule, Diagnosis, or Qualifier
- `trigger_qualifier` → Rule or Qualifier `-triggers->` Qualifier with `activation` triggered

## Fields

| Field | Who reads it | How to write it |
|---|---|---|
| `text` | Reasoning agent | Caveat, exclusion, or the condition under which to enable or disable a node. |
| `activation` | The walk before the reviewer | `always` or `triggered`, as above. |
| `description` | Human | Simpler wording than `text`. |
| `quote` | Node history | Span reference from `quote(section_id, start, end)`, or a list of them. |
| `sources` | Citation | Pass `["-1"]` only for builtin ECG. Literature ids come from quote keys. |
