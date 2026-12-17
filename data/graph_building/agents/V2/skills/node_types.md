# ECG, Patient, Rule, Qualifier

Two evaluators. Put every **computable** fact on ECG / Patient / Rule so the math engine can fire it without tokens. Qualifiers are for the **reasoning agent** that runs after the engine.

Write parents before the rule that mixes them. A parent is an intermediate variable: the rule stays a short combination.

```
inferior_st = ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II
older_female = age >= 65 and sex == "F"
rule: inferior_st and older_female  → results_in the diagnosis
```

## Math engine

- **ECG** — tracing feature, a Python formula over ECG **labels**, or a script when the value needs the waveform or fiducials. `inferior_st` above is a formula ECG node. A script is `define_ecg_script` (read `ecg_scripts` first): per-beat or one value for the recording, computed by the engine. `Name` is the canvas title (`"ST-deviation J-point lead-III"`).
- **Patient** — a subject leaf or a formula over Patient labels. A leaf's **label** is the JSON key (`age`, `sex`, `systolic_blood_pressure`, `chest_pain`). `Name` is the title (`"Age"`). `datatype` is `bool` | `number` | `string`. A parent such as `older_female` has a formula and no subject key. Missing or uncastable leaves fail the parent and the Rule closed.
- **Rule** — formula that mixes ECG parents, Patient parents, and other Rules. This is where a tracing pattern and a subject pattern meet. `Name` e.g. `"Rule Inferior ST and Older Female"`. Boolean or numeric formulas may `results_in` a Diagnosis.
- **Diagnosis** — named condition. Candidate when a Rule fires. Label `rca_occlusion`, Name `"RCA Occlusion"`.

A rule may name several ECG nodes. Prefer the parent form above so the rule reads as one tracing fact and one subject fact.

## Reasoning agent (second pass)

Qualifiers are **not** scored. The agent reads `text` plus the payload of the node they qualify (ECG values and indexes, Rule traces, Patient value, Diagnosis math status) and may **overwrite or disable** that node, with a motivation.

A Qualifier is in play when its activation says so. The qualifiers skill is the choice, including when the comment must be `triggered` instead of `always`.

1. `activation=always` and a node it `qualifies` is in play (every Diagnosis and its math tree, fired Rule, true ECG, available Patient, or another active Qualifier), or
2. `activation=triggered` after a **fired Rule** `triggers` it, or
3. `activation=triggered` after another **active Qualifier** `triggers` it. Walk chains in edge order. A triggered Qualifier with no triggers edge is never shown.

Examples that belong on Qualifiers, not Patient/ECG/Rule:

- Anatomy, treatment, guideline disagreements
- “This diagnosis is not possible under these clinical conditions”
- “If T and R look swapped in the delineation indexes, ignore this chain”
- Matching long uploaded notes to a special literature condition

`qualifies` may target **any** node type, including Patient.

If the book has both a formula and prose: the formula (ECG, Patient, or Rule) **and** a Qualifier.
