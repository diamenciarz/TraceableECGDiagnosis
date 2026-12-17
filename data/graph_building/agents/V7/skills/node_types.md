---
when: When choosing ECG, Patient, Rule, Diagnosis, or Qualifier nodes, or naming a diagnosis.
tools: []
---

# Nodes, trees, and names

Two evaluators. Put every **computable** fact on ECG / Patient / Rule so the math engine can fire it without tokens. Qualifiers are for the **reasoning agent** that runs after the engine.

A connected subtree is one `propose_tree`. That call patches this lead's one draft, keyed by `node_id`, then tries to commit it. Include every new node in that call. Leave a node out only when you are certain it is already on the graph. The Diagnosis is one of those nodes. A `results_in` end, a `qualifies` host, and every formula name is a `node_id` in this call or a node already on the graph. State `action` on every node: `add` for a node that is not on the graph and not already in the draft, `modify` for a node on the graph or only in the draft. `view_draft` shows every draft node; `remove_from_draft` drops nodes; `discard_draft` clears it.

Write parents before the rule that mixes them. A parent is an intermediate variable: the rule stays a short combination.

```
inferior_st = ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II
older_female = age >= 65 and sex == "F"
rule: inferior_st and older_female  → results_in the diagnosis
```

Encode one condition in that order:

1. Tracing predicates as **ECG** parents.
2. Subject fields as **Patient** leaves, combinations of those fields as **Patient** parents.
3. The **Diagnosis**.
4. A **Rule** that mixes those parents and `results_in` that Diagnosis.
5. Remaining prose as **Qualifiers**. Choose `activation`: `triggered` when the comment applies only after a Rule or another Qualifier, `always` when it should travel with the node. The qualifiers skill has the examples.

Reuse a ledger name when it is the same condition. Add a condition the ledger missed, or a clearer book wording. If the current editions contradict a node already on the graph, delete it. Keep nodes that still match the text.

## Math engine

- **ECG** — tracing feature, a closed-grammar formula over ECG **labels** (no Python eval), or a script when the value needs the waveform or fiducials. `inferior_st` above is a formula ECG node. A script is `write_ecg_script` (read `ecg_scripts` first): per-beat or one value for the recording, computed by the engine. `Name` is the canvas title (`"ST-deviation J-point lead-III"`).
- **Patient** — a subject leaf or a formula over Patient labels. A leaf's **label** is the JSON key (`age`, `sex`, `systolic_blood_pressure`, `chest_pain`). `Name` is the title (`"Age"`). `datatype` is `bool` | `number` | `enum`. An enum leaf also has `allowed_values`, a closed list of distinct short strings (for example `["M","F"]`). A parent such as `older_female` has a formula and no subject key. A missing or uncastable leaf is unknown, not false; Kleene `and`/`or`/`not` decide the parent Rule; `0` and `false` are values.
- **Rule** — formula that mixes ECG parents, Patient parents, and other Rules. This is where a tracing pattern and a subject pattern meet. `Name` e.g. `"Rule Inferior ST and Older Female"`. Boolean or numeric formulas may `results_in` a Diagnosis.
- **Diagnosis** — named condition. Candidate when a Rule fires. Label `rca_occlusion`, Name `"RCA Occlusion"`.

A rule may name several ECG nodes. Prefer the parent form above so the rule reads as one tracing fact and one subject fact.

## Diagnosis names

Use the book's own wording for a condition.

**Name** is book-title capitals:

- Capitalize principal words.
- Keep these lowercase unless they are the first or last word: a, an, the, for, in, of, and, to, with, by, on, at, from.
- Keep the book's acronyms as the book writes them (STEMI, RCA, MI, LBBB).

Examples: `RCA Occlusion`, `Criteria for Type 1 MI`, `ST-Segment Elevation in the Inferior Leads`.

**label** is a unique snake_case id for formulas and edges (`rca_occlusion`). You choose it. One section may name several conditions. A condition does not have to be the section title.

## Reasoning agent (second pass)

Qualifiers are **not** scored. The agent reads `text` plus the payload of the node they qualify (ECG values and indexes, Rule traces, Patient value, Diagnosis math status) and may **overwrite or disable** that node, with a motivation.

A Qualifier is in play when its activation says so. The qualifiers skill is the choice, including when the comment must be `triggered` instead of `always`.

1. `activation=always` and a node it `qualifies` is in play (every Diagnosis and its math tree, fired Rule, true ECG, available Patient, or another active Qualifier), or
2. `activation=triggered` after a **fired Rule** `triggers` it, or
3. `activation=triggered` after another **active Qualifier** `triggers` it. Walk chains in edge order. A triggered Qualifier with no triggers edge is not shown.

Examples that belong on Qualifiers, not Patient/ECG/Rule:

- Anatomy, treatment, guideline disagreements
- “This diagnosis is not possible under these clinical conditions”
- “If T and R look swapped in the delineation indexes, ignore this chain”
- Matching long uploaded notes to a special literature condition

`qualifies` may target **any** node type, including Patient.

If the book has both a formula and prose: the formula (ECG, Patient, or Rule) **and** a Qualifier.
