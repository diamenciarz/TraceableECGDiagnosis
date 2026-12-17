# Delineation experiments

Compare knowledge-graph **math-engine** diagnoses on LUDB when the same
recording is delineated different ways. There is no reasoning agent / LLM in
this path.

Code: `src/evaluation/delineation_experiments.py`. Notebook:
`notebooks/evaluation/Delineation_Experiments.ipynb`. Delineators:
OpenEcg (the only default, in the app, the demo, and evaluation),
NeurokitDwt, NeurokitProminence, and
GroundTruthLudb (`src/delineation/delineation_models/GROUND_TRUTH_LUDB.md`).
The shared NeuroKit pipeline lives in `neurokit_base.py`
(`NEUROKIT_BASE.md`) and is not a selectable strategy.

**Q and S are derived, not human-annotated.** LUDB marks P, QRS (onset / R /
offset), and T. GroundTruthLudb places Q at the lowest NeuroKit-cleaned sample
inside the human QRS before R, and S at the lowest sample after R. Features
and rules that use Q or S are **semi-ground-truth** even when the condition is
`GT` (`offset_ms=0`).

## What is measured

For each `(record, condition)` the pipeline is:

1. Delineate with the condition’s engine.
2. Run `AnomalyDetector.evaluate_rules` on that delineation (`include_trace=True`).
3. Write the fired Diagnosis nodes, the rules that produced them, and the LUDB
   report text **before any mapping**.

Matching graph node names to LUDB strings is a later, editable CSV step.
Rescoring never re-runs delineation or rules.

## Layout

```
data/evaluation/delineation_experiments/
  diagnosis_mapping.csv          # hand mapping (template committed)
  <run_id>/
    config.json
    results.jsonl                # one line per record × condition
    summary.txt
    distinct_labels.json         # optional dump for filling the CSV
    scores.json                  # written by the scorer
```

`run_id` is an experiment folder name (timestamp or a short label). It is not
the GraphML run id.

## Config

The offset loop and NeurokitProminence are not live arms. `python -m evaluation.delineation_experiments run` refuses. Historical `results.jsonl` folders can still be scored and dumped. New comparisons use the es2 arms `GroundTruthLudb`, `NeurokitDwt`, and `OpenEcg`.

`restrict_to_annotated=True` (default) keeps, **for every condition**, only
beats that fall inside LUDB’s annotated stretch of that strip: the half-open
sample span covering the human P/QRS/T marks in that record’s `label.json`
(union across leads). Edge beats NeuroKit finds outside that span are dropped
before rules run, so beat counts are comparable across GT and NeuroKit.
Pass `restrict_to_annotated=False` or `--no-restrict-to-annotated` to score
the full 10 s. The flag is written to `config.json`.

## `results.jsonl` line

```json
{
  "record_id": "21",
  "condition": "GT",
  "delineator": "GroundTruthLudb",
  "seed": 0,
  "offset_ms": 0.0,
  "graph_run_path": ".../run_20261012_234540_V2_424-nodes",
  "n_beats": 10,
  "elapsed_s": 1.23,
  "error": null,
  "restrict_to_annotated": true,
  "annotated_span": [641, 4003],
  "resulting_diagnoses": ["anterior_STEMI"],
  "satisfied_rules": ["..."],
  "fired_diagnoses": [
    {
      "name": "anterior_STEMI",
      "node": {"Name": "...", "type": "Diagnosis"},
      "rules": [
        {
          "rule_name": "...",
          "formula": "...",
          "value": true,
          "beat_ids": [3, 4],
          "indexes": {"kind": "points", "points": [], "ranges": []},
          "triggered_symptoms": []
        }
      ]
    }
  ],
  "ludb_diagnoses": [{"id": "...", "label": "STEMI: anterior wall", "group": "Ischemia"}],
  "ludb_by_group": {"Ischemia": ["STEMI: anterior wall"]},
  "subject": {"age": "51", "sex": "F"}
}
```

`triggered_symptoms` is the math-engine trace: ECG node names, formulas, and
the feature values used on the beats that joined the rule.

## Mapping CSV

Template: `data/evaluation/delineation_experiments/diagnosis_mapping.csv`

Columns: `node_name`, `ludb_label`, `ludb_group`, `notes`, `checked`.

The CSV is pre-filled with every Diagnosis node id from the graph run (empty
`ludb_label`, `checked=0`). Fill `ludb_label` by hand and set `checked=1` when
the pair is ready to score. `python -m evaluation.delineation_experiments dump-labels --run-id …`
writes every distinct fired graph node and every LUDB label seen in that run.

- One row per `(graph node, LUDB string)` pair. A node may claim several labels;
  several nodes may claim the same label (predicted-positive if **any** of them
  fired).
- Empty `node_name` or `ludb_label` rows are ignored.
- Scoring uses **only** rows with `checked=1`. Unchecked or `checked=0` rows
  stay in the file for the mapping workflow and do not enter TP/FP/FN.

This mapping is independent of `ludb_eval.DIAGNOSIS_TO_LUDB` (that dict is tied
to an older GraphML). Keep them separate.

## Scoring

```
python -m evaluation.delineation_experiments score --run-id <id>
```

Record-level multi-label, **per LUDB label** that appears as a `ludb_label` in
the mapping (the labels some mapped node can produce):

- GT positive: that string is in the record’s `label.json` diagnoses.
- Predicted positive: a fired Diagnosis node maps onto that string.

Then per label: TP / FP / FN / TN, sensitivity `TP/(TP+FN)`, PPV `TP/(TP+FP)`,
F1. Macro F1 is the unweighted mean of defined per-label F1 values (labels with
no GT and no predictions, or with undefined PPV/sensitivity, are omitted from
the mean; `n_labels_with_f1` says how many entered it).

LUDB labels that occur in the run but are not in the mapping are listed as
`uncovered_labels` and are not scored.

Rescoring reads `results.jsonl` + the CSV only.

## CLI / notebook

From the repo root (venv active, `src` on `PYTHONPATH`):

```
python -m evaluation.delineation_experiments dump-labels --run-id 20261014_gt
python -m evaluation.delineation_experiments score --run-id 20261014_gt
```

`run` refuses. It does not delineate, and it does not take offsets or Prominence.
`score` and `dump-labels` still read a historical folder. The notebook does not
call `run_experiment` or `expand_conditions`.

## Honesty

Raw jsonl is the scientific record. Do not drop unmapped fired nodes from it.
The mapping is allowed to be incomplete; uncovered LUDB text stays visible.

Q- and S-based ECG features under GroundTruthLudb are semi-ground-truth: those
points are argmin inside the human QRS, not LUDB annotations. P, R, T and the
QRS onset/offset remain human (plus optional `offset_ms` jitter).

`.gitignore` ignores `data/evaluation/*` except
`data/evaluation/delineation_experiments/` (the mapping CSV and run folders
`config.json`, `results.jsonl`, `summary.txt` are tracked).
