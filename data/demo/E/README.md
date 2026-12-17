# Demo patient E (Run 12 fixture; signal is LUDB 33 rescaled, not LUDB 55)

The committed `signal.npy` is LUDB record 33 with each lead scaled (and offset) by its own
constants. It is not LUDB record 55, although the documents below describe record 55
(54 F, left anterior hemiblock, anterior STEMI, posterior wall, scar). The ludb/55-based record
is `demo/E55` in `data/datasets/demo` (see `data/demo/README.md`). This folder stays frozen.

Read-only fixture for the Thursday demo. Synthetic patient (no real person). Loaded into the
app stores with **zero model calls**.

| Field | Value |
| --- | --- |
| **Commit** | `7030be6d1f53e6117d73869c04112a8a003064a5` (master after #295) |
| **Agent** | V8 |
| **KB path** | `data/graph_building/runs/run_20261028_175641_sex_enum/Graph.graphml` |
| **KB file sha256** | `86d01690212355bc009861ec0a67c00cdd8ea492d5544a099e9d3c4d3985edc7` |
| **kb_hash** | `kb1:68531e4f7f391e9a` |
| **Mapping cost** | $0.021940 |
| **Reasoning cost** | $1.199482 |
| **Total (Run 12)** | $1.221422 |
| **Reasoning run id** | `run_20261028_175641_sex_enum/uploaded/Demo_patient_E/ecg_2026-11-02_1144-run-d4cd9032/V8` |
| **Accept pick** | `days_since_prior_mi` = 24 (reinfarction path) |

Same stamp values live in `meta.json`. The sex-enum KB folder is **not** committed; build it with
`python -m kb.make_sex_enum_kb` (see `data/demo/README.md`).

## Layout

```
data/demo/E/
  README.md
  meta.json
  patient_entry.json
  uploaded/          → copied into data/uploaded/
    Demo_patient_E/ecg_2026-11-02_1144/{signal.npy,label.json,context.txt,…}
    documents/demo-e-0*.txt
  generated/         → copied into data/generated/
    mapping_reviews/Demo_patient_E/{snapshot,picks,draft,stage}.json
    patient_assignment_cache/*.json
    context_tabs_cache/Demo_patient_E.json
    reasoning_runs/…/V8/{report.json,report.md,workers/…,…}
```

## How to load

1. Build the sex-enum KB if needed: `python -m kb.make_sex_enum_kb`
2. Load the fixture (no LLM, `API_KEY` may be unset):

```bash
python -m ecgpipeline demo load-e --kb run_20261028_175641_sex_enum/Graph.graphml
```

The loader refuses when the active KB’s `kb_hash` is not `kb1:68531e4f7f391e9a`.

## Faithful re-key

`context.txt` is Run 12's text, `age: 54` and `sex: F`. The evidence is `snapshot.json`
`documents[6]`, the three `context.txt` spans in the assignment (0–7 twice, and 8–14), and
the V8 `run_scope.json` patient values (`age` 54, `sex` F). `context.txt.original` stays
`age: 58` and `sex: M`. The 58/M text that was committed came from the STA-342 capture bug.

The assignment file is `patient_assignment_cache/ck1_d992d329b5ec1cf4.json`. Its inputs were
recomputed with the real key function on this head: context hash `ch1:1a68d246a7df6f7d` from
the restored documents, prompt version V2, and model `openai/gpt-6-luna`. Assignments and
records are the Run 12 bytes. An earlier name, `ck1_bdf7af2f99763083`, is those same inputs
with prompt version V1. This head's patient-values default is V2, so the file uses the V2
key. Nothing was re-bought and no paid call was made. The cached patient-values output was
produced by mapping prompt V1 (Run 12, 2026-11-05) and re-keyed under V2, which is the version
this code looks up. Stan accepted that.

## What was excluded

Lead `messages.json`, `execution_log.jsonl`, `run_log.jsonl`, `cost.jsonl`, and every worker
`messages.jsonl` / `thread.json` are not committed (large transcripts that can embed tool
payloads). Run 12’s `state/` folder was not captured before the sandbox was removed; the
submitted `report.json` / `report.md` plus the worker index and event logs are enough to open
the report in the app.
