# Evaluation datasets

Notebooks that download a **chosen subset** of LUDB, STAFF III, and PTB-XL, convert each record to `.npy` plus a JSON_Interface label file, and score delineation / graph diagnoses under an honesty protocol (overlap-only mapping; PTB-XL MI ≠ STEMI).

Code lives in this monorepo: `src/evaluation/` (`common.py`, `ludb_eval.py`, `staff_eval.py`, `ptbxl_eval.py`, …) plus delineation / symptom detection under `src/delineation/` and `src/symptom_detection/`. Notebooks: `notebooks/evaluation/`. Thesis inventory: `thesis/Evaluation.md`.

Run notebooks from the **ECGPipeline** repo root (or from `notebooks/evaluation/`). **Already-processed** `signals/{id}.npy` + `labels/{id}.json` pairs are skipped — the notebooks do not re-fetch those waveforms.

```
data/evaluation/
  catalogs/               # tiny metadata (kept)
  processed/<dataset>/
    signals/*.npy         # (n_leads, n_samples) float64
    labels/*.json         # JSON_Interface (fs, channels, labels)
    figures/
    index.csv
  delineation_experiments/  # mapping CSV + run folders (tracked)
  raw/<dataset>/          # ephemeral WFDB; deleted after a successful convert
```

STAFF III recordings that you have not converted yet stay compressed in `data/staff_III`. When `Download_STAFF_III.ipynb` converts a record from that cache, it **deletes that record's WFDB** so the cache shrinks. If the file is not in the cache, it is downloaded temporarily, converted, and discarded.

| Notebook | Why it is in the thesis | Labels |
|---|---|---|
| `Download_LUDB.ipynb` | Gold-standard P/QRS/T on every lead + diagnoses | Multi-label diagnoses + per-lead bounds |
| `Download_STAFF_III.ipynb` | Balloon occlusion in LAD/RCA/LCX/LM | Phase, artery, D0/D1/D2, `.event` marks |
| `Download_PTB_XL.ipynb` | ~21k records, NORM vs disease, sex, folds | SCP-ECG codes, super/subclasses |
| `DisplayDownloaded.ipynb` | Coverage vs each catalogue | — |
| `Evaluate_STAFF_III.ipynb` | Graph rules vs balloon-up / artery | `src/evaluation/staff_eval.py` + `evaluate_recording()` |
| `Evaluate_LUDB.ipynb` | Delineator vs P/QRS/T + graph vs overlapping diagnoses | `src/evaluation/ludb_eval.py` + `evaluate_recording()` |
| `Delineation_Experiments.ipynb` | Same graph, math engine only, under GT / GT+offset / NeuroKit delineators | `src/evaluation/delineation_experiments.py` |
| `Evaluate_PTB_XL.ipynb` | Graph vs SCP-ECG labels (no fiducials; MI ≠ STEMI) | `src/evaluation/ptbxl_eval.py` + `evaluate_recording()` |
| `Cutting.ipynb` | Cut a processed STAFF window for the viewer / scoring | — |

Current evaluation direction: known-diagnosis checks and an evaluation panel, not numeric scores. See `../specs/evaluation_panel.md`.

The notebooks above remain runnable. Their numeric scoring strategies are archived:

- STAFF III, LUDB and PTB-XL strategies (long and short): `../archive/evaluation/`
- Delineation-swap experiment (still current): `DELINEATION_EXPERIMENTS.md`

Archived sibling layout notes: `REPO_README.md` (retargeted to this monorepo).

STAFF III spreadsheet parsing needs `openpyxl`.

## Dataset migration order

`ecgpipeline datasets migrate --apply` moves LUDB, PTB-XL, and STAFF III out of `data/uploaded` into `data/datasets/<dataset>/records/<id>`. Offline evaluation readers and writers in this repo now use that layout (`evaluation.record_storage`, `load_processed_record`, download notebooks, and the evaluation scripts). Running the real apply on the production tree is still Stan's operator step; see `../runbooks/dataset-migration.md`.

The KB-builder example ECG (`signal_utils.load_default_signal`, `load_example_ecg`) reads `data/datasets/ptb_xl/records/00400_hr` first, then the uploaded copy when it is still present.

Plots are Plotly. One-liners after convert:

```python
C.plot_ludb_record("1", PROC_DIR)
C.plot_staff_record("039c", PROC_DIR)
C.plot_ptbxl_record("00400_hr", PROC_DIR)
```
