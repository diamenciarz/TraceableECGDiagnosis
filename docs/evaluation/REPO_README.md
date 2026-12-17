# Evaluation (monorepo layout)

Thesis pipeline for downloading ECG datasets, converting them to a common processed format, and evaluating the knowledge-graph detector on LUDB, STAFF III, and PTB-XL under an honesty protocol.

Delineation and ECG features are implemented in this same codebase (`src/delineation/`, `src/symptom_detection/`), not in a sibling `Graph_Visualizer` checkout. Dataset helpers and scorers live in `src/evaluation/`.

## Layout

```
notebooks/evaluation/   download + Evaluate_*.ipynb
src/evaluation/         common.py, ludb_eval.py, staff_eval.py, ptbxl_eval.py, …
data/evaluation/        catalogs, processed .npy + labels/*.json
data/staff_III/         local WFDB cache (not committed)
thesis/Evaluation.md    mechanism inventory
docs/evaluation/        this folder (strategy notes + operator README)
```

See `docs/evaluation/README.md` for dataset notebooks.

## Setup

From the ECGPipeline repo root (editable install; see `STARTUP.md`):

```
pip install -e .
```

Knowledge graphs are runs under `data/graph_building/runs/` (built by `data/graph_building/agents/V4` in this monorepo). Old sibling checkouts (`Graph_Visualizer`, `LangChain`, `ECG_Expert_System_Evaluation`, `markdown/`) are archives.

Run notebooks from the repo root or from `notebooks/evaluation/`.
