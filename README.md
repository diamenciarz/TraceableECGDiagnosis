# TraceableECGDiagnosis

**Rule-based Heart Disease Diagnosis System Grounded by Medical Literature**

Code for the master's thesis of the same title (Maastricht University). LLM agents turn
cardiology literature into an executable, quote-backed knowledge base (KB); a 12-lead ECG
delineation and math-rule engine evaluates that KB on a recording and returns ranked,
explainable diagnoses whose every rule traces back to a verbatim sentence in its source.

## Quick start

Requires Python 3.12+ and Node.js 20+.

~~~bash
# 1. Clone
git clone https://github.com/diamenciarz/TraceableECGDiagnosis.git
cd TraceableECGDiagnosis

# 2. Python environment
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# 3. (Optional) LLM access for the agent phases: put your OpenRouter key in .env
cp .env.example .env                 # then set API_KEY=...

# 4. Run the tests
python -m pytest tests

# 5. Start the viewer: API on http://127.0.0.1:8000, UI on http://localhost:5173
python -m ecgpipeline viewer
cd apps/viewer && npm ci && npm run dev      # second terminal

# 6. Example signals are already in data/datasets/; fetch more from PhysioNet
python scripts/download_datasets.py all --n 5
python scripts/download_datasets.py ludb --all-records
~~~

Production build of the UI: `cd apps/viewer && npm run build` (output in `apps/viewer/dist/`).

## Architecture: four phases

| Phase | What it does | Code | Entry point |
|---|---|---|---|
| 1. Literature | Verbatim two-pass extraction of each source from its PDF text layer (pdfplumber, not OCR) into addressable sections | `src/literature/` | `python -m ecgpipeline documents build` |
| 2. Knowledge base | A lead agent plus section workers (LangChain / LangGraph) build a GraphML KB of diagnoses, rules, ECG features, patient facts and qualifiers; every node carries an exact-substring quote and provenance | `src/graph_building/`, `src/kb/`, `src/agent_harness/`, `data/graph_building/agents/` | `python -m ecgpipeline agents run <version>` |
| 3. Diagnosis | 12-lead delineation (OpenECG by default, NeuroKit2 as an alternative), deterministic Kleene-logic rule evaluation at zero token cost, optional LLM mapping of patient documents and post-math reasoning, full run records | `src/delineation/`, `src/symptom_detection/`, `src/mapping/`, `src/reasoning/`, `src/run_records/`, `src/app/`, `apps/viewer/` | `python -m ecgpipeline viewer` + `npm run dev` |
| 4. Evaluation | Label conversion, scoring and repeatability on LUDB, STAFF III and PTB-XL | `src/evaluation/` | `python -m ecgpipeline repeatability <run_a> <run_b>` |

LLM calls go through OpenRouter or any local OpenAI-compatible server (e.g. Ollama), selectable in the viewer.
Agent packages are versioned folders (`data/*_agents/V*`, `data/graph_building/agents/V*`) registered in `agent_versions.json`.

## Repository layout

~~~text
src/                 Python package (ecgpipeline CLI, app API, phases 1-4)
apps/viewer/         React + Vite operator UI
data/
  graph_building/agents/   KB-builder agent packages (prompts, skills, configs)
  reasoning_agents/        Diagnosis reasoning agents (V8-V10)
  mapping_agents/          Patient-document mapping agents
  kb_matching_agents/      KB matching agent
  label_maps/              Dataset-label -> KB-diagnosis maps
  literature/extractor_defaults/  Extractor prompts and skills
  datasets/                Example signals (LUDB, STAFF III, PTB-XL, demo clips)
  demo/E/                  Synthetic demo patient (documents + ECG)
scripts/             Utilities, incl. download_datasets.py
tests/               pytest suite (apps/viewer/tests for vitest)
fixtures/            Shared JSON fixtures (citation grammar, wiki mapping)
docs/                Design docs, ADRs, viewer API and data contracts
~~~

## Public datasets

All three datasets are open PhysioNet databases; please cite them when you use them.

| Dataset | Licence | Included example records | Full dataset |
|---|---|---|---|
| [LUDB 1.0.1](https://physionet.org/content/ludb/1.0.1/) | ODC-By 1.0 | 8 records (10 s, 500 Hz, with expert delineation) | `python scripts/download_datasets.py ludb --all-records` |
| [STAFF III 1.0.0](https://physionet.org/content/staffiii/1.0.0/) | ODC-By 1.0 | record 006a (baseline); demo clips of 039b/039c/077c/096c in `data/datasets/demo` | `python scripts/download_datasets.py staff_iii --records 039c 077c` |
| [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) | CC BY 4.0 | 6 records (10 s, 500 Hz) | `python scripts/download_datasets.py ptb_xl --n 24 --strat-fold 10` |

Each record is stored as `data/datasets/<name>/records/<id>/{signal.npy,label.json,context.txt}` and listed in
`records.csv`. The download script converts WFDB records into this layout and validates the result.
Some tests use records that are not shipped (e.g. full-length STAFF III inflations); they skip with a clear reason
until you download those records.

## Not included: literature and knowledge bases

The cardiology guidelines and textbooks used in the thesis are copyrighted, so this repository ships **no
source PDFs, no extracted source text, and no pre-built GraphML knowledge bases** (nor their run records).
The code to build them is complete; supply your own material:

- **Literature:** put each source in `data/literature/<SourceName>/original.pdf` (plus a `source.json`
  with its metadata), then run `python -m ecgpipeline documents build`.
- **Knowledge bases:** build one with `python -m ecgpipeline agents run <version>`, or drop an existing KB run
  folder (`Graph.graphml` plus its sidecars such as `kb_stamp.json`, `provenance.json`, `source_catalog.json`) into
  `data/graph_building/runs/<run_name>/`. The viewer lists every run in that folder.

These locations are in `.gitignore` (`*.graphml`, `data/graph_building/runs/`, `data/graph_building/archivized_runs/`, `data/literature/*`, `*.pdf`),
so local knowledge bases and sources are never tracked or pushed. Agent definitions in
`data/graph_building/agents/` stay tracked. Paths can also be redirected with environment variables
(`DATA_ROOT`, `GRAPH_ROOT`, `DOCUMENTS_ROOT`, `DATASETS_ROOT`; see `src/ecgpipeline/paths.py`).

## Configuration

| Variable | Purpose |
|---|---|
| `API_KEY` | OpenRouter API key for the agent phases (read from `.env`) |
| `DATA_ROOT`, `GRAPH_ROOT`, `DOCUMENTS_ROOT`, `DATASETS_ROOT` | Override data locations |

The deterministic parts (delineation, rule evaluation, viewer browsing, evaluation scoring) need no API key.

## Third-party notices

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
