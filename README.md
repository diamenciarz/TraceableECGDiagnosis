# TraceableECGDiagnosis

Rule-based heart disease diagnosis grounded in medical literature (master's thesis code, Maastricht University).
The app has a Python backend (API on `http://127.0.0.1:8000`) and a React frontend (UI on `http://localhost:5173`).

Requires Python 3.12+ and Node.js 20+.

## Start the app

Backend (terminal 1, from the repository root):

~~~bash
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows (cmd / PowerShell)
pip install -r requirements.txt
pip install -e .
python -m ecgpipeline viewer
~~~

Frontend (terminal 2):

~~~bash
cd apps/viewer
npm ci
npm run dev
~~~

Open http://localhost:5173. The app opens on the Developer Mode menu.

LLM features (building knowledge bases, extracting sources, reasoning) need an OpenRouter key:
`cp .env.example .env` and set `API_KEY=...`. Browsing and diagnosing with a ready knowledge base does not.

## Where to put the knowledge base and literature

The knowledge base and literature are not in this repository. Put the files you received by email here
(these paths are git-ignored, so they are never committed):

- **Knowledge base:** `data/graph_building/runs/`
  - a single file, e.g. `data/graph_building/runs/MyKb.graphml`, or
  - a run folder `data/graph_building/runs/<run_name>/` containing `Graph.graphml` and its sidecar files
    (e.g. `kb_stamp.json`, `provenance.json`).
  - Then pick it with **Select Knowledge Base** in the app.
- **Literature:** `data/literature/<SourceName>/`, one folder per source, containing `original.pdf`
  (also accepted: `original.md`, `original.txt`, `original.docx`) and its `source.json`.
  Already-extracted text goes in `data/literature/<SourceName>/generated_documents/V1/book_documents.jsonl`.
  Use **Extract Sources** in the app to extract a PDF.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party licences.
