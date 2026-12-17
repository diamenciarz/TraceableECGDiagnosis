# API


## Route index

Generated from `src/app/main.py` (136 routes).

### Health

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness probe. |

### UI preferences

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/ui-preferences` | Read persisted viewer layout and diagnose picks. |
| GET | `/api/ui-preferences/` | Read persisted viewer layout and diagnose picks. |
| PUT | `/api/ui-preferences` | Merge viewer layout and diagnose picks. |
| PUT | `/api/ui-preferences/` | Merge viewer layout and diagnose picks. |

### LLM settings

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/llm-settings` | Return Home LLM provider and per-use-case models from ui_preferences. |
| PUT | `/api/llm-settings` | Merge Home LLM settings into ui_preferences. |
| POST | `/api/llm-models` | Fetch chat model catalog from OpenRouter or a local server. |
| GET | `/api/llm-vision-models` | List vision-capable models for source transcription. |
| GET | `/api/llm-settings/source-vision` | Read the saved source_vision model id. |
| PUT | `/api/llm-settings/source-vision` | Set or clear the source_vision model id. |

### Knowledge base and graphs

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/graphs` | List GraphML files under GRAPH_ROOT. |
| GET | `/api/active-kb` | Return the active knowledge-base path. |
| POST | `/api/active-kb` | Set the active knowledge-base path. |
| DELETE | `/api/graphs` | Delete a graph file from GRAPH_ROOT. |
| GET | `/api/graphs/stamp` | Return graph mtime and ECG-scripts hash for stale checks. |
| GET | `/api/graph` | Load and normalize one graph payload. |
| GET | `/api/graph/sources` | Sources and editions used by a graph and fork ancestors. |
| GET | `/api/graph/section-history` | Section-level node history for a graph edition. |
| GET | `/api/wiki/index` | List wiki pages for graph node types. |
| GET | `/api/wiki/{page_type}/{node_id:path}` | Load one wiki page for a node id. |

### Literature and book viewer

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/sources` | Return literature source snippets by id list. |
| POST | `/api/book/diff` | Compute cached token diff between two book editions. |
| GET | `/api/book` | Load book viewer payload for graph-linked or full corpus scope. |

### Signals and diagnosis math

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/signals` | Catalog uploaded recordings and default signal id. |
| GET | `/api/delineation/strategies` | List available delineation strategy names. |
| GET | `/api/signal` | Load one recording payload; optional rule-cache ranges. |
| POST | `/api/signals/reset-cache` | Delete delineation and rule cache files for a signal. |
| POST | `/api/signals/upload` | Upload npy, label json, and optional context for a patient. |
| POST | `/api/signals/delineate` | Run delineation for a window without rule evaluation. |
| GET | `/api/signals/{signal_id:path}/analysis` | Whole-recording analysis progress and covered ranges. |
| POST | `/api/signals/evaluate` | Delineate and evaluate ECG rules for a window. |

### Math / Reasoning switch

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/signals/reason/applied` | Choose math or the corrections snapshot for evaluate. |

### Reasoning runs

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/reasoning/agents` | List reasoning packages. `preview=false` is names and descriptions for the picker. |
| GET | `/api/reasoning/runs` | List reasoning runs on disk. |
| GET | `/api/reasoning/runs/latest` | Newest seeded run for a knowledge base and recording, or null. |
| POST | `/api/reasoning/runs` | Seed and start a reasoning run. |
| POST | `/api/reasoning/runs/{run_id:path}/continue` | Continue a reasoning run. |
| GET | `/api/reasoning/runs/{run_id:path}/agent` | Read the agent package for a run. |
| GET | `/api/reasoning/runs/{run_id:path}` | Read run status, cost, and progress. |
| POST | `/api/reasoning/runs/{run_id:path}/stop` | Request stop on a reasoning run. |
| GET | `/api/reasoning/history` | Paginated execution-log outline. |
| GET | `/api/reasoning/turn-context` | Reconstructed prompt at a turn. |
| GET | `/api/reasoning/memory` | Run memory notes and tasks. |
| GET | `/api/reasoning/coverage` | Evidence coverage heatmap payload. |
| GET | `/api/reasoning/decision-changes` | Ledger rows that differ from math or pre-close. |
| GET | `/api/reasoning/case` | Frozen case store for the left Case pane. |
| GET | `/api/reasoning/report` | Rendered report JSON for the Report pane. |
| GET | `/api/reasoning/workers` | Diagnosis worker statuses and logs. |

### Patients and uploads

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/patients` | List patients with recordings and documents. |
| POST | `/api/patients` | Create a patient. |
| PATCH | `/api/patients/{patient_id}` | Rename a patient. |
| DELETE | `/api/patients/{patient_id}` | Delete a patient and uploads. |
| POST | `/api/patients/{patient_id}/documents` | Attach document files to a patient. |
| PATCH | `/api/patients/{patient_id}/documents` | Rename a patient document link. |
| DELETE | `/api/patients/{patient_id}/documents` | Remove a patient document link. |
| PATCH | `/api/patients/{patient_id}/signals` | Rename a patient recording. |
| DELETE | `/api/patients/{patient_id}/signals` | Delete a patient recording upload. |
| GET | `/api/patients/{patient_id}/records` | List recordings for one patient. |
| GET | `/api/patients/{patient_id}/signals/context` | Read clinical context text for a recording. |
| POST | `/api/patients/{patient_id}/signals/context` | Upload context file for a recording. |
| PUT | `/api/patients/{patient_id}/signals/context/text` | Save edited context text. |
| POST | `/api/patients/{patient_id}/signals/context/text/reset` | Restore context from original sidecar. |
| DELETE | `/api/patients/{patient_id}/signals/context` | Delete context sidecar files. |
| PUT | `/api/patients/{patient_id}/documents/text` | Save edited patient document text. |
| POST | `/api/patients/{patient_id}/documents/text/reset` | Restore patient document text from original. |
| GET | `/api/uploaded/documents/{name}` | Download an uploaded document by storage name. |

### Diagnosis assignment and rule cache

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/diagnosis/assign-patient` | Read cached Patient-node assignments for a signal. |
| PUT | `/api/diagnosis/assign-patient` | Replace cached Patient-node assignments. |
| GET | `/api/diagnosis/rule-cache` | List signals with rule cache for graph and patient. |
| POST | `/api/diagnosis/rule-cache/clear` | Delete rule pickles for one signal and graph. |
| POST | `/api/diagnosis/assign-patient` | Run LLM Patient-node assignment for a signal. |

### Case sessions (diagnose flow)

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/case-sessions` | Open a diagnose case session for graph and signal. |
| GET | `/api/case-sessions/{session_id}` | Read case session state and cached evaluation. |
| GET | `/api/case-sessions/{session_id}/evaluation` | Read evaluation payload attached to a session. |
| GET | `/api/case-sessions/{session_id}/events` | SSE stream of case session timeline events. |
| POST | `/api/case-sessions/{session_id}/run` | Run evaluate step for an open case session. |

### Live ECG sessions

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/live/replay` | Start a simulated live session from STAFF III replay. |
| POST | `/api/live/device` | Start a live session from a device stream descriptor. |
| GET | `/api/live/{session_id}` | Read live session state. |
| POST | `/api/live/{session_id}/stop` | Stop a live session. |
| POST | `/api/live/{session_id}/chunks` | Append samples to a live session. |
| POST | `/api/live/{session_id}/run` | Start reasoning on the committed watermark. 409 while a run is in flight or the watermark is not ready. |
| POST | `/api/live/{session_id}/reasoning-auto` | Body `{"enabled": bool}`. Turn auto reasoning on or off. A token-cap pause is not cleared by the toggle. |
| GET | `/api/live/{session_id}/events` | SSE. `since` is the last applied `seq`. Events are `delta` (plot samples and the committed ranking), `result` (one folded evaluation), `reasoning`, and `error`. A flush drops deltas at or below `n_flushed`. |

`GET /api/live/{session_id}` reports `n_flushed`, `flushed_seq`, `reasoning_auto`, and `reasoning_paused` (`off`, `token_cap`, or null). Reconnect with the flushed `.npy` and `since=flushed_seq`. Auto reasoning starts on a committed window, folds windows that arrive during a run into the next run, and pauses for the rest of the session when `token_cap` is reached. A failed window is listed on the result event and retried; it does not block later windows. Stop waits for the in-flight pass. It does not wait for or cancel an in-flight reasoning run. After a successful final flush, one final run starts when the switch is on and the cap is not reached.

### Source extractor

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/extractor/sources` | List extractor source packages. |
| GET | `/api/extractor/sources/{name}` | Read one extractor source metadata. |
| POST | `/api/extractor/upload` | Upload a new extractor source archive. |
| GET | `/api/extractor/sources/{name}/versions/{version}/usage` | Token usage for one source edition. |
| GET | `/api/extractor/sources/{name}/versions/{version}/cost` | USD cost for one source edition. |
| POST | `/api/extractor/sources/{name}/versions/{version}/rename` | Rename a source edition. |
| DELETE | `/api/extractor/sources/{name}/versions/{version}` | Delete a source edition. |
| POST | `/api/extractor/sources/{name}/versions` | Create a new source edition. |
| GET | `/api/extractor/sources/{name}/file` | Download original source file bytes. |
| GET | `/api/extractor/sources/{name}/raw` | Read raw markdown layer for an edition. |
| PUT | `/api/extractor/sources/{name}/raw` | Save raw markdown layer. |
| GET | `/api/extractor/sources/{name}/documents` | List generated section documents for an edition. |
| GET | `/api/extractor/sources/{name}/source` | Read editable source docx metadata or bytes. |
| PUT | `/api/extractor/sources/{name}/source` | Save source docx for an edition. |
| POST | `/api/extractor/sources/{name}/rebuild` | Rebuild generated documents from raw layer. |
| POST | `/api/extractor/sources/{name}/raw/regenerate` | Start background raw regeneration job. |
| GET | `/api/extractor/raw-jobs/{job_id}` | Poll raw regeneration job status. |
| POST | `/api/extractor/raw-jobs/{job_id}/cancel` | Cancel raw regeneration job. |
| GET | `/api/extractor/sources/{name}/prompt` | Read agent prompt for an extractor package. |
| PUT | `/api/extractor/sources/{name}/prompt` | Save agent prompt. |
| POST | `/api/extractor/sources/{name}/prompt/reset` | Reset agent prompt to package default. |
| POST | `/api/extractor/sources/{name}/prompt/edit` | LLM-assisted prompt edit for extractor. |
| POST | `/api/extractor/sources/{name}/runs` | Start extractor run for a source edition. |
| POST | `/api/extractor/runs/{run_id}/stop` | Stop an extractor run. |
| GET | `/api/extractor/runs/{run_id}` | Read extractor run status. |
| GET | `/api/extractor/runs/{run_id}/events` | SSE stream of extractor run events. |

### KB builder

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/builder/agents` | List KB builder agent packages. |
| GET | `/api/builder/runs` | List builder runs. |
| POST | `/api/builder/runs` | Start a KB builder run. |
| POST | `/api/builder/runs/fork` | Fork a builder run from a graph checkpoint. |
| POST | `/api/builder/runs/{run_id}/continue` | Continue a stopped builder run. |
| GET | `/api/builder/runs/{run_id}` | Read builder run status and cost block. |
| POST | `/api/builder/runs/{run_id}/stop` | Stop a builder run (checkpoint or immediate). |
| POST | `/api/builder/runs/{run_id}/abandon` | Abandon a builder run without saving graph. |
| GET | `/api/builder/graph-stats` | Graph node/edge counts for builder UI. |
| GET | `/api/builder/book` | Literature book payload for selected builder sources. |
| GET | `/api/builder/history` | Paginated builder execution log outline. |
| GET | `/api/builder/turn-context` | Reconstructed prompt at a builder turn. |
| GET | `/api/builder/memory` | Builder memory notes and global rules for a run. |
| GET | `/api/builder/runs/{run_id}/events` | SSE stream of builder run events. |
| POST | `/api/builder/compare` | Compare two graphs (structural diff). |
| POST | `/api/builder/compare/match` | Match diagnosis ids between two graphs. |

### Evaluation panel

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/evaluation/tests` | List evaluation tests and expected labels. |
| GET | `/api/evaluation/runs` | List saved evaluation run folders. |
| GET | `/api/evaluation/runs/show` | Load one evaluation run summary. |
| GET | `/api/evaluation/judge` | List reasoning-judge tables for an evaluation folder. |
| POST | `/api/evaluation/runs` | Start headless evaluation run for selected tests. |
| PUT | `/api/evaluation/labels` | Edit expected labels on uploaded recordings. |


## GET /api/ui-preferences
Returns the JSON object stored in `backend/data/generated/ui_preferences.json`.
A missing or invalid file yields `{}`. The frontend applies defaults, clamp, and 8% edge snap.

## PUT /api/ui-preferences
Merges the JSON body into that same file and returns the stored object without clamp/snap.
Typical keys:

- `graph_pane_height_ratio`: details vs plots in the center column (`0` = plots only, `1` = details only)
- `left_pane_width_ratio` / `right_pane_width_ratio`: diagnosis tree and graph columns
- `search_results_height_ratio`: graph search result list vs remaining graph pane (`0` = status only, `1` = list to the bottom)
- `diagnose_graph_path` / `diagnose_patient_id` / `diagnose_signal_id`: last Diagnose Patient picks (the main shell stays empty until Accept)
- `llm`: Home LLM provider, per-use-case models, and starred favorites (written by PUT `/api/llm-settings`)

## GET /api/llm-settings
Returns the Home LLM setup stored under `llm` in `data/generated/ui_preferences.json`. Includes `provider` (`openrouter` or `local`), `local_base`, `local_api_key`, `default_model`, per-use-case `models`, starred `favorites`, `openrouter_base`, `openrouter_key_set`, and `use_cases` from the backend registry (`src/ecgpipeline/llm_settings.py` `USE_CASES`): Source table of contents, Source transcription, Source vision (figures/tables), Extractor prompt editor, Build Knowledge Base, Diagnosis Reasoning, Reasoning judge (evaluation), Diagnose Patient, Compare diagnoses. Each entry has `id`, `label`, a one-line `description`, and `catalog` (`chat` or `vision`). An empty `source_vision` is stored empty and means "use `default_model`". Models are empty until assigned in Select LLM Provider. OpenRouter `API_KEY` stays in `.env`. Adding a future LLM use is a new `USE_CASES` row plus `chat_openai("<id>")` at the call site; the panel renders the new dropdown from this list.

## PUT /api/llm-settings
Merges provider, local URL/key, one model per use case, and starred `favorites` into `ui_preferences.json` as `llm`, leaving pane ratios and other keys in place. Select LLM Provider calls this on each change. Does not write OpenRouter `API_KEY`. 400 when the local base URL is not `http(s)`.

## POST /api/llm-models
Lists chat models from OpenRouter or a local OpenAI-compatible `/models` endpoint. Body: `provider`, optional `base_url`, optional `api_key`. Returns `{ provider, base_url, models }` with id, name, description, context, $/M prices, and modalities. 400 on a bad local URL. 502 when the catalog cannot be fetched; `detail` is `{ code: "llm_catalog_unreachable", title, message, steps }` with fix instructions (for example start Ollama on `11434`).

## GET /api/llm-vision-models
Models for the `source_vision` use case. `?refresh=true` bypasses the cache. Returns `{ provider, base_url, models, fetched_at, cached, stale, offline, error, current: { saved, effective, default_model }, ttl_seconds }`. Each model carries `image_support` (`yes` or `unknown`) and `pricing_image_per_image` (USD per image, or null).

When the saved provider is OpenRouter, the list is image-input, text-output models from the public `GET https://openrouter.ai/api/v1/models` (no API key), cached in the API process for one hour. `image_support` is `yes`. When OpenRouter is unreachable the last OpenRouter list is served with `stale: true`. With no list, `models` is empty, `offline` is true, and the panel shows the saved id in a text field.

When the saved provider is local, the list is `GET {local_base}/models` using the saved `local_api_key` (Ollama, LM Studio, llama.cpp, or vLLM). Image support is filled only from a documented capability endpoint, with a 5 second timeout. A failed probe still returns the `/models` rows. Vision rows come first, then rows whose image support is unknown; each group is ordered by name. The local list is cached per base URL for 60 seconds and is never filled from the OpenRouter cache. An unreachable local server with no cache for that base URL returns `offline: true`, `models: []`, and `error` shaped like a failed `POST /api/llm-models` (`code`, `title`, `message`, `steps`). The picker then offers a text field; empty means the default model.

- Ollama (port 11434): `POST /api/show` with `{"model": "<id>"}`. `capabilities` containing `vision` sets `image_support` to `yes`. A reported list without `vision` omits the model. A missing `capabilities` field, or a failed show for that one model, keeps it as `unknown`. A connection failure stops the remaining shows and marks the rest `unknown`. Docs: https://docs.ollama.com/api-reference/show-model-details and https://docs.ollama.com/api/openai-compatibility.
- LM Studio (port 1234): `GET /api/v0/models`. `type: "vlm"` is vision. Any other reported type is omitted. A blank type, or an id absent from that list, is `unknown`. A failed probe marks every `/models` row `unknown`. Docs: https://lmstudio.ai/docs/developer/rest/endpoints.
- llama.cpp (port 8080), vLLM (port 8000), and any other port: no capability probe. Every `/models` row is `unknown`. Docs: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md (`GET /v1/models`) and https://docs.vllm.ai/en/latest/serving/online_serving/ (`/v1/models`).

Headless: `ecgpipeline llm vision-models [--sort price] [--json] [--refresh]`. `ecgpipeline llm set-vision` refuses an id that is not in this list unless the list is empty or `--no-check` is set.

## GET / PUT /api/llm-settings/source-vision
Get or set only the `source_vision` model. PUT body `{ "model": "<id>" }`; `""` resets to the default model. Returns `{ saved, effective, default_model }`. Headless: `ecgpipeline llm get-vision` and `ecgpipeline llm set-vision <id|''> [--no-check]` (set-vision refuses ids that are not in the vision list unless the list is unavailable or `--no-check` is given).

## Headless commands

These commands call the same functions as the viewer and do not start the API server. `--json` prints one JSON object on stdout. A user error exits non-zero and prints one line on stderr. `kb start` and `sources extract` return as soon as the run is launched, the same way the viewer does; add `--wait` to stay in the foreground until that run ends. `signals reason` always runs in this process until the job finishes. Repeat `--source NAME:VERSION` and `--source-note NAME:VERSION=TEXT` for a KB run. A delineator (`ground_truth` or an algorithmic name) is passed through as `delineation_strategy` and copied onto `metadata.delineation_strategy` in the printed result. `labels set` edits diagnosis entries in an uploaded recording's `label.json`; `--must-not-call` stores that diagnosis with `group` `must_not_call`. Dataset recordings are refused. Patient, document, recording-upload, rename, delete, cache-reset, and context commands call the same service functions as the matching viewer routes. Without `--json` each of those prints one line. Document text and context text take either `--text` or `--text-file`.

- `ecgpipeline kb start --agent NAME [--source NAME:VERSION] [--source-note NAME:VERSION=TEXT] [--prompt TEXT|--prompt-file PATH] [--fork-from RUN] [--continue-from RUN] [--graph PATH] [--wait] [--json]`
- `ecgpipeline kb fork --graph PATH [--agent NAME] [--source NAME:VERSION] [--source-note NAME:VERSION=TEXT] [--prompt TEXT|--prompt-file PATH] [--json]`
- `ecgpipeline kb continue RUN [--agent NAME] [--source NAME:VERSION] [--source-note NAME:VERSION=TEXT] [--prompt TEXT|--prompt-file PATH] [--json]`
- `ecgpipeline kb stop RUN [--mode checkpoint|immediate] [--json]`
- `ecgpipeline kb abandon RUN [--json]`
- `ecgpipeline kb status RUN [--json]`
- `ecgpipeline kb list [--json]`
- `ecgpipeline kb compare GRAPH_A GRAPH_B [--json]`
- `ecgpipeline signals evaluate --kb GRAPH --signal ID [--delineator NAME] [--window START:END] [--patient-values JSON] [--json]`
- `ecgpipeline signals reason --kb GRAPH --signal ID [--agent V3] [--delineator NAME] [--window START:END] [--json]`
- `ecgpipeline signals upload --patient ID --npy FILE --metadata FILE.json [--context FILE] [--json]`
- `ecgpipeline signals migrate-labels --folder DIR [--json]`
- `ecgpipeline signals rename --patient ID --signal ID --name NAME [--json]`
- `ecgpipeline signals delete --patient ID --signal ID [--json]`
- `ecgpipeline signals reset-cache --signal ID [--json]`
- `ecgpipeline signals context get --patient ID --signal ID [--json]`
- `ecgpipeline signals context add --patient ID --signal ID FILE [--json]`
- `ecgpipeline signals context set --patient ID --signal ID (--text TEXT | --text-file PATH) [--json]`
- `ecgpipeline signals context reset --patient ID --signal ID [--json]`
- `ecgpipeline signals context delete --patient ID --signal ID [--json]`
- `ecgpipeline patients assign --kb GRAPH --signal ID [--patient ID] [--json]`
- `ecgpipeline patients list [--json]`
- `ecgpipeline patients create --name NAME [--json]`
- `ecgpipeline patients rename --patient ID --name NAME [--json]`
- `ecgpipeline patients delete --patient ID [--json]`
- `ecgpipeline patients documents add --patient ID FILE... [--json]`
- `ecgpipeline patients documents rename --patient ID --link LINK --name NAME [--json]`
- `ecgpipeline patients documents remove --patient ID --link LINK [--json]`
- `ecgpipeline patients documents text set --patient ID --link LINK (--text TEXT | --text-file PATH) [--json]`
- `ecgpipeline patients documents text reset --patient ID --link LINK [--json]`
- `ecgpipeline labels get --signal ID [--json]`
- `ecgpipeline labels set --signal ID [--add DX] [--remove DX] [--must-not-call DX] [--json]`
- `ecgpipeline evaluate run --kb GRAPH --tests IDS|@FILE [--set tune|held-out] [--delineator NAME] [--reasoning --cost-limit USD] [--json]`
- `ecgpipeline evaluate list [--kb GRAPH] [--json]`
- `ecgpipeline evaluate show FOLDER [--json]`
- `ecgpipeline evaluate rerun FOLDER --test ID [--json]`
- `ecgpipeline sources versions NAME [--json]`
- `ecgpipeline sources versions NAME --create [--mode empty|copy] [--copy-from VER] [--dest NAME] [--json]`
- `ecgpipeline sources rebuild NAME [--version VER] [--json]`
- `ecgpipeline sources extract NAME [--version VER] [--mode extract|toc|plan|outline] [--wait] [--json]`
- `ecgpipeline sources extract-status RUN [--json]`
- `ecgpipeline sources extract-stop RUN [--json]`

## GET /api/health
Returns liveness.

Response:

```json
{
  "status": "ok"
}
```

## GET /api/graphs
Returns available .graphml files under GRAPH_ROOT.

Response:

```json
{
  "graphs": ["ecg/graph_1.graphml", "graph_2.graphml"]
}
```

## GET /api/graph?path=...
Returns normalized graph payload for one file.

Errors:
- 400 invalid path
- 404 missing graph
- 422 parse error
- 500 unexpected

## GET /api/sources?ids=1,2,3
Returns source details keyed by id.

Response:

```json
{
  "sources": {
    "1": {
      "id": "1",
      "title": "Heading",
      "heading_path": "A > B",
      "start_page": 4,
      "page_content": "Snippet",
      "html": "<article>...</article>",
      "metadata": {}
    }
  }
}
```

## GET /api/signals
Returns the uploaded catalog. `roots` is one `uploaded` tree of patients as
datasets. A recording is `uploaded/<patient>/<name>/{signal.npy,label.json}` and
is selectable when both files exist. Incomplete records stay in `roots` with
`selectable: false` and `corrupt_reason`. `has_context` is true when the
sibling `context.txt` exists. Signal ids are `uploaded:<patient>/<name>`.

```json
{
  "roots": [
    {
      "kind": "uploaded",
      "datasets": [
        {
          "name": "staff_iii",
          "records": [
            {
              "name": "039c",
              "dataset": "staff_iii",
              "source_kind": "uploaded",
              "signal_id": "uploaded:staff_iii/039c",
              "selectable": true,
              "label": "039c",
              "relative_path": "uploaded/staff_iii/039c",
              "has_context": true
            }
          ]
        }
      ]
    }
  ],
  "signals": [
    {
      "signal_id": "uploaded:staff_iii/039c",
      "source_kind": "uploaded",
      "label": "uploaded/staff_iii/039c",
      "relative_path": "uploaded/staff_iii/039c",
      "dataset": "staff_iii",
      "name": "039c",
      "has_context": true
    }
  ],
  "default_signal_id": "uploaded:ptb_xl/00400_hr"
}
```

## GET /api/signal?signal_id=...
Loads one complete pair. Optional `graph_path` and `delineation_strategy`
attach `cached_ranges` from the rule cache.

## POST /api/signals/upload?patient_id=...
Multipart upload of `file` (`.npy`), `metadata` (label `.json` with `fs` and
`channels`), and optional `context` (`.txt` / `.md` / `.pdf`). Writes
`data/uploaded/<patient>/<stem>/{signal.npy,label.json}` and `context.txt` when
text is present. The context file is stored as written. Age, sex, height, and
weight from the JSON are appended to that file when it does not already contain
them. With no context file, `context.txt` is those four fields only. Every other
JSON field stays in `label.json` (`subject` keeps only an id; document links
are a top-level `documents` list; annotations go under `ground_truth`). The
server does not remove diagnoses from an uploaded context file. Overwrites the
same stem.

`ecgpipeline signals migrate-labels --folder DIR` rewrites `context.txt`, and an
existing `context.txt.original`, to age, sex, height, and weight, and moves
every other field into `label.json`. It does not create a missing sidecar. It
skips `archivized_runs` and `archived_runs`.

## GET /api/patients
Returns user patients with `signal_ids`, patient-wide `documents`, and
`datasets` (recordings with `has_context`).

## POST /api/patients/{id}/signals/context?signal_id=...
Multipart `file` (`.txt` / `.md` / `.pdf`). Stores extracted text as that
recording’s `context.txt`, as written. Context is for clinical facts such as
age, sex, height, and weight, not diagnoses or labels.

## GET /api/patients/{id}/signals/context?signal_id=...
Returns `{ text, has_original }`.

## PUT /api/patients/{id}/signals/context/text?signal_id=...
Body `{ text }`. Saves the edited context file.

## POST /api/patients/{id}/signals/context/text/reset?signal_id=...
Restores `context.txt` from `context.txt.original` when that sidecar exists. Label migration rewrites an existing sidecar to the same age, sex, height, and weight lines, so a reset cannot bring annotations back.

## DELETE /api/patients/{id}/signals/context?signal_id=...
Removes `context.txt` and `context.txt.original`.

## POST /api/signals/reset-cache?signal_id=...
Deletes delineation and rule cache files for that signal and clears the
in-memory entries. Returns `{ "deleted_delineation": N, "deleted_rules": N }`.
The viewer does not call this from Manage Patient Context.

## GET /api/diagnosis/rule-cache?graph_path=&patient_id=
Returns `{ "signal_ids": [...] }` for recordings that have a rule pickle for
that knowledge base and patient.

## POST /api/diagnosis/rule-cache/clear?graph_path=&patient_id=&signal_id=
Deletes every delineation-strategy rule pickle for that patient, knowledge
base, and signal. Delineation files stay. Returns `{ "deleted_rules": N }`.

## GET /api/graphs/stamp?path=
Returns `{ "graph_mtime", "scripts_hash" }` for the knowledge-base file. The shell
compares this with the stamp from Accept.

## POST /api/signals/delineate
Fills the delineation cache for the analysis window and returns
`delineation`, `heartbeat_boundaries`, `delineation_strategy`, and `window`.
Does not run graph rules. Used by the visualizer to compare a second
strategy against the evaluated one.

## POST /api/signals/evaluate
Runs delineation (filling uncached gaps) then ECG rules for the analysis
window, and appends that stretch to the rule file. The file is
`data/generated/rule_cache/<kb key>/<patient>/<strategy>/<kind>/<dataset>/<name>.pkl`.
Sliding the window keeps the file and adds the new stretch. Changing
delineation strategy uses another file. `accept_session: true` (Diagnose
Patient **Accept**) deletes every strategy file for that patient, knowledge
base, and signal when the Patient-node values or the graph file changed, then
stores the current stretch. A later read does not delete the file. When the
graph file no longer matches the stored stretches, the response sets
`kb_stale` (and the STA-215 wire alias `ontology_stale`) and does not
recalculate. `rules_cached` is true when this
stretch was stored.

## GET /api/book?path=&scope=graph|all
Loads literature documents for the Source Viewer. Each file includes
`references_by_version`, a cached cite/article hop dictionary written to
`data/generated/book_viewer_cache/references/<file>/<version>.json`.

`scope=graph` (default) returns only the sources and editions used by the graph
at `path` and its fork ancestors (see `app.graph_sources`). Each file then has
`version_options` (per edition: `node_count` / `edge_count` in the loaded graph,
`ancestor_counts`, `is_main`, `available`, `origin_run`, `status` /
`status_label`: cited, cited only in ancestor runs, selected (later: read),
not cited). `version` is the main edition. Without a valid `path` the response
has no documents and `graph_loaded: false`. `scope=all` returns the whole corpus.

## GET /api/graph/sources?path=
Headless: sources, editions with counts and flags, the basis used, and the fork
`ancestry` (loaded graph first, then each parent with the field that named it).

## GET /api/graph/section-history?path=&source=&version=
Section history (node interactions from `node_history.json`) keyed by section
source id, optionally only for one source and/or edition.

## POST /api/book/diff
Computes a token-level version diff for one book on a worker thread.
Body: `{ "file_name": "...", "left_version": "V1", "right_version": "V2" }`.
Results are cached at
`data/generated/book_viewer_cache/document_diff/<file>/<left>__<right>.json`.
