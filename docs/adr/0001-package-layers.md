# 0001. Package layers and the layer check

Status: Accepted (2026-11-02, by Stan, as part of the architecture cleanup plan)
Date: 2026-11-02
Linear: [STA-247](https://linear.app/stan-ostaszewski/issue/STA-247) (layer check); [STA-266](https://linear.app/stan-ostaszewski/issue/STA-266) (data agent scan, count ratchet, engine order); module moves [STA-251](https://linear.app/stan-ostaszewski/issue/STA-251) and sub-issues
Related: `../design_principles/EXTRACT_SHARED_FUNCTIONS.md`

## Context

`src/` holds ten packages. Read at master `b753619` (2026-11-01), imports go in every direction:

- `app` is both the HTTP layer and a domain library. `reasoning` imports `app` in 25 files, including about 53 private names (for example `app.signal_service._fill_delineation`, `_materialize_slots`).
- `graph_building` held two things: the KB builder agent, and the KB graph model that `reasoning`, `symptom_detection` and `evaluation` need. STA-257 moved the qualifier walker, qualifier fields, and stored quote-span helpers to `kb/` (layer 1). STA-256 moved display names and history reads the pack needs into `kb` as well. Graph loading and the builder's literature-backed `quote()` verifier remain in `graph_building` for now.
- `graph_building` also became the agent runtime that `reasoning` reuses (context editing, run state, progress, tool catalog): 30 `reasoning` files import it.
- There are cycles: `app <-> reasoning`, `app <-> graph_building`, `graph_building <-> reasoning`, `delineation <-> symptom_detection`, `run_records <-> graph_building`.
- Most upward imports are inside functions, so Python never reports the cycle, and nobody sees it in review.

Nothing in the repo states which direction is allowed, so each PR picks one.

## Decision

We will treat `src/` as four layers. A package may import its own layer's packages (with the exceptions below) and any lower layer, never a higher one.

| Layer | Packages | Owns |
|---|---|---|
| 3 HTTP and entry points | `app`, and the CLI modules `ecgpipeline/cli.py`, `ecgpipeline/cli_app.py`, `ecgpipeline/cli_eval.py` | FastAPI routes, request/response models, wiring services together, command-line entry points. No domain logic. |
| 2 Agents | `graph_building` (KB builder), `reasoning` (diagnosis reasoning), `literature` (source extractor and section store), `mapping` (mapping agent) | One agent family each: its prompts' tools, its run state, its output contract. Versioned packages under `data/` are this layer too (see the layer check). |
| 1 Engine | `delineation`, `symptom_detection`, `evaluation`, `kb` | Deterministic signal processing, rule evaluation, scoring, and the built-KB graph model (qualifier walker, qualifier fields, stored quote spans, display names, history reads). No LLM calls. |
| 0 Kernel | `ecgpipeline` (except the CLI modules), `run_records`, `agent_harness` | Settings, LLM client (`llm_settings.chat_openai`), atomic file IO, cost and run records, paths, and shared agent helpers (prompt loader, worker stream). Imports nothing from `src/` above it. |

Rules inside a layer:

- Agents do not import each other. Anything two agent families share moves down: shared runtime pieces go to the kernel (the lead-worker harness, ADR-0003); the KB graph model lives in `kb` (layer 1, STA-257).
- Engine packages on the chain **delineation → symptom_detection → evaluation** may import only earlier packages on that chain. `symptom_detection -> delineation` is allowed. `evaluation` may import both. `delineation` must not import `symptom_detection` or `evaluation`. `symptom_detection` must not import `evaluation`. `kb` is layer 1 and is not on this chain.
- Function-local imports count the same as top-level ones.

Private names (leading underscore) are never imported across packages.

### The layer check

Tech Guru writes the check as a pytest (no new package): it parses every `.py` file under `src/` and every versioned agent package under `data/` with `ast`, maps each `import`/`from` to its top-level package and its layer, and fails on any edge that breaks the rules above and is not on the allow-list. Agent scans cover `data/*_agents/<version>/*.py` (for example `data/reasoning_agents/V8/run.py` and `data/mapping_agents/V1/run.py`), `data/graph_building/agents/<version>/*.py`, and `data/literature/<book>/generated_documents/<version>/*.py` (for example per-book `interface.py`). `archivized_runs` is excluded. Those files are layer 2. The family comes from the path: `reasoning_agents` is `reasoning`, `mapping_agents` is `mapping`, `graph_building/agents` is `graph_building`, and `literature/.../generated_documents` is `literature`. The allow-list is a data file next to the test, keyed by importing file and imported package, so a new file with an old kind of back-edge still fails. The test runs in `testpr`; there is no GitHub Actions job.

The allow-list only shrinks. A PR may remove entries; adding one needs a new ADR or an edit to this ADR's allow-list approved by Stan. `tests/package_layers_allowlist.json` stores `edge_ceiling` and `private_ceiling`, and each must equal the matching row count. The test fails when either count differs from its ceiling: above needs Stan's approval; below means run `python tests/test_package_layers.py` to lower the ceiling (and update this ADR when counts drop). Ceilings only go down. A stale row still fails. Running `tests/test_package_layers.py` as `__main__` may only drop stale rows and sync ceilings down to the current counts. It never adds a row and never raises a ceiling.

**Known limits of the check.** Entries are keyed by importing file and imported package, so a listed file may add further imports from that same package without a new row. One PR which deletes a row and adds a new edge keeps the same count, so the check passes it. A versioned agent that loads another version's `run.py` through `importlib` is checked: the target has to be inside the scanned tree, and that file's own edges stay on this allow-list (`test_importlib_agent_loads_are_scanned`). Other string-built imports are unchecked. Cross-package use of `module._private` by attribute access, without `from pkg import _name`, is unchecked.

### Allow-list (checked by `tests/test_package_layers.py`)

Authoritative data: `tests/package_layers_allowlist.json` (STA-266). **54** `(importing file, imported package)` edges (`edge_ceiling`: 54) and **18** cross-package private-name imports (`private_ceiling`: 18). Case B item 8 moved the reasoning readers of the lead's turn rows and money rows onto `ecgpipeline.step_records`, so `reasoning/compare_runs.py` and `reasoning/coverage.py` no longer import `graph_building`, and `reasoning/turn_loop.py` and `reasoning/worker_log.py` no longer import its private `_read_cost_jsonl`. STA-251 (4g) retired `evaluation/demo_cases.py` (Stan, 18 Nov 2026): the module was deleted rather than moved, so its `evaluation` → `app` edge and its `app.patients._save` private import left the list with it. STA-397 dropped three engine-order rows: `delineation_models/OpenEcg` no longer imports `evaluation` (`openecg_pin` lives in `delineation`), and `delineation_cache` / `delineation_runtime` no longer import `evaluation` (the shared cache helpers and the pin live below `evaluation`). The tables below list every edge. `src/` file names match the JSON keys under `src/`. Agent keys are repo-relative paths under `data/`.

| From (data) | To | Files |
|---|---|---|
| `data/graph_building/agents` | `app` (layer up) | 6: `V2/run.py`, `V3/run.py`, `V4/run.py`, `V5/run.py`, `V7/run.py`, `V8/run.py` (import `app.ui_preferences`). V4 and earlier are obsolete and left unfixed. Stan approved the 57th edge on 2026-11-18: `data/graph_building/agents/V8/run.py` → `app` (`app.ui_preferences`), the allow-list entry `["data/graph_building/agents/V8/run.py", "app"]`. It matches V7, which already imports `app.ui_preferences`. |
| `data/mapping_agents` | `app` (layer up) | 2: `V1/run.py`, `V2/run.py` (`app.evaluation_cost`) |
| `data/mapping_agents` | `graph_building` (agent to agent) | 2: `V1/run.py`, `V2/run.py` (`graph_building.control`, `graph_building.cost`) |
| `data/reasoning_agents` | `graph_building` (agent to agent) | 2: `V8/run.py`, `V9/run.py` (`graph_building.control.stop_mode`). `rules_only/run.py` was the layer-up exception; STA-420 deleted that package with the overlay job. |

| From | To | Files | Removed by |
|---|---|---|---|
| `reasoning` | `app` (layer up) | 5: `context_tabs`, `diagnosis_timeline`, `overlay`, `report_tools`, `wiki_pages` | the module moves out of `app` (one module per PR). STA-266 dropped `harness` (`load_package_run` now comes from `reasoning.packages`). STA-304 dropped `rerun` and `seed` (settings / `validate_graph_path` / `cached_patient_quote_lookup` injected at app import; `rule_index_shift` moved into `symptom_detection`). STA-255 moved `rule_cache` and `cache_input_versions` into `symptom_detection`, dropping `long_signal` and `run_scope`. STA-254 moved signal_service internals into `symptom_detection.signal_eval`. STA-253 moved `delineation_cache` (with `analysis_window` and `signal_catalog`) into `symptom_detection`. `diagnosis_timeline` still reads app reasoning caches. |
| `graph_building` | `app` (up) | 2: `repeatability`, `tools` | module moves. STA-255 dropped `control` (`job_still_current` now lives in the engine). STA-389 moved `run_files` out of `app`. `tools` still binds `kb_hash_for` / `mark_kb_deleted` from app before `invalidate_kb`. |
| `symptom_detection` | `graph_building` (up) | 2: `AnomalyDetector` (`formula_variable_names`), `graph_loading` | remaining KB-model / formula helpers |
| `reasoning` | `graph_building` (agent to agent) | 24: `checks`, `context_editing`, `context_tabs`, `decide`, `freeze`, `generated_text`, `lead_worker`, `live_rerun`, `preclose`, `progress`, `qualifier_eval`, `report_fallback`, `report_tools`, `report_wiki`, `run_overrides`, `run_state`, `seed`, `tool_catalog`, `turn_context`, `turn_loop`, `wiki_index`, `wiki_pages`, `worker_log`, `workers` | remaining KB-model pieces and the harness (ADR-0003) |
| `graph_building` | `reasoning` (agent to agent) | 1: `cost` (reads reasoning run state) | cost and run records into the kernel |
| `graph_building` | `literature` (agent to agent) | 4: `corpus`, `history_schema`, `quote_spans`, `runner` | section store stays in `literature`; `graph_building.quote_spans` is the builder's `quote()` verifier (the small read API). Stored-span parse/display is `kb.quote_spans`. |
| `delineation` | `symptom_detection` (wrong direction on the engine chain) | 4: `DelineationVisualizer2`, `delineation_models/GroundTruthLudb`, `delineation_models/neurokit_base`, `delineation_utils` | move the shared helpers into `delineation` |

The CLI modules in `ecgpipeline` import `app`, `evaluation`, `graph_building` and `literature`; they are layer 3 by the table above, so they are not on the allow-list.

## Consequences

- Every new upward import fails `testpr` the day it is written, instead of being found in a sweep.
- The module moves in the cleanup plan (signal_service internals, delineation_cache, rule_cache, reasoning_pack/reasoning_report, the qualifier walker) each delete allow-list rows; progress is the row count.
- `app` shrinks to routes and wiring. Splitting `app/main.py` into routers is then mechanical.
- The qualifier walker, qualifier fields, stored quote spans, display names, and history reads live in `kb` (layer 1). Graph loading and formula helpers still sit in `graph_building`, so `symptom_detection` keeps those allow-listed imports until a later move.
- Cost: the check is one test file and one data file. Some moves are large (`signal_service.py` is 2,252 lines), so they go one module per PR.
