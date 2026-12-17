# Docs index

Specs and operator docs for this monorepo. Thesis mechanism inventories live under `thesis/`. Rule: an agreed idea becomes a change here first; implementation prompts link to the doc instead of restating it.

## Index

| Path | Content | Status |
|---|---|---|
| `product/vision.md` | Purpose, principles, agents as interfaces, users, scope | Current |
| `product/use_cases.md` | Analyse a signal, update the KB, add a patient, evaluate, improve the builder | Current |
| `product/demo_plan.md` | Doctor demo on 29/30 Oct 2026 | Current |
| `specs/evaluation_panel.md` | Headless evaluation, evaluation panel, ablation, improvement loop | Implemented (improvement loop excepted; see spec header) |
| `specs/live_ecg.md` | Simulated live ECG (STAFF III replay) and a real-stream back end | Implemented (replay; real device stream back end partial) |
| `specs/builder_multiagent_memory.md` | KB builder: lead builder + section workers, quote tool, verifier, ledger, four kinds of memory, global rules | Implemented in builder V5 (see spec header) |
| `specs/reports_widgets.md` | Reasoning reports: evidence card, trends, new widgets and tools | Implemented (no static export; see spec header) |
| `viewer/DESIGN_SYSTEM.md` | Target design (dark theme, tokens, component kit, navigation), current visual contract, graph canvas, screen gating | Current |
| `viewer/API.md`, `viewer/DATA_CONTRACT.md`, `viewer/README.md` | Viewer API and data contracts | Current |
| `design_principles/` | `AGENT_DESIGN_APPROACH.md`, `EXTRACT_SHARED_FUNCTIONS.md` | Current |
| `literature/` | Phase 1: verbatim text-layer extraction of sources | Current |
| `graph_building/` | Phase 2: KB builder, schema, ECG script sandbox | Current (operator) |
| `reasoning_agent/` | Diagnosis-reasoning agent | Current (operator) |
| `evaluation/` | Dataset notebooks and the delineation experiment | Current |
| `archive/` | Numeric evaluation strategies (LUDB, PTB-XL, STAFF III) | Archived |

Root runbook: `../STARTUP.md`. Pipeline overview: `../README.md`.

## System in one paragraph

Sources are extracted into verbatim, addressable sections. A KB builder turns selected sources into a knowledge base (KB): a graph of diagnoses, rules, ECG features, patient facts and qualifiers, every node backed by a verbatim quote. A deterministic math engine evaluates the KB on a recording and ranks diagnoses at no token cost. An optional reasoning agent reviews one analysis window using only what the KB holds, and writes a report of cited evidence. Each agent is described as an implementation of an interface (`SourceExtractor`, `KnowledgeBaseBuilder`, `ReasoningAgent`; see `product/vision.md`), so implementations can be swapped and evaluated with the same harness.

## User interface (a main contribution)

The thesis describes what the app does and how evidence reaches the user; styling detail stays in `viewer/DESIGN_SYSTEM.md`.

**Features**

- **Home with three tasks:** analyse a signal, update the knowledge base, add a patient. Clinicians see only the analysis path; KB building is a separate flow.
- **Diagnosis view (triple panel):** ranked diagnosis cards; signal plots with delineation markers and a per-beat diagnosis timeline; the KB canvas with node details.
- **Live monitoring:** a recording replayed as a live stream; beats are delineated as they arrive and the diagnoses and timeline update; reasoning re-runs about every 10 s.
- **Reasoning on demand:** a Run reasoning button and a panel with the agent's full tool history.
- **KB versions:** every added source creates a fork; forks are compared (diagnoses, rules, qualifiers) and one is made active.
- **Patients:** one patient per person, with documents, patient values extracted from them, and recordings.
- **Evaluation page:** pick tests with expected labels, run them with and without reasoning, open any test in the diagnosis view.

**How evidence is delivered**

- Every diagnosis card traces down through the rule formula, with each input coloured by its per-beat verdict, to the ECG features, patient values, and diagnosis booleans it used. An undecided diagnosis input is shown as missing.
- Reports render as interactive widgets. The **evidence card** chains diagnosis → rule with its evaluated values → inputs → the verbatim source quote stored on the KB node, every step clickable. Feature trends, beat figures and links to KB nodes complete the picture.
- Every quote is a verbatim span of a source; the reasoning agent cannot cite anything the KB does not store.

## Future work

- **ECG script sandbox.** KB nodes may carry agent-written Python feature scripts. They are checked with an import/name allowlist (numpy and math only) and run in a killed, resource-limited worker process, but this is not full isolation: there is no container-level network or filesystem isolation, and C-level code paths inside numpy remain reachable. Since source documents can carry indirect prompt injection, a script written under injected instructions is a residual risk. Proper isolation (a container with seccomp, namespaces and a read-only root) is future work. Details: `graph_building/SCHEMA.md` § ECG script sandbox.
- Proper PDF table extraction for all sources (`specs/builder_multiagent_memory.md` § Prerequisites).
- Cheaper incremental reasoning runs in live mode (`specs/live_ecg.md`).
- Report export once the widgets have a static form (`specs/reports_widgets.md`).

## Writing rules for these docs

- Thesis-facing docs (`product/`, `specs/`, this file) do not name agent package versions; they describe interfaces and designs.
- No time or effort estimates.
- Open questions are marked **Open:** in a section of that name.
- The term is **knowledge base (KB)**.
