# Reasoning Agent — current implementation

Diagnosis reasoning reviews one analysis window after the math engine. Every listed package runs through the current runtime in `src/reasoning/`.

**One start path.** The Diagnosis Reasoning window, a case-session Run click, live reasoning, and `ecgpipeline signals reason` all start a run on that runtime. The window opens the newest seeded run for the open recording and knowledge base, or the live session's `last_reasoning_run_id`.

**Agent choice.** The Diagnosis Reasoning viewer and case session list every package from `GET /api/reasoning/agents`. `POST /api/reasoning/runs` starts the package the operator chose (`reasoning_service.start_reasoning_run`), or the stored preference when `case_session_reasoning_agent_chosen` is true.

Evaluation's `rules_only` mode is a separate scoring mode. It is not a reasoning package.

## 1. Place in the pipeline

1. Math engine delineates the window, evaluates rules, and ranks diagnoses.
2. A reasoning run seeds a case from that window (`src/reasoning/seed.py`) and the selected `V<n>` package decides the ledger and the report.
3. A finished run writes a corrections snapshot. `POST /api/signals/reason/applied` selects whether evaluate shows that snapshot (`reasoning`) or the math ranking (`math`).

## 2. Packages

| Package | Role |
|---|---|
| V8 | Previous reference package. Still listed and runnable. |
| V9 | Candidate kept selectable. |
| V10 | Mapped context only: the model sees patient values and mapped notes, not document text. |

Each package is `data/reasoning_agents/<name>/` with `run.py` and `config.yaml`. `GET /api/reasoning/agents` lists them. The picker calls that route with `preview=false` and receives names and descriptions only.

The stored preference is used only when `case_session_reasoning_agent_chosen` is true. Otherwise the server resolver supplies the default agent. An explicit agent on the request still wins. `rules_only` and any name that is not a listed `V<n>` package are not a reasoning agent.

## 3. Runs

`POST /api/reasoning/runs` seeds the case and starts the package. The body carries `graph_run_key`, `kind`, `dataset`, `name`, `recording_id`, `graph_path`, `slot_range`, and an optional `agent`. An omitted agent resolves through the chosen preference or the server default when the preference was not chosen.

A run writes `run_manifest.json` before the budget phase and finalizes it when the run ends. Status is the continuation status when that is `completed`, `stopped`, or `failed`; otherwise `failed`. Continue does not reset `started_at`.

`GET /api/reasoning/runs/latest?graph_path=&recording_id=` returns `{id, status, agent}` for the newest seeded case that matches the knowledge-base run key and the recording, or JSON null. Newest is `started_at`. A manifest without `started_at` uses its file mtime and ranks below any run that has `started_at`. A tie goes to the higher id. Click-time folders match through the seeded case, not the folder name.

The window shows **interrupted** when the run status is `running` and `runtime.running` is false.

Live reasoning (`uploaded:live/…`) posts `POST /api/live/{id}/run` with no body. The session state includes `last_reasoning_run_id`. A 409 names why the stretch is not ready and opens no run.

## 4. Math / Reasoning switch

`POST /api/signals/reason/applied` stays. Body: graph path, signal id, and `applied` of `math` or `reasoning`. It does not start a run. Evaluate reads the corrections snapshot when `applied` is `reasoning` and a snapshot is present. With no snapshot, the response stays math.

## 5. CLI

```
ecgpipeline signals reason --kb demo/Graph.graphml --signal uploaded:demo/rec --agent V10
ecgpipeline signals reason --kb demo/Graph.graphml --signal uploaded:demo/rec --window 1000:3000
```

`--agent` names the package. When it is omitted, the CLI applies its configured default. The name is checked against the listed `V<n>` packages before any `reasoning_runs/` folder is created. An unknown name, including `rules_only`, exits non-zero and names the agent. `--window START:END` is the same slot range as `slot_range` `START-END` on `POST /api/reasoning/runs`.

## 6. V10 mapped context

Mapping V3 is the default patient-values package. V9 and V8 stay selectable.

`mapped_context_only: true` in the V10 config is the one switch. Mapping extracts every diagnosis-relevant fact as a Patient value or a free-text note. Links are proposals. Reasoning never receives document text or quotes. Every supported or unjudged mapped note reaches reasoning. A note whose mapping-artifact verdict is `unsupported` does not. There is no clinician include/exclude step. Notes are routed, after pre-close, to the tree workers and text-qualifier evaluators whose nodes they link to. Notes that reach no tree worker go to the lead in full, with a one-line index of the routed notes. A qualifier evaluator receives its linked notes plus every unlinked note. Clinician annotations and conflict answers are one clinician block, the only extra patient-side text the model sees. A missing or unreadable review still keeps the notes. An unreadable review blanks values and supplies the "review unreadable" clinician block.

## 7. Session context allow-list

A reasoning session copies only `age`, `sex`, `height`, and `weight` from `records.csv`. A blank cell is missing: it is not written as `unknown` beside the values already in `context.txt`. Diagnosis and answer columns stay in `label.json` and are not copied into the session.
