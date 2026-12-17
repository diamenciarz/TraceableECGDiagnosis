# Spec: evaluation panel and headless evaluation

Status: Implemented 2026-10-20, except the Improvement loop.

## Goal

Check a KB, and optionally the reasoning agent, on tests with known diagnoses: automatically, repeatably, without overwriting earlier results, and with the free (no-token) path always available. The same machinery evaluates a freshly built KB and drives an automated builder-improvement loop.

## Concepts

| Term | Meaning |
|---|---|
| Test | One pre-uploaded patient + recording + window(s) + expected labels. |
| Expected labels | Expected KB diagnoses, a "must not call" list, the windows to check. Stored per test; never shown to any agent. |
| Set | Each test is labelled `tune` or `held-out` (see Improvement loop). |
| Free mode | Math engine on the KB only. No LLM, no tokens. |
| Reasoning mode | Free mode, then the reasoning agent per test, under a token cap. |
| Evaluation | One run of a set of tests against one KB, in one or both modes. |

## Slots

The evaluation view is still the window the caller selected. Rules are cached on a fixed 10 s grid from sample 0. Slot k covers samples [k×10 s, (k+1)×10 s). A heartbeat belongs to the slot that contains its R-peak. Delineation may look a short distance past a slot edge so a boundary beat is fully measured, and that beat is counted in only one slot. When the selected 10 s window crosses a grid line, one reasoning run reads both overlapped slots, while the view stays the selected 10 s.

## Headless CLI

A command evaluates a KB on chosen tests without the UI (exact command name decided at implementation, e.g. `python -m ecgpipeline evaluate --kb <kb> --tests <selection> [--reasoning --token-cap N]`).

Per test it:

1. assigns patient values from the test's documents;
2. evaluates the window(s) with the math engine (free result);
3. if reasoning is enabled and the cap allows, runs the reasoning agent on the same window(s) (reasoning result);
4. runs deterministic checks on each result: expected diagnoses present (the expected diagnosis itself or a more specific subtype), "must not call" absent, every call cited, report passes the report validator.

The free and reasoning results are reported **side by side** for every test, which gives the ablation: what reasoning adds or breaks relative to the KB alone.

## Storage

```
data/evaluation/<kb>/<timestamp>/
  evaluation.json          # KB, tests, sets, modes, token cap, totals (pass counts and both diagnosis-metric variants)
  tests/<test_id>/
    expected.json          # copy of the expected labels used
    free.json              # math-engine result + checks
    reasoning.json         # overlay + checks (if run)
    report.json            # structured report (if run)
    run.jsonl              # full reasoning run log (if run)
```

`run.jsonl` is one JSON object per line, schema version 1. Each event has `at`, `kind`, `stage`, and `content`. V3 uses a single stage, `review`. Kinds: `stage` (start and end), `model_call` (model, prompt and completion token counts, duration), `thought`, `tool` (name, args), `tool_result` (full result and duration), `rejection` (a `submit_review` validator failure, with the error and the args), and `submission` (the committed decisions and report). A viewer run writes the same log beside the reasoning-cache JSON (`<name>_reasoning.jsonl`). The judge reads the evaluation copy. Prompts are not copied into the log; the thought text is.

A new evaluation always creates a new `<timestamp>` folder. Nothing is overwritten. Re-running reasoning on one test from the panel writes a new evaluation folder that references the original one. The rerun keeps the original run's cost limit; a run saved without one is rerun without reasoning unless a new limit is given. `label.json` is ground truth for scoring and display only and is never given to the reasoning agent.

Leakage rules: Patient-node values reach the rules and the reasoning agent only from the LLM assignment on the recording's context documents, then a clinician's manual entry on top. The assignment is used as soon as it is stored. An unassigned leaf stays missing. Each assigned value carries a list of verbatim quotes from those documents. A quote that still does not match after retries leaves that value missing. `label.json` has no subject id. Documents and cardiologist or dataset annotations (`report`, `human_validated`, `heart_axis`, infarct stage, diagnoses, delineation, and replay markers) stay in `label.json` and are not structured patient values in the case pack (`../reasoning_agent/REASONING_AGENT.md` § Case file). Context documents are still given to the assignment model and the reasoning agent as documents. The ground-truth delineator may pass computed feature values only.

## Evaluation panel (UI)

An **Evaluation** page, a separate flow from a clinician diagnosing a patient.

- **Select tests:** pick pre-uploaded patients and recordings, set or edit expected labels, mark `tune` / `held-out`.
- **Run:** free mode, or free + reasoning with a token cap.
- **List of all tests** with free and reasoning verdicts side by side; filter by set and by verdict; previous evaluations are browsable.
- **Apply reasoning to one test** from its row.
- **Open a test** in the triple-panel diagnosis view (diagnosis cards, signal plots, KB canvas) with:
  - the **reasoning tool-history panel** (the same panel exists for normal patients);
  - a **Run reasoning** button (also present for normal patients).
- **Esc** in an opened test returns to the Evaluation page.
- **Open on a Results row** (STA-425) shows the stored evaluation reasoning run read-only in the reasoning window: Report tab first, labelled "Evaluation run · read-only", with history, coverage, memory and workers. It cannot be started, continued, stopped or edited, and it never appears in app run lists or the app reasoning cache. A test with no stored reasoning run (rules only, a pruned run folder, or a run published before STA-425) shows an empty state.

## Automatic evaluation after a build

Optional setting: when a KB build finishes, run the free evaluation on the selected tests and attach the result to the new KB, so a fork can be compared with its parent on the same tests.

## Improvement loop

An automated agent-design loop in the style of ADAS (Hu et al., 2024, arXiv:2408.08435) and the Darwin Gödel Machine (Zhang et al., 2025, arXiv:2505.22954):

1. read run history and evaluation results;
2. propose a new `KnowledgeBaseBuilder` implementation (a change to tools, skills or prompts);
3. build a KB with it;
4. evaluate on the **tune** set;
5. accept it only if it is better on the **held-out** set, which the loop never sees while proposing.

The held-out split guards against the known failure of these loops: overfitting to, or gaming, their own checks.

## Subtype-aware diagnosis scoring

Scoring uses the evaluated KB only. `subtype_of` edges point from the more specific diagnosis to the broader parent (`child -subtype_of-> parent`) and are followed for the whole ancestor chain. A cycle is not walked twice. There is no depth cap. Reasoning, the math engine, and the report do not change: a subtype still does not call its parent there.

A called name and an expected name bind to a diagnosis node by exact node id. If that misses, they bind by the exact `Name` display attribute when exactly one diagnosis owns it. A node id wins when a display name collides with an id. Two strings that bind to the same node are the same diagnosis. If the KB file is missing or unreadable, only exact string equality is a match.

For one test, each expected diagnosis is compared with every called diagnosis:

| Relation | Status |
|---|---|
| Called name is the expected diagnosis, or reaches it along `subtype_of` (the call is equally specific or more specific) | match |
| Expected diagnosis reaches the called name along `subtype_of` (the call is strictly more general) | semi-match |
| Sibling, unrelated diagnosis, or a name that does not bind | miss |

The recorded producer is the best call: match over semi-match, then fewer hops, then the earlier name in the called list. A miss records no producer. One call may be the best producer for more than one expected diagnosis. Each expected diagnosis is scored on its own. `expected_present` passes only when every expected diagnosis is a match. A semi-match fails that check, so the test verdict is fail. `must_not_call_absent`, `every_call_cited`, and `report_valid` are unchanged and use exact called names: a subtype of a blocked diagnosis is not itself blocked.

Accuracy, precision, and recall are micro-averaged across the tests. Each expected diagnosis counts once and each called diagnosis counts once. Sum the counts, then divide once.

- E — expected diagnoses
- C — called diagnoses
- E_match — expected diagnoses whose best call is a match
- E_semi — expected diagnoses whose best call is a semi-match
- C_match — called diagnoses that are a match for at least one expected diagnosis on the same test
- C_semi — called diagnoses that are not a match for any expected diagnosis on that test, but are a semi-match for at least one

Semi-as-match counts a semi-match as correct:

- true expected = E_match + E_semi
- true called = C_match + C_semi

Semi-as-miss counts a semi-match as wrong:

- true expected = E_match
- true called = C_match

Both variants use the same ratios. Semi-matches and misses stay in E and C either way.

- precision = true called / C, null when C = 0
- recall = true expected / E, null when E = 0
- accuracy = (true expected + true called) / (E + C), null when E + C = 0

Free and reasoning are pooled separately. A skipped reasoning test is left out of the reasoning pool. A reasoning or free error with no calls counts its expected diagnoses as misses. Both variants are stored on `evaluation.json` `totals.free_diagnosis` and `totals.reasoning_diagnosis` as `semi_as_match` and `semi_as_miss`, each with `accuracy`, `precision`, `recall`, `expected`, `called`, `true_expected`, and `true_called`. The CLI summary and the Evaluation page print both variants for free, and for reasoning when that mode was requested. `semi_as_match` is the lenient reading and `semi_as_miss` the strict one. A semi-match is a called diagnosis broader than the expected one: a `subtype_of` ancestor, or a KB diagnosis the KB's label map (`data/label_maps/`) gives as `broader` for a dataset label. Lenient counts it as a true expected and a true called. Strict counts it as a missed expectation and leaves it out of the called count, so it is not a false positive. `totals.label_map` holds `status` and the map `digest`. `status` is `ok`, or why dataset labels are not scored: `unavailable: no label map for this KB`, `unavailable: label map is not for this graph (graph_sha256 differs)`, or `unavailable: label map changed since setup` (the map on disk is not the one the setup captured at confirm). The CLI summary says so.

On the KB canvas, diagnoses in the same undirected `subtype_of` family (two or more nodes) start in one column and are drawn inside a shared translucent outline. The outline follows the nodes as the layout moves. The details panel still lists parents and children.

## Open questions

- **Open:** where expected labels come from. Proposed default: dataset labels mapped to KB diagnoses (with the PTB-XL report removed), with manual overrides per test in the panel.
- **Open:** is the token cap per test, per whole evaluation, or both?
- **Open:** does each loop build wait for approval, or run on its own within a budget? Proposed: approval before each build at first.

## Decisions (2026-10-18)
- **Labels:** expected labels come from each dataset's JSON label files (diagnosis keys). The UI can add or edit diagnosis labels on newly uploaded signals to create more test cases.
- **Rule evaluation always runs** on every selected test (free, no tokens).
- **Reasoning budget:** one cost limit per evaluation. Tests get reasoning in the chosen order until the budget is used; remaining tests get rule evaluation only and are marked "reasoning skipped (budget)". From the results the user can raise the limit or run reasoning on a single test.
- **Test order** is user-selectable (drag to reorder or sort), so the more interesting tests get reasoning first.
- **Headless parity:** every app function (source extraction, KB build, fork, compare, evaluation, reasoning on one test, label editing) has a command or function equivalent that runs without the UI. Progress/UI-update hooks are no-ops when no UI is connected and never crash; all outputs are written to the same files and folders as UI runs. This lets agents operate and improve the system without someone clicking in the UI. Implemented 2026-10-20 for source extraction, KB build, fork, continue, stop, compare, free rule evaluation, reasoning on one test, patient assignment, and label editing; the evaluation-set command is still the separate panel item.

## Evaluation hooks to build now, settings chosen later (2026-10-18)
- The headless evaluation command and panel accept a delineator setting per run (`ground_truth` or any algorithmic delineator) and store it in the result metadata, so the GT-vs-algorithmic comparison is just two runs.
- Agreement metrics (kappa, positive/negative agreement, McNemar) are computed by the comparison code; which diagnoses, thresholds and test sets to report is decided after the builder and reasoning improvements.

## Decisions (2026-10-21)
- **Subtype scoring** is defined in "Subtype-aware diagnosis scoring". A more specific call is a full match. A more general call is a semi-match and fails the test verdict. Siblings and unrelated calls are misses. Accuracy, precision, and recall are reported twice, micro-averaged over expected and called diagnoses. `must_not_call` stays an exact name check. The canvas groups a `subtype_of` family with a shared outline and a shared starting column.

## Decisions (2026-10-23)
- **Patient values** come only from the LLM assignment on the recording's context documents, then a clinician's manual entry on top. Nothing is filled in before that assignment. The stored assignment feeds the rules directly. An unassigned leaf stays missing. Each assigned value is a list of verbatim document quotes and no motivation text. A quote that does not appear in the documents is sent back to the model with the closest sentence; a value that still fails stays missing. `label.json` does not store a subject id. `documents` and `record_id` stay. Age and sex used only to stratify a record are read from that record's ground-truth metadata.

## Reasoning-check table (LLM judge)

A saved reasoning trace can be scored by an LLM judge. The judge does not replace `check_result`. A human spot-check of the judge is an open question. This spec does not claim the judge is validated by a human.

### Case set

Own choice. By default, every test in the chosen evaluation folder that has `reasoning.json`, `run.jsonl`, and `report.json`, in `evaluation.json` order. `evaluate judge --tests` keeps a subset of those tests. A test missing any of the three files is not judged. The judge may see the expected labels. The reasoning agent never does.

### Step split

Own choice, id `tool-call-plus-report-v1`. One step per reasoning tool call in `run.jsonl`: a `tool` or `tool_call` event, plus the following `tool_result` when that result is next. A `thought` between them stays on that step and is not its own step. `model_call`, `stage`, `rejection`, and `submission` are not steps. A rejection is visible on that call's `tool_result`. A `tool_result` with no paired call is its own step. The final report in `report.json` is one more step, after the tool steps. `judge.json` stores this id and description.

### Rubric

Method source: MedR-Bench (Qiu et al., Nature Communications 2025, `qiu2025medrbench`). The Reasoning Evaluator scores efficiency, factuality, and completeness.

- **Efficiency**, per step: the step adds something new toward the final diagnosis in the trace, or it is redundant.
- **Factuality**, per step: the step is consistent with the KB nodes and quotes it uses and with the signal findings it was given, or it is inconsistent. Signal findings are the math-engine rule rows on that test's `free.json` (rule name, whether it fired, resulting diagnoses, and feature ids and values on those rows). If `free.json` has no rule rows, the reasoning log's math snapshot is used.
- **Completeness**, per trace: the trace checked the findings it needed.

The completeness reference is own choice: the criteria and features the evaluated KB links to that test's expected diagnoses. A criterion is a `Rule` that `results_in` the diagnosis, or a `Qualifier` that qualifies the diagnosis or one of those nodes. A feature is an `ECG`, `Symptom`, `Patient`, or `Feature` node that feeds such a rule or the diagnosis. Quotes stored on those nodes are shown to the judge. An expected label that does not bind to a KB node contributes no criteria. An empty reference means there was nothing required to check.

The judge returns one JSON object. The harness validates the fields the request asked for. Invalid output is retried once. If it is still invalid, that step is `unscored` (or completeness is `unscored` when the trace call is invalid). The harness does not invent a score.

Literature on LLM-as-judge validity, not a validation of this judge: `zheng2023judging`, `croxford2025judges`, `szymanski2025limitations`. A human spot-check is an open question.

### Different model

`ye2025justice`: the judge must not be the model that wrote the trace (self-preference bias). The harness refuses, with a clear error and no new folder, when the resolved `reasoning_judge` model equals the comparison model. The comparison model is the one recorded for that test, else the current `diagnosis_reasoning` model when none is recorded. Recorded fields, own choice: `model`, `model_name`, or `reasoning_model` on the test's `reasoning.json` (top level, `result`, or `result.log`), otherwise the same fields on the evaluation metadata. A test with no recorded model is compared with `diagnosis_reasoning` even if another test recorded one. An empty `reasoning_judge` model is also refused.

### Judge model

The model is the `reasoning_judge` use case, labelled "Reasoning judge (evaluation)". The harness does not hard-code a model id.

Own choice for the suggestion: a strong model from a different family than `diagnosis_reasoning`. When reasoning uses an OpenAI model, set an Anthropic Claude model, for example `anthropic/claude-sonnet-4.5`. MedR-Bench used GPT-4o as its judge. If `diagnosis_reasoning` is already that Claude model, pick a strong model from another family. Until `reasoning_judge` is set, it follows the default model. If that default equals the reasoning model, the harness refuses.

### Prompt

`src/app/prompts/reasoning_judge.md`, version `reasoning-judge-1`. The file states the three criteria, the JSON object, and that the judge uses only the given trace, knowledge-base excerpts, and findings. It names no source, guideline, dataset, or diagnosis. `judge.json` stores the version and the SHA-256 of the file.

### Aggregation

Own choice, stored on `judge.json`:

- Efficiency is the share of steps judged efficient. The total row is a micro-average: sum the efficient steps, sum the judged steps, then divide once. Unscored steps are out of the denominator. It is not the mean of the per-test shares.
- Factuality is the same micro-average over steps judged factual.
- Completeness is `complete` or `incomplete` on each test row (`complete` = 1, `incomplete` = 0). The total row is the mean of those scores. `unscored` and `skipped (budget)` tests are left out. When every test is left out, the total is `n/a`.

Deterministic checks on each row (`expected_present`, `must_not_call_absent`, `every_call_cited`, `report_valid`, and the verdict) are `check_result` on the stored reasoning result. They are not re-implemented. The total row is the pass count over tests that have that check.

### Budget

`--cost-limit USD` is optional. Before each test, if the spent provider cost is already at least the limit, that test and the ones after it are `skipped (budget)` and are not sent to the judge. The test that crosses the limit still finishes its remaining steps and its completeness call. A call that reports no provider cost makes the limit unknowable, so later tests are skipped the same way. A limit of zero skips every test. Skipped tests still get a step count and the deterministic checks.

### Storage

Nothing is overwritten. A run writes `<evaluation folder>/judge/<timestamp>/` with `judge.json`, `table.csv`, and `table.md`. The same timestamp gets a `-2` suffix. `judge.json` holds the judge model, the prompt version and hash, the rubric, the case list, the step split, per-test per-step scores, the cost, and the aggregation. Files are redacted the same way as the other evaluation files. API keys are not written.

The table has one row per judged or skipped test and a total row. Columns: test id, set (`tune` or `held-out`), steps, efficiency, factuality, completeness, unscored steps, and the deterministic checks above.

`python -m ecgpipeline evaluate judge <folder> [--tests ...] [--cost-limit USD]` writes that folder and prints the table. `evaluate judge-show <judge folder>` prints a saved table (an evaluation folder prints its latest table). `GET /api/evaluation/judge?folder=<evaluation folder>` is read-only and lists the judge runs, including the latest table. The Evaluation page shows that latest table only when `useAppMode().showInspection` is true. The page does not start a judge run.
