# Spec: simulated live ECG

Status: Implemented on 2026-10-20: replay and device sessions update delineation, rules, the timeline, and the viewer as samples arrive.

## Goal

Show a recording arriving as a live stream, with delineation, rule evaluation, the diagnosis ranking and the timeline updating as samples arrive. The back end must handle a real device stream later, not only a replay.

## Source

**STAFF III** replay. Its recordings run for several minutes and carry balloon-inflation regions, events and the occluded artery in `label.json`, which can be drawn as markers ("balloon inflated"). LUDB and PTB-XL recordings are one 10 s analysis window, so there is nothing to stream.

Event markers come from the replay metadata and are shown to the user; they are never given to the reasoning agent.

## Back end

- A `LiveSource` interface with `append(chunk)` and two implementations:
  - `ReplaySource` appends N seconds of a recorded file every N seconds, with a speed factor;
  - `DeviceSource` accepts chunks posted by a real recorder (`POST /api/live/{id}/chunks`).
- A `LiveSession` owns a growing buffer under `data/uploaded/live/<session>/`, flagged `append_only` in the record metadata.
- Ingest appends samples to an in-memory tail. It does not touch the file or the cache. A session worker flushes one whole `.npy` snapshot per pass, including the final flush when the stream stops or the replay ends.
- Window k on the existing analysis grid is due at `(k+1) × window + edge pad`. Each due interior is delineated once, with its own clipped pad. A beat belongs to the half-open interior that holds its R-peak. A successful interior is not delineated again.
- Pending windows fold into one evaluation. One result event carries the combined ranking, the timeline, and any window that failed. A failed window is not cached as valid, is retried on the next pass, and does not block later windows. `analysed_end` moves past every attempted window; coverage holds only the successes.
- Plot deltas carry `[start_sample, end_sample)`, the new samples, and the committed ranking, timeline, and coverage. At most one delta is emitted per `plot_interval_seconds` (default: the chunk interval). A flush drops delta events whose `end_sample` is at or below `n_flushed`. Reconnect with `GET` (the flushed base, `n_flushed`, and `flushed_seq`) and then `GET /events?since=<flushed_seq>`.
- **Cache:** an append-only record keeps a stable `content_identity` (`live1:` plus a uuid) in `label.json`. Delineation and rule keys use that identity, so growth does not change the key and does not drop delineated beats. Prerecorded recordings still hash their bytes.

## Reasoning in live mode

- Reasoning re-runs only when its input changes (decided 2026-10-18):
  - **Live signal:** `reasoning_auto` is on by default. The first run starts when a pass commits and no run is in flight. Windows that arrive during a run fold into the next run, chained from `previous_run_id`, over the new part `[last_run_end, analysed_end)`. A failed window is an explicit failed slot, not a silent gap. `POST /api/live/{id}/reasoning-auto` turns the switch off or back on; turning it on while idle starts one run for every pending window. A session `token_cap` (default off) pauses further auto starts for the rest of the session (`reasoning_paused: "token_cap"`) without clearing the switch. The doctor's stop of an auto run turns the switch off. Stop of the session waits for the in-flight pass and does not cancel an in-flight run; after a successful final flush, one last run covers any committed tail, including a partial last slot, when the switch is on and the cap is not reached. A failed run does not restart until another pass commits. Live reasoning runs continuously. Paid runs are about the session length divided by the time one run takes, and that number grows without bound. While one live session is reasoning, every other reasoning start in the app gets 409; a start from this session that hits that lock is deferred until some run finishes. A pre-agent exception is logged, recorded on the run, marked failed, and releases that lock. The API still accepts a reasoning interval; the reported interval is the slot length.
  - **Stored (constant) recording:** one reasoning run; re-run only when the user moves the analysis window, after the window stops moving.
  - Otherwise the cached result is shown.
- Each run may revise every decision on its window.
- Later: cheaper incremental runs that reuse the previous run's conclusions and only re-examine what changed. The "changed since last run" widget (`reports_widgets.md`) shows the difference.
- Token use per live session is shown. Proposed (not decided): a session cap that stops automatic re-runs when reached, while math-engine updates continue.

## Front end

- A `useLiveSession` hook on `EventSource` (the builder and extractor already push SSE; their pattern is reused).
- Live plot mode (scrolling or sweep), a **Follow live** toggle on the window slider, a growing timeline, event markers, a **Live** badge in the header.
- The live session follows the gating rules in `../viewer/DESIGN_SYSTEM.md` Part D.

## Open questions

- **Decided (2026-10-23):** the demo uses four STAFF III records. Inflation records `039c`, `077c`, and `096c` are replayed against healthy baseline `039b` (own choice: same patient as `039c`, cath-lab baseline before inflation). Admission-note contexts are ranked by difficulty: `039c` most suggestive, `077c` intermediate, `096c` least suggestive. The level is shown only to the user and stored in `ground_truth.demo_difficulty`. Admission notes apply per patient, so `039b` is its own demo patient with a neutral note (own choice) and `039c`'s note never reaches the baseline.
- **Decided (2026-10-23):** playback speed is 1× real time.
- **Decided (2026-10-23):** rules and live reasoning use a fixed 10 s grid from sample 0. A heartbeat belongs to the slot that contains its R-peak. This is not a rolling window.
- **Open:** chunk interval (proposed 2 s). Default: 2 s chunks.
- **Open:** whether there is a per-session token cap, and its size. Default: cap off (own choice). A caller can set one; math updates continue either way.
