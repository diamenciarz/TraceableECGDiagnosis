# KB builder: shared state and file access

Status: revised after Mike's review, for Stan's approval. No code changes yet.
Base: master `f660836` (includes STA-100 and STA-101). Trigger: `run_20261028_141330` died at lead turn 10.

## 1. What happened in run_20261028_141330

Turn 10 was a single `propose_tree` call that ran for about 68 s. The commit
succeeded in memory. Then `_after_committed_write` called `decide_finding` once
per cited finding (`lead_worker.py:3358-3363`). Each call re-read and rewrote the
whole 630 KB `findings.json` (438 findings) under `exclusive_run`
(`lead_worker.py:2598-2616`). One of those replaces got `PermissionError
[WinError 5]` for 20 x 50 ms (`atomic_io.py:12-31`). `_write_findings` raised a
plain `OSError`, which `decide_finding` does not catch (it only catches
`FindingsError`, `lead_worker.py:2617`). LangGraph's ToolNode re-raises anything
that is not a validation error, so the whole run stopped.

Who held the file? Nothing in the builder process: in-process readers open, read
and close within milliseconds, and the app process never reads `findings.json`.
The most likely holder is outside the process: Defender or the indexer scanning
a freshly written 630 KB file, or the IDE's file watcher or git scan, since run
folders live inside the repo. We can't control those holders. So the
design has to (a) write far less often, (b) wait longer, off the hot path, and
(c) never kill the run when a save fails.

## 2. Concurrency sources

| Source | Where | What runs at once |
|---|---|---|
| Lead parallel tool calls | LangGraph ToolNode thread pool (traceback shows `concurrent/futures/thread.py`); turns 5 and 6 ran 4 `ask_sections` at once | Any lead tools in the same AI message |
| Lead write serialization | `context_offload.py:1187-1207` (`_write_lock`, only for names in `serialized_write`, `context_offload.py:310-352`) | Graph writes, memory and concepts are serialized. `decide_finding`, `finish_sections`, `ask_sections`, ledger and task tools are not. |
| Worker pool per `ask_sections` call | `lead_worker.py:2307-2324`, cap `max_parallel_workers` | Pools nest: N parallel `ask_sections` x pool cap worker threads, all sharing the run dir |
| Worker tool calls | `lead_worker.py:1190-1209` forces `parallel_tool_calls=True` | Several `submit_finding` calls per worker turn. They share `holder`, guarded by `_holder_lock` (`lead_worker.py:947-952`). |
| LLM callbacks | cost rows via `llm_cost.append_jsonl_row` (`llm_cost.py:192-197`) from every worker thread | Appends to `cost.jsonl` |
| Progress loggers | `progress.py:240-480`: lead logger plus one `WorkerActivityLogger` per worker | Appends to `execution_log.jsonl` under `file_access` |
| Middleware state | `context_editing.py:1561-1591` (STA-97 stub), `context_offload.py:1244-1270` (offload) | Both return `Command(RemoveMessage(REMOVE_ALL), ...)` from a tool thread |
| Graph autosave | `GraphBuilder.py:265-302` rewrites `Graph.graphml` after every successful mutation (or once per `deferred_autosave` block) | Any thread that mutates the graph |
| Checkpoints | `checkpointing.py:131-185` holds the graph lock and `file_access` on every artifact while copying | Blocks every writer for the copy duration |
| Viewer/app process | `BuildKbWindow.tsx:408` polls stats every 800 ms → `builder_service.py:1234-1313` reads `Graph.graphml`, `section_ledger.json`, `execution_log.jsonl`, `cost.jsonl`, `workers.jsonl`, `run_manifest.json`, and stamps `node_history.json` | A separate process. In-process locks don't apply to it, and `flock` is a no-op on Windows (`run_records/locking.py:31-40`). |
| Builder subprocess | `builder_service.py:490`, `builder_worker.py:59-95` | One run per subprocess. Nothing prevents two processes from opening the same run dir. |

## 3. Shared state and run files

"Read back" means the file is read from disk mid-run as an input to logic, not
only at start or resume.

| State / file | Writers | Readers | Lock | Read back mid-run? | Save failure fatal? |
|---|---|---|---|---|---|
| `findings.json` | `_reserve_worker_ids`, `_store_submission`, `_store_findings_only` (worker threads, `lead_worker.py:1234-1348`); `_reject_undecided`, `decide_finding` (lead, `2396-2635`) | `_read_findings` without a lock: `_section_digest` 2360, `_undecided_rows` 2372, `_node_ids_from_decisions` 2461, every wrapped graph tool 3588, read tool 3717; `section_ledger._load_findings` 846 (state message, 685-1063); `ask_sections_cache._load_stored_findings` 155; checkpoint copy | `exclusive_run` + `file_access` for writers, none for readers | Yes, on every graph tool call and every state message | Yes: the `OSError` escapes (this crash). In a worker thread it escapes `fut.result()` at 2323. |
| `section_ledger.json` | `_with_ledger` (`section_ledger.py:559-574`), `revisit` (1693-1750), called from worker threads via `_record_on_ledger` (`lead_worker.py:1351-1406`) | `load_ledger` everywhere, state message, viewer (`builder_service.py:1271`) | `exclusive_run` for writers | Yes | Yes |
| `ask_sections_cache.json` | `store_cached` (`ask_sections_cache.py:268-293`) | `load_cache`, hydrate reads `findings.json` (167-182) | `exclusive_run` | Yes | Yes |
| `global_rules.json`, `playbook.json` | `_with_rules` (`global_rules.py:117-132`), `playbook.py:318` | `require_known_rule` (395) is called from history_changes under the graph lock | `exclusive_run` | Yes | Yes |
| Graph (`GraphBuilder.G`) and `Graph.graphml` | Graph tools under `kg._lock`; autosave (`GraphBuilder.py:269-276`, which swallows errors) | Workers read `G` without the lock: `build_briefing` → `_search_node_ids`/`_node_line` (`lead_worker.py:899-907`), `expand_node_fields` (736-748); `_rules_missing_results_in` iterates `G` (2482-2500); viewer | `kg._lock` (RLock) then `file_access` | No (memory is the source) | No: autosave failure is only logged, so memory and disk silently diverge |
| `node_history.json` | `NodeHistoryLog.append`/`record_entry` (`node_history.py:528-600`), `mark_extracted` (693) | `events()`, `entries()`, `extracted_ids()` (703-720), viewer stamp | `file_access` | Yes: **every write reloads from disk first** (`_reload` at 543, 579, ...) | Yes |
| `memory.json` | `tools.py:746-833`, `context.py:83-139` | Memory injection every model turn | graph lock (review edits) then `file_access` | Yes | Yes |
| `tasks.json` | `tasks.py:39-146` | `_tasks_line` in the state message (`context_offload.py:1000-1014`) | `file_access` | Yes | Yes |
| `unlocked_tools.json` | `save_unlocked_tools` (`skill_index.py:183`) | `load_unlocked_tools` (`skill_index.py:143-180`), which returns empty on any error | `file_access` | Yes | Yes |
| `diagnosis_concepts.json`, `pending_tree.json` | `diagnosis_concepts.py:33-170`; `tree_write._save_store` (1560-1571) | the same modules | `file_access`, graph lock | Yes | Yes |
| Committed citations | `tree_write._remember_commit` (`tree_write.py:291-303`) | `take_committed_citations` (286), `lead_worker.py:3351` | none (module global dict keyed by run path) | n/a | n/a |
| `messages.json` | `streaming._persist_thread` (`streaming.py:15-21, 85-91`), **called for the lead and for every worker** (worker `run_agent_streaming(..., run_path=run_path)`, `lead_worker.py:1225-1230`) | `load_messages` on resume (`thread_state.py:37`) | `file_access` inside `replace_text` | No | No (errors swallowed) |
| `run_log.jsonl` | `append_event` (`run_records/log.py:100-114`) | viewer; `read_run_log` | `exclusive_run` | Rarely | Yes |
| `workers.jsonl` | `record_worker_event` (`workers.py:162-172`) from worker threads | `load_worker_events` (139-160), viewer | `file_access` | Yes, in stats | Yes |
| `execution_log.jsonl` | progress loggers (`progress.py:334-371`) | `_restore_cursor` at start (`progress.py:244-260`), `workers.py:75-90` (tail scan for turn), viewer tail (`builder_service.py:1405-1425`) | `file_access` | Yes (turn lookup) | Yes |
| `cost.jsonl` | `llm_cost.py:192-197` (append) | viewer, `cost.py` | `file_access` | No | Yes |
| `context_offload.jsonl` | `context_offload.py:894` | `context_offload.py:183` | `file_access` | Yes | Yes |
| `progress.json`, `continuation.json`, `run_manifest.json` | `continuation.py:127-233`, `run_metadata.py:57-344` (read-modify-write under `file_access`) | viewer (`builder_service.py:742, 1355`), resume | `file_access` | Yes (manifest RMW) | Yes |
| Section index / corpus | `section_index.py:656` (build time only), `corpus.py:161` | lookups | none | No (read-only during a run) | n/a |

## 4. Races and hazards

1. **Save failure kills the run.** `replace_text` raises `OSError` and only
   `FindingsError`, `LedgerError` and similar are caught (`lead_worker.py:1299, 1346, 2425, 2617`;
   `section_ledger.py:574`). The ToolNode re-raises, so the run dies. In a worker the same
   error escapes `fut.result()` (`lead_worker.py:2323`) and ends all of `ask_sections`.
2. **Writes are far too frequent.** One `propose_tree` rewrites the 630 KB findings file
   once per cited finding (`lead_worker.py:3358-3363`), the graph once per mutation
   (autosave), and `node_history.json` once per event. Each rewrite gives a scanner
   another chance to lock the file.
3. **Unlocked readers race the writers.** On Windows, an open reader handle without
   `FILE_SHARE_DELETE` makes `os.replace` fail. On POSIX it's harmless, which is why tests never see it.
4. **Silent "empty" on read errors.** `section_ledger._load_findings` (846-853),
   `ask_sections_cache._load_stored_findings` (155-165), `load_unlocked_tools` (150-155)
   and `NodeHistoryLog._load` (415-427) return an empty payload on `OSError` or bad JSON.
   For node history this means data loss: a write reloads first, gets "empty" on a
   transient read error, appends one event and replaces the 216 KB history with it
   (`node_history.py:542-556`). The same pattern exists for `unlocked_tools` and tasks.
5. **Memory and disk diverge.** `propose_tree` commits the graph in memory, then
   records decisions one by one. If decision 3 of 5 fails, the graph has the nodes,
   findings 4-5 stay undecided, and `_COMMITTED` was already popped
   (`tree_write.py:286-288`). A retry of `propose_tree` is not idempotent. Likewise
   `_run_worker` stores the submission (`1588`) and then the ledger (`1597`): two files and two
   commits, so a failure between them leaves findings without ledger answers.
6. **Workers read the graph without the lock.** `build_briefing` and `_worker_task` iterate
   `graph.G` in worker threads (`lead_worker.py:899-907, 1147-1156`) while a parallel lead tool
   (e.g. `propose_tree` in the same AI message as `ask_sections`) mutates it. Result:
   "dictionary changed size during iteration". `build_briefing` runs outside `_run_worker`'s
   try (`lead_worker.py:1447`), so this also kills the run.
7. **Workers overwrite the lead's `messages.json`.** Every worker streams with the lead's
   `run_path` (`lead_worker.py:1225-1230` → `streaming.py:85`). If a run stops or crashes
   during `ask_sections`, resume loads a worker conversation as the lead thread.
8. **Three lock families with no enforced order:** `kg._lock` (RLock), `exclusive_run`
   (per-run RLock + flock), `file_access` (per-path RLock). The docstring order (graph,
   then file) is only a convention. `require_known_rule` takes `exclusive_run` under
   the graph lock (`history_changes.py:1094`), and `_edit_memory` takes graph then file
   (`tools.py:822-834`). Today no path takes them in reverse, but nothing prevents it.
9. **Cross-process locks don't work on Windows.** `_flock` silently returns when `fcntl` is
   missing (`run_records/locking.py:31-40`). The app process gets no protection, and
   neither does a second builder process on the same run dir.
10. **Parallel whole-state replacements.** The STA-97 stub (`context_editing.py:1579-1581`) and
    `offload_context` (`context_offload.py:1267-1269`) return `RemoveMessage(REMOVE_ALL)`
    built from the pre-batch state. If two such Commands come out of one tool batch, the
    second wipes the first tool's `ToolMessage`. The provider then sees a tool call with
    no result.
11. **Autosave defer flag is per instance, not per thread** (`GraphBuilder.py:222, 278-302`).
    Two threads in `deferred_autosave` blocks clear each other's flag, and a pending save can be lost.
12. **Checkpoints miss state.** `ARTIFACTS` (`continuation.py:55-76`) lists neither
    `section_ledger.json` nor `ask_sections_cache.json`. A
    resume from a checkpoint has findings without the ledger that refers to them.
13. **Appends are fine but scattered.** `append_text` opens, writes one line and closes under
    `file_access`. On Windows a reader doesn't block an append (Python opens with
    share read/write), so these are not the crash source. But there are 6 call paths
    with 3 different locks (`exclusive_run` for run_log, `file_access` elsewhere,
    none in `builder_service._append_log_line` at 321-327).
14. **Tight retry budget.** 1 s total (`atomic_io.py:12-13`) is shorter than a typical
    antivirus scan of a fresh file, and the retry sleeps while holding every lock the
    caller holds (`exclusive_run`, the graph lock), so all workers stall with it.


## 5. Design: one RunState per run

**No paid run until issues 1, 2 and 3 are merged.** Until then a long run can still
die on a save, lose node history on a transient read error, or resume from a
checkpoint without the ledger. Short free runs with fake runners are fine.

### 5.1 Shape

```
RunState (src/graph_building/run_state.py)
  lock: threading.RLock              # the only in-process lock for run state
  graph: GraphBuilder                # GraphBuilder gets this lock injected
  stores: dict[name, Store]          # findings, ledger, ask_cache, rules, playbook,
                                     # node_history, memory, tasks, unlocked_tools,
                                     # diagnosis_concepts, pending_tree
  version: int                       # bumped by every committed transaction
  persister: Persister               # versioned files + state manifest (5.3)
  logs: RunLogs                      # append-only streams
```

* **Single source of truth is memory.** `RunState.load(run_dir)` reads the newest
  complete state manifest once at start (new run, fork, continue, resume). After that
  no code reads a run JSON file to make a decision.
* **Writes go through one transaction API.**
  `with state.write("decide_findings") as tx: tx.update("findings", fid, fn)`.
  It takes `state.lock` and works on the stores copy-on-write (5.2). On a clean exit it
  installs the new store values, bumps `version` and marks the touched stores dirty.
  On an exception it discards the draft. Nothing needs restoring, because the
  committed values were never mutated.
* **Reads go through snapshots.** `state.read()` returns a `Snapshot` that holds
  references to the current store values and the current graph. No copy is made
  (5.2). Workers, the STA-96 state message, `read_findings`, briefings and cache
  hydration all read snapshots.
* **Rules:** never hold `state.lock` while calling an LLM, sleeping, or doing file I/O.
  Validation in `propose_tree` is CPU-only and may run under the lock.

### 5.2 Immutable values and snapshot cost

* **Stores are immutable values, replaced on write.** A store value is a
  `MappingProxyType` over a dict whose rows are frozen too (mapping proxies and tuples,
  built by `freeze()`). A transaction never edits a committed value. `tx.update(store,
  key, fn)` copies the top-level dict once per transaction (a shallow copy), and
  replaces only the rows it changes with new frozen rows. Commit swaps the store
  reference. A mutation attempt on a committed value raises `TypeError`, so a
  snapshot can't be corrupted by accident. The persister serializes with a
  `default=` hook that turns proxies back into dicts. No new dependency is needed. If
  profiling ever shows the shallow copy matters, `pyrsistent` maps are a drop-in
  replacement.
* **A snapshot is a tuple of references:** `(version, {name: value}, graph)`. Taking one
  under the lock costs about 1 µs. Readers keep it as long as they like.
* **The graph is copy-on-write as well, and the draft lives on the transaction.** The
  first graph mutation in a transaction makes `G.copy()` and mutates the copy. The copy
  is `tx.graph_draft`; it is published only at commit, by `_commit_graph` from the
  transaction's own draft (never from `_graph_value()`). `builder.G` is a property: the
  owner thread of an open transaction sees its draft (read-your-writes, so existing
  `self.G` / `kg.G` sites keep working); every other thread sees the last committed
  graph. `state.read()` and `_graph_value()` always return the committed graph. A set of
  `builder.G` is allowed only inside a transaction (it writes the draft) or in
  attach/load under the lock (`_publish_graph`). Commit freezes the draft and publishes
  it. Abort drops the draft and publishes nothing, which gives graph rollback for free.
  Old snapshots keep the old frozen graph object, which nobody mutates, so a reader that
  is iterating it is safe while a commit swaps the reference. We do not use
  `G.copy(as_view=True)`: a view follows the live graph, so a reader iterating it while
  the writer mutates would hit "changed size during iteration" again.
* **Rough cost (measured on run_20261028_141330, Linux box, CPython):**

  | Operation | Today | Proposed |
  |---|---|---|
  | Snapshot for a reader | `json.load` of 630 KB findings, about 4 ms (deep copy is similar), on every graph tool call and state message | about 1 µs (references only) |
  | Write one finding decision | read + dump + replace 630 KB, per finding | shallow copy of a 438-key dict (~10 µs) + one frozen row |
  | Graph mutation per transaction | in place (unsafe for readers) | `G.copy()`: 0.17 ms at 103 nodes/17 edges; linear, so about 2-5 ms at 2k nodes/4k edges, once per transaction, not per mutation |
  | Persist findings at a commit point | per decision | `json.dumps` ~4 ms + sha256 ~0.3 ms, only if dirty, outside the lock for file I/O |

  So per `propose_tree` the overhead is a few ms in total, against seconds of disk
  churn today.

### 5.3 Who writes: worker results and one apply step

* The lead's tools write through `state.write`. ToolNode may still run lead tools in
  parallel, because they serialize on one lock. The `serialize_writes` / `_write_lock`
  machinery in `context_offload.py` is deleted.
* **The locking contract (STA-478).**
  1. A transaction belongs to the thread that opened it. `state.write()` takes
     `state.lock` (an `RLock`), creates the transaction and registers it in a
     `threading.local`; the lock is held until commit or abort. `state.active_tx()`
     answers for the calling thread only; there is no shared `_active_tx`. The
     `Transaction` mutators refuse any other thread (`RuntimeError`).
  2. A nested `state.write` / `run_transaction` on the owner thread joins the open
     transaction and does not commit at inner exit. A second thread blocks on the lock
     and then opens a transaction of its own.
  3. **One transaction per write-tool call, including its pre-reads.** `wrap_graph_writes`
     opens it around `_read_findings`, `_citations_for_committed_write`, the argument
     expansion, the tool function and `_after_committed_write`. A tool that reads outside
     the transaction and replaces the whole value inside it loses a parallel call's update
     (a lost update with no error). The read tools (`view_draft`, `read_history`,
     `get_all_ecg_nodes`, `get_edge_details`, `get_node_details`, `query_node_names`,
     `list_global_rules`) and `read_findings` open none and stay parallel. An exception
     that leaves the wrapper aborts the whole transaction, draft graph included.
  4. The citation mailbox is gone. `propose_tree` records the accepted citations on
     `tx.citations`; the wrapper reads them while its `with` is still open and
     `decide_findings` joins the same transaction, so the graph, the history and the
     decision commit together.
  5. No thread may be started and awaited inside a `state.write` block: it would wait on
     the lock its parent holds. The `ask_sections` worker pool runs outside any
     transaction.
* **Workers never write.** A worker gets a snapshot at dispatch (section text, node
  fields, rules, ledger entry) and keeps findings in its `holder`. It returns a
  `WorkerResult`:

  ```
  WorkerResult
    worker_id, section_id, snapshot_version
    findings: tuple[Finding]       # ids namespaced by worker_id (w12-f3)
    ledger_answers: tuple[Answer]
    pointers, digest, cache_row
    ok: bool, error: str | None    # run_job catches everything
  ```

* **One apply step.** `ask_sections` collects results as futures complete and calls
  `apply_worker_result(state, result)`, which runs one `state.write` transaction against
  the **current** state, not the snapshot the worker read. It first checks for
  conflicts, then applies findings, ledger answers and the cache row together, or
  nothing:

  | Conflict | Check against current state |
  |---|---|
  | Same finding twice | a stored finding with the same content key (section id, normalized statement, span set) from another worker |
  | Same id twice | the finding id already exists. If the stored content is identical and from this worker, it's a re-apply and a no-op `ok`. Otherwise it's a conflict. |
  | Same node twice | a finding proposes a new node whose normalized label already exists in the graph or in another stored finding's proposal |
  | Ledger answer | the question was answered after `snapshot_version` by another worker |
  | Removed target | a finding cites or targets a node id that is no longer in the graph |
  | Section state | the section was finished or failed by the lead after dispatch |

  **Partial apply (Stan's decision, 2026-10-28).** Everything that doesn't conflict is
  applied in one transaction. An identical duplicate (same id and same content, or the
  same content key with identical content) is not a conflict: it is merged quietly and
  the existing id is kept. A real conflict is the same id or content key with different
  content, or any other row of the table above. That item is dropped, together with
  everything in the same result that depends on it (ledger answers, pointers and the
  cache row that cite a dropped finding). A conflict never raises and never stores a
  duplicate. The result row comes back as `ok: true, partial: true` (or `ok: false` if
  nothing was applied) with `dropped: [{"kind": "duplicate_finding", "finding": "w12-f3",
  "existing": "w07-f1", "dependents": ["answer q4"]}, ...]` and a one-line text the lead
  can act on (for example "w12-f3 left out: node N41 was removed after w12 started;
  re-ask the section"). The accepted part is one transaction, so a failure while
  applying it still rolls back the whole accepted part.
* **Prevention before detection:** `ask_sections` keeps an in-flight set of section ids
  in RunState. Asking a section that is already in flight is a normal tool error naming
  the worker that has it. Detection still covers parallel `ask_sections` calls that
  race between the check and dispatch, and sections reached through different routes.
* This replaces the two-commit `_store_submission` / `_record_on_ledger` pair, and
  `_reserve_worker_ids` becomes a counter in memory.
* Workers stream without `run_path` persistence. Only the lead writes `messages.json`.

### 5.4 Persistence: versioned files and a state manifest

* **Layout.** Every persisted store lives in `run_dir/state/` under a versioned,
  never-reused filename: `<store>.v<version>.<ext>` (for example
  `findings.v000412.json`, `Graph.v000412.graphml`). A store that didn't change keeps its
  older file. Last, the persister writes `state/manifest.v000412.json`:

  ```json
  {
    "format": 1,
    "version": 412,
    "created_at": "2026-10-28T13:22:31Z",
    "label": null,
    "files": {
      "findings":       {"path": "findings.v000412.json", "sha256": "…", "bytes": 630265},
      "section_ledger": {"path": "section_ledger.v000409.json", "sha256": "…", "bytes": 125365},
      "graph":          {"path": "Graph.v000411.graphml", "sha256": "…", "bytes": 60211}
    }
  }
  ```

  (`run_manifest.json` already exists for run metadata. The new file is always called
  the *state manifest* to keep them apart.)
* **Write order.** Each new store file goes to a tmp file, is flushed and fsynced, then
  `os.replace(tmp, final)`. The manifest is written the same way, after every file it
  lists. A version exists only once its manifest exists. Every target name is new, so
  an outside reader holding yesterday's file can't block today's write. The WinError 5
  case from this crash (replacing a file someone holds) goes away, rather than just
  being retried. The bounded backoff (50 ms doubling up to 1 s, 10 s total per file)
  stays for the rare scanner lock on the tmp file.
* **Commit points:** the end of every lead tool call (in the existing middleware
  `wrap_tool_call`), the end of `ask_sections`, stop, and run end. `state.persist()` takes
  the lock briefly, serializes the dirty stores to bytes and records the version, then
  releases the lock and does all file I/O outside it.
* **Idempotent:** a save writes the full value of each dirty store at one version. A
  failed save leaves the stores dirty, and the next commit point writes a new version.
  Nothing is re-applied: the state change happened once, in memory.
* **Errors become tool text, not exceptions.** If a save fails after the budget, the
  middleware appends to the tool result:
  `Error: saved in memory, but writing state v412 failed (WinError 5). Do not repeat
  this call. The next tool call retries the save.` The run stops cleanly through the
  stop path only after 3 consecutive failed commit points, or if a labelled checkpoint
  or the run-end save fails.
* **Resume** lists the manifests newest first, and loads the first one whose files all
  exist and match their `sha256` and `bytes`. Partial versions (files without a
  manifest, or a manifest whose files are missing or don't match) are ignored, logged
  and later pruned. Hashing about 1.5 MB takes a few ms.
* **Pruning** runs after a successful persist, outside the lock. It keeps the newest 3
  manifests plus every labelled checkpoint manifest, deletes the other manifests first,
  then deletes every file in `state/` that no kept manifest references and that is
  older than the newest manifest. A delete that fails (a reader holds the file) is
  skipped and retried at the next prune. A held old file never blocks the run.
* **Far fewer writes:** `_after_committed_write` decides all committed findings in one
  transaction, so one `propose_tree` gives at most one new findings file. Graph
  autosave per mutation is deleted.
* **Append-only logs** (`run_log`, `workers`, `execution_log`, `cost`,
  `context_offload`) stay at the run root, unversioned, and go through
  `state.logs.append(stream, row)`: one lock per stream, open-append-close, one complete
  line per write. They are never read back mid-run. Turn and checkpoint counters that
  `workers.py:75-90` and `progress.py:244` recover from the log tail become in-memory
  counters, read from the log only at load. After a crash the logs may hold lines newer
  than the loaded manifest, so resume appends a `resumed_from` event naming the version.
  `state.lock` may be held while appending. Log locks never take `state.lock`. That is
  the only lock order.

### 5.5 Store registry, checkpoints, resume and fork

* **One registry, `STORES`, defined in issue 1**, maps a store name to its filename
  stem, format (json/graphml), serializer and loader. The persister, the state manifest,
  `RunState.load`, `continuation.ARTIFACTS`, fork and `ensure_run_files` all derive from
  it, so the ledger and the ask cache can't be forgotten again. Issue 1 registers
  findings, section_ledger, ask_sections_cache, global_rules and playbook. Issue 2 only
  adds entries (graph, node_history, memory, tasks, unlocked_tools,
  diagnosis_concepts, pending_tree). It doesn't change the format.
* `RunState.load` is strict: if no manifest is complete, or a store fails to parse, that
  is a startup error naming the file. It is never silently empty, which deletes the
  "return {} on error" readers.
* **A checkpoint is a labelled manifest.** `create_checkpoint` runs `state.persist()`,
  which must succeed, then writes the manifest with `"label": "<name>"`. Pruning never
  deletes a labelled manifest or its files. Nothing is copied, and no lock is held
  across file I/O. Restore loads that manifest. Fork copies the files one manifest
  lists into a new run's `state/` and writes it as that run's `manifest.v<same>.json`.
* **Old runs (Stan's decision, 2026-10-28):** no compatibility reader. A one-off script
  (`scripts/migrate_run_state.py`) converts a flat run dir into `state/` plus a v1
  manifest. It converts `data/graph_building/runs/` in place, and writes converted
  copies of `data/graph_building/archivized_runs/*` to
  `data/graph_building/archivized_runs_v2/`. The originals in `archivized_runs` are
  never modified; the viewer lists archived runs from `archivized_runs_v2`.

### 5.6 Viewer and app

* The app finds the current state through the manifest only. `current_state(run_dir)`
  lists `state/manifest.v*.json`, takes the newest that parses and whose files exist,
  and returns the paths. It skips the hash check: the builder hashes, and the viewer only
  needs a complete version. Files are never rewritten in place, so the viewer can't see
  half a file. Appends are whole lines, and the existing tail reader already drops a
  trailing partial line.
* App readers use one helper, `read_run_file(path)`: read the bytes in one call, close,
  then parse, with up to 3 retries of 100 ms on `PermissionError` or `FileNotFoundError`.
  On `FileNotFoundError` the manifest is re-resolved first, because pruning may have
  removed an old version. Evaluation and the other offline readers of `Graph.graphml`
  switch to `current_state` too.
* The builder's live stats come from disk, about one commit point behind. That is
  fine for an 800 ms poll. The `node_history.json` stamp in `builder_service.py`
  becomes a read of the manifest version.
* A second builder on the same run dir is refused at `RunState.load` with an exclusive
  `builder.pid` create (`O_EXCL`). This replaces the `flock` that does nothing on Windows.

### 5.7 What gets deleted (no shims)

* `run_records/locking.exclusive_run` and `.run_records.lock` (every use, including `run_records/log.py:111`).
* `file_access` for run files. `file_queue.py` stays only for shared non-run files
  (`llm_settings`, skills folders, corpus), or is deleted if those move to `replace_bytes`.
* `_read_findings` mid-run calls, `section_ledger._load_findings`,
  `ask_sections_cache._load_stored_findings`, `NodeHistoryLog._reload` per write,
  per-call `_load` in tasks, memory, unlocked_tools and diagnosis_concepts.
* `tree_write._COMMITTED`: the commit returns its citations in the transaction result.
* `GraphBuilder` autosave, `_defer_autosave`, `deferred_autosave`.
* `serialize_writes` and `_write_lock` in `context_offload.py`.
* Worker `messages.json` persistence.
* The `exclusive_run` + reread + rewrite bodies of `decide_finding`,
  `_reject_undecided`, `_store_submission`, `_store_findings_only`, `_reserve_worker_ids`,
  `_with_ledger`, `_with_rules`, `store_cached`.
* The flat store files at the run root, and the checkpoint copy in
  `checkpointing.py:131-185`.

### 5.8 Message-state risks

* **Prompt-cache byte stability** (`tests/graph_building/test_cache_markers.py`,
  `test_context_editing.py`): the prefix bytes don't change, because no message text
  changes. The risk is the STA-97 stub and offload both returning `REMOVE_ALL` from a
  tool thread (hazard 10). Proposal: apply the commit stub in `before_model` from a
  `committed_call_ids` set on the middleware, not as a tool `Command`. The next request
  is the first to contain the stub either way, so the bytes sent are identical. A new test
  asserts byte equality of the request built both ways on the same transcript.
* **STA-96 state message** (`section_ledger.py:685-1063`, `context_offload.py:1000-1049`)
  currently renders from disk. It will render from a snapshot. The output must be
  byte-identical for the same state. A golden test renders a fixture run both ways
  before the disk readers are deleted. One behaviour change: it now reflects
  the in-memory state even when a save failed, which is the truth the lead acts on.

## 6. Proposed issues

Order: **1 → 2 → 3**, with 4 after 1, in parallel with 2 and 3. Issue 1 includes the
earlier fix A. **No paid run until 1, 2 and 3 are merged.** Issue 3 holds the end-to-end
acceptance test that gates it.

### Issue 1: RunState core, versioned persistence, and the findings/ledger cluster (grok-4.6)

Add `run_state.py`: RunState, copy-on-write Store values with `freeze()`, Snapshot,
transactions, the Persister with versioned files, state manifest, resume selection and
pruning (5.4), and the `STORES` registry (5.5). Register findings, section ledger, ask
cache, global rules and playbook. Add `WorkerResult` and `apply_worker_result` with
conflict detection and partial apply, plus the in-flight section set (5.3). Rewrite `decide_finding`
(batched in `_after_committed_write`), `_reject_undecided`, worker-id reservation and
every findings reader to use it. Add the commit point in the lead middleware, with the
save-error text. Delete `exclusive_run` for these files.

Tests:
* The persister's `os.replace` raises `PermissionError` 3 times, then succeeds: the tool
  result is clean and the newest manifest matches memory.
* `os.replace` always raises: the tool returns the save error, the run continues, and
  memory has the decision once. After un-patching, the next call writes a new version
  with exactly one decision per finding.
* A crash between store files and the manifest (stop after file 2 of 3): load picks the
  previous manifest. A manifest whose file hash doesn't match is skipped.
* Pruning keeps 3 manifests plus labelled ones. A file that can't be deleted is skipped
  and pruned on the next run.
* Disk is write-only mid-run: after load, patch `Path.read_text`/`open` for `state/` to
  raise. A scripted lead sequence (ask → decide → propose → finish) still passes.
* 16 threads applying results while 16 threads take snapshots: no exceptions,
  snapshots stay internally consistent, the final manifest equals memory, and a committed
  value raises `TypeError` on mutation.
* **Two workers create the same finding** (same section, statement and spans, identical
  content, different worker ids). The first applies. The second is merged quietly onto
  the existing id, no exception is raised, and `findings` holds one copy. **Real
  conflict:** same content key, different content (for example a different target
  node). The second result's item is dropped with `duplicate_finding` naming both ids,
  and the rest of that result still applies. Also tested: the same result applied twice is a no-op `ok`, two answers to one
  ledger question conflict, and a finding targeting a removed node conflicts.
* Partial apply: a result with one conflicting finding and one clean finding stores the
  clean one, drops the conflicting one plus the ledger answer that cites it, and reports
  both in `dropped`. An identical duplicate is merged quietly with no `dropped` entry.
* STA-96 golden: the state message is byte-identical from disk-backed and RunState-backed state.

### Issue 2: Graph, node history and the small stores (grok-4.6, after 1)

Inject `state.lock` into `GraphBuilder` and make graph mutations copy-on-write inside
transactions, with `nx.freeze` on commit (5.2). Delete autosave, the defer flag and
`_COMMITTED`. Register graph, `node_history`, memory, tasks, unlocked_tools,
diagnosis_concepts and pending_tree in `STORES`. No format change. Make checkpoints
labelled manifests and fork a manifest copy. Delete the checkpoint copy code and the
remaining `file_access` uses on run files. Add `scripts/migrate_run_state.py` (5.5), now
that every store is registered, and run it on `runs/` and into `archivized_runs_v2/`.

Tests:
* A transient read error during the run can't shrink node history: there are no reads mid-run.
* A checkpoint manifest lists every STORES entry, including the ledger and ask cache,
  and survives pruning.
* Resume equals the pre-stop state, and a corrupt store fails load with its name.
* A reader iterating a snapshot graph while 100 commits swap the graph never raises
  "changed size during iteration". An aborted transaction leaves the graph unchanged.
* The existing tree_write, history and checkpoint tests stay green.

### Issue 3: Workers, tool threads and the end-to-end acceptance test (grok-4.6, after 2)

Workers get a snapshot and return `WorkerResult`s, and `run_job` never raises.
`build_briefing` reads only the snapshot. Workers don't persist `messages.json`.
Delete `serialize_writes`/`_write_lock`. Move the STA-97 commit stub to `before_model`.

Tests:
* **End-to-end crash and resume (acceptance; gates paid runs).** Fake runners, no LLM. Start
  `ask_sections` with 4 workers on 6 sections, including two workers on the same section
  through two parallel `ask_sections` calls, and a `propose_tree` that commits nodes
  citing findings. Patch `os.replace` to succeed for the first k calls of a checkpoint
  and then raise `SystemExit` (a simulated crash partway through, k swept over every
  position). Then build a fresh RunState from the run dir. Assert:
  * it loaded the newest complete manifest, and the partial version is ignored;
  * every finding in that manifest is present once (no duplicate ids or content keys),
    and none is lost compared with the in-memory state at that manifest's version;
  * every finding id cited by a graph node or node-history entry exists in findings, and
    every decided finding's target node exists in the graph;
  * the ledger answers refer only to stored findings;
  * the resumed run continues and persists a newer version.
* **Conflict through real threads:** two workers created for the same section in two
  parallel `ask_sections` calls produce the same finding: it is stored once and both rows
  are `ok`. With different content for the same content key, one item is dropped and
  reported in `dropped`, and both calls return normally.
* A worker whose briefing raises yields an `ok: false` row, and `ask_sections` returns normally.
* `ask_sections` running in parallel with `propose_tree` (fake runner) passes 100 iterations.
* `messages.json` after a stop during `ask_sections` is the lead thread.
* Two tree writes in one batch keep both `ToolMessage`s.
* Cache byte-equality: the stub applied in `before_model` matches the stub applied at commit.
* `test_cache_markers.py` and `test_context_editing.py` stay green.

### Issue 4: Logs and the app side (composer-2.5, after 1, parallel with 2 and 3)

Route `run_log`, `workers`, `execution_log`, `cost` and `context_offload` through
`state.logs`. Replace the tail scans in `workers.py:75-90` with counters. Add
`current_state` and `read_run_file` in the app, and move every viewer, stats and
evaluation reader of store files onto them. Replace the `flock` with the `O_EXCL` builder
marker. Delete `run_records/locking.py`.

Tests:
* 8 threads x 500 appends give exactly 4000 parseable lines.
* App stats survive `PermissionError` on the first two reads, and survive a prune
  removing the version they resolved (`FileNotFoundError` → re-resolve).
* The viewer ignores a partial version (files without a manifest).
* A second builder on the same run dir is refused.
* The viewer API tests stay green.
