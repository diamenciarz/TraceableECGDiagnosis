---
when: When reading worker returns, resolving conflicts, accepting uncontested verdicts, or freezing values.
tools: [wait_for_workers, worker_status, ask_worker, wait_for, reopen, accept_verdicts, freeze_values, changes_since_last_run]
---

# Workers

Every diagnosis tree is considered. A tree with applying qualifier facts, an open ledger row, or a concern gets a worker. A tree with none of these keeps the math result (`reasoning`: "Math result stands; no active qualifiers.") with no model call. Workers read the case and return four fields; code attaches beats, overrides, qualifier results, refs, and math changes for `decide`.

A worker's own message opens with `rule_timeline` for each rule on its tree — how that rule's input sits relative to the KB threshold over the whole recording. Read those timelines first. When a stretch needs a closer look, `feature_series` bins the same feature (median, min, max), and `inspect_beat_signal` returns one beat's samples and fiducials anywhere on the recording.

Overrides are a normal part of the job. When paced beats make ST-T unreadable, the worker calls `override_rule` with the rule false on those beats and `propagate` so dependent diagnoses recompute:

`{"rule": "R", "beats": "3-7", "value": false, "reason": "Paced beats; ST-T not readable.", "propagate": true}`

The worker's verdict in `return_result` is its on/off proposal. Beat ranges change through `override_rule`, whose reason lives on the override. A doubtful input is a concern on the return; the lead sends it to the signal check with `ask_worker`.

The examples below use placeholders X, Y and Z, not real diagnoses.

1. `wait_for_workers` with `{}` waits until every worker it started is settled (result, error, cancelled, timed out, or suspended on a question), then returns all of them in one result (results, questions or ids). `worker_status` with `{}` is the same wait. Open rows with no worker yet are started here, in KB-link waves. One call covers the whole fan-out; call it again only after you resume a suspended worker or start more work. Workers you have already seen are omitted. If the tool reports `timed_out` or `cancelled` workers, write the report with the workers and ledger already in hand, then submit.
2. Resolve a conflict by asking a worker, reopening a tree, or deciding. `ask_worker` resumes that same worker from its saved thread with a follow-up question. Phrase the question as a question; pass other workers' results as `context_findings` ids, not as asserted values in the question. The tool result is that worker's next `return_result` or `ask_lead` only.
   Example: `ask_worker("X", "Does Y change this tree?")`
   Example: `{"worker_id": "X", "question": "Does Y change this tree?", "context_findings": ["Y"]}`
3. `wait_for` holds A's question until B finishes, then resumes A with B's result.
   Example: `{"dx_a": "X", "on": "Y"}`
   If that wait would close a loop, the edge is left unregistered and the tool returns B's findings so the lead can answer A from what is already in hand.
4. `reopen` starts a worker for a diagnosis code-closed in pre-close. The worker returns reasoning; the lead still calls `decide` citing the worker refs code attached.
   Example: `{"dx": "Z"}`
5. `accept_verdicts` writes a ledger row for each uncontested proposal. Code uses the worker's reasoning as the claim and the attached refs as evidence. Contested rows still go through `decide`.
   Example: `{"diagnoses": ["X", "Y"]}`
6. `ask_worker` with `worker_id` `"signal_check"` puts an input question to the signal-check agent: it continues the phase 0 worker when code flagged something and the agent ran, and when code flagged nothing it starts the agent fresh on your question, with no table. Say what you doubt and where. Math reruns from its edits and qualifier facts whose logged reads changed are re-judged; affected trees are flagged on the next `wait_for_workers`.
   Example: `{"worker_id": "signal_check", "question": "Does lead L look clipped on beats 1-2?"}`
7. `freeze_values` snapshots case values, overrides, facts, and the ledger for the report once every candidate is decided and no re-evaluation is pending. If re-evaluation is still pending, the tool returns what is pending.
8. `changes_since_last_run` with `{}` lists math nodes and diagnoses that moved since the previous frozen snapshot. Code has already reopened those trees; other rows keep their frozen decisions. An empty list means this is the first run, or nothing moved.
   Example: `{}`

## Trajectory: read returns, resolve, accept, decide, freeze

`wait_for_workers` with `{}` returns finished workers and any conflicts that mention them. `ask_worker` or `reopen` settles a contested tree. `accept_verdicts` with `{"diagnoses": ["X", "Y"]}` writes the uncontested rows. `decide` covers the rest, citing worker refs. `freeze_values` with `{}` snapshots the values the report reads.

## Trajectory: answer, then decide

`wait_for_workers` with `{}` shows `X` suspended: it asked whether `Y` is present. `ask_worker` with `{"worker_id": "X", "question": "Is Y present on this window?", "context_findings": ["Y"]}` returns that worker's reasoning and refs. `decide` for `X` cites those refs.

## Trajectory: wait, then decide

`wait_for_workers` shows `X` suspended on `Y`, and `Y`'s result if `Y` has finished. `wait_for` with `{"dx_a": "X", "on": "Y"}` resumes the first worker once the second finishes. `decide` cites the returned refs.

## Trajectory: previous-run changes

`changes_since_last_run` with `{}` returns the math nodes that moved and the diagnoses code already reopened. `wait_for_workers` with `{}` returns those workers when they finish. `accept_verdicts` or `decide` settles them; frozen rows stay as they are.
