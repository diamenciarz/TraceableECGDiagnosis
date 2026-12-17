"""The V8 wait blocks inside one lead turn; a restarted worker gets its own clock.

Measured on a real run (evaluation run aafc8c9d..., attempt at-0b4db9b1...):
91 workers ``timed_out`` events, every one on a re-started worker, none on a
first run, none longer than 8 s after the restart, and no ``model_call_deadline``
event anywhere. The wall-clock limit read the *first* ``started`` event, so a
worker restarted after 300 s was timed out on the next poll. A re-evaluation
cleared only on a new ``result``, so every wait restarted the same four trees
and the lead waited again each time.

A worker is never judged by silence: it logs its ``turn`` events after its
agent loop returns, so a healthy multi-call worker is quiet for minutes.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import Future
from datetime import datetime, timedelta, timezone
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from reasoning import worker_log
from reasoning.freeze import mark_tree_reeval, reeval_pending
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call, run_dry_v5
from reasoning.lead_tools import WorkerLeadContext, _maybe_start_open_workers
from reasoning.run_state import discard_reasoning_run_state
from reasoning.seed import seed_reasoning_run
from reasoning.worker_lifecycle import (
    LEAD_STATE_RUNNING,
    LEAD_STATE_TIMED_OUT,
    expire_stale_workers,
    forget_worker_lifecycle,
    lead_state,
    register_worker_future,
)
from reasoning.worker_log import (
    load_worker_events,
    load_worker_index,
    record_worker_event,
    worker_step_id,
)
from reasoning.worker_wait import (
    _FANOUT,
    _abandon_fanout,
    _run_key,
    forget_worker_wait,
    start_open_workers_background,
    wait_for_workers,
)
from reasoning.workers import run_open_workers
from tests.reasoning.test_reasoning_workers import _beats
from tests.reasoning.test_sta360_wait_for_workers import (
    _DX,
    _delayed_factory,
    _open_rows,
    _seed_three,
    _three_graph,
    _three_visualization,
    notify_first_request_started,
)
from tests.reasoning.test_sta370_worker_stall import (
    ReportLead,
    _hanging_factory,
    _patch_open_workers,
    _run_lead,
    _tree_states,
    _v7_config,
)
from tests.reasoning.test_tree_overrides import _seed_override_run

WALL_CLOCK_S = 300
WORKER = "tree:Ghost"
WORKER_CALL_S = 0.4
ALPHA = _DX[0]
ALPHA_ID = f"tree:{ALPHA}"
WAITS = {"wait_for_workers", "worker_status"}


def _state_of(state, worker_id: str) -> str:
    for row in load_worker_index(state.run_dir).get("workers") or []:
        if isinstance(row, dict) and row.get("id") == worker_id:
            return lead_state(str(row.get("state") or ""))
    return ""


def _event_at(monkeypatch, seconds_ago: float) -> None:
    stamp = (datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)).isoformat()
    monkeypatch.setattr(worker_log, "_now_iso", lambda: stamp)


def _cleanup(state) -> None:
    forget_worker_wait(state.run_dir)
    forget_worker_lifecycle(state.run_dir)
    discard_reasoning_run_state(state.run_dir)


def _run_with(tmp_path: Path, monkeypatch, factory, lead, *, wall_clock_s: float = 300.0):
    """Real V8 turn loop and lead tools; the workers come from ``factory``.

    The run is *seeded* with the wall clock: a run keeps the config it was
    seeded with, so a later override is ignored.
    """
    config = _v7_config(worker_wall_clock_timeout_s=wall_clock_s)
    graph = _three_graph()
    state = seed_reasoning_run(
        tmp_path / "sta360",
        graph=graph,
        visualization=_three_visualization(),
        beats=_beats(),
        signal_id="uploaded:demo/sta360",
        slot_range="all",
        config=config,
        agent_name="V8",
        persist=True,
    )
    _open_rows(state)
    _patch_open_workers(monkeypatch, factory)
    run_dry_v5(
        state,
        lead,
        via="execute",
        agent_name="V8",
        config=config,
        graph=graph,
        recording_id="uploaded:demo/sta370",
    )
    return lead, state


def _run_hung(tmp_path: Path, monkeypatch, factory, *, wall_clock_s: float):
    lead = ReportLead(responses=[AIMessage(content="unused")])
    return _run_with(tmp_path, monkeypatch, factory, lead, wall_clock_s=wall_clock_s)


class OneWaitLead(ScriptedChatModel):
    """Waits; reads the delta; waits again only if workers are still running.

    That is what a real lead does. Its model calls are its lead turns: a wait
    that returns on the first finish makes it wait again and costs more turns.
    """

    guard: int = 12

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        del stop, run_manager, kwargs
        self.captured_messages.append(list(messages))
        last = next((item for item in reversed(messages) if isinstance(item, ToolMessage)), None)
        still_running = last is not None and json.loads(str(last.content)).get("still_running", 0) > 0
        if last is None or (still_running and len(self.captured_messages) < self.guard):
            message = ai_tool_call(
                "wait_for_workers", {}, call_id=f"lead-wait-{len(self.captured_messages)}"
            )
        else:
            message = ai_stop("Done.")
        token_usage = {"prompt_tokens": 24, "completion_tokens": 8, "cost": 0}
        message = message.model_copy(update={"response_metadata": {"token_usage": token_usage}})
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={"token_usage": token_usage},
        )


def _wait_results(messages) -> list[dict]:
    return [
        json.loads(str(item.content))
        for item in messages
        if isinstance(item, ToolMessage) and str(item.name) in WAITS
    ]


# --- the wall-clock: newest run segment, not the first start ----------------


def test_restarted_worker_is_not_timed_out_by_its_first_start(tmp_path: Path, monkeypatch) -> None:
    state, _window = _seed_override_run(tmp_path / "restart")
    try:
        _event_at(monkeypatch, WALL_CLOCK_S + 100)
        record_worker_event(state.run_dir, WORKER, "started", {"diagnosis": "Ghost"})
        record_worker_event(state.run_dir, WORKER, "result", {"verdict": "present"})
        monkeypatch.undo()
        record_worker_event(state.run_dir, WORKER, "started", {"diagnosis": "Ghost"})
        assert _state_of(state, WORKER) == LEAD_STATE_RUNNING

        expire_stale_workers(state, {"worker_wall_clock_timeout_s": WALL_CLOCK_S})

        assert _state_of(state, WORKER) == LEAD_STATE_RUNNING
    finally:
        _cleanup(state)


def test_resumed_worker_is_not_timed_out_by_its_original_start(tmp_path: Path, monkeypatch) -> None:
    """Started 400 s ago, suspended on a question, resumed now: a fresh run segment."""
    state, _window = _seed_override_run(tmp_path / "resume")
    try:
        _event_at(monkeypatch, WALL_CLOCK_S + 100)
        record_worker_event(state.run_dir, WORKER, "started", {"diagnosis": "Ghost"})
        record_worker_event(state.run_dir, WORKER, "question", {"question": "age?"})
        monkeypatch.undo()
        record_worker_event(state.run_dir, WORKER, "resumed", {"diagnosis": "Ghost"})
        assert _state_of(state, WORKER) == LEAD_STATE_RUNNING

        expire_stale_workers(state, {"worker_wall_clock_timeout_s": WALL_CLOCK_S})

        assert _state_of(state, WORKER) == LEAD_STATE_RUNNING
    finally:
        _cleanup(state)


def test_worker_past_its_current_wall_clock_still_times_out(tmp_path: Path, monkeypatch) -> None:
    state, _window = _seed_override_run(tmp_path / "wall")
    try:
        _event_at(monkeypatch, WALL_CLOCK_S + 100)
        record_worker_event(state.run_dir, WORKER, "started", {"diagnosis": "Ghost"})
        monkeypatch.undo()

        expire_stale_workers(state, {"worker_wall_clock_timeout_s": WALL_CLOCK_S})

        assert _state_of(state, WORKER) == LEAD_STATE_TIMED_OUT
    finally:
        _cleanup(state)


# --- a healthy worker is never judged by silence ----------------------------


def _busy_factory(per_call_s: float, calls: int):
    """Each model call is quick; the worker makes several, so it runs a while."""

    def factory(item: str):
        diagnosis = str(item)

        class Busy(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                notify_first_request_started()
                time.sleep(per_call_s)
                return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

        responses = [
            ai_tool_call("no_such_tool", {}, call_id=f"x{i}-{diagnosis}") for i in range(calls - 2)
        ] + [
            ai_tool_call(
                "return_result",
                {
                    "verdict": "undetermined",
                    "reasoning": f"{diagnosis} stays open because age is missing.",
                    "concerns": [],
                    "report_snippet": f"{diagnosis} is undetermined.",
                },
                call_id=f"ret-{diagnosis}",
            ),
            ai_stop("done"),
        ]
        return Busy(responses=responses)

    return factory


def test_healthy_multi_call_worker_longer_than_the_call_deadline_returns_its_result(
    tmp_path: Path, monkeypatch
) -> None:
    """4 calls x 0.6 s = 2.4 s of work against a 1.0 s call deadline.

    The worker logs nothing between ``started`` and its result, as in the real
    run (253.6 s for ``multivessel_or_left_main_ischemia``). It must finish.
    """
    monkeypatch.setattr("reasoning.worker_wait.WORKER_CALL_DEADLINE_S", 1.0)
    state = None
    try:
        lead, state = _run_lead(
            tmp_path / "busy", monkeypatch, _busy_factory(0.6, 4), worker_wall_clock_timeout_s=600
        )
        states = _tree_states(state.run_dir)
        assert states and all(value == "done" for value in states.values()), states
        for dx in _DX:
            kinds = [row["kind"] for row in load_worker_events(state.run_dir, f"tree:{dx}")]
            assert "result" in kinds and "timed_out" not in kinds, (dx, kinds)
        assert lead.submitted is True
        # One wait for the whole fan-out, submit_report, final stop.
        assert len(_wait_results(lead.captured_messages[-1])) == 1
        assert len(lead.captured_messages) == 3
    finally:
        if state is not None:
            _cleanup(state)


def test_wait_blocks_for_a_running_worker_then_returns_its_result(tmp_path: Path) -> None:
    state, window = _seed_override_run(tmp_path / "progress")
    ctx = WorkerLeadContext(
        state=state, graph=window.graph, agent_name="V8", config=_v7_config()
    )
    future: Future[None] = Future()
    try:
        record_worker_event(state.run_dir, WORKER, "started", {"diagnosis": "Ghost"})
        register_worker_future(state.run_dir, WORKER, future)

        def finish() -> None:
            time.sleep(0.4)
            record_worker_event(
                state.run_dir, WORKER, "result", {"verdict": "present", "reasoning": "ok"}
            )
            future.set_result(None)

        threading.Thread(target=finish, daemon=True).start()
        began = time.monotonic()

        payload = json.loads(wait_for_workers(ctx, start_workers=None))
        elapsed = time.monotonic() - began

        assert elapsed >= 0.3, "the wait must block until the worker returns"
        rows = {row["id"]: row for row in payload["workers"]}
        assert rows[WORKER]["state"] == "done"
        assert rows[WORKER]["verdict"] == "present"
    finally:
        _cleanup(state)


# --- a stalled worker reaches a terminal state and costs one extra turn -----


def _hang_one_factory(release: threading.Event, stuck: str):
    """``stuck`` never answers; the other workers return at once."""
    quick = _delayed_factory({})
    hang = _hanging_factory(release)

    def factory(item: str):
        return hang(item) if str(item) == stuck else quick(item)

    return factory


def test_hung_worker_ends_on_the_wall_clock_and_costs_no_extra_lead_turn(
    tmp_path: Path, monkeypatch
) -> None:
    """One worker never answers. The wall clock ends it; the lead is told once."""
    release = threading.Event()
    state = None
    try:
        lead, state = _run_hung(
            tmp_path / "one-stuck",
            monkeypatch,
            _hang_one_factory(release, ALPHA),
            wall_clock_s=1.0,
        )
        assert _tree_states(state.run_dir)[ALPHA] == LEAD_STATE_TIMED_OUT
        (delta,) = _wait_results(lead.captured_messages[-1])
        rows = {row["diagnosis"]: row for row in delta["workers"]}
        assert set(rows) == set(_DX), delta
        assert rows[ALPHA]["state"] == LEAD_STATE_TIMED_OUT
        assert delta["done"] is True
        # wait (all three), submit_report, final stop: the hung worker added no turn.
        assert len(lead.captured_messages) == 3, len(lead.captured_messages)
        assert lead.submitted is True
    finally:
        release.set()
        if state is not None:
            _cleanup(state)


def test_every_worker_hung_is_one_wait_and_one_delta(tmp_path: Path, monkeypatch) -> None:
    release = threading.Event()
    state = None
    try:
        lead, state = _run_hung(
            tmp_path / "all-stuck", monkeypatch, _hanging_factory(release), wall_clock_s=1.0
        )
        states = _tree_states(state.run_dir)
        assert all(value == LEAD_STATE_TIMED_OUT for value in states.values()), states
        (delta,) = _wait_results(lead.captured_messages[-1])
        assert {row["diagnosis"] for row in delta["workers"]} == set(_DX)
        assert len(lead.captured_messages) == 3, len(lead.captured_messages)
        assert lead.submitted is True
    finally:
        release.set()
        if state is not None:
            _cleanup(state)


# --- the batch wait: all started workers, one delta, one lead turn -----------


def test_three_staggered_workers_come_back_in_one_wait_and_one_lead_turn(
    tmp_path: Path, monkeypatch
) -> None:
    """Workers finish ~0.6 s apart. One wait returns all three; the lead waits once."""
    delays = {_DX[0]: 0.2, _DX[1]: 0.9, _DX[2]: 1.6}
    lead = OneWaitLead(responses=[AIMessage(content="unused")])
    state = None
    try:
        lead, state = _run_with(
            tmp_path / "staggered", monkeypatch, _delayed_factory(delays), lead
        )
        finished = {
            dx: max(
                datetime.fromisoformat(row["at"]).timestamp()
                for row in load_worker_events(state.run_dir, f"tree:{dx}")
                if row["kind"] == "result"
            )
            for dx in _DX
        }
        spread = max(finished.values()) - min(finished.values())
        assert spread >= 0.8, f"the workers did not finish at different times: {finished}"

        # One model call issues the wait for the whole fan-out; the next only reads
        # the single delta. A wait that returns on the first finish makes the lead
        # wait again (3 waits, 4 model calls).
        assert len(lead.captured_messages) == 2, len(lead.captured_messages)
        (delta,) = _wait_results(lead.captured_messages[-1])
        assert {row["diagnosis"]: row["state"] for row in delta["workers"]} == {
            dx: "done" for dx in _DX
        }
        assert delta["done"] is True and delta["still_running"] == 0
    finally:
        if state is not None:
            _cleanup(state)


def _ask_then_stop_factory(asking: str, quick_delays: dict[str, float]):
    """``asking`` pauses with a question for the lead; the others return a result."""
    quick = _delayed_factory(quick_delays)

    def factory(item: str):
        if str(item) != asking:
            return quick(item)

        class Pause(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                notify_first_request_started()
                time.sleep(0.4)
                return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

        return Pause(
            responses=[
                ai_tool_call(
                    "ask_lead",
                    {"question": f"Is {_DX[0]} present on this window?", "depends_on": _DX[0]},
                    call_id=f"ask-{asking}",
                ),
                ai_stop("paused"),
            ]
        )

    return factory


def test_paused_worker_is_settled_so_one_wait_returns_two_results_and_the_question(
    tmp_path: Path, monkeypatch
) -> None:
    lead = OneWaitLead(responses=[AIMessage(content="unused")])
    state = None
    try:
        lead, state = _run_with(
            tmp_path / "pause",
            monkeypatch,
            _ask_then_stop_factory(_DX[2], {_DX[0]: 0.1, _DX[1]: 1.2}),
            lead,
        )
        assert len(lead.captured_messages) == 2, len(lead.captured_messages)
        (delta,) = _wait_results(lead.captured_messages[-1])
        rows = {row["diagnosis"]: row for row in delta["workers"]}
        assert set(rows) == set(_DX), delta
        assert rows[_DX[0]]["state"] == "done" and rows[_DX[1]]["state"] == "done"
        paused = rows[_DX[2]]
        assert paused["state"] == "suspended"
        assert paused["question"] == f"Is {_DX[0]} present on this window?"
        assert delta["still_running"] == 0
    finally:
        if state is not None:
            _cleanup(state)


def test_resumed_worker_joins_the_next_wait(tmp_path: Path) -> None:
    state, window = _seed_override_run(tmp_path / "resumed-joins")
    ctx = WorkerLeadContext(state=state, graph=window.graph, agent_name="V8", config=_v7_config())
    future: Future[None] = Future()
    try:
        record_worker_event(state.run_dir, WORKER, "started", {"diagnosis": "Ghost"})
        record_worker_event(state.run_dir, WORKER, "question", {"question": "age?"})
        first = json.loads(wait_for_workers(ctx, start_workers=None))
        assert [row["state"] for row in first["workers"]] == ["suspended"]
        assert first["workers"][0]["question"] == "age?"

        record_worker_event(state.run_dir, WORKER, "resumed", {"diagnosis": "Ghost"})
        register_worker_future(state.run_dir, WORKER, future)

        def finish() -> None:
            time.sleep(0.4)
            record_worker_event(state.run_dir, WORKER, "result", {"verdict": "present"})
            future.set_result(None)

        threading.Thread(target=finish, daemon=True).start()
        began = time.monotonic()
        second = json.loads(wait_for_workers(ctx, start_workers=None))

        assert time.monotonic() - began >= 0.3, "a running worker is not settled"
        assert [(row["id"], row["state"]) for row in second["workers"]] == [(WORKER, "done")]
    finally:
        _cleanup(state)


def test_fanout_that_fails_to_start_comes_back_as_a_start_error(tmp_path: Path) -> None:
    state, window = _seed_override_run(tmp_path / "start-error")
    ctx = WorkerLeadContext(state=state, graph=window.graph, agent_name="V8", config=_v7_config())

    def broken(_ctx):
        raise RuntimeError("worker fan-out failed")

    try:
        result: list[str] = []
        caller = threading.Thread(
            target=lambda: result.append(
                wait_for_workers(
                    ctx, start_workers=lambda c: start_open_workers_background(c, broken)
                )
            ),
            daemon=True,
        )
        caller.start()
        caller.join(timeout=10)
        assert not caller.is_alive(), "the wait hangs on a fan-out that failed to start"
        out = json.loads(result[0])
        assert "RuntimeError: worker fan-out failed" in out["start_error"]
        assert out["done"] is True
    finally:
        _cleanup(state)


def test_abandoned_fanout_is_never_replaced_while_its_thread_is_alive(
    tmp_path: Path, monkeypatch
) -> None:
    state, window = _seed_override_run(tmp_path / "abandon")
    ctx = WorkerLeadContext(state=state, graph=window.graph, agent_name="V8", config=_v7_config())
    monkeypatch.setattr("reasoning.worker_wait._needs_another_fanout", lambda _ctx: True)
    block = threading.Event()
    started: list[str] = []
    try:
        start_open_workers_background(ctx, lambda _c: block.wait(30))
        slot = _FANOUT[_run_key(state.run_dir)]
        first = slot.thread
        assert first.is_alive()

        _abandon_fanout(_run_key(state.run_dir))
        assert not slot.in_flight(), "the wait stops counting it"

        start_open_workers_background(ctx, lambda _c: started.append("second"))
        time.sleep(0.2)
        assert started == [], "a second fan-out started beside a live thread"
        assert _FANOUT[_run_key(state.run_dir)].thread is first

        block.set()
        first.join(timeout=5)
        assert not first.is_alive()
        start_open_workers_background(ctx, lambda _c: started.append("second"))
        _FANOUT[_run_key(state.run_dir)].thread.join(timeout=5)
        assert started == ["second"]
    finally:
        block.set()
        _cleanup(state)


# --- a re-evaluation settles on any terminal event ---------------------------


def test_re_eval_that_times_out_is_settled_and_not_restarted(tmp_path: Path, monkeypatch) -> None:
    state, window = _seed_override_run(tmp_path / "reeval")
    ctx = WorkerLeadContext(
        state=state, graph=window.graph, llm=object(), agent_name="V8", config=_v7_config()
    )
    runs: list[str] = []
    monkeypatch.setattr(
        "reasoning.workers.run_worker", lambda _state, dx, **_kwargs: runs.append(dx)
    )
    monkeypatch.setattr("reasoning.lead_tools._diagnosis_workers_started", lambda _state: True)
    dx = ALPHA
    wid = f"tree:{dx}"
    try:
        record_worker_event(state.run_dir, wid, "started", {"diagnosis": dx})
        record_worker_event(state.run_dir, wid, "result", {"verdict": "present"})
        mark_tree_reeval(state, [dx])
        assert [item["id"] for item in reeval_pending(state)] == [dx]

        _maybe_start_open_workers(ctx)
        assert runs == [dx], "a pending re-evaluation is started"

        record_worker_event(state.run_dir, wid, "started", {"diagnosis": dx})
        record_worker_event(state.run_dir, wid, "timed_out", {"error": "wall-clock timeout (300s)"})
        assert reeval_pending(state) == []

        _maybe_start_open_workers(ctx)
        assert runs == [dx], "a settled re-evaluation must not start another fan-out"
    finally:
        _cleanup(state)


def test_re_eval_settles_on_error_cancel_skip_and_question(tmp_path: Path) -> None:
    state, _window = _seed_override_run(tmp_path / "reeval-kinds")
    try:
        for index, kind in enumerate(("error", "cancelled", "skipped", "question")):
            dx = f"Tree_{index}"
            wid = f"tree:{dx}"
            record_worker_event(state.run_dir, wid, "started", {"diagnosis": dx})
            record_worker_event(state.run_dir, wid, "result", {"verdict": "present"})
            mark_tree_reeval(state, [dx])
            assert dx in [item["id"] for item in reeval_pending(state)]
            record_worker_event(state.run_dir, wid, kind, {"error": "x"})
            assert dx not in [item["id"] for item in reeval_pending(state)], kind
    finally:
        _cleanup(state)


# --- the measured failure through the real V8 loop ---------------------------


class RestartLead(ScriptedChatModel):
    """Lead and workers share one fake model, as in a real run.

    The lead script is wait, freeze_values, then wait again only while a tree
    is still pending (what the real lead did), else stop. ``guard`` only keeps
    this fake from looping forever when the code is broken.
    """

    guard: int = 25
    lead_turns: int = 0
    counter: int = 0
    waits: int = 0

    def _worker_reply(self, messages) -> AIMessage:
        self.counter += 1
        # A real worker call takes seconds; the wait polls every 50 ms.
        time.sleep(WORKER_CALL_S)
        if isinstance(messages[-1], ToolMessage):
            return ai_stop("done")
        return ai_tool_call(
            "return_result",
            {
                "verdict": "undetermined",
                "reasoning": "stays open because age is missing.",
                "concerns": [],
                "report_snippet": "undetermined.",
            },
            call_id=f"ret-{self.counter}",
        )

    def _lead_reply(self, messages) -> AIMessage:
        self.lead_turns += 1
        last = next((m for m in reversed(messages) if isinstance(m, ToolMessage)), None)
        name = str(getattr(last, "name", "") or "")
        if last is None:
            self.waits += 1
            return ai_tool_call("wait_for_workers", {}, call_id="lead-wait-0")
        if name in WAITS:
            return ai_tool_call("freeze_values", {}, call_id=f"lead-freeze-{self.lead_turns}")
        payload = json.loads(str(last.content))
        pending = [item for item in payload.get("pending") or [] if item.get("kind") == "tree"]
        if pending and self.waits < self.guard:
            self.waits += 1
            return ai_tool_call("wait_for_workers", {}, call_id=f"lead-wait-{self.lead_turns}")
        return ai_stop("Done.")

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        del stop, run_manager, kwargs
        if "return_result" in self.captured_tool_names:
            message = self._worker_reply(list(messages))
        else:
            self.captured_messages.append(list(messages))
            message = self._lead_reply(list(messages))
        token_usage = {"prompt_tokens": 24, "completion_tokens": 8, "cost": 0}
        message = message.model_copy(update={"response_metadata": {"token_usage": token_usage}})
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={"token_usage": token_usage},
        )


def _backdate_first_start(state, worker_id: str) -> None:
    from ecgpipeline.step_records import record_path

    path = record_path(state.run_dir, worker_step_id(state.run_dir, worker_id))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    first = next(row for row in rows if row.get("event") == "started")
    first["ts"] = (datetime.now(timezone.utc) - timedelta(seconds=WALL_CLOCK_S + 100)).isoformat()
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_re_flagged_tree_is_restarted_once_and_returns_its_result(tmp_path: Path) -> None:
    """The measured failure.

    A tree finished, then is re-flagged by ``mark_tree_reeval`` after its first
    ``started`` event is over 300 s old. The restart must run to its result.
    With the clock on the first start it was cancelled seconds after it began,
    the re-evaluation never cleared, and the lead waited again each time.
    """
    state, graph = _seed_three(tmp_path / "restart-lead")
    config = _v7_config(worker_wall_clock_timeout_s=WALL_CLOCK_S)
    lead = RestartLead(responses=[AIMessage(content="unused")])
    try:
        run_open_workers(
            state, llm=_delayed_factory({}), graph=graph, agent_name="V8", config=config
        )
        first_kinds = [row["kind"] for row in load_worker_events(state.run_dir, ALPHA_ID)]
        assert first_kinds.count("result") == 1, first_kinds
        # The lead has seen the first wave: prime the wait's "already reported" set.
        seen = WorkerLeadContext(state=state, graph=graph, agent_name="V8", config=config)
        assert json.loads(wait_for_workers(seen, start_workers=None))["done"] is True
        _backdate_first_start(state, ALPHA_ID)
        mark_tree_reeval(state, [ALPHA])
        assert [item["id"] for item in reeval_pending(state)] == [ALPHA]

        run_dry_v5(
            state,
            lead,
            via="execute",
            agent_name="V8",
            config=config,
            graph=graph,
            recording_id="uploaded:demo/restart",
        )

        kinds = [row["kind"] for row in load_worker_events(state.run_dir, ALPHA_ID)]
        assert kinds.count("timed_out") == 0, kinds
        assert kinds.count("started") == 2, kinds
        assert kinds.count("result") == 2, kinds
        assert reeval_pending(state) == []
        # Scripted: wait, freeze_values, stop. One extra call is allowed.
        assert len(lead.captured_messages) <= 3 + 1, len(lead.captured_messages)
    finally:
        _cleanup(state)
