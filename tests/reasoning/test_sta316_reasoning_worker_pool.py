"""STA-316: reasoning waves use the shared V7 pool and keep item order."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from agent_harness.worker_pool import WorkerPool, notify_first_request_started
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call, seed_zero_beat_run
from reasoning.lead_worker import STATUS_FINISHED, LeadWorker, WorkerKind, WorkerOutcome
from reasoning.run_state import discard_reasoning_run_state
from reasoning.turn_loop import load_package_config

_HANG_S = 30.0


def _fake_kind() -> WorkerKind:
    def make_tools(_state, holder, **_):
        @tool("finish")
        def finish(note: str) -> str:
            """Finish this fake worker with a note."""
            holder["kind"] = "result"
            holder["payload"] = {"note": note}
            return note

        return [finish]

    def parse(holder, *, item, worker_id, wave, worker, **_):
        del wave, worker
        if holder.get("kind") != "result":
            return None
        note = str((holder.get("payload") or {}).get("note") or "")
        return WorkerOutcome(
            diagnosis=str(item),
            worker_id=worker_id,
            status=STATUS_FINISHED,
            argument=note,
        )

    return WorkerKind(
        name="fake",
        prompt_file="worker",
        skill_names=(),
        role="worker",
        system_id="fake-system",
        make_tools=make_tools,
        own_message=lambda _state, item, **_: HumanMessage(content=f"item={item}", id="fake-own"),
        build_prefix=lambda _state, **_: [
            SystemMessage(content="You are a fake worker.", id="fake-system"),
            HumanMessage(content="shared", id="fake-case"),
        ],
        parse_outcome=parse,
        started_payload=lambda item, **_: {"diagnosis": str(item)},
        worker_id_for=lambda item: f"fake:{item}",
        no_result_error="fake returned no result",
    )


def test_v7_wave_keeps_item_order_on_the_shared_pool(tmp_path: Path) -> None:
    state, _fixture = seed_zero_beat_run(tmp_path / "v7-pool-order")
    pool = None
    try:
        config = load_package_config("V8")
        pool = WorkerPool.from_config(config)
        assert pool is not None

        def factory(item: str):
            class SlowModel(ScriptedChatModel):
                def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                    if item == "a":
                        time.sleep(0.12)
                    result = super()._generate(
                        messages, stop=stop, run_manager=run_manager, **kwargs
                    )
                    notify_first_request_started()
                    return result

            return SlowModel(
                responses=[
                    ai_tool_call("finish", {"note": str(item)}, call_id=f"fin-{item}"),
                    ai_stop("done"),
                ]
            )

        items = ["a", "b", "c", "d"]
        worker = LeadWorker(
            state,
            _fake_kind(),
            factory,
            model_name="scripted-fake",
            agent_name="V8",
            config=config,
        )
        results = worker.run_wave(items, wave=0)
        assert [item.diagnosis for item in results] == items
        assert all(item.status == STATUS_FINISHED for item in results)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        discard_reasoning_run_state(state.run_dir)


def test_v7_wave_shares_pool_width(tmp_path: Path) -> None:
    state, _fixture = seed_zero_beat_run(tmp_path / "v7-pool-width")
    pool = None
    hold = threading.Event()
    two_running = threading.Event()
    timeouts: list[str] = []
    wave_error: list[BaseException] = []
    try:
        config = load_package_config("V8")
        config["worker_pool"] = {"start_width": 2, "max_width": 8}
        pool = WorkerPool.from_config(config)
        assert pool is not None
        stats = {"current": 0, "peak": 0}
        lock = threading.Lock()

        class HeldModel(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                result = super()._generate(
                    messages, stop=stop, run_manager=run_manager, **kwargs
                )
                notify_first_request_started()
                with lock:
                    stats["current"] += 1
                    stats["peak"] = max(stats["peak"], stats["current"])
                    if stats["current"] == 2:
                        two_running.set()
                if not hold.wait(timeout=_HANG_S):
                    timeouts.append("hold")
                with lock:
                    stats["current"] -= 1
                return result

        def factory(item: str):
            return HeldModel(
                responses=[
                    ai_tool_call("finish", {"note": str(item)}, call_id=f"fin-{item}"),
                    ai_stop("done"),
                ]
            )

        items = ["a", "b", "c", "d", "e"]
        worker = LeadWorker(
            state,
            _fake_kind(),
            factory,
            model_name="scripted-fake",
            agent_name="V8",
            config=config,
        )

        def run_wave() -> None:
            try:
                worker.run_wave(items, wave=0)
            except BaseException as exc:
                wave_error.append(exc)

        wave = threading.Thread(target=run_wave)
        wave.start()
        assert two_running.wait(timeout=_HANG_S)
        with lock:
            assert stats["peak"] == 2
            assert stats["current"] == 2
        hold.set()
        wave.join(timeout=_HANG_S)
        assert not wave.is_alive()
        assert wave_error == []
        assert timeouts == []
        assert stats["peak"] == 2
    finally:
        hold.set()
        if pool is not None:
            pool.shutdown(wait=True)
        discard_reasoning_run_state(state.run_dir)
