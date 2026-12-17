"""STA-316: V7 shared WorkerPool (cache-first, AIMD width, safety ceiling)."""

from __future__ import annotations

import asyncio
import inspect
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import yaml
from langchain_core.messages import AIMessageChunk, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from agent_harness.errors import WorkerErrorPolicy
from agent_harness.worker_pool import (
    WorkerPool,
    WorkerPoolStopped,
    notify_first_request_started,
)
from agent_harness.worker_stream import stream_worker_messages
from ecgpipeline.llm_resilience import ResilientChatOpenAI
from ecgpipeline.paths import AGENTS_DIR, REPO_ROOT
from graph_building.lead_worker import ask_sections
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call, seed_zero_beat_run
from reasoning.lead_worker import STATUS_FINISHED, LeadWorker, WorkerKind, WorkerOutcome
from reasoning.run_state import discard_reasoning_run_state
from reasoning.turn_loop import load_package_config
from tests.graph_building.test_lead_worker import SID, _lookup, _not_found_runner, _record

V5_BUILDER_RUN = AGENTS_DIR / "V5" / "run.py"
V7_BUILDER_RUN = AGENTS_DIR / "V7" / "run.py"
V8_REASONING_RUN = REPO_ROOT / "data" / "reasoning_agents" / "V8" / "run.py"
LEAD_WORKER = REPO_ROOT / "src" / "graph_building" / "lead_worker.py"
REASONING_LEAD = REPO_ROOT / "src" / "reasoning" / "lead_worker.py"
_HANG_S = 30.0


def test_six_jobs_wait_until_first_request_starts_streaming() -> None:
    with WorkerPool(start_width=4, max_width=16) as pool:
        lock = threading.Lock()
        running: list[int] = []
        peak_before_stream = 0
        first_entered = threading.Event()
        may_signal = threading.Event()
        others_running = threading.Event()

        def job(n: int) -> int:
            nonlocal peak_before_stream
            with lock:
                running.append(n)
                if not pool.cache_released:
                    peak_before_stream = max(peak_before_stream, len(running))
            if n == 0:
                first_entered.set()
                if not may_signal.wait(timeout=_HANG_S):
                    raise TimeoutError("hang guard: may_signal")
                pool.first_request_started()
                if not others_running.wait(timeout=_HANG_S):
                    raise TimeoutError("hang guard: others_running")
            else:
                others_running.set()
            with lock:
                running.remove(n)
            return n

        futs = [pool.submit(job, i) for i in range(6)]
        assert first_entered.wait(timeout=_HANG_S)
        with lock:
            assert running == [0]
        assert peak_before_stream == 1
        may_signal.set()
        assert [fut.result(timeout=_HANG_S) for fut in futs] == list(range(6))


def test_first_job_failure_before_streaming_still_runs_the_rest() -> None:
    with WorkerPool(start_width=4, max_width=16) as pool:
        started: list[int] = []
        lock = threading.Lock()

        def job(n: int) -> int:
            with lock:
                started.append(n)
            if n == 0:
                raise RuntimeError("boom before stream")
            return n

        futs = [pool.submit(job, i) for i in range(6)]
        assert futs[0].exception(timeout=_HANG_S) is not None
        assert [fut.result(timeout=_HANG_S) for fut in futs[1:]] == [1, 2, 3, 4, 5]
        assert set(started) == {0, 1, 2, 3, 4, 5}


def test_slow_down_halves_width_success_widens_never_above_max() -> None:
    with WorkerPool(start_width=4, max_width=8) as pool:
        assert pool.width == 4
        pool.on_slow_down(1.0)
        assert pool.width == 2
        pool.on_slow_down(1.0)
        assert pool.width == 1
        pool.on_slow_down(1.0)
        assert pool.width == 1
        for _ in range(10):
            pool.submit(lambda: None).result(timeout=_HANG_S)
        assert pool.width == 8

        hold = threading.Event()
        at_capacity = threading.Event()
        current = 0
        peak = 0
        lock = threading.Lock()

        def held() -> None:
            nonlocal current, peak
            pool.first_request_started()
            with lock:
                current += 1
                peak = max(peak, current)
                if current == 8:
                    at_capacity.set()
            if not hold.wait(timeout=_HANG_S):
                raise TimeoutError("hang guard: hold")
            with lock:
                current -= 1

        futs = [pool.submit(held) for _ in range(20)]
        assert at_capacity.wait(timeout=_HANG_S)
        with lock:
            assert peak == 8
            assert current == 8
        hold.set()
        for fut in futs:
            fut.result(timeout=_HANG_S)
        assert peak == 8
        assert pool.width == 8


def test_error_policy_slow_down_narrows_the_pool() -> None:
    policy = WorkerErrorPolicy()
    with WorkerPool(start_width=4, max_width=16, error_policy=policy) as pool:
        policy.on_slow_down(0.5)
        assert pool.width == 2


def test_waiting_lead_threads_do_not_hold_a_slot_or_deadlock() -> None:
    with WorkerPool(start_width=1, max_width=4) as pool:

        def wait_on_inner() -> list[int]:
            futs = [pool.submit(lambda i=i: i) for i in range(3)]
            return [fut.result(timeout=_HANG_S) for fut in futs]

        with ThreadPoolExecutor(max_workers=2) as leads:
            first = leads.submit(wait_on_inner)
            second = leads.submit(wait_on_inner)
            assert first.result(timeout=_HANG_S) == [0, 1, 2]
            assert second.result(timeout=_HANG_S) == [0, 1, 2]


def test_stop_check_skips_queued_jobs_running_ones_finish() -> None:
    stopped = {"flag": False}
    started: list[int] = []
    lock = threading.Lock()
    four_running = threading.Event()
    hold = threading.Event()

    def stop_check() -> bool:
        return stopped["flag"]

    def job(n: int) -> int:
        with lock:
            started.append(n)
            if len(started) == 4:
                four_running.set()
        pool.first_request_started()
        if not hold.wait(timeout=_HANG_S):
            raise TimeoutError("hang guard: hold")
        return n

    with WorkerPool(start_width=4, max_width=16, stop_check=stop_check) as pool:
        futs = [pool.submit(job, i) for i in range(6)]
        assert four_running.wait(timeout=_HANG_S)
        with lock:
            assert len(started) == 4
        stopped["flag"] = True
        pool.interrupt()
        hold.set()
        outcomes: list[int | str] = []
        for fut in futs:
            try:
                outcomes.append(fut.result(timeout=_HANG_S))
            except WorkerPoolStopped:
                outcomes.append("stopped")
        assert outcomes.count("stopped") == 2
        assert set(started) == set(range(4))


def test_notify_helper_uses_the_current_pool() -> None:
    with WorkerPool(start_width=2, max_width=4) as pool:
        released = threading.Event()

        def job() -> str:
            notify_first_request_started()
            released.set()
            return "ok"

        fut = pool.submit(job)
        assert released.wait(timeout=_HANG_S)
        assert pool.cache_released is True
        assert fut.result(timeout=_HANG_S) == "ok"


def test_bind_exposes_the_pool_on_the_client() -> None:
    with WorkerPool(start_width=1, max_width=2) as pool:
        client = type("Client", (), {})()
        pool.bind(client)
        assert WorkerPool.on_client(client) is pool
        assert WorkerPool.on_client(object()) is None


def test_v5_builder_does_not_opt_in() -> None:
    v5 = yaml.safe_load((AGENTS_DIR / "V5" / "config.yaml").read_text(encoding="utf-8"))
    assert WorkerPool.from_config(v5) is None
    assert "worker_pool" not in v5
    assert v5["max_parallel_workers"] == 4
    assert "WorkerPool" not in V5_BUILDER_RUN.read_text(encoding="utf-8")
    assert "ThreadPoolExecutor" in LEAD_WORKER.read_text(encoding="utf-8")
    assert "Semaphore" in REASONING_LEAD.read_text(encoding="utf-8")


def test_v7_opts_in_with_named_widths() -> None:
    builder = yaml.safe_load((AGENTS_DIR / "V7" / "config.yaml").read_text(encoding="utf-8"))
    reasoning = load_package_config("V8")
    for cfg in (builder, reasoning):
        assert "max_parallel_workers" not in cfg
        assert cfg["worker_pool"]["start_width"] == 4
        assert cfg["worker_pool"]["max_width"] == 16
        pool = WorkerPool.from_config(cfg)
        assert pool is not None
        assert pool.start_width == 4
        assert pool.max_width == 16
        assert WorkerPool.attached(cfg) is pool
        pool.shutdown(wait=True)
    assert "WorkerPool.from_config" in V7_BUILDER_RUN.read_text(encoding="utf-8")
    assert "WorkerPool.from_config" in V8_REASONING_RUN.read_text(encoding="utf-8")
    assert "max_parallel_workers" not in V7_BUILDER_RUN.read_text(encoding="utf-8")


def _openai_ok() -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "openai/gpt-test",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def test_v7_workers_use_generate_and_signal_after_the_provider_answers() -> None:
    generate_src = inspect.getsource(ResilientChatOpenAI._generate)
    assert generate_src.index("parent._generate") < generate_src.index(
        "_signal_pool_request_started"
    )
    agenerate_src = inspect.getsource(ResilientChatOpenAI._agenerate)
    assert agenerate_src.index("parent._agenerate") < agenerate_src.index(
        "_signal_pool_request_started"
    )
    stream_src = inspect.getsource(stream_worker_messages)
    assert 'stream_mode="updates"' in stream_src
    from langchain.agents import factory as agent_factory

    assert "model_.invoke(messages)" in inspect.getsource(agent_factory)


def test_jobs_two_through_six_do_not_start_while_first_request_is_in_flight() -> None:
    """V7 path: invoke → _generate. Others stay queued until the first 200."""
    in_flight = threading.Event()
    respond = threading.Event()
    started: list[int] = []
    lock = threading.Lock()

    def handler(_request: httpx.Request) -> httpx.Response:
        in_flight.set()
        if not respond.wait(timeout=_HANG_S):
            raise TimeoutError("hang guard: respond")
        return httpx.Response(200, json=_openai_ok())

    llm = ResilientChatOpenAI(
        model="openai/gpt-test",
        api_key="test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )

    def job(n: int) -> int:
        with lock:
            started.append(n)
        if n == 0:
            llm.invoke([HumanMessage(content="ping")])
        return n

    with WorkerPool(start_width=4, max_width=16) as pool:
        pool.bind(llm)
        futs = [pool.submit(job, i) for i in range(6)]
        assert in_flight.wait(timeout=_HANG_S)
        with lock:
            assert started == [0]
        assert pool.cache_released is False
        respond.set()
        assert [fut.result(timeout=_HANG_S) for fut in futs] == list(range(6))
        assert pool.cache_released is True


def test_stream_signals_on_the_first_chunk(monkeypatch) -> None:
    def fake_stream(self, messages, stop=None, run_manager=None, **kwargs):
        del self, messages, stop, run_manager, kwargs
        yield ChatGenerationChunk(message=AIMessageChunk(content="a"))
        yield ChatGenerationChunk(message=AIMessageChunk(content="b"))

    async def fake_astream(self, messages, stop=None, run_manager=None, **kwargs):
        del self, messages, stop, run_manager, kwargs
        yield ChatGenerationChunk(message=AIMessageChunk(content="a"))
        yield ChatGenerationChunk(message=AIMessageChunk(content="b"))

    monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
    monkeypatch.setattr(ChatOpenAI, "_astream", fake_astream)
    with WorkerPool(start_width=2, max_width=4) as pool:
        llm = pool.bind(ResilientChatOpenAI(model="openai/gpt-test", api_key="test"))
        chunks = list(llm._stream([HumanMessage(content="hi")]))
        assert len(chunks) == 2
        assert pool.cache_released is True

    with WorkerPool(start_width=2, max_width=4) as pool:
        llm = pool.bind(ResilientChatOpenAI(model="openai/gpt-test", api_key="test"))

        async def collect() -> int:
            n = 0
            async for _chunk in llm._astream([HumanMessage(content="hi")]):
                n += 1
            return n

        assert asyncio.run(collect()) == 2
        assert pool.cache_released is True


def _probe_kind() -> WorkerKind:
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


def test_v5_and_v6_calls_never_see_worker_pool_current(tmp_path: Path) -> None:
    assert WorkerPool.current() is None
    builder_seen: list[object] = []

    def runner(**kwargs):
        builder_seen.append(WorkerPool.current())
        return _not_found_runner()(**kwargs)

    builder_dir = tmp_path / "builder"
    builder_dir.mkdir()
    ask_sections(
        builder_dir,
        [{"section_id": SID, "questions": ["What does this section state?"]}],
        lookup=_lookup({SID: _record(SID)}),
        worker_runner=runner,
        graph=None,
    )
    assert builder_seen == [None]

    state, _fixture = seed_zero_beat_run(tmp_path / "v6-current")
    reasoning_seen: list[object] = []
    try:
        class Probe(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                reasoning_seen.append(WorkerPool.current())
                return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

        worker = LeadWorker(
            state,
            _probe_kind(),
            Probe(
                responses=[
                    ai_tool_call("finish", {"note": "a"}, call_id="fin-a"),
                    ai_stop("done"),
                ]
            ),
            model_name="scripted-fake",
            agent_name="V8",
            config=load_package_config("V8"),
        )
        results = worker.run_wave(["a"], wave=0)
        assert [item.status for item in results] == [STATUS_FINISHED]
        assert reasoning_seen
        assert all(item is None for item in reasoning_seen)
    finally:
        discard_reasoning_run_state(state.run_dir)
    assert WorkerPool.current() is None

