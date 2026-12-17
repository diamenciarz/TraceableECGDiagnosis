"""Reasoning-speed: the V10 pool opens at full width and a 429 backs it off without extra retries."""

from __future__ import annotations

import threading
import time

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI

from agent_harness import worker_pool as pool_module
from agent_harness.errors import WorkerErrorPolicy
from agent_harness.worker_pool import WorkerPool
from ecgpipeline import llm_resilience
from ecgpipeline.llm_resilience import ResilientChatOpenAI
from reasoning.turn_loop import load_package_config

HANG_S = 20.0


def _rate_limit(retry_after: str | None) -> openai.RateLimitError:
    headers = {} if retry_after is None else {"retry-after": retry_after}
    request = httpx.Request("POST", "https://provider.test/v1/chat/completions")
    response = httpx.Response(429, headers=headers, request=request)
    return openai.RateLimitError("rate limited", response=response, body=None)


def test_v10_opens_the_pool_at_its_configured_width() -> None:
    cfg = load_package_config("V10")
    assert cfg["worker_pool"]["start_width"] == 16
    assert cfg["worker_pool"]["max_width"] == 16
    pool = WorkerPool.from_config(cfg)
    assert pool is not None
    with pool:
        assert (pool.start_width, pool.max_width, pool.width) == (16, 16, 16)


def test_a_start_width_of_sixteen_runs_sixteen_jobs_at_once_after_the_first_answer() -> None:
    with WorkerPool(start_width=16, max_width=16) as pool:
        hold = threading.Event()
        full = threading.Event()
        lock = threading.Lock()
        running = 0

        def job() -> int:
            nonlocal running
            pool.first_request_started()
            with lock:
                running += 1
                if running == 16:
                    full.set()
            assert hold.wait(HANG_S)
            return 1

        futures = [pool.submit(job) for _ in range(20)]
        assert full.wait(HANG_S), "only part of the 16 slots was used"
        hold.set()
        assert sum(f.result(timeout=HANG_S) for f in futures) == 20


def test_rate_limit_halves_once_per_burst_and_pauses_new_starts() -> None:
    with WorkerPool(start_width=16, max_width=16, rand=lambda: 0.0) as pool:
        pool.first_request_started()
        for _ in range(16):  # sixteen workers hit the same limit together
            pool.on_rate_limit(0.4)
        assert pool.width == 8
        assert [(e["from"], e["to"], e["reason"]) for e in pool.width_events] == [(16, 8, "rate_limit")]
        started = time.monotonic()
        pool.submit(lambda: None).result(timeout=HANG_S)
        assert time.monotonic() - started >= 0.35  # waited for the pause, did not skip it
        # The usual recovery: +1 per finished job.
        assert pool.width == 9


def test_rate_limit_pause_is_capped_and_jittered() -> None:
    low = WorkerPool(start_width=4, max_width=4, rand=lambda: 0.0)
    high = WorkerPool(start_width=4, max_width=4, rand=lambda: 1.0)
    try:
        for pool in (low, high):
            pool.on_rate_limit(10.0)
        assert high._pause_until - low._pause_until > 1.0  # jitter spreads restarts apart
        huge = WorkerPool(start_width=4, max_width=4, rand=lambda: 0.0)
        before = time.monotonic()
        huge.on_rate_limit(3600.0)
        assert huge._pause_until - before <= pool_module.RATE_LIMIT_MAX_PAUSE_S + 1.0
        huge.shutdown()
    finally:
        low.shutdown()
        high.shutdown()


def test_rate_limit_leaves_the_existing_slow_down_alone() -> None:
    with WorkerPool(start_width=4, max_width=8) as pool:
        pool.on_slow_down(1.0)
        pool.on_slow_down(1.0)
        assert pool.width == 1


@pytest.mark.parametrize("retry_after", ["0.05", None])
def test_a_429_in_the_client_loop_backs_the_pool_off_with_no_extra_attempt(monkeypatch, retry_after) -> None:
    calls = {"n": 0}

    def fake_generate(self, messages, stop=None, run_manager=None, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _rate_limit(retry_after)
        message = AIMessage(content="ok")
        return ChatResult(generations=[ChatGeneration(message=message)])

    monkeypatch.setattr(ChatOpenAI, "_generate", fake_generate)
    slept: list[float] = []
    monkeypatch.setattr(llm_resilience.time, "sleep", slept.append)

    policy = WorkerErrorPolicy()
    with WorkerPool(start_width=16, max_width=16, error_policy=policy) as pool:
        llm = ResilientChatOpenAI(model="stub", api_key="k", transport_max_retries=3)
        policy.bind(llm)
        pool.bind(llm)
        result = llm._generate([HumanMessage(content="hi")])
        assert result.generations[0].message.content == "ok"
        # One failure, one retry: the pool did not add a retry of its own.
        assert calls["n"] == 2
        assert len(slept) == 1
        if retry_after is not None:
            assert slept[0] == pytest.approx(float(retry_after))  # Retry-After is honoured
        assert pool.width == 8
        assert [e["reason"] for e in pool.width_events] == ["rate_limit"]


def test_a_non_429_transport_error_does_not_touch_the_pool(monkeypatch) -> None:
    calls = {"n": 0}

    def fake_generate(self, messages, stop=None, run_manager=None, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            request = httpx.Request("POST", "https://provider.test/v1/chat/completions")
            raise openai.InternalServerError(
                "boom", response=httpx.Response(500, request=request), body=None
            )
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    monkeypatch.setattr(ChatOpenAI, "_generate", fake_generate)
    monkeypatch.setattr(llm_resilience.time, "sleep", lambda _s: None)
    policy = WorkerErrorPolicy()
    with WorkerPool(start_width=16, max_width=16, error_policy=policy) as pool:
        llm = ResilientChatOpenAI(model="stub", api_key="k", transport_max_retries=3)
        policy.bind(llm)
        llm._generate([HumanMessage(content="hi")])
        assert calls["n"] == 2
        assert pool.width == 16


def test_start_width_changes_only_concurrency_not_what_a_job_sees_or_returns() -> None:
    import contextvars

    marker: contextvars.ContextVar[str] = contextvars.ContextVar("marker", default="unset")

    def run(width: int) -> list[tuple[int, str]]:
        marker.set("caller")
        with WorkerPool(start_width=width, max_width=16) as pool:
            futures = [pool.submit(lambda i=i: (i * i, marker.get())) for i in range(24)]
            return [f.result(timeout=HANG_S) for f in futures]

    assert run(4) == run(16) == [(i * i, "caller") for i in range(24)]
