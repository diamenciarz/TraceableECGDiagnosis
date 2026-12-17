"""STA-314: shared WorkerErrorPolicy classifies and aborts; retries stay in the client."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_harness.errors import (
    WorkerErrorAction,
    WorkerErrorPolicy,
    load_model_unreachable_notice,
    provider_status_code,
    retry_after_seconds,
)
from ecgpipeline.llm_resilience import BODY_ATTEMPTS, BODY_BACKOFF_S
from ecgpipeline.llm_settings import CAUSE_NO_INTERNET, ModelUnreachable
from reasoning.turn_loop import load_package_config


class _RateLimit(Exception):
    def __init__(self, retry_after: str | int | None = None, status_code: int = 429):
        super().__init__("rate limited")
        self.status_code = status_code
        headers = {}
        if retry_after is not None:
            headers["Retry-After"] = retry_after
        self.response = type("Resp", (), {"headers": headers, "status_code": status_code})()


def test_classify_model_unreachable_aborts_even_when_status_is_429() -> None:
    policy = WorkerErrorPolicy()
    exc = ModelUnreachable(cause=CAUSE_NO_INTERNET, status_code=429)
    assert policy.classify(exc) is WorkerErrorAction.ABORT_RUN


def test_classify_429_and_other_retryable_codes() -> None:
    policy = WorkerErrorPolicy()
    assert policy.classify(_RateLimit()) is WorkerErrorAction.RETRY
    assert policy.classify(_RateLimit(status_code=503)) is WorkerErrorAction.RETRY
    assert policy.classify(ValueError({"message": "rate limited", "code": 429})) is WorkerErrorAction.RETRY
    assert policy.classify(RuntimeError("plain boom")) is WorkerErrorAction.WORKER_ERROR


def test_retry_after_header_wins_over_backoff() -> None:
    exc = _RateLimit(retry_after="7")
    assert provider_status_code(exc) == 429
    assert retry_after_seconds(exc) == 7.0
    policy = WorkerErrorPolicy()
    assert policy.delay_for(exc, 1) == 7.0
    assert policy.delay_for(RuntimeError("no header"), 1) == BODY_BACKOFF_S[0]
    assert policy.delay_for(RuntimeError("no header"), 9) == BODY_BACKOFF_S[-1]


def test_bind_attaches_the_policy_to_the_client() -> None:
    policy = WorkerErrorPolicy()
    client = type("Client", (), {})()
    policy.bind(client)
    assert WorkerErrorPolicy.on_client(client) is policy
    assert WorkerErrorPolicy.on_client(object()) is None


def test_abort_writes_the_lead_notice(tmp_path: Path) -> None:
    policy = WorkerErrorPolicy()
    exc = ModelUnreachable(cause=CAUSE_NO_INTERNET)
    with pytest.raises(ModelUnreachable):
        policy.abort(tmp_path, exc)
    notice = load_model_unreachable_notice(tmp_path)
    assert notice is not None
    assert notice["status"] == "model_unreachable"
    assert notice["detail"] == notice["message"]
    assert notice["cause"] == CAUSE_NO_INTERNET


def test_v8_reasoning_opts_in_to_worker_error_policy() -> None:
    cfg = load_package_config("V8")
    assert WorkerErrorPolicy.enabled(cfg) is True
    assert "abort_on_worker_unreachable" not in cfg
    policy = WorkerErrorPolicy.from_config(cfg)
    assert policy is not None
    assert policy.attempts == BODY_ATTEMPTS
