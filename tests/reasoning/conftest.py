"""Reasoning test hygiene: in-memory wait/stall maps must not leak across tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _reset_reasoning_worker_wait_globals() -> None:
    yield
    from reasoning import worker_lifecycle, worker_wait

    with worker_wait._LOCK:
        worker_wait._FANOUT.clear()
        worker_wait._SEEN.clear()
    with worker_lifecycle._LOCK:
        worker_lifecycle._FUTURES.clear()
        worker_lifecycle._CANCEL.clear()
