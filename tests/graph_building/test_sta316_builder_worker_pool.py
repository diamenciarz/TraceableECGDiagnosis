"""STA-316: builder ask_sections uses the shared V7 pool."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent_harness.worker_pool import WorkerPool, notify_first_request_started
from graph_building.lead_worker import ask_sections
from tests.graph_building.test_lead_worker import (
    SID,
    SID_B,
    _lookup,
    _not_found_runner,
    _question_request,
    _record,
)

SID_C = "book/v9/3"
SID_D = "book/v9/4"
_HANG_S = 30.0


def _all_lookup():
    return _lookup(
        {
            SID: _record(SID),
            SID_B: _record(SID_B),
            SID_C: _record(SID_C),
            SID_D: _record(SID_D),
        }
    )


def test_two_concurrent_ask_sections_share_one_pool_width(tmp_path: Path) -> None:
    lookup = _all_lookup()
    hold = threading.Event()
    both_leads = threading.Barrier(2)
    two_running = threading.Event()
    lock = threading.Lock()
    current = 0
    peak = 0
    started: list[str] = []
    worker_timeouts: list[str] = []

    def runner(**kwargs):
        nonlocal current, peak
        # Fake worker: the first model response has already arrived; hold the
        # slot so overlapping ask_sections share one pool width.
        notify_first_request_started()
        with lock:
            current += 1
            peak = max(peak, current)
            started.append(kwargs["section_id"])
            if current == 2:
                two_running.set()
        if not hold.wait(timeout=_HANG_S):
            worker_timeouts.append(str(kwargs["section_id"]))
        with lock:
            current -= 1
        return _not_found_runner()(**kwargs)

    with WorkerPool(start_width=2, max_width=16) as pool:

        def first_call() -> dict:
            both_leads.wait(timeout=_HANG_S)
            raw = ask_sections(
                tmp_path / "lead-a",
                [
                    _question_request(SID, "What does the first section state?"),
                    _question_request(SID_B, "What does the second section state?"),
                ],
                lookup=lookup,
                worker_runner=runner,
                graph=None,
                worker_pool=pool,
            )
            return json.loads(raw)

        def second_call() -> dict:
            both_leads.wait(timeout=_HANG_S)
            raw = ask_sections(
                tmp_path / "lead-b",
                [
                    _question_request(SID_C, "What does the third section state?"),
                    _question_request(SID_D, "What does the fourth section state?"),
                ],
                lookup=lookup,
                worker_runner=runner,
                graph=None,
                worker_pool=pool,
            )
            return json.loads(raw)

        with ThreadPoolExecutor(max_workers=2) as leads:
            fut_a = leads.submit(first_call)
            fut_b = leads.submit(second_call)
            assert two_running.wait(timeout=_HANG_S)
            with lock:
                assert peak == 2
                assert current == 2
            hold.set()
            payload_a = fut_a.result(timeout=_HANG_S)
            payload_b = fut_b.result(timeout=_HANG_S)

    assert worker_timeouts == []
    assert [row["ok"] for row in payload_a["results"]] == [True, True]
    assert [row["ok"] for row in payload_b["results"]] == [True, True]
    assert set(started) == {SID, SID_B, SID_C, SID_D}
    assert peak == 2


def test_ask_sections_results_stay_in_request_order(tmp_path: Path) -> None:
    lookup = _lookup({SID: _record(SID), SID_B: _record(SID_B)})

    def runner(**kwargs):
        if kwargs["section_id"] == SID:
            time.sleep(0.12)
        notify_first_request_started()
        return _not_found_runner()(**kwargs)

    with WorkerPool(start_width=4, max_width=16) as pool:
        raw = ask_sections(
            tmp_path,
            [
                _question_request(SID, "What does the first section state?"),
                _question_request(SID_B, "What does the second section state?"),
            ],
            lookup=lookup,
            worker_runner=runner,
            graph=None,
            worker_pool=pool,
        )
    payload = json.loads(raw)
    assert [row["section_id"] for row in payload["results"]] == [SID, SID_B]
    assert [row["ok"] for row in payload["results"]] == [True, True]
