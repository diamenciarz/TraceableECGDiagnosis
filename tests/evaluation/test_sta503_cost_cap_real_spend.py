"""STA-503: the cap is real spend plus bounded live holds, and holds are never spend.

These tests drive the real ``job_budget`` / ``AttemptCostGate`` / ``bind_paid_llm`` wiring through a
scripted httpx transport. No model is called and nothing is paid.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path

import pytest

from tests.evaluation.test_sta296_ac_fixtures import _completion, _httpx, _usd

MODEL = "openai/gpt-test"
STAMP = "2026-01-01T00:00:00+00:00"
WIDTH = 32


def _prices(p_out: float, max_tokens: int) -> dict:
    return {
        "fetched_at": STAMP,
        MODEL: {"p_in": 0.0, "p_out": p_out, "max_completion_tokens": max_tokens, "fetched_at": STAMP},
    }


def _scenario_a_prices() -> dict:
    # Ceiling per attempt 128000 x 7.5e-7 = $0.096, so 32 ceilings are $3.07 and would fill a $2 cap.
    # The live hold is capped at 8192 output tokens, $0.0061, so 32 holds are $0.20.
    return _prices(7.5e-7, 128000)


def _ledger(folder: Path) -> list[dict]:
    path = folder / "cost.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _info(attempt_id: str, *, max_tokens: int = 1000):
    from ecgpipeline.paid_attempt import AttemptInfo

    return AttemptInfo(
        attempt_id=attempt_id,
        invoke_id="i",
        attempt_index=0,
        use_case="patient_assignment",
        model=MODEL,
        payload={},
        payload_bytes=0,
        max_tokens=max_tokens,
        worker_id="w",
    )


def test_scenario_a_wide_pool_with_a_transport_error_does_not_hit_the_cap(monkeypatch, tmp_path: Path) -> None:
    """AC3/AC4: 32 workers in flight, one transport error, about $0.05 real spend. The cap never trips."""
    from langchain_core.messages import HumanMessage

    from app.evaluation_cost import AttemptCostGate, bind_paid_llm, job_budget, summarize_rows
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models
    from ecgpipeline.paid_attempt import observers, override_transport
    from graph_building.cost import CostLimitReached

    real_usd = 0.0015
    monkeypatch.setenv("API_KEY", "scripted")
    module = _httpx()
    all_in_flight = threading.Barrier(WIDTH, timeout=10)
    lock = threading.Lock()
    sends = {"n": 0}
    failed_once = {"done": False}

    def handler(request):
        with lock:
            sends["n"] += 1
            pool_call = sends["n"] <= WIDTH
        if pool_call:
            all_in_flight.wait()  # every worker was admitted and sent before any one finishes
        with lock:
            fail = pool_call and not failed_once["done"]
            failed_once["done"] = failed_once["done"] or fail
        if fail:
            raise module.ReadTimeout("scripted transport error", request=request)
        return module.Response(200, json=_completion({"role": "assistant", "content": "ok"}, cost=real_usd))

    outcomes: list[str] = []

    def worker() -> None:
        llm = bind_paid_llm(chat_openai("patient_assignment", max_retries=0))
        try:
            llm.invoke([HumanMessage(content="tree worker")])
            outcomes.append("ok")
        except CostLimitReached:
            outcomes.append("cost_cap")
        except Exception as exc:  # the injected transport error, surfaced to its own worker only
            outcomes.append(type(exc).__name__)

    with override_use_case_models({"patient_assignment": MODEL}):
        with job_budget(2.0, run_path=tmp_path, prices=_scenario_a_prices()) as budget:
            gate = next(item for item in observers() if isinstance(item, AttemptCostGate))
            with override_transport(lambda sync: module.MockTransport(handler)):
                with ThreadPoolExecutor(max_workers=WIDTH) as pool:
                    futures = [pool.submit(copy_context().run, worker) for _ in range(WIDTH)]
                    for future in futures:
                        future.result(timeout=30)
                worker()  # the run continues after the error
            stopped, peak, in_flight = budget.stopped, budget.peak_in_flight, budget.in_flight
            open_holds, open_ceilings = dict(gate.holds), dict(gate.ceilings)

    assert sends["n"] == WIDTH + 1
    assert "cost_cap" not in outcomes, outcomes
    assert outcomes.count("ok") == WIDTH and len(outcomes) == WIDTH + 1
    assert stopped is False
    assert peak == WIDTH
    # Released on completion and on the transport error.
    assert in_flight == 0 and open_holds == {} and open_ceilings == {}

    rows = _ledger(tmp_path)
    failed = [row for row in rows if row.get("category") == "failed_attempt"]
    assert len(failed) == 1
    assert failed[0]["error_class"] == "OpenAITimeoutError"
    assert _usd(failed[0]) == 0.0 and failed[0]["usd_source"] == "none"
    assert not any(row.get("usd_source") == "reservation" for row in rows)
    real = [row for row in rows if row.get("category") != "failed_attempt"]
    assert len(real) == WIDTH and all(row["usd_source"] == "provider" for row in real)
    spent = summarize_rows(rows)
    assert spent["usd_known"] is True
    assert spent["usd"] == pytest.approx(WIDTH * real_usd)  # about $0.05, real usage only
    assert spent["calls"] == WIDTH + 1  # the sent-then-failed $0 row is counted


@pytest.mark.parametrize("real_usd", [0.08, 0.15])
def test_wide_pool_overshoot_is_bounded_by_the_live_holds(monkeypatch, tmp_path: Path, real_usd: float) -> None:
    """AC2: 32 workers at a $0.10 hold each against a $2 cap. Real spend stays within cap + in-flight bound."""
    from langchain_core.messages import HumanMessage

    from app.evaluation_cost import AttemptCostGate, bind_paid_llm, job_budget, summarize_rows
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models
    from ecgpipeline.paid_attempt import observers, override_transport
    from graph_building.cost import CostLimitReached

    cap, hold = 2.0, 0.10
    monkeypatch.setenv("API_KEY", "scripted")
    module = _httpx()
    lock = threading.Lock()
    release = threading.Event()
    sends = {"n": 0}
    refused = {"n": 0}

    def handler(request):
        with lock:
            sends["n"] += 1
        release.wait(timeout=10)
        return module.Response(200, json=_completion({"role": "assistant", "content": "ok"}, cost=real_usd))

    def worker() -> None:
        llm = bind_paid_llm(chat_openai("patient_assignment", max_retries=0))
        try:
            llm.invoke([HumanMessage(content="tree worker")])
        except CostLimitReached:
            with lock:
                refused["n"] += 1

    def wait_for(predicate) -> None:
        deadline = time.monotonic() + 10
        while not predicate() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert predicate()

    with override_use_case_models({"patient_assignment": MODEL}):
        with job_budget(cap, run_path=tmp_path, prices=_prices(0.0001, 1000)) as budget:
            gate = next(item for item in observers() if isinstance(item, AttemptCostGate))
            with override_transport(lambda sync: module.MockTransport(handler)):
                with ThreadPoolExecutor(max_workers=WIDTH) as pool:
                    futures = [pool.submit(copy_context().run, worker) for _ in range(WIDTH)]
                    admitted = round(cap / hold)
                    wait_for(lambda: sends["n"] == admitted and refused["n"] == WIDTH - admitted)
                    release.set()
                    for future in futures:
                        future.result(timeout=30)
            assert budget.in_flight == 0 and gate.holds == {}

    assert sends["n"] == admitted  # live holds capped the pool well below its width of 32
    spent = summarize_rows(_ledger(tmp_path))["usd"]
    assert spent == pytest.approx(admitted * real_usd)
    # The bound: the cap plus, for each admitted call, whatever its real cost exceeded its hold.
    assert spent <= cap + admitted * max(0.0, real_usd - hold) + 1e-9
    if real_usd <= hold:
        assert spent <= cap + 1e-9


def test_live_holds_count_in_admission_and_release_on_every_exit(tmp_path: Path) -> None:
    """AC1/AC2: spent + holds gates admission, every exit releases, and no hold is ever a ledger row."""
    from app.evaluation_cost import AttemptCostGate, emit_usage, job_budget, load_rows
    from ecgpipeline.paid_attempt import invoke_scope, observers
    from graph_building.cost import CostLimitReached

    with job_budget(2.0, run_path=tmp_path, prices=_prices(0.0001, 1000)) as budget:
        emit_usage(model=MODEL, usd=1.80)
        before = load_rows(tmp_path)
        gate = next(item for item in observers() if isinstance(item, AttemptCostGate))
        with invoke_scope("i"):
            gate.on_request(_info("a"))
            gate.on_request(_info("b"))  # 1.80 + 0.10 + 0.10 reaches the cap exactly
            assert gate._held() == pytest.approx(0.20) and budget.in_flight == 2
            gate.on_error(_info("a"), RuntimeError("never sent"))  # failure before send releases
            assert gate._held() == pytest.approx(0.10)
            gate.on_request(_info("c"))  # the released hold makes room again
            gate.on_error(_info("b"), KeyboardInterrupt())  # cancel releases
            gate.on_error(_info("c"), KeyboardInterrupt())
            assert gate.holds == {} and budget.in_flight == 0
            gate.on_request(_info("d"))
            gate.on_request(_info("e"))
            with pytest.raises(CostLimitReached, match=r"cost limit \$2 reached"):
                gate.on_request(_info("f"))  # spent + live holds + its own hold is over the cap
            assert budget.stopped is True
        assert load_rows(tmp_path) == before  # holds wrote no row, so they are never spend


def test_the_cap_still_stops_on_real_spend(tmp_path: Path) -> None:
    """AC1: real spend at the cap closes admission and latches the job."""
    from app.evaluation_cost import AttemptCostGate, emit_usage, job_budget
    from ecgpipeline.paid_attempt import invoke_scope, observers
    from graph_building.cost import CostLimitReached

    with job_budget(2.0, run_path=tmp_path, prices=_prices(0.0001, 10)) as budget:
        emit_usage(model=MODEL, usd=2.0)
        gate = next(item for item in observers() if isinstance(item, AttemptCostGate))
        with invoke_scope("i"):
            with pytest.raises(CostLimitReached, match=r"cost limit \$2 reached"):
                gate.on_request(replace(_info("a"), max_tokens=10))
        assert budget.stopped is True
        assert budget.in_flight == 0 and gate.holds == {}


def test_sent_then_failed_zero_rows_are_counted_and_known() -> None:
    """AC3: a sent-then-failed $0 row is a counted call, adds $0, and does not make spend unknown."""
    from app.evaluation_cost import summarize_rows

    failed = {"category": "failed_attempt", "cost_usd": 0.0, "usd_source": "none", "usd_known": True}
    paid = {"category": "completion", "cost_usd": 0.25, "usd_source": "provider", "usd_known": True}
    spent = summarize_rows([failed, failed, paid])
    assert spent["calls"] == 3
    assert spent["usd_known"] is True
    assert spent["usd"] == pytest.approx(0.25)
    assert summarize_rows([failed]) == {
        "usd": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "calls": 1,
        "usd_known": True,
    }
