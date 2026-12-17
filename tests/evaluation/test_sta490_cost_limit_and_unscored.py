"""STA-490: the in-flight hold must not trip the cap, and a stopped or invalid run is not scored.

Case B rerun on master 14fb4cc0: --cost-limit 2.00, V9 judges at max_in_flight 32, a model whose
catalogue max_completion_tokens is 128000 at $0.75/M out (a $0.096 hold per call). Actual spend
was $0.0051 over 30 calls, yet 21 holds filled the cap and the run was scored as a finished fail.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path

import pytest

from tests.evaluation.test_sta296_ac_fixtures import _completion, _httpx
from tests.evaluation.test_sta296_ac_gaps import _price

CASE_B_P_OUT = "0.00000075"
CASE_B_MAX_COMPLETION = 128000
IN_FLIGHT = 32
ACTUAL_CALL_USD = 0.0002


def _run_calls(tmp_path: Path, monkeypatch, *, count: int, limit: float, cost: float, barrier: int):
    from langchain_core.messages import HumanMessage

    from app.evaluation_cost import bind_paid_llm, job_budget
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models
    from ecgpipeline.paid_attempt import override_transport
    from graph_building.cost import CostLimitReached

    monkeypatch.setenv("API_KEY", "scripted")
    module = _httpx()
    gate = threading.Barrier(barrier) if barrier else None
    tally = {"sent": 0, "refused": 0}
    lock = threading.Lock()

    def handler(request):
        with lock:
            tally["sent"] += 1
        if gate is not None:
            gate.wait(timeout=10)
        return module.Response(200, json=_completion({"role": "assistant", "content": "ok"}, cost=cost))

    def one_call() -> None:
        try:
            bind_paid_llm(chat_openai("reasoning_judge", max_retries=0)).invoke([HumanMessage(content="judge")])
        except CostLimitReached:
            with lock:
                tally["refused"] += 1

    prices = _price("openai/gpt-test", prompt="0", completion=CASE_B_P_OUT, tokens=CASE_B_MAX_COMPLETION)
    with override_use_case_models({"reasoning_judge": "openai/gpt-test"}):
        with job_budget(limit, run_path=tmp_path, prices=prices, configured_max_concurrency=16) as budget:
            with override_transport(lambda sync: module.MockTransport(handler)):
                with ThreadPoolExecutor(max_workers=count) as pool:
                    futures = [pool.submit(copy_context().run, one_call) for _ in range(count)]
                    for future in futures:
                        future.result(timeout=30)
            peak = budget.peak_in_flight
    return tally, peak


def test_ac1_32_in_flight_under_a_two_dollar_cap_is_not_refused(tmp_path: Path, monkeypatch) -> None:
    tally, peak = _run_calls(
        tmp_path, monkeypatch, count=IN_FLIGHT, limit=2.0, cost=ACTUAL_CALL_USD, barrier=IN_FLIGHT
    )
    assert tally == {"sent": IN_FLIGHT, "refused": 0}
    assert peak == IN_FLIGHT


def test_real_spend_still_stops_at_the_limit(tmp_path: Path, monkeypatch) -> None:
    """Holds are estimates; measured spend is what closes the cap."""
    tally, _peak = _run_calls(tmp_path, monkeypatch, count=1, limit=0.05, cost=0.03, barrier=0)
    assert tally == {"sent": 1, "refused": 0}
    from langchain_core.messages import HumanMessage

    from app.evaluation_cost import bind_paid_llm, job_budget
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models
    from ecgpipeline.paid_attempt import override_transport
    from graph_building.cost import CostLimitReached

    module = _httpx()
    prices = _price("openai/gpt-test", prompt="0", completion=CASE_B_P_OUT, tokens=CASE_B_MAX_COMPLETION)
    outcomes: list[str] = []
    with override_use_case_models({"reasoning_judge": "openai/gpt-test"}):
        with job_budget(0.05, run_path=tmp_path / "seq", prices=prices):
            with override_transport(
                lambda sync: module.MockTransport(
                    lambda request: module.Response(200, json=_completion({"role": "assistant", "content": "ok"}, cost=0.03))
                )
            ):
                for _ in range(3):
                    try:
                        bind_paid_llm(chat_openai("reasoning_judge", max_retries=0)).invoke([HumanMessage(content="j")])
                        outcomes.append("sent")
                    except CostLimitReached:
                        outcomes.append("refused")
    assert outcomes == ["sent", "sent", "refused"]


# --- stopped and invalid runs are not scored -------------------------------------------------


def _stopped_case_b_run(tmp_path: Path, monkeypatch):
    """Case B state after the lead never ran: the cap stopped it, a fallback report stands in."""
    from app.reasoning_service import _stop_reason_extra
    from graph_building.continuation import write_continuation
    from reasoning.report_fallback import apply_ledger_fallback_report_if_needed
    from tests.reasoning.test_sta491_rerun_evaluability import seed_case_b

    state, _graph, _config = seed_case_b(tmp_path, monkeypatch)
    apply_ledger_fallback_report_if_needed(state, stopped_reason="cost_limit")
    state.persist(label="run")
    write_continuation(
        state.run_dir,
        status="completed",
        agent_name="V9",
        note="cost limit reached",
        extra=_stop_reason_extra(state.run_dir),
    )
    return state


def test_ac2_a_cost_limit_stop_is_stopped_and_not_scored(tmp_path: Path, monkeypatch) -> None:
    from app.evaluation_service import _v5_result_payload
    from reasoning.run_state import discard_reasoning_run_state
    from tests.evaluation.test_sta385_identity_followups import (
        _GT_RECORD,
        _GT_STAMP,
        _confirm_gt_fixture,
        _gt_output,
        _judge,
        _mapping,
        _rules,
    )
    from app.experiment_run import run_record

    state = _stopped_case_b_run(tmp_path, monkeypatch)
    discard_reasoning_run_state(state.run_dir)
    payload = _v5_result_payload(state.run_dir)
    assert payload["stopped_reason"] == "cost_limit"
    assert payload["report"]["submitted"] is False
    assert payload["report"]["fallback_reason"] == "cost limit reached"

    calls = {"judge": 0, "scores": 0}
    scored_reasoning: list = []

    def judge(**kwargs):
        calls["judge"] += 1
        return _judge(**kwargs)

    def scores(**kwargs):
        calls["scores"] += 1
        scored_reasoning.append(kwargs.get("reasoning_output"))
        return {"status": "complete", "score": {"verdict": "fail"}}

    root = tmp_path / "store"
    manifest = _confirm_gt_fixture(root)
    outcome = run_record(
        root,
        manifest,
        dataset_namespace="fixture",
        record_id=_GT_RECORD,
        actual_kb_hash="kb-gt-fixture",
        waveform_digest="wave-gt-fixture",
        fs=500,
        lead_order=["II"],
        produce_delineation=lambda **_kw: _gt_output(_GT_STAMP),
        produce_mapping=_mapping,
        produce_rules=_rules,
        produce_reasoning=lambda **_kw: payload,
        produce_judge=judge,
        produce_score=scores,
        scripts_hash="scripts-gt-fixture",
        requested_stages=["delineation", "mapping", "rules", "reasoning", "judge", "scores"],
        labels_digest="lb1:test",
    )
    assert outcome["status"] == "stopped_cost_cap"
    # No judge call, and the stand-in report is never handed to the scorer.
    assert calls == {"judge": 0, "scores": 1}
    assert scored_reasoning == [None]
    assert outcome["result"]["stages"]["reasoning"]["output"]["status"] == "stopped_cost_cap"


def test_ac3_an_invalid_report_is_unscored_with_a_reason(tmp_path: Path, monkeypatch) -> None:
    """The cost-stop fallback named diagnoses the late ledger does not hold: report_valid fails."""
    from app.evaluation_job import score_from_label_file
    from app.evaluation_service import _report_errors, _v5_result_payload
    from reasoning.run_state import REPORT_STORE, discard_reasoning_run_state

    state = _stopped_case_b_run(tmp_path, monkeypatch)
    with state.write("invalid_fallback_report") as tx:
        from graph_building.run_state import thaw

        report = thaw(tx.current(REPORT_STORE))
        report["sections"]["findings"]["markdown"] = (
            "- {{evidence diagnosis=not_in_the_late_ledger rule=rule_not_in_the_late_ledger beats=all}}"
        )
        tx.replace(REPORT_STORE, report)
    state.persist(label="run")
    discard_reasoning_run_state(state.run_dir)
    payload = _v5_result_payload(state.run_dir)
    assert _report_errors(payload), "fixture must fail report_valid"

    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    label = tmp_path / "label.json"
    label.write_text(
        json.dumps({
            "fs": 500, "n_samples": 40, "channels": leads,
            "diagnoses": [{"id": "x", "label": "low_simple_risk_mortality"}],
        }),
        encoding="utf-8",
    )
    scored = score_from_label_file(label, {"status": "complete"}, reasoning_output=payload)
    reasoning = scored["reasoning"]
    assert reasoning["verdict"] == "not_evaluable"
    assert reasoning["reason"].startswith("invalid report:")
    assert reasoning["checks"] == {}
    assert reasoning["report_errors"]
