"""Run 9: qualifier re-check starts, wait does not block on ghosts, feature_series Allowed."""

from __future__ import annotations

import json
import time
from pathlib import Path

from reasoning.freeze import reeval_pending
from reasoning.harness import run_dry_v5
from reasoning.lead_tools import WorkerLeadContext
from reasoning.long_signal import format_feature_series
from reasoning.preclose import STATUS_OPEN
from reasoning.run_state import LEDGER_STORE, discard_reasoning_run_state
from reasoning.turn_loop import load_package_config

from reasoning.worker_lifecycle import (
    SETTLED_LEAD_STATES,
    forget_worker_lifecycle,
    lead_state,
)
from reasoning.worker_log import load_worker_index
from reasoning.worker_wait import forget_worker_wait, wait_for_workers
from reasoning.workers import run_open_workers, run_worker
from tests.reasoning.test_long_signal import QRS_NODE, _rerun_window, _seed_window_run
from tests.reasoning.test_reasoning_workers import _returning_model
from tests.reasoning.test_sta370_worker_stall import ReportLead
from tests.reasoning.test_tree_overrides import (
    OTHER_DX,
    WIDE_QRS_ID,
    _seed_override_run,
    _tool,
)
from reasoning.workers import make_worker_tools


def _open_rows(state, names: list[str]) -> None:
    with state.write("open-rows") as tx:
        ledger = dict(state.read().payload(LEDGER_STORE))
        rows = dict(ledger.get("rows") or {})
        for name in names:
            row = dict(rows.get(name) or {})
            row["status"] = STATUS_OPEN
            rows[name] = row
        ledger["rows"] = rows
        tx.replace(LEDGER_STORE, ledger)


def _v8_config(**overrides) -> dict:
    config = load_package_config("V8")
    config.update(overrides)
    return config


def _allowed_from_error(text: str) -> list[str]:
    marker = "Allowed: "
    start = text.find(marker)
    assert start >= 0, text
    rest = text[start + len(marker) :]
    if ". Example:" in rest:
        rest = rest.split(". Example:", 1)[0]
    elif rest.endswith("."):
        rest = rest[:-1]
    return [item.strip() for item in rest.split(",") if item.strip() and item.strip() != "(none)"]


def _tree_states(run_dir: Path) -> dict[str, str]:
    index = load_worker_index(run_dir)
    found: dict[str, str] = {}
    for row in index.get("workers") or []:
        if not isinstance(row, dict):
            continue
        worker_id = str(row.get("id") or "")
        diagnosis = str(row.get("diagnosis") or worker_id)
        found[worker_id] = lead_state(str(row.get("state") or ""))
        found[diagnosis] = lead_state(str(row.get("state") or ""))
    return found


def test_qualifier_changed_does_not_register_a_running_worker(tmp_path: Path) -> None:
    state, window = _seed_override_run(tmp_path / "ghost")
    try:
        tools = make_worker_tools(state, {}, diagnosis=WIDE_QRS_ID, graph=window.graph)
        payload = json.loads(
            _tool(tools, "override_rule").invoke(
                {
                    "rule": "wide_qrs_rule",
                    "beats": "all",
                    "value": True,
                    "reason": "The QRS criterion holds on this recording.",
                    "propagate": True,
                }
            )
        )
        assert payload.get("qualifier_changed")
        index = load_worker_index(state.run_dir)
        rows = [row for row in (index.get("workers") or []) if isinstance(row, dict)]
        assert not any(str(row.get("state") or "") == "" for row in rows)
        assert not any(
            lead_state(str(row.get("state") or "")) == "running" and not str(row.get("state") or "").strip()
            for row in rows
        )
        pending = [item.get("id") for item in reeval_pending(state) if item.get("kind") == "tree"]
        assert OTHER_DX in pending
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_recheck_after_qualifier_change_is_terminal_and_lead_submits(
    tmp_path: Path, monkeypatch
) -> None:
    state, window = _seed_override_run(tmp_path / "recheck")
    config = _v8_config()
    _open_rows(state, [WIDE_QRS_ID, OTHER_DX, "ST_Elevation"])

    def factory(item: str):
        return _returning_model(str(item))

    real_run_worker = run_worker

    def patched_run_worker(state_arg, diagnosis, *, llm, **kwargs):
        del llm
        return real_run_worker(
            state_arg, diagnosis, llm=_returning_model(str(diagnosis)), **kwargs
        )

    monkeypatch.setattr("reasoning.workers.run_worker", patched_run_worker)
    try:
        run_open_workers(
            state,
            llm=factory,
            graph=window.graph,
            agent_name="V8",
            config=config,
        )
        first = _tree_states(state.run_dir)
        assert first
        assert all(value in SETTLED_LEAD_STATES for value in first.values())

        tools = make_worker_tools(
            state,
            {},
            diagnosis=WIDE_QRS_ID,
            graph=window.graph,
            llm=factory,
            agent_name="V8",
        )
        payload = json.loads(
            _tool(tools, "override_rule").invoke(
                {
                    "rule": "wide_qrs_rule",
                    "beats": "all",
                    "value": True,
                    "reason": "The QRS criterion holds on this recording.",
                    "propagate": True,
                }
            )
        )
        assert payload.get("qualifier_changed")
        pending = [item.get("id") for item in reeval_pending(state) if item.get("kind") == "tree"]
        assert OTHER_DX in pending

        lead = ReportLead(responses=[])
        run_dry_v5(
            state,
            lead,
            via="execute",
            agent_name="V8",
            config=config,
            graph=window.graph,
            recording_id="uploaded:demo/run9",
        )
        after = _tree_states(state.run_dir)
        other_state = after.get(OTHER_DX) or after.get(f"tree:{OTHER_DX}")
        assert other_state in SETTLED_LEAD_STATES
        assert other_state != "running"
        assert lead.submitted is True
        assert any(payload.get("done") for payload in lead.wait_payloads)
    finally:
        forget_worker_wait(state.run_dir)
        forget_worker_lifecycle(state.run_dir)
        discard_reasoning_run_state(state.run_dir)


def test_wait_for_workers_does_not_block_when_nothing_is_in_flight(tmp_path: Path) -> None:
    state, window = _seed_override_run(tmp_path / "idle")
    try:
        ctx = WorkerLeadContext(
            state=state,
            graph=window.graph,
            agent_name="V8",
            config=_v8_config(),
        )
        started = time.monotonic()
        payload = json.loads(wait_for_workers(ctx, start_workers=None))
        elapsed = time.monotonic() - started
        assert payload.get("done") is True
        assert payload.get("still_running") == 0
        assert elapsed < 1.0
    finally:
        forget_worker_wait(state.run_dir)
        forget_worker_lifecycle(state.run_dir)
        discard_reasoning_run_state(state.run_dir)


def test_feature_series_accepts_every_id_from_its_own_allowed_error(tmp_path: Path) -> None:
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path / "allowed", window)
    try:
        err = format_feature_series(state, "qrs_widht", graph=window.graph)
        assert err.startswith("Error: feature_id:")
        assert "is not a feature_id" in err
        allowed = _allowed_from_error(err)
        assert allowed
        assert QRS_NODE in allowed or any("qrs" in item.lower() for item in allowed)
        for ident in allowed:
            raw = format_feature_series(state, ident, graph=window.graph)
            assert "is not a feature_id" not in raw, raw
            if raw.startswith("Error:"):
                continue
            payload = json.loads(raw)
            assert payload.get("n", 0) >= 1
            assert payload.get("feature")
    finally:
        discard_reasoning_run_state(state.run_dir)
