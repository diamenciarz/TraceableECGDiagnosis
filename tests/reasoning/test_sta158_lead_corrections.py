"""STA-158 / R4: lead corrections, signal-check resume, and value freeze."""

from __future__ import annotations

from pathlib import Path

from graph_building.run_state import thaw
from reasoning.case_reads import candidate_ids
from reasoning.freeze import is_frozen, load_frozen, report_case_ledger
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from reasoning.lead_tools import make_worker_lead_tools, worker_status
from reasoning.preclose import STATUS_UNDETERMINED
from reasoning.run_state import CASE_STORE, EVIDENCE_STORE, LEDGER_STORE, discard_reasoning_run_state
from reasoning.signal_check import IdleSignalCheckModel, run_signal_check_phase
from reasoning.tool_catalog import lead_tool_names
from reasoning.worker_spec import derived_worker_id
from reasoning.workers import load_worker_thread, run_worker
from tests.reasoning.test_lead_tools import _loads, _tools
from tests.reasoning.test_reasoning_workers import (
    CONDUCTION_ID,
    ISCHAEMIA_ID,
    RHYTHM_ID,
    _returning_model,
    _seed_linked,
)
from tests.reasoning.test_signal_check import (
    ST_NODE,
    WIDE_QRS_ID,
    _feature_values,
    _rerun_window,
    _seed_window_run,
)


def _present_model(diagnosis: str, *, concerns=None) -> ScriptedChatModel:
    return ScriptedChatModel(
        responses=[
            ai_tool_call(
                "return_result",
                {
                    "verdict": "present",
                    "reasoning": f"{diagnosis} criterion holds on this window.",
                    "concerns": list(concerns or []),
                    "report_snippet": f"{diagnosis} is present on this window.",
                },
                call_id=f"ret-{diagnosis}",
            ),
            ai_stop("Returned."),
        ]
    )


def _override_absent_model(diagnosis: str, rule: str) -> ScriptedChatModel:
    return ScriptedChatModel(
        responses=[
            ai_tool_call(
                "override_rule",
                {
                    "rule": rule,
                    "beats": "all",
                    "value": False,
                    "reason": "Paced beats; ST-T not readable.",
                    "propagate": False,
                },
                call_id=f"ov-{diagnosis}",
            ),
            ai_tool_call(
                "return_result",
                {
                    "verdict": "absent",
                    "reasoning": f"{diagnosis} criterion does not hold on this window.",
                    "concerns": [],
                    "report_snippet": f"{diagnosis} is absent on this window.",
                },
                call_id=f"ret-{diagnosis}",
            ),
            ai_stop("Returned."),
        ]
    )


def _resume_edit_model() -> ScriptedChatModel:
    return ScriptedChatModel(
        responses=[
            ai_tool_call(
                "set_feature_value",
                {
                    "feature": "st_deviation_j_point",
                    "lead": "V3",
                    "beats": "all",
                    "value": 1.0,
                    "reason": "Neighbouring leads read about 1 mm.",
                },
                call_id="sc-edit",
            ),
            ai_tool_call(
                "finish_signal_check",
                {"summary": "Corrected ST in V3."},
                call_id="sc-finish-2",
            ),
            ai_stop("Signal check finished."),
        ]
    )


def _close_all(state) -> None:
    with state.write("close") as tx:
        ledger = thaw(tx.current(LEDGER_STORE))
        if not isinstance(ledger, dict):
            ledger = {"schema_version": 1, "rows": {}}
        rows = ledger.get("rows")
        if not isinstance(rows, dict):
            rows = {}
            ledger["rows"] = rows
        case = tx.current(CASE_STORE)
        for dx_id in candidate_ids(case if isinstance(case, dict) else {}):
            rows[dx_id] = {
                "status": STATUS_UNDETERMINED,
                "decided_by": "agent",
                "evidence_ids": [],
                "missing_fields": [],
                "note": "",
                "beats": "all",
                "previous": rows.get(dx_id) if isinstance(rows.get(dx_id), dict) else None,
            }
        tx.replace(LEDGER_STORE, ledger)


def test_lead_mounts_correction_tools_and_not_input_writes():
    names = set(lead_tool_names("V8"))
    assert "accept_verdicts" in names
    assert "ask_worker" in names
    assert "resume_signal_check" not in names
    assert "freeze_values" in names
    assert "move_fiducial" not in names
    assert "set_feature_value" not in names


def test_accept_verdicts_writes_uncontested_and_rejects_contested(tmp_path: Path):
    state, graph = _seed_linked(tmp_path)
    try:
        run_worker(
            state,
            CONDUCTION_ID,
            llm=_override_absent_model(CONDUCTION_ID, "cond_rule"),
            graph=graph,
            wave=0,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        run_worker(
            state,
            ISCHAEMIA_ID,
            llm=_present_model(
                ISCHAEMIA_ID,
                concerns=[{"node": "V2", "note": "V2 amplitude looks clipped on beats 1-2."}],
            ),
            graph=graph,
            wave=1,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        run_worker(
            state,
            RHYTHM_ID,
            llm=_returning_model(RHYTHM_ID),
            graph=graph,
            wave=0,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        tools = _tools(state, graph=graph)
        status = _loads(worker_status(state, graph=graph))
        conflicts = status.get("conflicts") or []
        contested = {name for item in conflicts for name in (item.get("trees") or [])}
        assert ISCHAEMIA_ID in contested
        assert CONDUCTION_ID in contested
        isch_row = next(row for row in status["workers"] if row["diagnosis"] == ISCHAEMIA_ID)
        assert isch_row.get("concerns")

        rejected = tools["accept_verdicts"].invoke({"diagnoses": [ISCHAEMIA_ID]})
        assert rejected.startswith("Error: diagnoses:")
        assert "has a conflict or no proposal" in rejected
        assert "Allowed:" in rejected
        assert RHYTHM_ID in rejected

        accepted = _loads(tools["accept_verdicts"].invoke({"diagnoses": [RHYTHM_ID]}))
        assert RHYTHM_ID in accepted["accepted"]
        ledger = state.read().payload(LEDGER_STORE)
        row = ledger["rows"][RHYTHM_ID]
        assert row["decided_by"] == "agent"
        assert row["status"] in {"present", "absent", "undetermined"}
        evidence = state.read().payload(EVIDENCE_STORE)
        items = evidence.get("items") or {}
        if row.get("evidence_ids"):
            claim = items[row["evidence_ids"][0]]["claim"]
            assert claim
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_conflict_appears_in_worker_status(tmp_path: Path):
    state, graph = _seed_linked(tmp_path)
    try:
        run_worker(
            state,
            CONDUCTION_ID,
            llm=_override_absent_model(CONDUCTION_ID, "cond_rule"),
            graph=graph,
            wave=0,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        run_worker(
            state,
            ISCHAEMIA_ID,
            llm=_present_model(ISCHAEMIA_ID),
            graph=graph,
            wave=1,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        payload = _loads(worker_status(state, graph=graph))
        assert payload["conflicts"]
        trees = {tuple(sorted(item.get("trees") or [])) for item in payload["conflicts"]}
        assert tuple(sorted([CONDUCTION_ID, ISCHAEMIA_ID])) in trees
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_resume_signal_check_reruns_and_freeze_gates(tmp_path: Path):
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path / "resume", window)
    try:
        run_signal_check_phase(
            state,
            llm=IdleSignalCheckModel(),
            graph=window.graph,
        )
        sc_id = derived_worker_id("signal_check", "signal_check")
        thread = load_worker_thread(state.run_dir, sc_id)
        assert thread
        _close_all(state)
        resume_tools = {
            item.name: item
            for item in make_worker_lead_tools(
                state,
                llm=_resume_edit_model(),
                graph=window.graph,
            )
        }
        description = resume_tools["ask_worker"].description or ""
        assert "Example:" in description
        resumed = _loads(
            resume_tools["ask_worker"].invoke(
                {
                    "worker_id": sc_id,
                    "question": "Does V2 look clipped on beats 1-2?",
                }
            )
        )
        assert resumed["status"] == "finished"
        assert resumed.get("reran") is True
        pending = resumed.get("pending") or []
        assert pending
        st_after = _feature_values(state.read().payload(CASE_STORE), ST_NODE)
        assert st_after
        assert all(value == 1.0 for value in st_after.values())

        freeze_tools = {
            item.name: item
            for item in make_worker_lead_tools(
                state,
                llm=_returning_model(WIDE_QRS_ID),
                graph=window.graph,
            )
        }
        frozen = _loads(freeze_tools["freeze_values"].invoke({}))
        assert frozen["frozen"] is False
        assert frozen.get("pending")

        status = _loads(worker_status(state))
        flagged = [row["diagnosis"] for row in status["workers"] if row.get("reeval")]
        assert flagged or status.get("pending") or frozen.get("pending")

        for dx_id in {item.get("id") for item in (frozen.get("pending") or []) if item.get("kind") == "tree"}:
            run_worker(
                state,
                dx_id,
                llm=_returning_model(dx_id),
                graph=window.graph,
                recording_id="uploaded:demo/window",
                graph_label="graph",
                slot_range="all",
            )
        success = _loads(freeze_tools["freeze_values"].invoke({}))
        assert success["frozen"] is True
        assert is_frozen(state)
        snapshot = load_frozen(state)
        assert snapshot["case"]
        assert "ledger" not in snapshot or snapshot["ledger"] is None  # STA-474: the freeze is not a second ledger
        assert snapshot["overrides"] is not None
        assert snapshot["facts"] is not None

        with state.write("mutate") as tx:
            case = thaw(tx.current(CASE_STORE))
            case["mutated"] = True
            tx.replace(CASE_STORE, case)
        assert load_frozen(state)["case"].get("mutated") is None
        report_case, live_ledger = report_case_ledger(state)
        assert live_ledger == thaw(state.read().payload(LEDGER_STORE))
        assert "mutated" not in report_case
        later = _loads(freeze_tools["freeze_values"].invoke({}))
        assert later["frozen"] is True
        assert load_frozen(state)["case"].get("mutated") is None
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_accept_verdicts_description_has_example():
    names = lead_tool_names("V8")
    assert "accept_verdicts" in names
    from reasoning.tool_catalog import tool_text_for_agent

    text = tool_text_for_agent("V8", "accept_verdicts")
    assert '{"diagnoses": ["Sinus_Rhythm", "Right_Bundle_Branch_Block"]}' in text
    freeze_text = tool_text_for_agent("V8", "freeze_values")
    assert "Example" in freeze_text
