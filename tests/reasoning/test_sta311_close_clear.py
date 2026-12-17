"""STA-311 AC6: reasoning stubs keep conclusion + evidence ids after close-clearing."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import ToolMessage

from agent_harness.context import ContextEditingMiddleware
from agent_harness.context_clear import is_cleared_stub, message_text
from agent_harness.tool_contracts import ToolContractSpec
from graph_building.run_state import thaw
from reasoning.context_editing import (
    reasoning_branch_stub,
    reasoning_context_kwargs,
    reasoning_injections,
)
from reasoning.harness import (
    LONG_QT_ID,
    STEMI_ID,
    ScriptedChatModel,
    ai_stop,
    ai_tool_call,
    first_live_evidence_id,
    report_markdown,
    seed_zero_beat_run,
)
from reasoning.preclose import STATUS_OPEN
from reasoning.run_state import (
    EVIDENCE_STORE,
    LEDGER_STORE,
    REPORT_STORE,
    discard_reasoning_run_state,
)
from reasoning.turn_loop import load_package_config, package_extra_tools, run_turn_loop


def _reopen(state, diagnosis_id: str) -> None:
    with state.write("reopen") as tx:
        ledger = thaw(tx.current(LEDGER_STORE))
        rows = dict(ledger.get("rows") or {})
        row = dict(rows.get(diagnosis_id) or {})
        row["status"] = STATUS_OPEN
        row["decided_by"] = ""
        row["evidence_ids"] = []
        row["note"] = ""
        rows[diagnosis_id] = row
        ledger["rows"] = rows
        tx.replace(LEDGER_STORE, ledger)


def _next_evidence_id(state) -> str:
    payload = state.read().payload(EVIDENCE_STORE) or {}
    items = payload.get("items") if isinstance(payload, dict) else {}
    highest = 0
    for key in items or {}:
        text = str(key)
        if len(text) < 2 or text[0] not in {"E", "e"}:
            continue
        try:
            highest = max(highest, int(text[1:]))
        except ValueError:
            continue
    return f"E{highest + 1}"


def test_reasoning_stub_keeps_preclosed_conclusion_and_ids(tmp_path: Path) -> None:
    state, _fixture = seed_zero_beat_run(tmp_path / "stub-unit")
    try:
        inspect = json.dumps({"id": STEMI_ID, "diagnosis": STEMI_ID})
        stub = reasoning_branch_stub(state, "inspect_diagnosis", inspect)
        assert stub.startswith("Cleared inspect_diagnosis")
        assert STEMI_ID in stub
        eid = first_live_evidence_id(state, STEMI_ID)
        if eid:
            assert eid in stub
            assert "Evidence ids:" in stub
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_scripted_close_clear_report_cites_ruled_out_evidence(tmp_path: Path) -> None:
    config = load_package_config("V8")
    config["max_iterations"] = 20
    config.setdefault("context_editing", {})
    config["context_editing"]["cache_read_ratio"] = 100.0
    config["context_editing"]["cache_write_ratio"] = 0.01
    config["context_length"] = 1_000_000
    state, fixture = seed_zero_beat_run(tmp_path / "stub-run", config=config)
    try:
        _reopen(state, STEMI_ID)
        predicted = _next_evidence_id(state)
        findings = (
            f"STEMI is ruled out of the working set ([{predicted}]). "
            "Long QT remains the open question."
        )
        conclusion = (
            f"Long QT remains open. STEMI is closed on [{predicted}]."
        )
        extras = package_extra_tools(
            state,
            agent_name="V8",
            config=config,
            llm=None,
            graph=fixture.graph,
            recording_id="uploaded:demo/zero_beat_039c",
            graph_label="run_x/Graph.graphml",
            slot_range="all",
        )
        handoff, panel, writes, closed = reasoning_injections(state, config=config)
        middleware = ContextEditingMiddleware(
            state.run_dir,
            handoff=handoff,
            state_panel=panel,
            committed_writes=writes,
            closed_work=closed,
            context_length=config.get("context_length"),
            **reasoning_context_kwargs(config),
        )
        fake = ScriptedChatModel(
            responses=[
                ai_tool_call(
                    "inspect_diagnosis",
                    {"diagnoses": [STEMI_ID]},
                    thought="Read the STEMI branch before ruling it out.",
                    call_id="h-inspect-stemi",
                ),
                ai_tool_call(
                    "decide",
                    {
                        "diagnosis": STEMI_ID,
                        "status": "undetermined",
                        "beats": "all",
                        "evidence_items": [
                            {
                                "direction": "caveat",
                                "claim": "No analysable beats to apply the STEMI rule.",
                                "refs": ["rule:stemi_rule@all"],
                            }
                        ],
                    },
                    thought="Close STEMI; Long QT still depends on that ruling.",
                    call_id="h-decide-stemi",
                ),
                ai_tool_call(
                    "inspect_diagnosis",
                    {"diagnoses": [LONG_QT_ID]},
                    thought="Read the remaining open branch.",
                    call_id="h-inspect-lqt",
                ),
                ai_tool_call(
                    "decide",
                    {
                        "diagnosis": LONG_QT_ID,
                        "status": "undetermined",
                        "missing": ["age"],
                    },
                    thought="Leave Long QT open on the missing patient field.",
                    call_id="h-decide-lqt",
                ),
                ai_tool_call(
                    "write_report",
                    {"section": "findings", "markdown": findings},
                    thought="Cite the ruled-out STEMI evidence.",
                    call_id="h-findings",
                ),
                ai_tool_call(
                    "write_report",
                    {"section": "conclusion", "markdown": conclusion},
                    thought="Keep the STEMI evidence id in the conclusion.",
                    call_id="h-conclusion",
                ),
                ai_stop("Stopped after citing the closed-branch evidence."),
            ]
        )
        result = run_turn_loop(
            state,
            llm=fake,
            model_name="fake-test-model",
            agent_name="V8",
            config=config,
            extra_tools=extras,
            tool_contract=ToolContractSpec(),
            middleware=middleware,
            graph=fixture.graph,
            recording_id="uploaded:demo/zero_beat_039c",
            graph_label="run_x/Graph.graphml",
            slot_range="all",
        )
        eids = [
            str(item).strip()
            for item in (
                (state.read().payload(LEDGER_STORE).get("rows") or {})
                .get(STEMI_ID, {})
                .get("evidence_ids")
                or []
            )
            if str(item).strip()
        ]
        assert eids, "STEMI decide should allocate evidence ids"
        inspect_stubs: list[str] = []
        for captured in fake.captured_messages:
            for message in captured:
                if not isinstance(message, ToolMessage):
                    continue
                if str(getattr(message, "name", "") or "") != "inspect_diagnosis":
                    continue
                body = message_text(message.content)
                if is_cleared_stub(body) and STEMI_ID in body:
                    inspect_stubs.append(body)
        assert inspect_stubs, "stage 1 should stub the closed STEMI inspect"
        stub_text = inspect_stubs[0]
        assert "Evidence ids:" in stub_text
        for eid in eids:
            assert eid in stub_text
        report = state.read().payload(REPORT_STORE) or {}
        sections = report.get("sections") if isinstance(report, dict) else {}
        findings_md = str(((sections or {}).get("findings") or {}).get("markdown") or "")
        conclusion_md = str(((sections or {}).get("conclusion") or {}).get("markdown") or "")
        markdown = findings_md + "\n" + conclusion_md + "\n" + report_markdown(state)
        for eid in eids:
            assert eid in markdown
        assert predicted in eids
    finally:
        discard_reasoning_run_state(state.run_dir)
