"""Ledger-only fallback report when submit_report never runs (STA-121 / R11)."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage

from reasoning.embed_grammar import find_embeds, scan_markdown_refs, validate_embed
from reasoning.paths import REPORT_JSON_FILENAME, REPORT_MD_FILENAME
from reasoning.report_fallback import apply_ledger_fallback_report_if_needed, report_is_submitted
from reasoning.report_render import preview_model_markdown
from reasoning.run_package import execute_v5_turn_loop
from reasoning.run_state import REPORT_STORE, discard_reasoning_run_state
from reasoning.turn_loop import load_package_config, stub_decide_tool, stub_write_report_tool
from tests.reasoning.test_report import _zero_beat_state
from tests.reasoning.test_turn_loop import ScriptedChatModel, _seed_run


def _loads_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_fake_model_run_ends_with_incomplete_fallback_report(tmp_path: Path):
    state = _seed_run(tmp_path)
    try:
        fake = ScriptedChatModel(
            responses=[AIMessage(content="Stopping without submit_report.")],
        )
        config = load_package_config()
        config["max_iterations"] = 2
        from reasoning.context_tabs import IdleContextTabsModel
        from reasoning.qualifier_eval import IdleQualifierEvalModel
        from reasoning.signal_check import IdleSignalCheckModel

        result = execute_v5_turn_loop(
            state,
            llm=fake,
            model_name="fake-test-model",
            extra_tools=[stub_decide_tool(), stub_write_report_tool()],
            config=config,
            signal_check_llm=IdleSignalCheckModel(),
            qualifier_eval_llm=IdleQualifierEvalModel(),
            context_tabs_llm=IdleContextTabsModel(),
        )
        assert result.stopped_reason in {"no_tool_calls", "max_iterations", "completed"}
        report_store = state.read().payload(REPORT_STORE)
        assert report_is_submitted(report_store) is False
        assert report_store.get("incomplete") is True
        assert report_store.get("fallback_reason")
        assert (state.run_dir / REPORT_MD_FILENAME).is_file()
        payload = _loads_report(state.run_dir / REPORT_JSON_FILENAME)
        assert payload.get("incomplete") is True
        assert payload.get("submitted") is False
        section_ids = {row.get("id") for row in payload.get("sections") or []}
        assert "technical_quality" in section_ids
        assert "conclusion" in section_ids
        assert "findings" in section_ids
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_fallback_markdown_passes_embed_and_ref_resolver(tmp_path: Path):
    state = _zero_beat_state(tmp_path)
    try:
        applied = apply_ledger_fallback_report_if_needed(
            state,
            stopped_reason="max_iterations",
            config={"serious_diagnoses": ["Long_QT"]},
        )
        assert applied
        snapshot = state.read()
        case = snapshot.payload("case")
        evidence = snapshot.payload("evidence")
        report_store = snapshot.payload(REPORT_STORE)
        for section_id in ("findings", "conclusion"):
            body = report_store["sections"][section_id]["markdown"]
            evidence_ids, dx_ids = scan_markdown_refs(body)
            for eid in evidence_ids:
                assert eid in (evidence.get("items") or {})
            for dx_id in dx_ids:
                assert any(
                    str(item.get("id") or "") == dx_id
                    for item in (case.get("candidates") or [])
                    if isinstance(item, dict)
                )
            for token in find_embeds(body):
                assert validate_embed(token, case=case) is None
            _preview, unresolved = preview_model_markdown(body, case=case, evidence=evidence)
            assert unresolved == []
        payload = _loads_report(state.run_dir / REPORT_JSON_FILENAME)
        for section in payload.get("sections") or []:
            if section.get("owner") == "model":
                assert section.get("unresolved_refs") in ([], None)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_fallback_skipped_when_report_already_submitted(tmp_path: Path):
    state = _seed_run(tmp_path)
    try:
        with state.write("submit") as tx:
            from graph_building.run_state import thaw

            report = thaw(tx.current(REPORT_STORE))
            report["submitted"] = True
            report["incomplete"] = False
            tx.replace(REPORT_STORE, report)
        applied = apply_ledger_fallback_report_if_needed(state, stopped_reason="no_tool_calls")
        assert not applied
        report_store = state.read().payload(REPORT_STORE)
        assert report_store.get("submitted") is True
        assert not (state.run_dir / REPORT_JSON_FILENAME).is_file()
    finally:
        discard_reasoning_run_state(state.run_dir)
