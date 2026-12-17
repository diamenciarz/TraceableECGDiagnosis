"""STA-175 / AI1: generated_text checks and clinician withholding."""

from __future__ import annotations

import json
from pathlib import Path

from reasoning.generated_text import (
    GENERATED_TEXT_WITHHELD_NOTE,
    check_generated_text,
    present_wiki_page,
    write_generated_text,
)
from reasoning.report_tools import write_report
from reasoning.run_state import CASE_STORE, WIKI_GENERATED_STORE, ReasoningRunState, discard_reasoning_run_state
from tests.reasoning.test_read_tools import _case, _graph


def _state(tmp_path: Path) -> ReasoningRunState:
    return ReasoningRunState.load(tmp_path / "ai1")


def test_unknown_wiki_link_id_errors(tmp_path: Path):
    graph = _graph()
    case = _case()
    errors = check_generated_text(
        "See [ghost](feature:missing_feature_id) 1.",
        page={"type": "feature", "id": "qrs_duration_lead_V1"},
        graph=graph,
        case=case,
    )
    assert errors
    assert any("does not resolve" in item for item in errors)


def test_matching_number_at_written_precision_passes(tmp_path: Path):
    graph = _graph()
    case = _case()
    errors = check_generated_text(
        "[QRS](feature:qrs_duration_lead_V1) 140.",
        page={"type": "feature", "id": "qrs_duration_lead_V1"},
        graph=graph,
        case=case,
    )
    assert errors == []


def test_mismatching_number_includes_stored_value(tmp_path: Path):
    graph = _graph()
    case = _case()
    errors = check_generated_text(
        "[QRS](feature:qrs_duration_lead_V1) 200.",
        page={"type": "feature", "id": "qrs_duration_lead_V1"},
        graph=graph,
        case=case,
    )
    assert len(errors) == 1
    assert "200" in errors[0]
    assert "140" in errors[0]


def test_number_without_cited_id_fails(tmp_path: Path):
    graph = _graph()
    case = _case()
    errors = check_generated_text(
        "QRS duration is 140.",
        page={"type": "feature", "id": "qrs_duration_lead_V1"},
        graph=graph,
        case=case,
    )
    assert errors
    assert any("cited node id" in item for item in errors)


def test_integer_vs_one_decimal_precision(tmp_path: Path):
    graph = _graph()
    case = _case()
    ok = check_generated_text(
        "[QRS](feature:qrs_duration_lead_V1) 140.",
        page={"type": "feature", "id": "qrs_duration_lead_V1"},
        graph=graph,
        case=case,
    )
    assert ok == []
    bad = check_generated_text(
        "[QRS](feature:qrs_duration_lead_V1) 140.1.",
        page={"type": "feature", "id": "qrs_duration_lead_V1"},
        graph=graph,
        case=case,
    )
    assert bad


def test_withheld_block_in_clinician_payload(tmp_path: Path):
    page = {
        "type": "feature",
        "id": "qrs_duration_lead_V1",
        "title": "QRS",
        "blocks": [
            {
                "id": "summary",
                "kind": "generated_text",
                "text": "bad",
                "check_errors": ["Error: value: oops"],
                "valid": False,
            }
        ],
    }
    clinician = present_wiki_page(page, audience="clinician")
    dev = present_wiki_page(page, audience="developer")
    block = clinician["blocks"][0]
    assert block.get("withheld") is True
    assert block.get("note") == GENERATED_TEXT_WITHHELD_NOTE
    assert "text" not in block
    assert dev["blocks"][0].get("text") == "bad"


def test_same_bad_number_in_report_text_and_wiki(tmp_path: Path):
    graph = _graph()
    case = _case()
    body = "[QRS](feature:qrs_duration_lead_V1) 200."
    wiki_err = check_generated_text(
        body,
        page={"type": "feature", "id": "qrs_duration_lead_V1"},
        graph=graph,
        case=case,
    )
    state = _state(tmp_path)
    try:
        with state.write("seed") as tx:
            tx.replace(CASE_STORE, case)
        report_err = write_report(state, "conclusion", body, graph=graph)
        assert wiki_err
        assert "Error: value:" in report_err
        assert "not saved" in report_err
        assert wiki_err[0] in report_err
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_write_generated_text_stores_block(tmp_path: Path):
    graph = _graph()
    case = _case()
    state = _state(tmp_path)
    try:
        with state.write("seed") as tx:
            tx.replace(CASE_STORE, case)
        payload = json.loads(
            write_generated_text(
                state,
                "feature",
                "qrs_duration_lead_V1",
                "summary",
                "[QRS](feature:qrs_duration_lead_V1) 140.",
                graph=graph,
            )
        )
        assert payload["valid"] is True
        store = state.read().payload(WIKI_GENERATED_STORE)
        rows = store["blocks"]["feature/qrs_duration_lead_V1"]
        assert rows[0]["kind"] == "generated_text"
    finally:
        discard_reasoning_run_state(state.run_dir)
