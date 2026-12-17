"""Evidence coverage payload (STA-122)."""

from __future__ import annotations

from pathlib import Path

from reasoning.coverage import CELL_CITED, evidence_coverage_payload, ledger_row_summaries
from reasoning.run_state import CASE_STORE, EVIDENCE_STORE, LEDGER_STORE
from tests.reasoning.test_read_tools import _recording_case
from tests.reasoning.test_reasoning_run_state import _sample_payloads


def test_ledger_row_summaries_include_decided_by():
    payloads = _sample_payloads()
    rows = ledger_row_summaries(payloads[CASE_STORE], payloads[LEDGER_STORE])
    assert rows[0]["decided_by"] == "code"
    assert rows[0]["status"] == "present"


def test_coverage_math_status_matches_recording_scoped_helper():
    case = _recording_case(satisfied=True)
    dx = "acute_myocardial_infarction"
    rows = ledger_row_summaries(case, {"rows": {dx: {"status": "open", "decided_by": ""}}})
    assert rows[0]["math_status"] == "present"


def test_coverage_pending_math_status_lists_missing_patient():
    from tests.reasoning.test_case_builder import pending_ami_case

    _graph, _visualization, case = pending_ami_case()
    dx = "acute_myocardial_infarction"
    rows = ledger_row_summaries(case, {"rows": {dx: {"status": "open", "decided_by": ""}}})
    assert rows[0]["math_status"] == "pending"
    assert "troponin" in (rows[0].get("missing_patient") or [])


def test_coverage_marks_cited_evidence(tmp_path: Path):
    payloads = _sample_payloads()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    payload = evidence_coverage_payload(
        run_dir,
        case=payloads[CASE_STORE],
        ledger=payloads[LEDGER_STORE],
        evidence=payloads[EVIDENCE_STORE],
    )
    long_qt = next(item for item in payload["section_visits"] if item["file_name"] == "Long_QT")
    feature_cells = [section for section in long_qt["sections"] if section["source_id"] == "features"]
    assert feature_cells[0]["write_count"] == CELL_CITED
