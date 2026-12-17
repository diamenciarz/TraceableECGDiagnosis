"""Report fold, measurement, and widget payload builders (STA-132)."""

from __future__ import annotations

from pathlib import Path

from symptom_detection.delineation_cache import DELINEATION_MISSING_STATUS, DELINEATION_OK_STATUS
from reasoning.case_builder import build_case_store
from reasoning.case_reads import attach_case_reads
from reasoning.harness import beats_window_fixture, seed_zero_beat_run
from reasoning.preclose import STATUS_ABSENT, STATUS_PRESENT
from reasoning.report_measurements import (
    NOT_COMPUTED,
    collect_measurement_rows,
    feature_display_value,
    median_of,
    render_measurements_table,
    render_within_normal_limits_line,
)
from reasoning.report_render import (
    assemble_report_document,
    conclusion_evidence_folds,
    diagnosis_category,
    preview_model_markdown,
    render_code_sections,
)
from reasoning.report_widgets import fill_widgets_from_markdown
from reasoning.resolve import resolve_ref
from tests.reasoning.test_read_tools import (
    _beats,
    _documents,
    _ecg_rule,
    _graph,
    _history,
    _labels,
)
from reasoning.run_state import (
    CASE_STORE,
    EVIDENCE_STORE,
    LEDGER_STORE,
    REPORT_STORE,
    discard_reasoning_run_state,
)
from reasoning.turn_loop import load_package_config


def _section(document: dict, section_id: str) -> dict:
    for row in document.get("sections") or []:
        if isinstance(row, dict) and row.get("id") == section_id:
            return row
    raise AssertionError(f"missing section {section_id}")


def test_wnl_line_is_computed_from_measured_values(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "wnl", fixture=beats_window_fixture())
    try:
        case = state.read().payload(CASE_STORE)
        rows = collect_measurement_rows(case)
        by_id = {row["id"]: row for row in rows}
        named = ["rate", "rhythm", "PR", "QRS", "QT", "QTc", "axis"]
        assert list(by_id)[: len(named)] == named
        for name in named:
            assert by_id[name]["status"] == "not_computed"
            assert by_id[name]["display"].startswith("delineation stamp missing")
        line = render_within_normal_limits_line(rows)
        assert line != "Within normal limits: rate, PR, axis, QT"
        assert line.startswith("Within normal limits: none")
        assert "delineation stamp missing" in " ".join(row["display"] for row in rows)
        assert "rate, PR, axis, QT" not in line
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_measurements_table_is_the_named_rows_not_every_feature(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "meas", fixture=beats_window_fixture())
    try:
        case = state.read().payload(CASE_STORE)
        rows = collect_measurement_rows(case)
        table = render_measurements_table(rows, beats=3)
        assert "ST_deviation" not in table
        assert "delineation stamp missing" in table
        assert "| rate |" in table
        assert "| rhythm |" in table
        assert "| PR |" in table
        assert "| QRS |" in table
        assert "| QT |" in table
        assert "| QTc |" in table
        assert "| axis |" in table
        document = assemble_report_document(
            case=case,
            ledger=state.read().payload(LEDGER_STORE),
            evidence=state.read().payload(EVIDENCE_STORE),
            report_store=state.read().payload(REPORT_STORE),
            graph=beats_window_fixture().graph,
            config=load_package_config(),
        )
        measurements = _section(document, "measurements")
        assert "ST_deviation" not in str(measurements.get("body") or "")
        wnl = _section(document, "within_normal_limits")
        assert wnl.get("fold_target") == "measurements"
        assert "rate, PR, axis, QT" not in str(wnl.get("body") or "")
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_excluded_fold_stays_collapsed_and_groups_by_category(tmp_path: Path):
    state, fixture = seed_zero_beat_run(tmp_path / "ex", fixture=beats_window_fixture())
    try:
        snapshot = state.read()
        sections = render_code_sections(
            case=snapshot.payload(CASE_STORE),
            ledger=snapshot.payload(LEDGER_STORE),
            evidence=snapshot.payload(EVIDENCE_STORE),
            graph=fixture.graph,
            config=load_package_config(),
        )
        excluded = sections["considered_excluded"]
        assert excluded["body"] == "1 ruled out"
        fold = excluded["folds"][0]
        assert fold["open"] is False
        assert fold["id"] == "ruled_out_by_category"
        body = fold["body"]
        assert "Right bundle branch block" in body or "Right_Bundle_Branch_Block" in body
        assert "120" in body
        assert "80" in body
        rows = snapshot.payload(LEDGER_STORE).get("rows") or {}
        assert rows["Right_Bundle_Branch_Block"]["status"] == STATUS_ABSENT
        assert diagnosis_category(
            "Right_Bundle_Branch_Block",
            graph=fixture.graph,
            case=snapshot.payload(CASE_STORE),
            config=load_package_config(),
        ) == "Other"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_conclusion_gets_an_evidence_fold_per_linked_diagnosis(tmp_path: Path):
    state, fixture = seed_zero_beat_run(tmp_path / "ev", fixture=beats_window_fixture())
    try:
        snapshot = state.read()
        folds = conclusion_evidence_folds(
            "[[STEMI]] is present.",
            case=snapshot.payload(CASE_STORE),
            ledger=snapshot.payload(LEDGER_STORE),
            evidence=snapshot.payload(EVIDENCE_STORE),
        )
        assert folds
        fold = folds[0]
        assert fold["id"] == "conclusion_STEMI"
        assert fold["open"] is False
        assert fold["body"]
        assert fold["folds"]
        inner = fold["folds"][0]
        assert inner["id"] == "conclusion_STEMI_trace"
        assert inner["open"] is False
        rows = snapshot.payload(LEDGER_STORE).get("rows") or {}
        assert rows["STEMI"]["status"] == STATUS_PRESENT
        document = assemble_report_document(
            case=snapshot.payload(CASE_STORE),
            ledger=snapshot.payload(LEDGER_STORE),
            evidence=snapshot.payload(EVIDENCE_STORE),
            report_store={
                "schema_version": 1,
                "sections": {
                    "findings": {"markdown": "ST elevation."},
                    "conclusion": {"markdown": "[[STEMI]]."},
                },
                "decision_changes": [],
            },
            graph=fixture.graph,
            config=load_package_config(),
        )
        conclusion = _section(document, "conclusion")
        assert conclusion["folds"][0]["id"] == "conclusion_STEMI"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_widget_payloads_carry_rule_threshold_trend_and_missing_fields(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "wid", fixture=beats_window_fixture())
    try:
        case = dict(state.read().payload(CASE_STORE))
        case["candidates"] = list(case.get("candidates") or []) + [
            {
                "id": "Needs_Age",
                "math_status": "pending",
                "missing_patient": ["age"],
                "rules": [],
            }
        ]
        markdown = (
            "{{gauge feature=qrs_duration lead=V1}} "
            "{{strip lead=V1 beats=0-2}} "
            "{{trend feature=qt_interval range=all}} "
            "{{missing diagnosis=Needs_Age}}"
        )
        widgets = fill_widgets_from_markdown(markdown, case)
        by_type = {item["block"]["type"]: item for item in widgets}
        gauge = by_type["gauge"]
        assert gauge["not_measured"] is False
        assert gauge["block"]["value"] == 80
        assert gauge["block"]["threshold"] == 120
        strip = by_type["strip"]
        assert strip["block"]["feature_values"]
        assert "qrs_duration" in strip["block"]["feature_values"]
        trend = by_type["trend"]
        assert trend["block"]["points"]
        assert trend["block"]["points"][0]["value"] == 400
        missing = by_type["missing"]
        fields = missing["block"]["entries"][0]["fields"]
        assert any(row["id"] == "age" for row in fields)
        document = assemble_report_document(
            case=case,
            ledger=state.read().payload(LEDGER_STORE),
            evidence=state.read().payload(EVIDENCE_STORE),
            report_store={
                "schema_version": 1,
                "sections": {"conclusion": {"markdown": "[[STEMI]]. " + markdown}},
                "decision_changes": [],
            },
            graph=_fixture.graph,
            config=load_package_config(),
        )
        # Findings is code-derived (STA-475); the model's widgets render in the Conclusion.
        conclusion = _section(document, "conclusion")
        types = [item["block"]["type"] for item in conclusion.get("widgets") or []]
        assert types == ["gauge", "strip", "trend", "missing"]
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_value_embeds_do_not_take_widget_slots():
    from reasoning.report_widgets import fill_widgets_from_markdown

    text = "QRS {{value feature=qrs_duration lead=V1}} then {{gauge rule=r1}}"
    widgets = fill_widgets_from_markdown(text, {})
    assert len(widgets) == 1


def test_technical_quality_names_missing_delineation_not_zero_beats():
    missing = render_code_sections(
        case={
            "evaluability": {
                "analysable_beats": 0,
                "delineation_status": DELINEATION_MISSING_STATUS,
            },
            "candidates": [],
        },
        ledger={"rows": {}},
    )
    body = str(missing["technical_quality"]["body"])
    assert DELINEATION_MISSING_STATUS in body
    assert "beat-based criteria could not be checked" in body
    assert "0 analysable beats" not in body

    flat = render_code_sections(
        case={
            "evaluability": {
                "analysable_beats": 0,
                "delineation_status": DELINEATION_OK_STATUS,
            },
            "candidates": [],
        },
        ledger={"rows": {}},
    )
    flat_body = str(flat["technical_quality"]["body"])
    assert "0 analysable beats" in flat_body
    assert DELINEATION_MISSING_STATUS not in flat_body


def _qrs_spread_case() -> dict:
    """V1 QRS values whose mean and median differ (80, 90, 200)."""
    graph = _graph()
    values = [80.0, 90.0, 200.0]
    visualization = [
        _ecg_rule(
            "Wide_QRS_Rule",
            "Right_Bundle_Branch_Block",
            feature="qrs_duration_lead_V1",
            formula="qrs_duration >= 120",
            satisfied=False,
            values=values,
            flags=[False, False, True],
            n=3,
        ),
    ]
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=_beats(3),
        labels=_labels(),
        documents=_documents(),
        node_history=_history(),
        signal_id="uploaded:demo/qrs_spread",
    )
    return attach_case_reads(
        case,
        graph,
        visualization=visualization,
        beats=_beats(3),
        labels=_labels(),
        documents=_documents(),
        node_history=_history(),
    )


def test_embed_table_and_gauge_show_the_same_feature_number():
    case = _qrs_spread_case()
    payload, err = resolve_ref(case, "feature:qrs_duration@all:V1")
    assert err is None and isinstance(payload, dict)
    expected = median_of([80.0, 90.0, 200.0])
    assert expected == 90.0
    assert feature_display_value(payload) == expected
    assert payload.get("mean") != expected

    preview, unresolved = preview_model_markdown(
        "{{value feature=qrs_duration lead=V1}}",
        case=case,
        evidence={"schema_version": 1, "items": {}},
    )
    assert unresolved == []
    assert "90" in preview
    assert "123" not in preview

    widgets = fill_widgets_from_markdown("{{gauge feature=qrs_duration lead=V1}}", case)
    assert widgets
    assert widgets[0]["block"]["value"] == expected

    rows = collect_measurement_rows(case)
    qrs = next(row for row in rows if row["id"] == "QRS")
    assert qrs["status"] == "not_computed"
    assert qrs["display"].startswith("delineation stamp missing")
    assert qrs["value"] is None
