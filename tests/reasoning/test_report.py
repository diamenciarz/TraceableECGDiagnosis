"""Report store, embed grammar, and code rendering (STA-118 / R7)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from reasoning.case_builder import build_case_store
from reasoning.case_reads import attach_case_reads
from reasoning.embed_grammar import (
    PLACEABLE_WIDGETS,
    VALUE_EMBED,
    VALUE_EXAMPLE,
    contains_single_brace_tokens,
    find_embeds,
    validate_embed,
)
from reasoning.paths import REPORT_JSON_FILENAME, REPORT_MD_FILENAME
from reasoning.preclose import apply_preclose
from reasoning.report_render import NOT_MEASURED, preview_model_markdown
from reasoning.report_tools import view_report, write_report
from reasoning.run_state import (
    CASE_STORE,
    ReasoningRunState,
    discard_reasoning_run_state,
)

from tests.reasoning.test_preclose import _ecg_rule, _preclose, _three_dx_graph
from tests.reasoning.test_read_tools import (
    _beats,
    _case,
    _documents,
    _graph,
    _history,
    _labels,
    _visualization,
)


def _loads(text: str) -> dict:
    assert not text.startswith("Error:"), text
    return json.loads(text)


def _zero_beat_state(tmp_path: Path) -> ReasoningRunState:
    graph = _three_dx_graph()
    visualization = [
        _ecg_rule(
            "stemi_rule",
            "STEMI",
            feature="ST_deviation_J_point_lead_V3",
            formula="ST_deviation_J_point_lead_V3 >= 1",
        ),
        _ecg_rule(
            "long_qt_rule",
            "Long_QT",
            feature="qt_interval_lead_V2",
            formula="qt_interval_lead_V2 >= 480",
        ),
        _ecg_rule("rbbb_rule", "Right_Bundle_Branch_Block"),
    ]
    case = build_case_store(graph, visualization=visualization, beats=[], labels=_labels())
    case = attach_case_reads(
        case,
        graph,
        visualization=visualization,
        beats=[],
        labels=_labels(),
        documents=_documents(),
        node_history=_history(),
    )
    run = tmp_path / "zero"
    state = ReasoningRunState.load(run)
    with state.write("seed") as tx:
        tx.replace(CASE_STORE, case)
    config = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "data/reasoning_agents/V8/config.yaml").read_text(
            encoding="utf-8"
        )
    )
    apply_preclose(state, graph=graph, visualization=visualization, config=config, case=case)
    return state


def test_zero_beat_view_report_lists_not_assessed(tmp_path: Path):
    state = _zero_beat_state(tmp_path)
    payload = _loads(view_report(state, config={"serious_diagnoses": ["Long_QT"]}))
    markdown = payload["markdown"]
    assert "cannot be interpreted" in markdown
    for name in ("STEMI", "Long QT", "Right Bundle Branch Block"):
        assert name in markdown
    assert (state.run_dir / REPORT_MD_FILENAME).is_file()
    assert (state.run_dir / REPORT_JSON_FILENAME).is_file()
    discard_reasoning_run_state(state.run_dir)


def test_write_report_unknown_feature_returns_recoverable_error(tmp_path: Path):
    graph = _graph()
    visualization = _visualization(n=3)
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=_beats(3),
        labels=_labels(),
    )
    case = attach_case_reads(
        case,
        graph,
        visualization=visualization,
        beats=_beats(3),
        labels=_labels(),
        documents=_documents(),
        node_history=_history(),
    )
    state = ReasoningRunState.load(tmp_path / "gauge")
    with state.write("case") as tx:
        tx.replace(CASE_STORE, case)
    result = write_report(
        state,
        "conclusion",
        "Check {{gauge feature=qrs_widht lead=V1}}.",
    )
    assert "Error: feature:" in result
    assert "not saved" in result
    assert "Allowed:" in result
    discard_reasoning_run_state(state.run_dir)


def test_valid_gauge_without_data_renders_not_measured(tmp_path: Path):
    state = _zero_beat_state(tmp_path / "nm")
    result = write_report(
        state,
        "conclusion",
        "QT review {{gauge feature=qt_interval lead=V2}}.",
        config={},
    )
    payload = _loads(result)
    assert NOT_MEASURED in payload["preview"]
    discard_reasoning_run_state(state.run_dir)


def test_write_report_rejects_code_owned_section(tmp_path: Path):
    state = ReasoningRunState.load(tmp_path / "section")
    result = write_report(state, "measurements", "table")
    assert "Error: section:" in result
    assert "conclusion" in result
    assert "rendered by code" in write_report(state, "findings", "text")
    discard_reasoning_run_state(state.run_dir)


@pytest.mark.parametrize(
    "text",
    [
        "plain text",
        "{single brace}",
        "{{",
        "}}",
        "{{unknown_widget x=1}}",
        "before {{gauge feature=qrs_duration lead=V1}} after",
        "{{gauge feature=bad_feature lead=V1}}",
    ],
)
def test_embed_grammar_scan_never_raises(text: str):
    tokens = find_embeds(text)
    assert isinstance(tokens, list)
    for token in tokens:
        err = validate_embed(token, case={"candidates": []})
        assert err is None or err.startswith("Error:")


def test_single_braces_are_not_embeds():
    text = "Use {old_style token} and {{gauge feature=qrs_duration lead=V1}}."
    tokens = find_embeds(text)
    assert len(tokens) == 1
    assert tokens[0].name == "gauge"
    assert contains_single_brace_tokens("{legacy}")


def test_placeable_widget_names_match_package_skill():
    assert len(PLACEABLE_WIDGETS) == 11
    assert VALUE_EMBED not in PLACEABLE_WIDGETS


def test_value_embed_parses_in_closed_grammar():
    tokens = find_embeds(f"QRS duration {VALUE_EXAMPLE}.")
    assert len(tokens) == 1
    assert tokens[0].name == VALUE_EMBED
    assert tokens[0].attrs["feature"] == "qrs_duration"
    assert tokens[0].attrs["lead"] == "V1"
    err = validate_embed(tokens[0], case=_case())
    assert err is None


def test_value_embed_preview_fills_stored_number_and_unit():
    preview, unresolved = preview_model_markdown(
        f"QRS duration {VALUE_EXAMPLE}.",
        case=_case(),
        evidence={"schema_version": 1, "items": {}},
    )
    assert unresolved == []
    assert "{{value" not in preview
    assert "140" in preview
    assert "ms" in preview


def test_preview_resolves_evidence_id():
    graph = _three_dx_graph()
    visualization = [
        _ecg_rule("stemi_rule", "STEMI", feature="ST_deviation_J_point_lead_V3", formula="ST_deviation_J_point_lead_V3 >= 1"),
        _ecg_rule("long_qt_rule", "Long_QT", feature="qt_interval_lead_V2", formula="qt_interval_lead_V2 >= 480"),
        _ecg_rule("rbbb_rule", "Right_Bundle_Branch_Block"),
    ]
    case, preclose = _preclose(graph, visualization, beats=_beats(3))
    preview, unresolved = preview_model_markdown(
        "See [E1].",
        case=case,
        evidence={"schema_version": 1, "items": preclose["items"]},
    )
    assert unresolved == []
    assert preview.startswith("See [E1:")
