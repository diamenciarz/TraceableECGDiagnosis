"""Confidence widget fill rules (STA-148 / STA-203)."""

from __future__ import annotations

from reasoning.case_builder import build_case_store
from reasoning.case_reads import attach_case_reads
from reasoning.report_widgets import attach_widgets, fill_widgets_from_markdown
from tests.reasoning.test_read_tools import (
    _beats,
    _documents,
    _ecg_rule,
    _graph,
    _history,
    _labels,
)

_FIGURES = [{"label": "sensitivity", "value": "83%"}]


def _case_with_quotes(
    *,
    confidence_value: str | None = "Class IIa",
    marker_on: str | None = None,
    stated_figures: list[dict[str, str]] | None = None,
) -> dict:
    graph = _graph()
    if confidence_value is not None:
        graph.nodes["Right_Bundle_Branch_Block"]["confidence_value"] = confidence_value
    graph.nodes["Right_Bundle_Branch_Block"]["quote"] = {
        "text": "Synthetic criterion excerpt A.",
        "source_id": "Fixture/V1/1",
        "source_version": "V1",
        "section_id": "Fixture/V1/1",
        "section": "Morphology",
        "start": 0,
        "end": 10,
        "span_kind": "verbatim",
    }
    if marker_on == "second":
        marked = {
            "text": "Synthetic certainty excerpt B.",
            "source_id": "Fixture/V1/2",
            "source_version": "V1",
            "section_id": "Fixture/V1/2",
            "section": "Certainty",
            "start": 0,
            "end": 10,
            "span_kind": "verbatim",
            "states_certainty": True,
        }
        if stated_figures:
            marked["stated_figures"] = stated_figures
        graph.nodes["Right_Bundle_Branch_Block"]["quote"] = [
            {
                "text": "Synthetic criterion excerpt A.",
                "source_id": "Fixture/V1/1",
                "source_version": "V1",
                "section_id": "Fixture/V1/1",
                "section": "Morphology",
                "start": 0,
                "end": 10,
                "span_kind": "verbatim",
            },
            marked,
        ]
    visualization = [
        _ecg_rule(
            "Wide_QRS_Rule",
            "Right_Bundle_Branch_Block",
            feature="qrs_duration_lead_V1",
            formula="qrs_duration >= 120",
        ),
    ]
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=_beats(3),
        labels=_labels(),
        documents=_documents(),
        node_history=_history(),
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
    if marker_on == "second":
        quotes = case["reads"]["quotes"]
        marked_ids = [
            qid
            for qid, row in quotes.items()
            if isinstance(row, dict)
            and row.get("node") == "Right_Bundle_Branch_Block"
            and row.get("states_certainty") is True
        ]
        assert len(marked_ids) == 1
    return case


def _marked_quote(case: dict) -> dict:
    quotes = case["reads"]["quotes"]
    return next(
        row
        for row in quotes.values()
        if isinstance(row, dict)
        and row.get("node") == "Right_Bundle_Branch_Block"
        and row.get("states_certainty") is True
    )


def test_empty_confidence_embed_is_dropped_without_unresolved_refs():
    case = _case_with_quotes(confidence_value="Likelihood ratio 8")
    markdown = (
        "{{impression diagnosis=Right_Bundle_Branch_Block}} "
        "{{confidence node=Right_Bundle_Branch_Block}} "
        "{{changed range=all}}"
    )
    node = attach_widgets({"markdown": markdown}, case)
    assert "{{confidence" not in node["markdown"]
    assert [item["block"]["type"] for item in node.get("widgets") or []] == ["impression", "changed"]
    assert "unresolved_refs" not in node
    widgets = fill_widgets_from_markdown("{{confidence node=Right_Bundle_Branch_Block}}", case)
    assert widgets == []


def test_confidence_not_measured_without_value():
    case = _case_with_quotes(confidence_value=None, marker_on="second")
    node = attach_widgets({"markdown": "{{confidence node=Right_Bundle_Branch_Block}}"}, case)
    assert len(node["widgets"]) == 1
    block = node["widgets"][0]["block"]
    assert block["source"] == _marked_quote(case)["id"]
    assert "value" not in block
    assert node["widgets"][0]["not_measured"] is False
    assert "unresolved_refs" not in node


def test_confidence_uses_quote_marked_states_certainty():
    case = _case_with_quotes(confidence_value="Evidence level B", marker_on="second")
    widgets = fill_widgets_from_markdown("{{confidence node=Right_Bundle_Branch_Block}}", case)
    block = widgets[0]["block"]
    assert block["source"] == _marked_quote(case)["id"]
    assert "value" not in block
    assert widgets[0]["not_measured"] is False


def test_confidence_block_carries_stated_figures_not_graph_value():
    case = _case_with_quotes(
        confidence_value="Class IIa",
        marker_on="second",
        stated_figures=_FIGURES,
    )
    widgets = fill_widgets_from_markdown("{{confidence node=Right_Bundle_Branch_Block}}", case)
    block = widgets[0]["block"]
    assert block["stated_figures"] == _FIGURES
    assert "value" not in block
    assert widgets[0]["not_measured"] is False
    assert _marked_quote(case)["stated_figures"] == _FIGURES
