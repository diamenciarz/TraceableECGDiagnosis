"""STA-147: V5 agent-visible cleanup (quotes, widgets; qualifiers on master via STA-142)."""

from __future__ import annotations

import re
from pathlib import Path

from reasoning.case_builder import build_case_store
from reasoning.case_reads import attach_case_reads
from reasoning.harness import zero_beat_039c_fixture
from reasoning.ledger_view import render_case_facts
from reasoning.qualifiers import active_qualifiers_for
from reasoning.read_tools import inspect_diagnosis, make_read_tools_from_case
from reasoning.report_widgets import fill_widgets_from_markdown
from tests.graph_building.test_qualifier_context import _graph as rca_graph_builder
from tests.reasoning.test_read_tools import (
    _beats,
    _case,
    _loads,
)

V8 = Path(__file__).resolve().parents[2] / "data/reasoning_agents/V8"
_QUOTE_RE = re.compile(r"\bquote\b", re.IGNORECASE)
_ALLOWED_QUOTE = re.compile(r"quote:[A-Za-z0-9_]+")


def _collect_agent_visible_text() -> list[str]:
    texts: list[str] = []
    fixture = zero_beat_039c_fixture()
    case = build_case_store(
        fixture.graph,
        visualization=fixture.visualization,
        beats=[],
        signal_id=fixture.signal_id,
    )
    case = attach_case_reads(
        case,
        fixture.graph,
        visualization=fixture.visualization,
        beats=[],
    )
    texts.append(render_case_facts(case, None))

    for tool in make_read_tools_from_case(case):
        texts.append(tool.description or "")
        name = tool.name
        if name == "inspect_diagnosis":
            texts.append(tool.invoke({"diagnoses": ["STEMI", "Long_QT"]}))
        elif name == "inspect_rule":
            texts.append(tool.invoke({"rule": "stemi_rule"}))
        elif name == "missing_info":
            texts.append(tool.invoke({"diagnosis": "STEMI"}))

    return texts


def _disallowed_quote_mentions(text: str) -> list[str]:
    hits: list[str] = []
    for match in _QUOTE_RE.finditer(text):
        start = match.start()
        snippet = text[max(0, start - 8) : start + 24]
        if _ALLOWED_QUOTE.search(snippet):
            continue
        hits.append(snippet.strip())
    return hits


def test_agent_visible_surfaces_have_no_quote_mentions():
    offenders: list[str] = []
    for index, text in enumerate(_collect_agent_visible_text()):
        for hit in _disallowed_quote_mentions(text):
            offenders.append(f"block[{index}]: {hit}")
    assert offenders == []


def test_inspect_overview_qualifiers_match_active_qualifiers_for():
    gb = rca_graph_builder()
    graph = gb.G
    visualization = [
        {
            "rule_name": "RCA_rule",
            "satisfied": True,
            "resulting_diagnoses": ["RCA_occlusion"],
            "value": [True],
            "beat_ids": [0],
            "triggered_symptoms": [
                {
                    "node_name": "STE_III_gt_II",
                    "value": [1.0],
                    "beat_ids": [0],
                    "components": [],
                }
            ],
        }
    ]
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=_beats(1),
    )
    case = attach_case_reads(
        case,
        graph,
        visualization=visualization,
        beats=_beats(1),
    )
    expected = {
        item["id"]
        for item in active_qualifiers_for(
            case,
            "RCA_occlusion",
            graph=graph,
            visualization=visualization,
        )
    }
    payload = _loads(inspect_diagnosis(case, ["RCA_occlusion"]))
    row = payload["diagnoses"][0]
    inspect_ids = {item["id"] for item in row.get("qualifiers") or []}
    assert inspect_ids == expected


def test_report_code_still_resolves_quotes_on_nodes():
    case = _case()
    quotes = case["reads"]["quotes"]
    on_node = [
        row
        for row in quotes.values()
        if isinstance(row, dict) and row.get("node") == "Right_Bundle_Branch_Block"
    ]
    assert on_node, "fixture should store quotes on the diagnosis tree"
    widgets = fill_widgets_from_markdown("{{confidence node=Right_Bundle_Branch_Block}}", case)
    assert widgets == []
