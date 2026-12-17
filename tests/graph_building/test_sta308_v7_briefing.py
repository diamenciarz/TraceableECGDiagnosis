"""STA-308: V7 related-node briefings are full; V5 stays clipped. No LLM."""

from __future__ import annotations

from pathlib import Path

import yaml

from ecgpipeline.paths import AGENTS_DIR
from graph_building.GraphBuilder import GraphBuilder
from graph_building.lead_worker import (
    BRIEFING_TEXT_LIMIT,
    build_briefing,
    related_node_briefings_full,
)
from graph_building.section_ledger import start_section

from tests.graph_building.test_lead_worker import SID, _lookup, _record

NODE = "zedq_node"
VALUE = "VALUE-TOKEN-MUST-APPEAR-IN-V7"
NEIGHBOUR_BODY = "NEIGHBOUR-BODY-MUST-NOT-APPEAR"
LONG_DESCRIPTION = ("LONG-DESCRIPTION-TOKEN-" + ("x" * (BRIEFING_TEXT_LIMIT + 80))).strip()
HEADING = "Zedqnode Pattern"


def _graph() -> GraphBuilder:
    graph = GraphBuilder()
    graph.G.add_node(
        NODE,
        Name=HEADING,
        type="ECG",
        formula="zedq_feature > 1",
        description=LONG_DESCRIPTION,
        value=VALUE,
    )
    graph.G.add_node(
        "zeta_nbr",
        Name="Zeta Neighbour",
        type="ECG",
        description=NEIGHBOUR_BODY,
    )
    graph.G.add_node(
        "alpha_nbr",
        Name="Alpha Neighbour",
        type="ECG",
        description=NEIGHBOUR_BODY,
    )
    graph.G.add_edge(NODE, "zeta_nbr", relationship="results_in")
    graph.G.add_edge("alpha_nbr", NODE, relationship="part_of")
    return graph


def _briefing(tmp_path: Path, *, full: bool, heading: str = HEADING) -> str:
    graph = _graph()
    lookup = _lookup({SID: _record(SID, heading=heading, text="SECTION-BODY-NOT-FOR-BRIEFING")})
    assert start_section(tmp_path, SID, ["Which criterion is still open?"], lookup).startswith("Started")
    return build_briefing(
        SID,
        run_path=tmp_path,
        lookup=lookup,
        graph=graph,
        full_related_node_briefings=full,
    )


def test_v7_related_node_longer_than_limit_is_sent_in_full_with_sorted_neighbours(tmp_path: Path):
    text = _briefing(tmp_path, full=True)
    related = text.split("Related nodes:", 1)[1].split("Open questions:", 1)[0]
    assert LONG_DESCRIPTION in related
    assert "…" not in related
    assert f"value: {VALUE}" in related
    assert "type: ECG" in related
    assert "formula: zedq_feature > 1" in related
    assert "neighbours: Alpha Neighbour, Zeta Neighbour" in related
    assert related.index("Alpha Neighbour") < related.index("Zeta Neighbour")
    assert NEIGHBOUR_BODY not in text
    assert "results_in" not in related
    assert "part_of" not in related


def test_v7_heading_longer_than_limit_is_still_omitted(tmp_path: Path):
    long_heading = "HEADING-TOKEN-" + ("h" * (BRIEFING_TEXT_LIMIT + 20))
    text = _briefing(tmp_path, full=True, heading=long_heading)
    assert long_heading not in text
    assert "heading:" not in text


def test_v5_related_node_still_clips_and_omits_value_and_neighbours(tmp_path: Path):
    text = _briefing(tmp_path, full=False)
    related = text.split("Related nodes:", 1)[1].split("Open questions:", 1)[0]
    assert LONG_DESCRIPTION not in related
    assert "…" in related
    assert VALUE not in related
    assert "neighbours:" not in related
    assert NEIGHBOUR_BODY not in text


def test_v7_config_enables_full_related_node_briefings_and_v5_does_not():
    v7 = yaml.safe_load((AGENTS_DIR / "V7" / "config.yaml").read_text(encoding="utf-8"))
    v5 = yaml.safe_load((AGENTS_DIR / "V5" / "config.yaml").read_text(encoding="utf-8"))
    assert v7["agent_name"] == "V7"
    assert related_node_briefings_full(v7) is True
    assert related_node_briefings_full(v5) is False
    assert related_node_briefings_full(None) is False
