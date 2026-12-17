"""Shared helpers for the case B builder tests (fixtures under tests/fixtures/caseB)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from graph_building.GraphBuilder import GraphBuilder
from graph_building.graph_saving import load_graphml

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "caseB"
F4 = "Fourth_Definition_of_MI_2018/V2"
A9 = "AHA_Ischemia_Infarction_2009_PartVI/V1"
ED = "ECG_Emergency_Decision_Making/V1"


def load_slice(name: str) -> GraphBuilder:
    """A real GraphBuilder holding one committed graphml slice."""
    graph = GraphBuilder()
    graph.G = load_graphml(FIXTURES / name)
    return graph


def build1_sections() -> dict[str, dict[str, str]]:
    return json.loads((FIXTURES / "build1_sections.json").read_text(encoding="utf-8"))


def allowlist_sections() -> dict[str, str]:
    return json.loads((FIXTURES / "sources_allowlist_sections.json").read_text(encoding="utf-8"))


def section_lookup(sections: dict[str, dict[str, str]]) -> Any:
    def lookup(section_id: str) -> Any:
        row = sections.get(section_id)
        if row is None:
            return None
        return {
            "text": row["text"],
            "section_id": section_id,
            "heading_path": row["title"],
            "source_id": section_id.split("/")[0],
            "source_version": section_id.split("/")[1],
        }

    return lookup


def use_sections(graph: GraphBuilder, sections: dict[str, dict[str, str]]) -> None:
    """Give the graph the real section titles/text through its record lookup."""
    graph.set_section_record_lookup(section_lookup(sections))


def quote_events(quotes: dict[str, list[tuple[str, str]]]) -> list[dict[str, Any]]:
    """History events: node -> [(section_id, quoted text)], one ``created`` event per node."""
    events: list[dict[str, Any]] = []
    for index, (node, spans) in enumerate(quotes.items()):
        events.append(
            {
                "op": "created",
                "target": "node",
                "node": node,
                "quotes": [{"text": text, "section_id": section_id} for section_id, text in spans],
                "event_id": f"e{index}",
            }
        )
    return events


def record_quote(history: Any, node: str, section_id: str, text: str, section_text: str, title: str = "Section") -> None:
    """One real ``citation_added`` entry (and its edit event) quoting ``text`` from a section."""
    start = section_text.index(text)
    source_id, version = section_id.split("/")[0], section_id.split("/")[1]
    quote = {
        "text": text,
        "source_id": source_id,
        "source_version": version,
        "section_id": section_id,
        "section": title,
        "start": start,
        "end": start + len(text),
        "span_kind": "verbatim",
    }
    history.record_entry(
        {
            "type": "citation_added",
            "tool": "add_citation",
            "node": node,
            "quotes": [quote],
            "source_versions": [{"source_id": source_id, "version": version}],
        },
        [
            {
                "op": "edited",
                "target": "node",
                "node": node,
                "tool": "add_citation",
                "thoughts": "Cite the source.",
                "quotes": [quote],
                "sources": [section_id],
            }
        ],
    )
