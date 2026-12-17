"""Synthetic section text and span quotes for tests.

The strings are invented for the test. They are not copied from a literature source.
"""

from __future__ import annotations

from typing import Any


class SyntheticSections:
    def __init__(self) -> None:
        self.bodies: dict[str, str] = {}
        self.meta: dict[str, dict[str, str]] = {}

    def bind(self, graph: Any) -> "SyntheticSections":
        graph.set_section_record_lookup(self.lookup)
        graph._synthetic_sections = self
        return self

    def lookup(self, section_id: str) -> dict[str, str] | None:
        if section_id not in self.bodies:
            return None
        meta = self.meta[section_id]
        return {
            "text": self.bodies[section_id],
            "source_id": meta["source_id"],
            "source_version": meta["source_version"],
            "section": meta["section"],
        }

    def span(
        self,
        section_id: str,
        text: str,
        *,
        source_id: str | None = None,
        source_version: str = "1",
        section: str = "Synthetic",
    ) -> dict[str, Any]:
        excerpt = str(text)
        body = self.bodies.get(section_id, "")
        if excerpt not in body:
            if body and not body.endswith("\n"):
                body += "\n"
            start = len(body)
            self.bodies[section_id] = body + excerpt
        else:
            start = body.index(excerpt)
        if section_id not in self.meta:
            literature = source_id or (section_id.split("/")[0] if "/" in section_id else section_id)
            self.meta[section_id] = {
                "source_id": literature,
                "source_version": str(source_version),
                "section": section,
            }
        meta = self.meta[section_id]
        return {
            "text": excerpt,
            "source_id": meta["source_id"],
            "source_version": meta["source_version"],
            "section_id": section_id,
            "section": meta["section"],
            "start": start,
            "end": start + len(excerpt),
            "span_kind": "verbatim",
        }


def quotes(graph: Any, mapping: Any) -> Any:
    """Turn a ``{section_id: excerpt}`` test value into verified span references."""
    if mapping is None or mapping in ("", {}, []):
        return mapping
    if isinstance(mapping, list):
        return mapping
    if isinstance(mapping, dict) and (
        "section_id" in mapping or "span_kind" in mapping or "start" in mapping
    ):
        return mapping
    if not isinstance(mapping, dict):
        return mapping
    sections = getattr(graph, "_synthetic_sections", None)
    if sections is None:
        sections = SyntheticSections()
        bind = getattr(graph, "set_section_record_lookup", None)
        if callable(bind):
            sections.bind(graph)
        else:
            graph._synthetic_sections = sections
    spans: list[dict[str, Any]] = []
    for section_id, value in mapping.items():
        values = value if isinstance(value, list) else [value]
        for text in values:
            spans.append(sections.span(str(section_id), str(text)))
    return spans
