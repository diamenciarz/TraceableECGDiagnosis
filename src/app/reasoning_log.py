"""Diagnosis-reasoning log (viewer JSON), sibling of node_history.json."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

SCHEMA_VERSION = 1


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def empty_log(
    *,
    signal_id: str,
    graph_path: str,
    agent_name: str = "",
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "signal_id": signal_id,
        "graph_path": graph_path,
        "agent_name": agent_name,
        "started_at": None,
        "finished_at": None,
        "status": "idle",
        "applied": "math",
        "cost": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "usd": 0.0,
            "iterations": 0,
        },
        "summary": {
            "enabled": [],
            "disabled": [],
            "beats_changed": [],
            "reordered": False,
        },
        "math": {"order": [], "diagnoses": {}},
        "overlay": {"order": [], "diagnoses": {}},
        "diagnoses": [],
        "events": [],
        "report": [],
    }


def snapshot_from_ranking(ranking: list[dict[str, Any]]) -> dict[str, Any]:
    diagnoses: dict[str, Any] = {}
    order: list[str] = []
    for item in ranking:
        name = str(item.get("name") or "")
        if not name:
            continue
        order.append(name)
        diagnoses[name] = {
            "active": bool(item.get("active")),
            "active_r_peaks": [int(p) for p in item.get("active_r_peaks") or []],
            "concurrent_support": item.get("concurrent_support"),
            "index_fraction": item.get("index_fraction"),
        }
    return {"order": order, "diagnoses": diagnoses}


def _change_kind(math_active: bool, overlay_active: bool, math_peaks: set[int], overlay_peaks: set[int]) -> str:
    if math_peaks != overlay_peaks and math_active == overlay_active:
        return "beats_changed"
    if math_active and not overlay_active:
        return "disabled"
    if overlay_active and not math_active:
        return "enabled"
    if math_peaks != overlay_peaks:
        return "beats_changed"
    return "unchanged"


def build_diagnosis_entries(
    math_snap: dict[str, Any],
    overlay_snap: dict[str, Any],
    motivations_by_name: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    math_dx = math_snap.get("diagnoses") or {}
    overlay_dx = overlay_snap.get("diagnoses") or {}
    names = list(overlay_snap.get("order") or [])
    for name in math_snap.get("order") or []:
        if name not in names:
            names.append(name)
    for name in set(math_dx) | set(overlay_dx) | set(motivations_by_name):
        if name not in names:
            names.append(name)

    entries: list[dict[str, Any]] = []
    for name in names:
        math_item = math_dx.get(name) or {}
        overlay_item = overlay_dx.get(name) or {}
        math_peaks = {int(p) for p in math_item.get("active_r_peaks") or []}
        overlay_peaks = {int(p) for p in overlay_item.get("active_r_peaks") or []}
        math_active = bool(math_item.get("active") or math_peaks)
        overlay_active = bool(overlay_item.get("active") or overlay_peaks)
        change = _change_kind(math_active, overlay_active, math_peaks, overlay_peaks)
        impact = len(math_peaks.symmetric_difference(overlay_peaks))
        if change == "enabled":
            impact = max(impact, len(overlay_peaks) or 1)
        if change == "disabled":
            impact = max(impact, len(math_peaks) or 1)
        entries.append(
            {
                "name": name,
                "math_active": math_active,
                "overlay_active": overlay_active,
                "math_r_peaks": sorted(math_peaks),
                "overlay_r_peaks": sorted(overlay_peaks),
                "change": change,
                "impact": impact,
                "beat_delta": {
                    "added": sorted(overlay_peaks - math_peaks),
                    "removed": sorted(math_peaks - overlay_peaks),
                },
                "motivations": list(motivations_by_name.get(name) or []),
            }
        )
    entries.sort(key=lambda item: (-int(item["impact"]), 0 if item["change"] != "unchanged" else 1, item["name"]))
    return entries


def summarize(entries: list[dict[str, Any]], math_order: list[str], overlay_order: list[str]) -> dict[str, Any]:
    return {
        "enabled": [item["name"] for item in entries if item["change"] == "enabled"],
        "disabled": [item["name"] for item in entries if item["change"] == "disabled"],
        "beats_changed": [item["name"] for item in entries if item["change"] == "beats_changed"],
        "reordered": list(math_order) != list(overlay_order) and bool(overlay_order),
    }


def append_event(log: dict[str, Any], kind: str, content: Any, *, stage: str | None = None) -> None:
    events = log.setdefault("events", [])
    event: dict[str, Any] = {"at": _now(), "kind": kind, "content": content}
    if stage:
        event["stage"] = stage
    events.append(event)


def grounds_from_citations(citations: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grounds: dict[str, list[dict[str, Any]]] = {
        "qualifiers": [],
        "features": [],
        "patient": [],
        "documents": [],
        "nodes": [],
    }
    for citation in citations:
        kind = str(citation.get("kind") or "")
        payload = {key: value for key, value in citation.items() if value not in (None, "", [])}
        if kind == "qualifier":
            grounds["qualifiers"].append(payload)
        elif kind in {"symptom", "ecg", "rule"}:
            grounds["features"].append(payload)
        elif kind == "patient":
            grounds["patient"].append(payload)
        elif kind == "document":
            grounds["documents"].append(payload)
        else:
            grounds["nodes"].append(payload)
    return grounds
