"""Shared diagnosis ledger for a graph-building run.

Survey writes conditions here. Later teammates read the list and may extend it.
Names are stored as the agent wrote them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graph_building.GraphBuilder import NODE_NAME_RE
from graph_building.corpus import extract_file_names
from graph_building.paths import DIAGNOSIS_CONCEPTS_FILENAME
from graph_building.run_state import DIAGNOSIS_CONCEPTS_STORE, mutate_store, store_payload
from graph_building.sources import coerce_sources, section_identity

SCHEMA_VERSION = 1


def concepts_path(run_path: Path) -> Path:
    return Path(run_path) / DIAGNOSIS_CONCEPTS_FILENAME


def empty_ledger() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "concepts": [], "reviewed": []}


def load_ledger(run_path: Path) -> dict[str, Any]:
    payload = store_payload(Path(run_path), DIAGNOSIS_CONCEPTS_STORE)
    return _normalize_ledger(payload)


def _normalize_ledger(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("diagnosis_concepts.json is not an object.")
    concepts = payload.get("concepts")
    reviewed = payload.get("reviewed")
    if not isinstance(concepts, list) or not isinstance(reviewed, list):
        raise ValueError("diagnosis_concepts.json is missing concepts or reviewed.")
    payload["schema_version"] = SCHEMA_VERSION
    return payload


def edit_ledger(run_path: Path, fn: Any) -> Any:
    """Run ``fn(ledger)`` on the committed ledger inside one transaction. Returns its value.

    A ValueError from a malformed ledger leaves the store as it was.
    """
    box: dict[str, Any] = {}

    def apply(current: dict[str, Any]) -> dict[str, Any]:
        ledger = _normalize_ledger(current)
        box["value"] = fn(ledger)
        return ledger

    mutate_store(Path(run_path), DIAGNOSIS_CONCEPTS_STORE, apply, label="diagnosis_concepts")
    return box.get("value")


def _concept_by_label(payload: dict[str, Any], label: str) -> dict[str, Any] | None:
    for item in payload["concepts"]:
        if isinstance(item, dict) and str(item.get("label") or "") == label:
            return item
    return None


def record_concepts(run_path: Path, concepts: list[dict[str, Any]]) -> str:
    """Append concepts. An existing label keeps its name and gains source ids."""
    if not isinstance(concepts, list) or not concepts:
        return "Error: pass at least one concept {name, label, source_ids, claim}."

    def apply(payload: dict[str, Any]) -> str:
        return _record_concepts(payload, concepts)

    try:
        return edit_ledger(run_path, apply)
    except ValueError as exc:
        return f"Error: {exc}"


def _record_concepts(payload: dict[str, Any], concepts: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for raw in concepts:
        if not isinstance(raw, dict):
            lines.append("Error: each concept must be an object.")
            continue
        label = str(raw.get("label") or "").strip()
        name = str(raw.get("name") or "").strip()
        claim = str(raw.get("claim") or "").strip()
        source_ids = coerce_sources(raw.get("source_ids"))
        if not NODE_NAME_RE.match(label):
            lines.append(
                f"Error: label {label!r} must be snake_case "
                "(letters, digits, underscores; start with a letter)."
            )
            continue
        if not name:
            lines.append(f"Error: {label} needs a name.")
            continue
        if not claim:
            lines.append(f"Error: {label} needs a one-line claim.")
            continue
        if not source_ids:
            lines.append(f"Error: {label} needs the source_ids it was read from.")
            continue
        existing = _concept_by_label(payload, label)
        if existing is None:
            payload["concepts"].append(
                {
                    "label": label,
                    "name": name,
                    "source_ids": source_ids,
                    "claim": claim,
                }
            )
            lines.append(f"Recorded {label} | {name}")
            continue
        known = [str(item) for item in existing.get("source_ids") or []]
        for source_id in source_ids:
            if source_id not in known:
                known.append(source_id)
        existing["source_ids"] = known
        if claim and claim != str(existing.get("claim") or ""):
            existing["claim"] = claim
        stored = str(existing.get("name") or "")
        if stored == name:
            lines.append(f"{label} already on the ledger. Sources updated.")
        else:
            lines.append(
                f"{label} is already {stored!r}. Sources updated. "
                "revise_concept to change the title."
            )
    return "\n".join(lines)


def revise_concept(
    run_path: Path,
    label: str,
    name: str = "",
    claim: str = "",
    source_ids: list[str] | None = None,
) -> str:
    label = str(label or "").strip()

    def apply(payload: dict[str, Any]) -> str:
        existing = _concept_by_label(payload, label)
        if existing is None:
            return f"Error: {label!r} is not on the ledger. record_concepts adds it."
        if str(name or "").strip():
            existing["name"] = str(name).strip()
        if str(claim or "").strip():
            existing["claim"] = str(claim).strip()
        if source_ids is not None:
            known = [str(item) for item in existing.get("source_ids") or []]
            for source_id in coerce_sources(source_ids):
                if source_id not in known:
                    known.append(source_id)
            existing["source_ids"] = known
        return f"Revised {label} | {existing.get('name')}"

    try:
        return edit_ledger(run_path, apply)
    except ValueError as exc:
        return f"Error: {exc}"


def mark_sections_reviewed(run_path: Path, source_ids: list[str], note: str = "") -> str:
    ids = coerce_sources(source_ids)
    if not ids:
        return "Error: pass the source_ids of the span you read."
    note = str(note or "").strip()

    def apply(payload: dict[str, Any]) -> str:
        by_id = {
            str(item.get("source_id")): item
            for item in payload["reviewed"]
            if isinstance(item, dict) and item.get("source_id")
        }
        for source_id in ids:
            by_id[source_id] = {"source_id": source_id, "note": note}
        payload["reviewed"] = [by_id[key] for key in sorted(by_id)]
        return f"Marked {len(ids)} section(s) reviewed."

    try:
        return edit_ledger(run_path, apply)
    except ValueError as exc:
        return f"Error: {exc}"


def format_concept_list(payload: dict[str, Any]) -> str:
    concepts = [item for item in payload.get("concepts") or [] if isinstance(item, dict)]
    if not concepts:
        return "No concepts recorded yet."
    lines = [f"{len(concepts)} concept(s)"]
    for item in concepts:
        sources = ", ".join(str(source) for source in item.get("source_ids") or [])
        lines.append(
            f"- {item.get('label')} | {item.get('name')} | {sources} | {item.get('claim')}"
        )
    return "\n".join(lines)


def format_coverage(
    payload: dict[str, Any],
    documents: list[Any],
    file_status: dict[str, dict[str, Any]] | None = None,
    file: str = "",
) -> str:
    cited: set[str] = set()
    for item in payload.get("concepts") or []:
        if isinstance(item, dict):
            for source in coerce_sources(item.get("source_ids")):
                key = section_identity(source)
                if key:
                    cited.add(key)
    reviewed: set[str] = set()
    for item in payload.get("reviewed") or []:
        if isinstance(item, dict):
            for source in coerce_sources(item.get("source_id")):
                key = section_identity(source)
                if key:
                    reviewed.add(key)
    extract = extract_file_names(file_status)
    by_file: dict[str, list[tuple[str, str, bool]]] = {}
    seen: dict[str, set[str]] = {}
    for document in documents:
        metadata = getattr(document, "metadata", {}) or {}
        source_id = str(metadata.get("source_id") or "")
        file_name = str(metadata.get("file_name") or "")
        title = str(metadata.get("title") or "")
        if not source_id or not str(getattr(document, "page_content", "") or "").strip():
            continue
        if extract is not None and file_name not in extract:
            continue
        key = section_identity(source_id)
        if not key:
            continue
        file_seen = seen.setdefault(file_name, set())
        if key in file_seen:
            continue
        file_seen.add(key)
        accounted = key in cited or key in reviewed
        by_file.setdefault(file_name, []).append((source_id, title, accounted))
    if not by_file:
        return "No content-bearing sections in the selected editions."
    wanted = str(file or "").strip()
    if wanted:
        if wanted not in by_file:
            editions = ", ".join(sorted(by_file))
            return f"Error: no selected edition '{wanted}'. Editions: {editions}."
        uncovered = [
            (source_id, title)
            for source_id, title, accounted in by_file[wanted]
            if not accounted
        ]
        if not uncovered:
            return "0 uncovered."
        prefix = wanted + "/"
        lines = []
        for source_id, title in uncovered:
            shown = source_id[len(prefix):] if source_id.startswith(prefix) else source_id
            lines.append(f"{shown}: {title}")
        return "\n".join(lines)
    lines = []
    for file_name, rows in sorted(by_file.items()):
        uncovered_count = sum(1 for _source_id, _title, accounted in rows if not accounted)
        lines.append(f"{file_name}: {uncovered_count}/{len(rows)}")
    return "\n".join(lines)
