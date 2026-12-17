"""One-shot section extraction and deterministic graph writes for V7."""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from graph_building.GraphBuilder import GraphBuilder
from graph_building.search import DEFAULT_TOP_K, closest_match
from graph_building.corpus import load_section_by_source_id
from graph_building.node_history import NodeHistoryLog
from kb.quote_spans import (
    LEGACY_MAP_ERROR,
    is_span_payload,
)
from graph_building.quote_spans import prepare_write_quotes
from graph_building.sources import coerce_sources, is_builtin_source

EXTRACTOR_SYSTEM = """You extract ECG knowledge-base findings from one literature section.
Return JSON only: {"findings": [...], "notes": ""}.
Each finding MUST include:
- kind: Symptom | Diagnosis | Rule | Qualifier
- name: unique snake_case node id (label)
- Name: unique canvas title with capitals (e.g. "RCA Occlusion")
- thoughts: how THIS section is used to create or edit THAT node (not a section dump)
- source_ids: [file_name/version/index] including this section
- claim: one sentence copied closely from the section
- quote: one span reference from quote(section_id, start, end), or a list of them.
  Each object includes text, source_id, source_version, section_id, section, start, end, and span_kind.
  start and end are character offsets into this section (end exclusive). span_kind is verbatim,
  page_transcription, table_transcription, or figure_description, matching the section.
  source_version is the literature source record's version and is required. Pass the object unchanged.
  Do not pass {source_id: substring}.
Optional: description, formula, datatype (float|int|bool|str), symptom, diagnosis,
activation (always|triggered), qualifies, triggered_by, text (Qualifier payload).
Qualifier: caveats, exclusions, patient context, anatomy — not a numeric score.
Only extract items for the requested phase."""

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def locate_quote(text: str, claim: str, *, limit: int = DEFAULT_TOP_K) -> list[str]:
    """Return exact substrings of ``text`` that support ``claim``. No length cap.

    An exact substring is returned as written. Otherwise the closest sentences
    are kept, with no score cutoff.
    """
    body = text or ""
    needle = (claim or "").strip()
    if not body or not needle:
        return []
    if needle in body:
        return [needle]
    parts = [part.strip() for part in _SENTENCE_RE.split(body) if part.strip() and part.strip() in body]
    unique: list[str] = []
    seen: set[str] = set()
    for match in closest_match(needle, parts, top_k=limit):
        part = parts[match.index]
        if part in seen or part not in body:
            continue
        seen.add(part)
        unique.append(part)
    return unique


def _parse_json(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            payload = json.loads(text[start : end + 1])
            if isinstance(payload, dict):
                return payload
        except json.JSONDecodeError:
            pass
    return {"findings": [], "notes": text[:500], "parse_error": True}


def _compact_apply(
    kg: GraphBuilder,
    findings: Sequence[dict[str, Any]],
    history: NodeHistoryLog,
) -> dict[str, Any]:
    applied = apply_findings(kg, findings, history) if findings else []
    nodes: list[str] = []
    errors: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    for item, row in zip(findings, applied):
        if row.get("ok"):
            name = str(row.get("name") or "")
            if name:
                nodes.append(name)
            continue
        errors.append(
            {
                "name": row.get("name"),
                "error": row.get("error") or row.get("message"),
            }
        )
        failed.append(item)
    payload: dict[str, Any] = {
        "findings_count": len(findings),
        "applied_ok": len(nodes),
        "nodes": nodes,
        "errors": errors,
    }
    if failed:
        payload["failed_findings"] = failed
    return payload


def extract_section(
    llm: Any,
    source_id: str,
    phase: str,
    document: Document | None = None,
    history: NodeHistoryLog | None = None,
    kg: GraphBuilder | None = None,
    progress_logger: Any | None = None,
) -> dict[str, Any]:
    doc = document or load_section_by_source_id(source_id)
    if doc is None:
        return {"error": f"Unknown source_id {source_id}", "findings": []}
    title = str(doc.metadata.get("title") or "")
    body = doc.page_content or ""
    user = (
        f"Phase: {phase}\nSource: {source_id}\nTitle: {title}\n\n{body}\n\n"
        "Return JSON with findings for this phase only."
    )
    response = llm.invoke([SystemMessage(content=EXTRACTOR_SYSTEM), HumanMessage(content=user)])
    content = response.content if hasattr(response, "content") else response
    if not isinstance(content, str):
        content = str(content)
    payload = _parse_json(content)
    findings = []
    for item in payload.get("findings") or []:
        if not isinstance(item, dict):
            continue
        sources = item.get("source_ids") or item.get("sources") or [source_id]
        if isinstance(sources, str):
            sources = [sources]
        if source_id not in sources:
            sources = [source_id, *sources]
        thoughts = str(item.get("thoughts") or "").strip()
        findings.append(
            {
                **item,
                "source_ids": coerce_sources(sources),
                "thoughts": thoughts,
                "claim": str(item.get("claim") or "")[:400],
            }
        )
    parse_error = bool(payload.get("parse_error"))
    if history is not None and not parse_error:
        history.mark_extracted(source_id, phase)
    result: dict[str, Any] = {
        "source_id": source_id,
        "title": title,
        "phase": phase,
        "findings": findings,
        "notes": str(payload.get("notes") or "")[:500],
        "parse_error": parse_error,
    }
    if kg is not None and history is not None and not parse_error:
        result.update(_compact_apply(kg, findings, history))
        result.pop("findings", None)
    if progress_logger is not None:
        progress_logger.log(
            "extract_section_done",
            (
                f"Extracted {source_id} ({phase}): "
                f"applied={result.get('applied_ok', 0)} "
                f"parse_error={parse_error}"
            ),
            {
                "source_id": source_id,
                "phase": phase,
                "applied_ok": result.get("applied_ok", 0),
                "parse_error": parse_error,
            },
        )
    return result


def extract_file(
    llm: Any,
    documents: Sequence[Document],
    file_name: str,
    phase: str,
    history: NodeHistoryLog | None = None,
    kg: GraphBuilder | None = None,
    progress_logger: Any | None = None,
) -> dict[str, Any]:
    key = file_name.strip().removeprefix("data/").strip("/")
    findings: list[dict[str, Any]] = []
    notes: list[str] = []
    parse_errors: list[str] = []
    scanned = 0
    apply_inside = kg is not None and history is not None
    applied_ok = 0
    nodes: list[str] = []
    errors: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    targets = [
        document
        for document in documents
        if str(document.metadata.get("file_name") or "") == key
        and str(document.page_content or "").strip()
    ]
    if progress_logger is not None:
        progress_logger.log(
            "extract_file_start",
            f"Extract file {key} phase={phase} sections={len(targets)}",
            {"file": key, "phase": phase, "sections": len(targets)},
        )
    for document in targets:
        scanned += 1
        source_id = str(document.metadata.get("source_id") or "")
        if progress_logger is not None:
            progress_logger.log(
                "extract_section",
                f"Extract {source_id} ({phase}) {scanned}/{len(targets)}",
                {
                    "source_id": source_id,
                    "phase": phase,
                    "n": scanned,
                    "total": len(targets),
                },
            )
        result = extract_section(
            llm,
            source_id,
            phase,
            document=document,
            history=history,
            kg=kg if apply_inside else None,
            progress_logger=None,
        )
        if progress_logger is not None:
            progress_logger.log(
                "extract_section_done",
                (
                    f"Extracted {source_id} ({phase}) {scanned}/{len(targets)}: "
                    f"applied={result.get('applied_ok', 0)} "
                    f"parse_error={bool(result.get('parse_error'))}"
                ),
                {
                    "source_id": source_id,
                    "phase": phase,
                    "applied_ok": result.get("applied_ok", 0),
                    "parse_error": bool(result.get("parse_error")),
                },
            )
        if result.get("parse_error"):
            parse_errors.append(source_id)
        if result.get("notes"):
            notes.append(f"{source_id}: {result['notes']}")
        if apply_inside:
            applied_ok += int(result.get("applied_ok") or 0)
            nodes.extend(result.get("nodes") or [])
            errors.extend(result.get("errors") or [])
            failed.extend(result.get("failed_findings") or [])
        else:
            findings.extend(result.get("findings") or [])
    payload: dict[str, Any] = {
        "file": key,
        "phase": phase,
        "sections": scanned,
        "parse_errors": parse_errors,
        "notes": "\n".join(notes)[:2000],
    }
    if apply_inside:
        payload.update(
            {
                "findings_count": applied_ok + len(failed),
                "applied_ok": applied_ok,
                "nodes": nodes,
                "errors": errors,
            }
        )
        if failed:
            payload["failed_findings"] = failed
    else:
        payload["findings"] = findings
    return payload


def _quotes_for_finding(
    kg: GraphBuilder,
    finding: dict[str, Any],
) -> tuple[list[str], list[dict[str, Any]], str | None]:
    raw = finding.get("quote")
    sources = coerce_sources(finding.get("source_ids") or finding.get("sources"))
    if raw in (None, "", {}, []):
        return [], [], (
            "Error: quote must be a span reference returned by quote(section_id, start, end). "
            "Do not pass {source_id: substring}."
        )
    if not is_span_payload(raw):
        return [], [], LEGACY_MAP_ERROR
    combined, spans, err = prepare_write_quotes(
        kg.section_record,
        raw,
        sources,
        node=str(finding.get("name") or ""),
        require_any=False,
    )
    if err:
        return [], [], err
    literature = [sid for sid in combined if not is_builtin_source(sid)]
    if literature and not spans:
        return [], [], (
            "Error: quote must include a span from quote(section_id, start, end) "
            f"for each literature source. Missing quotes for: {literature}."
        )
    return combined, spans, None


def apply_findings(
    kg: GraphBuilder,
    findings: Sequence[dict[str, Any]],
    history: NodeHistoryLog,
    *,
    tool: str = "apply_findings",
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    history.bind_sections(kg.section_record)
    for item in findings:
        name = str(item.get("name") or "").strip()
        kind = str(item.get("kind") or "").strip()
        thoughts = str(item.get("thoughts") or "").strip()
        if not name:
            results.append({"ok": False, "error": "Finding missing name"})
            continue
        if not thoughts:
            results.append({"ok": False, "name": name, "error": "Finding missing thoughts"})
            continue
        sources, quotes, quote_error = _quotes_for_finding(kg, item)
        if quote_error:
            results.append({"ok": False, "name": name, "error": quote_error})
            continue
        close = kg.query_node_names(name, top_k=3)
        if close and close[0] != name and kg.G.has_node(close[0]) and not kg.is_builtin_node(close[0]):
            existing_type = kg.G.nodes[close[0]].get("type")
            if existing_type == kind or not kind:
                name = close[0]
        op = "edited" if kg.G.has_node(name) else "created"
        requested = str(item.get("op") or op)
        message = _write_finding(kg, item, name, kind, sources, quotes)
        ok = not str(message).startswith("Error") and not str(message).startswith("ArithmeticError")
        if ok:
            try:
                history.append(
                    op=requested,
                    node=name,
                    thoughts=thoughts,
                    quotes=quotes,
                    sources=sources,
                    tool=tool,
                    details={"kind": kind, "claim": item.get("claim") or ""},
                )
            except ValueError as exc:
                results.append({"ok": False, "name": name, "error": str(exc)})
                continue
            _link_qualifier_edges(kg, item, name, sources)
        results.append({"ok": ok, "name": name, "kind": kind, "op": op, "message": message})
    return results


def _write_finding(
    kg: GraphBuilder,
    item: dict[str, Any],
    name: str,
    kind: str,
    sources: list[str],
    quotes: list[dict[str, Any]],
) -> str:
    description = str(item.get("description") or item.get("claim") or name)
    display_name = str(item.get("Name") or item.get("display_name") or "")
    if kg.G.has_node(name):
        formula = str(item.get("formula") or item.get("symptom") or "") or None
        return kg.modify_node(
            name,
            new_description=description if item.get("description") or item.get("claim") else None,
            new_sources=sources,
            new_quote=quotes,
            new_text=(str(item.get("text") or "") or None) if kind == "Qualifier" else None,
            new_name=display_name or None,
            new_formula=formula if kind in {"ECG", "Symptom", "Patient", "Rule"} else None,
            new_datatype=str(item.get("datatype") or "") or None if kind in {"ECG", "Symptom", "Patient"} else None,
            new_activation=str(item.get("activation") or "") or None if kind == "Qualifier" else None,
            new_subject_key=str(item.get("subject_key") or "") or None if kind == "Patient" else None,
            new_diagnosis=str(item.get("diagnosis") or "") or None if kind == "Rule" else None,
            new_effect=item.get("effect") if kind == "Qualifier" else None,
            new_condition=item.get("condition") if kind == "Qualifier" else None,
            new_targets=item.get("targets") or item.get("qualifies") if kind == "Qualifier" else None,
        )
    if kind == "Diagnosis":
        return kg.define_diagnosis_node(
            name, description, sources, quote=quotes, Name=display_name
        )
    if kind in {"ECG", "Symptom"}:
        type_map = {"float": float, "int": int, "str": str, "bool": bool}
        datatype = type_map.get(str(item.get("datatype") or "bool"), bool)
        formula = str(item.get("formula") or "").strip()
        if not formula:
            return "Error: ECG finding needs formula"
        return kg.define_ecg_node(
            name,
            datatype,
            formula,
            description,
            sources,
            quote=quotes,
            Name=display_name,
        )
    if kind == "Patient":
        return kg.define_patient_node(
            name,
            str(item.get("datatype") or "string"),
            description,
            sources,
            quote=quotes,
            subject_key=str(item.get("subject_key") or ""),
            Name=display_name,
            allowed_values=item.get("allowed_values"),
        )
    if kind == "Rule":
        return kg.define_rule_node(
            name,
            str(item.get("formula") or item.get("symptom") or ""),
            description,
            sources,
            quote=quotes,
            diagnosis=str(item.get("diagnosis") or ""),
            Name=display_name,
        )
    if kind == "Qualifier":
        return kg.define_qualifier_node(
            name,
            str(item.get("text") or item.get("claim") or thoughts_fallback(item)),
            sources,
            str(item.get("activation") or "always"),
            quote=quotes,
            description=description,
            Name=display_name,
            effect=item.get("effect"),
            condition=item.get("condition"),
            targets=item.get("targets") or item.get("qualifies"),
        )
    return f"Error: unknown kind {kind!r}"


def thoughts_fallback(item: dict[str, Any]) -> str:
    return str(item.get("thoughts") or item.get("claim") or "")


def _link_qualifier_edges(
    kg: GraphBuilder,
    item: dict[str, Any],
    name: str,
    sources: list[str],
) -> None:
    if str(item.get("kind") or "") != "Qualifier":
        return
    targets = item.get("qualifies") or []
    if isinstance(targets, str):
        targets = [targets]
    for target in targets:
        if kg.G.has_node(str(target)):
            kg.link_qualifier(name, str(target), sources)
    triggers = item.get("triggered_by") or []
    if isinstance(triggers, str):
        triggers = [triggers]
    for source in triggers:
        if kg.G.has_node(str(source)):
            kg.trigger_qualifier(str(source), name, sources)
