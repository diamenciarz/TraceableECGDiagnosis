"""Fill report widget payloads from the case and evidence stores (STA-132 / gap 8).

The viewer is a renderer: every gauge, strip, trend and missing-info widget
carries the values code already has, so it does not have to look them up from
live signal or rule views.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

from kb.quote_spans import copy_stated_figures
from reasoning.report_model import parse_beats_spec
from reasoning.case_reads import _feature_rows, case_reads, window_ordinals
from reasoning.embed_grammar import VALUE_EMBED, EmbedToken, find_embeds
from reasoning.preclose import _expression_cutoffs
from reasoning.read_tools import missing_info
from reasoning.refs import expand_beat_spec, parse_ref
from reasoning.report_measurements import feature_display_value
from reasoning.resolve import resolve_ref
from reasoning.run_state import EVIDENCE_ITEMS_KEY


def _split_csv(text: str) -> list[str]:
    return [item.strip() for item in str(text or "").split(",") if item.strip()]


def _int_beats(spec: str, window: list[int]) -> list[int]:
    ordinals, err = expand_beat_spec(spec or "all", window)
    if err or ordinals is None:
        parsed, parse_err = parse_beats_spec(str(spec or "").strip() or "all")
        if parse_err or parsed is None:
            return list(window)
        return [int(item) for item in parsed]
    return [int(item) for item in ordinals]


def heartbeat_intervals_from_case(case: Mapping[str, Any]) -> list[list[int]]:
    """Approximate beat sample windows from R-peak positions in the beat index."""
    beat_index = case.get("beat_index") if isinstance(case.get("beat_index"), dict) else {}
    mapping = beat_index.get("peak_to_ordinal") if isinstance(beat_index.get("peak_to_ordinal"), dict) else {}
    peaks: list[int] = []
    for key in mapping:
        try:
            peaks.append(int(key))
        except (TypeError, ValueError):
            continue
    peaks.sort()
    if len(peaks) < 2:
        return [[peak, peak] for peak in peaks]
    intervals: list[list[int]] = []
    for index, peak in enumerate(peaks):
        if index == 0:
            half = max(1, (peaks[1] - peak) // 2)
            start = max(0, peak - half)
        else:
            start = (peaks[index - 1] + peak) // 2
        if index == len(peaks) - 1:
            half = max(1, (peak - peaks[index - 1]) // 2)
            end = peak + half
        else:
            end = (peak + peaks[index + 1]) // 2
        intervals.append([start, end])
    return intervals


def _gauge_block(token: EmbedToken, case: Mapping[str, Any]) -> dict[str, Any]:
    feature = str(token.attrs.get("feature") or "").strip()
    lead = str(token.attrs.get("lead") or "").strip()
    rule = str(token.attrs.get("rule") or "").strip()
    ref = f"feature:{feature}@all"
    if lead:
        ref = f"{ref}:{lead}"
    payload, err = resolve_ref(dict(case), ref)
    block: dict[str, Any] = {
        "type": "gauge",
        "feature": feature,
        "rule": rule or None,
        "group": lead or None,
        "unit": "",
    }
    n = 0
    if isinstance(payload, dict):
        try:
            n = int(payload.get("n") or 0)
        except (TypeError, ValueError):
            n = 0
    if err or payload is None or n <= 0:
        return {"raw": token.raw, "not_measured": True, "block": block}
    value = feature_display_value(payload)
    cutoff = payload.get("cutoff")
    if cutoff is None:
        cutoffs = payload.get("cutoffs") if isinstance(payload.get("cutoffs"), list) else []
        if cutoffs and isinstance(cutoffs[0], dict):
            cutoff = cutoffs[0].get("cutoff")
    if cutoff is None and rule:
        cutoff = _cutoff_from_rule(case, rule, feature)
    block["value"] = value
    if cutoff is not None:
        block["threshold"] = cutoff
    block["unit"] = str(payload.get("unit") or "")
    not_measured = value is None
    return {"raw": token.raw, "not_measured": not_measured, "block": block}


def _cutoff_from_rule(case: Mapping[str, Any], rule_id: str, feature: str) -> float | None:
    rules = case_reads(case).get("rules") or {}
    row = rules.get(rule_id) if isinstance(rules, dict) else None
    formula = str((row or {}).get("formula") or "")
    for name, _op, cutoff in _expression_cutoffs(formula):
        stem = str(name or "").lower()
        if stem == feature.lower() or feature.lower().startswith(stem) or stem.startswith(feature.lower()):
            return float(cutoff)
    return None


def _trend_block(token: EmbedToken, case: Mapping[str, Any]) -> dict[str, Any]:
    feature = str(token.attrs.get("feature") or "").strip()
    range_spec = str(token.attrs.get("range") or "all").strip() or "all"
    window = window_ordinals(case)
    ordinals = _int_beats(range_spec, window)
    allowed = set(ordinals) if range_spec.lower() not in {"", "all"} else None
    rows = _feature_rows(case, feature, None)
    points: list[dict[str, Any]] = []
    unit = ""
    for row in rows:
        values = row.get("values") if isinstance(row.get("values"), dict) else {}
        unit = str(row.get("unit") or unit)
        items: list[tuple[int, float]] = []
        for key, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            try:
                beat = int(key)
            except (TypeError, ValueError):
                continue
            if allowed is not None and beat not in allowed:
                continue
            items.append((beat, float(value)))
        items.sort()
        for beat, value in items:
            points.append({"ordinal": beat, "value": value, "window": None})
    block = {
        "type": "trend",
        "feature": feature,
        "range": range_spec,
        "points": points,
        "unit": unit,
    }
    return {"raw": token.raw, "not_measured": not points, "block": block}


def _strip_block(token: EmbedToken, case: Mapping[str, Any]) -> dict[str, Any]:
    lead = str(token.attrs.get("lead") or "").strip()
    beats_spec = str(token.attrs.get("beats") or "all").strip() or "all"
    window = window_ordinals(case)
    ordinals = _int_beats(beats_spec, window)
    wanted = set(ordinals)
    feature_values: dict[str, dict[str, float]] = {}
    features = case_reads(case).get("features") or {}
    if isinstance(features, dict):
        for row in features.values():
            if not isinstance(row, dict):
                continue
            row_lead = str(row.get("lead") or "").strip()
            if lead and row_lead and row_lead.lower() != lead.lower():
                continue
            stem = str(row.get("stem") or row.get("id") or "")
            values = row.get("values") if isinstance(row.get("values"), dict) else {}
            selected: dict[str, float] = {}
            for key, value in values.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                try:
                    beat = int(key)
                except (TypeError, ValueError):
                    continue
                if wanted and beat not in wanted:
                    continue
                selected[str(beat)] = float(value)
            if selected and stem:
                feature_values[stem] = selected
    block: dict[str, Any] = {
        "type": "strip",
        "lead": lead or None,
        "beats": ordinals,
        "feature_values": feature_values,
        "heartbeat_intervals": heartbeat_intervals_from_case(case),
    }
    return {
        "raw": token.raw,
        "not_measured": not feature_values,
        "block": block,
    }


def _missing_block(token: EmbedToken, case: Mapping[str, Any]) -> dict[str, Any]:
    diagnosis = str(token.attrs.get("diagnosis") or "").strip()
    fields: list[dict[str, Any]] = []
    text = missing_info(dict(case), diagnosis) if diagnosis else ""
    if text and not str(text).startswith("Error:"):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            payload = {}
        for group in payload.get("sets") or []:
            if not isinstance(group, dict):
                continue
            for item in group.get("fields") or []:
                if not isinstance(item, dict):
                    continue
                field_id = str(item.get("id") or "").strip()
                if not field_id:
                    continue
                subject = str(item.get("subject_key") or field_id)
                datatype = str(item.get("datatype") or "string")
                fields.append(
                    {
                        "id": field_id,
                        "label": str(item.get("label") or field_id),
                        "datatype": datatype,
                        "subject_key": subject,
                        "ref": str(item.get("ref") or ""),
                        "notes": _notes_for_field(case, subject, diagnosis),
                        "input": _input_spec(subject, datatype),
                        "draft": _draft_for_field(case, subject),
                        "deferred": _field_is_deferred(case, subject),
                    }
                )
    block = {
        "type": "missing",
        "entries": [{"diagnosis": diagnosis, "fields": fields}] if diagnosis else [],
    }
    return {"raw": token.raw, "not_measured": False, "block": block}


_TROPONIN_FIELD = (
    "troponin",
    "url",
    "type4a",
    "type_4a",
    "cabg_troponin",
    "procedural_troponin",
    "arc2_procedural_troponin",
)


def _input_spec(subject: str, datatype: str) -> dict[str, Any]:
    lowered = subject.lower()
    if any(token in lowered for token in _TROPONIN_FIELD):
        return {
            "kind": "lab",
            "metric": "troponin",
            "fields": ["value", "unit", "time", "url", "assay"],
        }
    return {"kind": "node", "datatype": datatype or "string"}


def _notes_for_field(case: Mapping[str, Any], subject: str, diagnosis: str) -> list[dict[str, Any]]:
    from reasoning.context_notes import linked_notes, mapping_notes, render_note

    wanted = subject.strip()
    rows = linked_notes(case, diagnosis) if diagnosis else mapping_notes(case)
    matched = [
        render_note(note)
        for note in rows
        if wanted and wanted in {str(item).strip() for item in (note.get("subject_keys") or [])}
    ]
    return matched


def _draft_for_field(case: Mapping[str, Any], subject: str) -> Any:
    drafts = case.get("patient_drafts")
    if isinstance(drafts, Mapping) and subject in drafts:
        return drafts.get(subject)
    values = case.get("value_drafts")
    if isinstance(values, Mapping):
        return values.get(subject)
    return None


def _field_is_deferred(case: Mapping[str, Any], subject: str) -> bool:
    raw = case.get("deferred_items")
    if not isinstance(raw, list):
        return False
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        names = {
            str(item.get(key) or "").strip()
            for key in ("node_name", "subject_key", "field")
        }
        if subject in names:
            return True
    return False


def _certainty_quote_row(case: Mapping[str, Any], node_id: str) -> dict[str, Any] | None:
    node = str(node_id or "").strip()
    if not node:
        return None
    quotes = case_reads(case).get("quotes")
    if not isinstance(quotes, dict):
        return None
    found: list[dict[str, Any]] = []
    for qid in sorted(quotes):
        row = quotes.get(qid)
        if not isinstance(row, dict):
            continue
        if str(row.get("node") or "").strip() != node:
            continue
        if row.get("states_certainty") is not True:
            continue
        found.append(row)
    return found[0] if found else None


def _certainty_quote_source(case: Mapping[str, Any], node_id: str) -> str | None:
    row = _certainty_quote_row(case, node_id)
    if row is None:
        return None
    source = str(row.get("id") or "").strip()
    return source or None


def _drop_empty_confidence_embeds(markdown: str, case: Mapping[str, Any]) -> str:
    """Remove confidence embeds that have no quote marked states_certainty."""
    tokens = [token for token in find_embeds(markdown) if token.name == "confidence"]
    if not tokens:
        return markdown
    rebuilt = markdown
    for token in reversed(tokens):
        node = str(token.attrs.get("node") or "").strip()
        if _certainty_quote_source(case, node):
            continue
        rebuilt = rebuilt[: token.start] + rebuilt[token.end :]
    return rebuilt


def _confidence_block(token: EmbedToken, case: Mapping[str, Any]) -> dict[str, Any]:
    node = str(token.attrs.get("node") or "").strip()
    row = _certainty_quote_row(case, node)
    source = str(row.get("id") or "").strip() if row else ""
    block: dict[str, Any] = {
        "type": "confidence",
        "node": node or None,
        "source": source or None,
    }
    figures = copy_stated_figures(None if row is None else row.get("stated_figures"))
    if figures:
        block["stated_figures"] = figures
    return {"raw": token.raw, "not_measured": False, "block": block}


def _beats_from_evidence(
    case: Mapping[str, Any],
    token: EmbedToken,
    evidence: Mapping[str, Any] | None,
) -> list[int]:
    """Beats the decision or worker actually inspected for this evidence embed."""
    window = window_ordinals(case)
    spec = str(token.attrs.get("beats") or "all").strip() or "all"
    if spec.lower() not in {"", "all"}:
        parsed = _int_beats(spec, window)
        if parsed:
            return parsed
    diagnosis = str(token.attrs.get("diagnosis") or "").strip()
    rule = str(token.attrs.get("rule") or "").strip()
    items = {}
    if isinstance(evidence, Mapping):
        raw = evidence.get(EVIDENCE_ITEMS_KEY)
        if isinstance(raw, dict):
            items = raw
        elif isinstance(evidence.get("items"), dict):
            items = evidence.get("items") or {}
    collected: list[int] = []
    seen: set[int] = set()

    def _add(ordinals: list[int]) -> None:
        for beat in ordinals:
            if beat not in seen:
                seen.add(beat)
                collected.append(beat)

    for item in items.values() if isinstance(items, dict) else []:
        if not isinstance(item, dict):
            continue
        item_dx = str(item.get("diagnosis") or "").strip()
        if diagnosis and item_dx and item_dx != diagnosis:
            continue
        item_beats = str(item.get("beats") or "").strip()
        if item_beats and item_beats.lower() not in {"", "all"}:
            _add(_int_beats(item_beats, window))
        for ref in item.get("refs") or []:
            parsed = parse_ref(ref)
            if parsed is None:
                continue
            if rule and parsed.scheme == "rule" and parsed.id != rule:
                continue
            if parsed.beats and str(parsed.beats).lower() not in {"", "all"}:
                _add(_int_beats(str(parsed.beats), window))
    if collected:
        return collected
    return _int_beats("all", window)


def _evidence_block(
    token: EmbedToken,
    case: Mapping[str, Any],
    evidence: Mapping[str, Any] | None,
) -> dict[str, Any]:
    attrs = dict(token.attrs)
    block = {
        "type": "evidence",
        "diagnosis": attrs.get("diagnosis"),
        "rule": attrs.get("rule"),
        "beats": _beats_from_evidence(case, token, evidence),
    }
    return {"raw": token.raw, "not_measured": False, "block": block}


def _generic_block(token: EmbedToken) -> dict[str, Any]:
    attrs = dict(token.attrs)
    name = token.name
    if name == "figure":
        block: dict[str, Any] = {
            "type": "figure",
            "lead": attrs.get("lead"),
            "overlays": attrs.get("overlays"),
            "beats": _csv_ints(attrs.get("beats") or ""),
        }
    elif name == "table":
        block = {
            "type": "table",
            "features": _split_csv(attrs.get("features") or ""),
            "beats": _csv_ints(attrs.get("beats") or ""),
        }
    elif name == "impression":
        block = {"type": "impression", "diagnosis": attrs.get("diagnosis")}
    elif name == "leads":
        block = {
            "type": "leads",
            "met": _split_csv(attrs.get("met") or ""),
            "rule": attrs.get("rule"),
            "groups": [{"leads": _split_csv(attrs.get("leads") or "")}],
        }
    elif name == "changed":
        block = {"type": "changed", "range": attrs.get("range")}
    else:
        block = {"type": "text", "markdown": token.raw}
    return {"raw": token.raw, "not_measured": False, "block": block}


def _csv_ints(text: str) -> list[int]:
    if not text or text.lower() == "all":
        return []
    parsed, err = parse_beats_spec(text)
    if err or parsed is None:
        out: list[int] = []
        for item in _split_csv(text):
            try:
                out.append(int(item))
            except (TypeError, ValueError):
                continue
        return out
    return [int(item) for item in parsed]


def fill_widget(
    token: EmbedToken,
    case: Mapping[str, Any],
    evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return one filled widget payload for a parsed embed token."""
    if token.name == "gauge":
        return _gauge_block(token, case)
    if token.name == "trend":
        return _trend_block(token, case)
    if token.name == "strip":
        return _strip_block(token, case)
    if token.name == "missing":
        return _missing_block(token, case)
    if token.name == "confidence":
        return _confidence_block(token, case)
    if token.name == "evidence":
        return _evidence_block(token, case, evidence)
    return _generic_block(token)


def fill_widgets_from_markdown(
    markdown: str,
    case: Mapping[str, Any],
    evidence: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Filled widgets in embed order. Empty when the text has no placeable embeds."""
    widgets: list[dict[str, Any]] = []
    for token in find_embeds(markdown):
        if token.name == VALUE_EMBED:
            # Inline value embeds render as text, not widgets; the viewer skips
            # them without consuming a widget slot, so keep the order aligned.
            continue
        if token.name == "confidence":
            node = str(token.attrs.get("node") or "").strip()
            if not _certainty_quote_source(case, node):
                # Empty confidence embeds are dropped from the text; skip the
                # widget so remaining embeds keep their slot order.
                continue
        widgets.append(fill_widget(token, case, evidence))
    return widgets


def attach_widgets(
    node: dict[str, Any],
    case: Mapping[str, Any],
    evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Copy ``node`` and attach filled ``widgets`` from markdown/body, recursively."""
    updated = dict(node)
    source = str(updated.get("markdown") or updated.get("body") or "")
    widgets = fill_widgets_from_markdown(source, case, evidence)
    if "markdown" in updated:
        updated["markdown"] = _drop_empty_confidence_embeds(str(updated.get("markdown") or ""), case)
    if "body" in updated:
        updated["body"] = _drop_empty_confidence_embeds(str(updated.get("body") or ""), case)
    if "markdown" not in updated and "body" not in updated and source:
        updated["markdown"] = _drop_empty_confidence_embeds(source, case)
    if widgets:
        updated["widgets"] = widgets
        if any(item.get("not_measured") for item in widgets):
            updated.setdefault("unresolved_refs", [])
    folds = updated.get("folds")
    if isinstance(folds, list):
        updated["folds"] = [
            attach_widgets(fold, case, evidence) if isinstance(fold, dict) else fold for fold in folds
        ]
    return updated
