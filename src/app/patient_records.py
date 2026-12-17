"""Typed labs, meds, and visits taken from the same assignment model call."""

from __future__ import annotations

import re
from typing import Any

from symptom_detection.patient_values import UNAVAILABLE, coerce_patient_value

_NUMBER = re.compile(r"[-+]?(?:\d+\.\d+|\d+|\.\d+)(?:[eE][-+]?\d+)?")
_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_SLASH_DATE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
_UNIT_TOKEN = re.compile(r"[^\s,;:]+")


def empty_records() -> dict[str, list[dict[str, Any]]]:
    return {"labs": [], "meds": [], "visits": []}


def records_response(cached: dict[str, Any] | None) -> dict[str, Any]:
    """API payload. ``records`` is null when this cache predates extraction."""
    if cached is None or "records" not in cached:
        return {"records": None, "flagged": []}
    return {
        "records": stored_records(cached.get("records")),
        "flagged": stored_flagged(cached.get("flagged")),
    }


def parse_model_records(payload: Any) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    body = payload if isinstance(payload, dict) else {}
    raw_records = body.get("records") if isinstance(body.get("records"), dict) else {}
    labs = [_draft_lab(item) for item in _rows(raw_records.get("labs"))]
    meds = [_draft_med(item) for item in _rows(raw_records.get("meds"))]
    visits = [_draft_visit(item) for item in _rows(raw_records.get("visits"))]
    flagged = [_draft_flag(item) for item in _rows(body.get("flagged"))]
    return (
        {
            "labs": [item for item in labs if item is not None],
            "meds": [item for item in meds if item is not None],
            "visits": [item for item in visits if item is not None],
        },
        [item for item in flagged if item is not None],
    )


def check_records(
    records: dict[str, list[dict[str, Any]]],
    flagged: list[dict[str, Any]],
    context: str,
    documents: list[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], list[dict[str, str]]]:
    """Keep records whose quote is verbatim and has a document span; drop the rest."""
    from app.patient_assignment import _closest_sentence, _quote_in_context
    from app.patient_quote_spans import find_span

    failures: list[dict[str, str]] = []
    kept = empty_records()
    for kind, rows in (("lab", records.get("labs") or []), ("med", records.get("meds") or []), ("visit", records.get("visits") or [])):
        bucket = "labs" if kind == "lab" else "meds" if kind == "med" else "visits"
        for row in rows:
            quote = str(row.get("quote") or "")
            label = _row_label(kind, row)
            if not quote or not _quote_in_context(quote, context):
                failures.append(_failure(label, quote, context, _closest_sentence))
                continue
            span = find_span(quote, documents)
            if span is None:
                failures.append(_failure(label, quote, context, _closest_sentence))
                continue
            kept[bucket].append(_filled(kind, row, quote, span))
    kept_flags: list[dict[str, Any]] = []
    for row in flagged:
        quote = str(row.get("quote") or "")
        label = _row_label("flagged", row)
        if not quote or not _quote_in_context(quote, context):
            failures.append(_failure(label, quote, context, _closest_sentence))
            continue
        span = find_span(quote, documents)
        if span is None:
            failures.append(_failure(label, quote, context, _closest_sentence))
            continue
        kept_flags.append({
            "concept": str(row.get("concept") or "").strip(),
            "quote": quote,
            "span": span,
        })
    return kept, kept_flags, failures


def stored_records(raw: Any) -> dict[str, list[dict[str, Any]]]:
    body = raw if isinstance(raw, dict) else {}
    return {
        "labs": [_stored_lab(item) for item in _rows(body.get("labs")) if _stored_lab(item)],
        "meds": [_stored_med(item) for item in _rows(body.get("meds")) if _stored_med(item)],
        "visits": [_stored_visit(item) for item in _rows(body.get("visits")) if _stored_visit(item)],
    }


def stored_flagged(raw: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in _rows(raw):
        concept = str(item.get("concept") or "").strip()
        quote = str(item.get("quote") or "").strip()
        if not concept:
            continue
        rows.append({"concept": concept, "quote": quote, "span": _stored_span(item.get("span"))})
    return rows


def _rows(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, dict)]


def _one_quote(item: dict[str, Any]) -> str:
    raw = item.get("quote")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    quotes = item.get("quotes")
    if isinstance(quotes, str) and quotes.strip():
        return quotes.strip()
    if isinstance(quotes, list):
        for entry in quotes:
            if isinstance(entry, str) and entry.strip():
                return entry.strip()
    return ""


def _draft_lab(item: dict[str, Any]) -> dict[str, Any] | None:
    metric = str(item.get("metric") or "").strip()
    if not metric:
        return None
    return {
        "metric": metric,
        "value": item.get("value"),
        "unit": str(item.get("unit") or "").strip(),
        "date": _text(item.get("date")),
        "quote": _one_quote(item),
    }


def _draft_med(item: dict[str, Any]) -> dict[str, Any] | None:
    drug = str(item.get("drug") or "").strip()
    if not drug:
        return None
    return {
        "drug": drug,
        "dose": str(item.get("dose") or "").strip(),
        "start": _text(item.get("start")),
        "stop": _text(item.get("stop")),
        "quote": _one_quote(item),
    }


def _draft_visit(item: dict[str, Any]) -> dict[str, Any] | None:
    observation = str(item.get("observation") or "").strip()
    date = _text(item.get("date"))
    quote = _one_quote(item)
    if not observation and not date and not quote:
        return None
    if not observation and not date:
        return None
    return {"date": date, "observation": observation, "quote": quote}


def _draft_flag(item: dict[str, Any]) -> dict[str, Any] | None:
    concept = str(item.get("concept") or "").strip()
    if not concept:
        return None
    return {"concept": concept, "quote": _one_quote(item)}


def _filled(kind: str, row: dict[str, Any], quote: str, span: dict[str, Any]) -> dict[str, Any]:
    if kind == "lab":
        value = value_from_quote(quote, row.get("value"))
        unit = unit_from_quote(quote, row.get("unit"), value)
        date = date_from_quote(quote, row.get("date"))
        return {
            "metric": str(row.get("metric") or "").strip(),
            "value": value,
            "unit": unit,
            "date": date,
            "quote": quote,
            "span": span,
        }
    if kind == "med":
        dates = dates_in_quote(quote)
        start = date_from_quote(quote, row.get("start")) or (dates[0] if dates else None)
        remaining = [item for item in dates if item != start]
        stop = date_from_quote(quote, row.get("stop"))
        if stop is None and remaining:
            stop = remaining[0]
        return {
            "drug": str(row.get("drug") or "").strip(),
            "dose": dose_from_quote(quote, row.get("dose")),
            "start": start,
            "stop": stop,
            "quote": quote,
            "span": span,
        }
    dates = dates_in_quote(quote)
    observation = str(row.get("observation") or "").strip()
    if observation and observation not in quote:
        observation = quote
    elif not observation:
        observation = quote
    return {
        "date": date_from_quote(quote, row.get("date")) or (dates[0] if dates else None),
        "observation": observation,
        "quote": quote,
        "span": span,
    }


def value_from_quote(quote: str, hinted: Any) -> Any:
    """Prefer a number written in ``quote``; otherwise the hinted text if it appears there."""
    matches = _measurement_numbers(quote)
    hint_number = _as_number(hinted)
    if matches:
        if hint_number is not None:
            for match in matches:
                parsed = _as_number(match.group())
                if parsed is not None and parsed == hint_number:
                    return parsed
        return _as_number(matches[0].group())
    if isinstance(hinted, str):
        text = hinted.strip()
        if text and text in quote:
            return text
    return hint_number if hint_number is not None else (str(hinted).strip() if hinted is not None and str(hinted).strip() else None)


def unit_from_quote(quote: str, hinted: Any, value: Any) -> str:
    hinted_text = str(hinted or "").strip()
    if hinted_text and hinted_text in quote:
        return hinted_text
    if value is None:
        return hinted_text
    needle = str(value)
    at = quote.find(needle)
    if at < 0:
        return hinted_text
    rest = quote[at + len(needle) :]
    match = _UNIT_TOKEN.search(rest)
    if not match:
        return hinted_text
    token = match.group()
    if _ISO_DATE.fullmatch(token) or _SLASH_DATE.fullmatch(token) or _NUMBER.fullmatch(token):
        return hinted_text
    return token


def date_from_quote(quote: str, hinted: Any) -> str | None:
    hinted_text = _text(hinted)
    if hinted_text and hinted_text in quote:
        return hinted_text
    found = dates_in_quote(quote)
    return found[0] if found else None


def dates_in_quote(quote: str) -> list[str]:
    found: list[str] = []
    for pattern in (_ISO_DATE, _SLASH_DATE):
        for match in pattern.finditer(quote):
            text = match.group()
            if text not in found:
                found.append(text)
    return found


def _date_spans(quote: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for pattern in (_ISO_DATE, _SLASH_DATE):
        for match in pattern.finditer(quote):
            spans.append((match.start(), match.end()))
    return spans


def _measurement_numbers(quote: str) -> list[re.Match[str]]:
    blocked = _date_spans(quote)
    matches: list[re.Match[str]] = []
    for match in _NUMBER.finditer(quote):
        if any(start <= match.start() and match.end() <= end for start, end in blocked):
            continue
        matches.append(match)
    return matches


def dose_from_quote(quote: str, hinted: Any) -> str:
    hinted_text = str(hinted or "").strip()
    if hinted_text and hinted_text in quote:
        return hinted_text
    matches = _measurement_numbers(quote)
    match = matches[0] if matches else None
    if not match:
        return hinted_text
    unit = unit_from_quote(quote, "", _as_number(match.group()) or match.group())
    if unit:
        spaced = f"{match.group()} {unit}"
        glued = f"{match.group()}{unit}"
        if spaced in quote:
            return spaced
        if glued in quote:
            return glued
    return match.group()


def _as_number(raw: Any) -> int | float | None:
    if raw is None or isinstance(raw, bool):
        return None
    coerced = coerce_patient_value(raw, "number")
    if coerced is UNAVAILABLE:
        return None
    if isinstance(coerced, (int, float)) and not isinstance(coerced, bool):
        return coerced
    return None


def _text(raw: Any) -> str | None:
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip()
    return text or None


def _row_label(kind: str, row: dict[str, Any]) -> str:
    if kind == "lab":
        return f"lab {row.get('metric') or ''}".strip()
    if kind == "med":
        return f"med {row.get('drug') or ''}".strip()
    if kind == "visit":
        return "visit"
    concept = str(row.get("concept") or "").strip()
    return f"flagged {concept}".strip()


def _failure(label: str, quote: str, context: str, closest) -> dict[str, str]:
    probed = quote or label
    return {"node_name": label, "quote": quote, "closest": closest(probed, context)}


def _stored_span(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    doc_id = str(raw.get("doc_id") or "").strip()
    start = raw.get("start")
    end = raw.get("end")
    if not doc_id or not isinstance(start, int) or not isinstance(end, int) or end <= start:
        return None
    return {"doc_id": doc_id, "start": start, "end": end}


def _stored_lab(item: dict[str, Any]) -> dict[str, Any] | None:
    metric = str(item.get("metric") or "").strip()
    if not metric:
        return None
    return {
        "metric": metric,
        "value": item.get("value"),
        "unit": str(item.get("unit") or "").strip(),
        "date": _text(item.get("date")),
        "quote": str(item.get("quote") or "").strip(),
        "span": _stored_span(item.get("span")),
    }


def _stored_med(item: dict[str, Any]) -> dict[str, Any] | None:
    drug = str(item.get("drug") or "").strip()
    if not drug:
        return None
    return {
        "drug": drug,
        "dose": str(item.get("dose") or "").strip(),
        "start": _text(item.get("start")),
        "stop": _text(item.get("stop")),
        "quote": str(item.get("quote") or "").strip(),
        "span": _stored_span(item.get("span")),
    }


def _stored_visit(item: dict[str, Any]) -> dict[str, Any] | None:
    observation = str(item.get("observation") or "").strip()
    date = _text(item.get("date"))
    if not observation and not date:
        return None
    return {
        "date": date,
        "observation": observation,
        "quote": str(item.get("quote") or "").strip(),
        "span": _stored_span(item.get("span")),
    }
