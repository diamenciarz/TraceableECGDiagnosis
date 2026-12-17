"""Resolve evidence refs against the case store (STA-117 / R6).

Uses the single grammar in ``reasoning.refs``. Code fills measured values and
cut-points; the model cites refs and never types those numbers.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

from reasoning.case_builder import RULE_STATUS_NOT_EVALUABLE
from reasoning.case_reads import (
    _feature_rows,
    case_reads,
    document_names,
    feature_ids,
    is_known_ref,
    known_refs,
    patient_field_ids,
    quote_ids,
    rule_ids,
    split_feature_id,
    window_ordinals,
)
from reasoning.errors import tool_error
from reasoning.frozen_rows import _numeric_values, _outputs_from_frozen
from reasoning.preclose import _expression_cutoffs
from reasoning.read_tools import format_output_runs
from reasoning.report_measurements import median_of
from reasoning.refs import (
    BEATS_ALL,
    SCHEME_DOC,
    SCHEME_NOTE,
    SCHEME_FEATURE,
    SCHEME_PATIENT,
    SCHEME_QUOTE,
    SCHEME_RULE,
    compact_ordinals,
    expand_beat_spec,
    format_ref,
    parse_beat_spec,
    parse_ref,
)

GRAMMAR_EXAMPLE = "rule:Wide_QRS_Rule@all"
GRAMMAR_ALLOWED = (
    "rule:<id>@<beats>, feature:<name>@<beats>:<leads>, "
    "quote:<id>, patient:<field>, doc:<name>, note:<id>. "
    f"Example: {GRAMMAR_EXAMPLE}"
)
GRAMMAR_MAPPED = (
    "rule:<id>@<beats>, feature:<name>@<beats>:<leads>, "
    "quote:<id>, patient:<field>, note:<id>. "
    f"Example: {GRAMMAR_EXAMPLE}"
)

_BAD_INPUT = (TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError)


def resolve_ref(
    case: dict[str, Any] | None,
    text: Any,
    *,
    default_beats: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Fill one ref from the case. Returns ``(payload, None)`` or ``(None, Error: ...)``."""
    try:
        raw = str(text or "").strip()
        from reasoning.mapped_context import mapped_context_only

        grammar = GRAMMAR_MAPPED if mapped_context_only(case) else GRAMMAR_ALLOWED
        if not raw:
            return None, tool_error("refs", "a ref is required", grammar)
        parsed = parse_ref(raw)
        if parsed is None:
            return None, tool_error("refs", f"{raw} is not a ref", grammar)
        beats = _effective_beats(parsed.beats, default_beats)
        if parsed.scheme == SCHEME_RULE:
            return _resolve_rule(case, parsed.id, beats, raw)
        if parsed.scheme == SCHEME_FEATURE:
            return _resolve_feature(case, parsed.id, beats, parsed.leads, raw)
        if parsed.scheme == SCHEME_QUOTE:
            return _resolve_quote(case, parsed.id, raw)
        if parsed.scheme == SCHEME_PATIENT:
            return _resolve_patient(case, parsed.id, raw)
        if parsed.scheme == SCHEME_DOC:
            return _resolve_doc(case, parsed.id, raw)
        if parsed.scheme == SCHEME_NOTE:
            return _resolve_note(case, parsed.id, raw)
        return None, tool_error("refs", f"{raw} is not a ref", grammar)
    except _BAD_INPUT as exc:
        from reasoning.mapped_context import mapped_context_only

        grammar = GRAMMAR_MAPPED if mapped_context_only(case) else GRAMMAR_ALLOWED
        return None, tool_error("refs", str(exc) or "invalid ref", grammar)


def resolve_refs(
    case: dict[str, Any] | None,
    texts: Iterable[Any],
    *,
    default_beats: str | None = None,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Resolve several refs. Stops at the first error."""
    out: list[dict[str, Any]] = []
    for text in texts:
        payload, err = resolve_ref(case, text, default_beats=default_beats)
        if err or payload is None:
            return None, err or tool_error("refs", "invalid ref", GRAMMAR_ALLOWED)
        out.append(payload)
    return out, None


def allowed_refs(case: dict[str, Any] | None, scheme: str | None = None) -> list[str]:
    """Canonical refs the case currently accepts, optionally one scheme."""
    found = known_refs(case)
    if scheme:
        prefix = f"{scheme}:"
        found = [item for item in found if item.startswith(prefix)]
    return found


_REF_SCHEMES = (SCHEME_RULE, SCHEME_FEATURE, SCHEME_QUOTE, SCHEME_PATIENT, SCHEME_DOC, SCHEME_NOTE)
_CORE_SCHEMES = (SCHEME_RULE, SCHEME_FEATURE, SCHEME_QUOTE, SCHEME_PATIENT)


def refs_that_resolve(case: dict[str, Any] | None) -> list[str]:
    """Every ref the case accepts now, grouped by scheme. Nothing is dropped."""
    found = known_refs(case)
    return [ref for scheme in _REF_SCHEMES for ref in found if ref.startswith(f"{scheme}:")]


def _in_words(missing: Iterable[str]) -> str:
    return "; ".join(f"no {scheme}: refs exist in this case" for scheme in missing)


def allowed_for_scheme(
    case: dict[str, Any] | None, scheme: str, values: Iterable[str] | None = None
) -> list[str] | str:
    """The ids an error lists for one scheme. An empty scheme says so, then lists what resolves."""
    shown = list(allowed_refs(case, scheme) if values is None else values)
    if shown:
        return shown
    resolvable = refs_that_resolve(case)
    if not resolvable:
        return f"no {scheme}: refs exist in this case, and no other refs exist either"
    return f"{_in_words([scheme])}. Refs that resolve: {', '.join(resolvable)}"


def refs_overview(case: dict[str, Any] | None) -> list[str] | str:
    """Allowed refs for an item that has none: every ref that resolves, grouped by scheme."""
    resolvable = refs_that_resolve(case)
    missing = [scheme for scheme in _CORE_SCHEMES if not allowed_refs(case, scheme)]
    if not missing:
        return resolvable
    if not resolvable:
        return "no refs exist in this case"
    return f"{_in_words(missing)}. Refs that resolve: {', '.join(resolvable)}"


def rule_is_not_evaluable(resolved: dict[str, Any]) -> bool:
    """True when a resolved rule ref was not evaluated on this window."""
    if str(resolved.get("status") or "") == RULE_STATUS_NOT_EVALUABLE:
        return True
    try:
        return int(resolved.get("analysable_beats") or 0) == 0
    except (TypeError, ValueError):
        return False


def _effective_beats(ref_beats: str | None, default_beats: str | None) -> str:
    if ref_beats and ref_beats != BEATS_ALL:
        return ref_beats
    if default_beats:
        canonical, err = parse_beat_spec(default_beats)
        if canonical and not err:
            return canonical
    return ref_beats or BEATS_ALL


def _resolve_rule(
    case: dict[str, Any] | None,
    rule_id: str,
    beats: str,
    raw: str,
) -> tuple[dict[str, Any] | None, str | None]:
    allowed = allowed_for_scheme(case, SCHEME_RULE)
    reads = case_reads(case)
    row = (reads.get("rules") or {}).get(rule_id)
    eval_row = ((case or {}).get("evaluability") or {}).get("rules") or {}
    meta = eval_row.get(rule_id) if isinstance(eval_row.get(rule_id), dict) else {}
    if row is None and not meta:
        if rule_id not in set(rule_ids(case)):
            return None, tool_error("refs", f"{raw} is not a known ref", allowed)
        row = {}
    row = row if isinstance(row, dict) else {}
    window = window_ordinals(case)
    if row.get("evaluable_ordinals"):
        try:
            window = [int(item) for item in row["evaluable_ordinals"]] or window
        except (TypeError, ValueError):
            pass
    elif meta.get("evaluable_ordinals"):
        try:
            window = [int(item) for item in meta["evaluable_ordinals"]] or window
        except (TypeError, ValueError):
            pass
    if beats == BEATS_ALL and not window:
        ordinals: list[int] = []
    else:
        ordinals, beat_err = expand_beat_spec(beats, window if window else window_ordinals(case))
        if beat_err or ordinals is None:
            if beats == BEATS_ALL and not window:
                ordinals = []
            else:
                own = compact_ordinals(window) if window else "(none)"
                outside = re.fullmatch(r"beat (\d+) is outside the window", beat_err or "")
                if outside and window:
                    noun = "beat" if len(window) == 1 else "beats"
                    message = (
                        f"{raw} is evaluable on {noun} {own} only; "
                        f"beat {outside.group(1)} is outside it"
                    )
                else:
                    message = beat_err or f"{raw} has an invalid beat range"
                return None, tool_error("refs", message, f"all, {own}")
    beat_text = BEATS_ALL if beats == BEATS_ALL else compact_ordinals(ordinals)
    outputs = _outputs_from_frozen(row)
    selected = {beat: outputs[beat] for beat in ordinals if beat in outputs}
    formula = row.get("formula") or ""
    cutoffs = [
        {"feature": name, "op": op, "cutoff": cutoff}
        for name, op, cutoff in _expression_cutoffs(formula)
    ]
    analysable = row.get("analysable_beats")
    if analysable is None:
        analysable = meta.get("analysable_beats")
    if analysable is None:
        analysable = len(row.get("evaluable_ordinals") or meta.get("evaluable_ordinals") or [])
    payload = {
        "ref": format_ref(SCHEME_RULE, rule_id, beats=beat_text),
        "scheme": SCHEME_RULE,
        "id": rule_id,
        "beats": beat_text,
        "status": row.get("status") if row.get("status") is not None else meta.get("status"),
        "analysable_beats": analysable,
        "evaluable_ordinals": [int(item) for item in (row.get("evaluable_ordinals") or meta.get("evaluable_ordinals") or [])],
        "formula": formula or None,
        "output_runs": format_output_runs(selected) if selected else (
            format_output_runs(outputs) if outputs else "no beats"
        ),
        "cutoffs": cutoffs,
    }
    if row.get("unattributed_outputs"):
        payload["unattributed_outputs"] = list(row["unattributed_outputs"])
    if cutoffs and len({item["cutoff"] for item in cutoffs}) == 1:
        payload["cutoff"] = cutoffs[0]["cutoff"]
    return payload, None


def _resolve_feature(
    case: dict[str, Any] | None,
    feature: str,
    beats: str,
    leads: tuple[str, ...],
    raw: str,
) -> tuple[dict[str, Any] | None, str | None]:
    allowed = allowed_for_scheme(
        case, SCHEME_FEATURE, allowed_refs(case, SCHEME_FEATURE) or feature_ids(case)
    )
    requested = [str(item) for item in leads if str(item).strip()]
    rows = _feature_rows(case, feature, requested or None)
    if not rows:
        unfiltered = _feature_rows(case, feature, None)
        if unfiltered and requested:
            have = sorted(
                {
                    str(row.get("lead") or "")
                    for row in unfiltered
                    if row.get("lead")
                }
            )
            return None, tool_error(
                "refs",
                f"{requested[0]} is not a lead of {feature}",
                have or allowed,
            )
        return None, tool_error("refs", f"{raw} is not a known ref", allowed)
    if requested:
        have = {
            str(row.get("lead") or "")
            for row in rows
            if row.get("lead")
        }
        missing = [lead for lead in requested if lead not in have]
        if missing:
            return None, tool_error(
                "refs",
                f"{missing[0]} is not a lead of {feature}",
                sorted(have) or allowed,
            )
        by_requested = {
            str(row.get("lead") or ""): row
            for row in rows
            if row.get("lead")
        }
        rows = [by_requested[lead] for lead in requested if lead in by_requested]
    window = window_ordinals(case)
    if beats == BEATS_ALL:
        ordinals = list(window)
        beat_text = BEATS_ALL
    else:
        ordinals, beat_err = expand_beat_spec(beats, window)
        if beat_err or ordinals is None:
            allowed_beats = compact_ordinals(window) if window else "(none)"
            return None, tool_error(
                "refs",
                beat_err or f"{raw} has an invalid beat range",
                f"all, {allowed_beats}",
            )
        beat_text = compact_ordinals(ordinals)
    stem = str(rows[0].get("stem") or split_feature_id(feature)[0] or feature)
    by_lead: dict[str, dict[str, Any]] = {}
    all_values: list[float] = []
    unit = ""
    lead_names: list[str] = []
    for row in rows:
        lead = row.get("lead")
        values = _numeric_values(row.get("values") or {}, ordinals)
        stats = _stats(list(values.values())) or {}
        unit = str(row.get("unit") or unit or "")
        lead_key = str(lead) if lead else stem
        if lead:
            lead_names.append(str(lead))
        payload = {"n": len(values), "unit": str(row.get("unit") or unit or "")}
        payload.update(stats)
        by_lead[lead_key] = payload
        all_values.extend(values.values())
    overall = _stats(all_values) or {}
    cutoffs = _cutoffs_for_feature(case, stem)
    resolved = {
        "ref": format_ref(SCHEME_FEATURE, stem, beats=beat_text, leads=lead_names or requested),
        "scheme": SCHEME_FEATURE,
        "id": stem,
        "beats": beat_text,
        "leads": lead_names or requested,
        "unit": unit,
        "n": len(all_values),
        "by_lead": by_lead,
        "cutoffs": cutoffs,
    }
    resolved.update(overall)
    distinct = {item["cutoff"] for item in cutoffs}
    if len(distinct) == 1:
        resolved["cutoff"] = next(iter(distinct))
    return resolved, None


def _resolve_quote(
    case: dict[str, Any] | None,
    quote_id: str,
    raw: str,
) -> tuple[dict[str, Any] | None, str | None]:
    allowed = allowed_for_scheme(
        case, SCHEME_QUOTE, [format_ref(SCHEME_QUOTE, item) for item in quote_ids(case)]
    )
    quotes = case_reads(case).get("quotes") or {}
    row = quotes.get(quote_id)
    if row is None:
        for item in quotes.values():
            if not isinstance(item, dict):
                continue
            if str(item.get("ref") or "") in {raw, format_ref(SCHEME_QUOTE, quote_id)}:
                row = item
                break
            if str(item.get("id") or "") == quote_id:
                row = item
                break
    if not isinstance(row, dict):
        why = f"{raw} is not a known ref"
        if not quotes:
            why = f"{raw} is not a known ref (none stored)"
        return None, tool_error("refs", why, allowed)
    qid = str(row.get("id") or quote_id)
    return (
        {
            "ref": row.get("ref") or format_ref(SCHEME_QUOTE, qid),
            "scheme": SCHEME_QUOTE,
            "id": qid,
            "source_title": row.get("source_title") or "",
            "section": row.get("section") or "",
            "node": row.get("node"),
            "excerpt": row.get("excerpt") or "",
        },
        None,
    )


def _resolve_patient(
    case: dict[str, Any] | None,
    field: str,
    raw: str,
) -> tuple[dict[str, Any] | None, str | None]:
    allowed = allowed_for_scheme(
        case, SCHEME_PATIENT, [format_ref(SCHEME_PATIENT, item) for item in patient_field_ids(case)]
    )
    if field not in set(patient_field_ids(case)):
        return None, tool_error("refs", f"{raw} is not a known ref", allowed)
    patient = case_reads(case).get("patient") or {}
    row = patient.get(field) if isinstance(patient.get(field), dict) else {}
    eval_fields = ((case or {}).get("evaluability") or {}).get("patient_fields") or {}
    available = {str(item) for item in (eval_fields.get("available") or [])}
    present = bool(row.get("present")) if row else field in available
    payload: dict[str, Any] = {
        "ref": format_ref(SCHEME_PATIENT, field),
        "scheme": SCHEME_PATIENT,
        "id": field,
        "present": present,
    }
    if present and "value" in row:
        payload["value"] = row.get("value")
    return payload, None


def _resolve_note(
    case: dict[str, Any] | None,
    note_id: str,
    raw: str,
) -> tuple[dict[str, Any] | None, str | None]:
    from reasoning.context_notes import mapping_notes, note_by_id

    notes = mapping_notes(case)
    allowed = allowed_for_scheme(
        case, SCHEME_NOTE, [format_ref(SCHEME_NOTE, str(row.get("note_id") or "")) for row in notes]
    )
    found = note_by_id(case, note_id)
    if found is None:
        return None, tool_error("refs", f"{raw} is not a context note", allowed)
    from reasoning.mapped_context import mapped_context_only, model_item

    if mapped_context_only(case):
        item = model_item(found, case)
        return {
            "ref": format_ref(SCHEME_NOTE, item["id"]),
            "scheme": SCHEME_NOTE,
            "id": item["id"],
            "text": item["text"],
            "why_relevant": item["why_relevant"],
            "links": item["links"],
            "unresolved": item["unresolved"],
        }, None
    return {
        "ref": format_ref(SCHEME_NOTE, str(found.get("note_id") or note_id)),
        "scheme": SCHEME_NOTE,
        "id": str(found.get("note_id") or note_id),
        "text": found.get("text") or "",
        "quotes": list(found.get("quotes") or []),
        "document_id": found.get("document_id") or "",
        "why_relevant": found.get("why_relevant") or "",
        "subject_keys": list(found.get("subject_keys") or []),
    }, None


def _resolve_doc(
    case: dict[str, Any] | None,
    name: str,
    raw: str,
) -> tuple[dict[str, Any] | None, str | None]:
    from reasoning.mapped_context import mapped_context_only

    allowed = allowed_for_scheme(
        case, SCHEME_DOC, [format_ref(SCHEME_DOC, item) for item in document_names(case)]
    )
    if mapped_context_only(case):
        return None, tool_error("refs", f"{raw} is not a known ref", allowed)
    docs = case_reads(case).get("documents") or {}
    match = docs.get(name)
    if match is None:
        for item in docs.values():
            if not isinstance(item, dict):
                continue
            if str(item.get("name") or "") == name or str(item.get("ref") or "") in {
                raw,
                format_ref(SCHEME_DOC, name),
            }:
                match = item
                break
    if not isinstance(match, dict) and name not in set(document_names(case)):
        return None, tool_error("refs", f"{raw} is not a known ref", allowed)
    key = str((match or {}).get("name") or name)
    return (
        {
            "ref": format_ref(SCHEME_DOC, key),
            "scheme": SCHEME_DOC,
            "id": key,
            "name": key,
            "present": True,
        },
        None,
    )


def _cutoffs_for_feature(case: dict[str, Any] | None, stem: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    seen: set[tuple[str, str, float]] = set()
    for rule in (case_reads(case).get("rules") or {}).values():
        if not isinstance(rule, dict):
            continue
        formula = str(rule.get("formula") or "")
        if not formula:
            continue
        for name, op, cutoff in _expression_cutoffs(formula):
            if not _feature_name_matches(stem, name):
                continue
            key = (name, op, float(cutoff))
            if key in seen:
                continue
            seen.add(key)
            found.append(
                {
                    "feature": name,
                    "op": op,
                    "cutoff": float(cutoff),
                    "rule": str(rule.get("id") or ""),
                }
            )
    return found


def _feature_name_matches(stem: str, formula_name: str) -> bool:
    a = str(stem or "").strip()
    b = str(formula_name or "").strip()
    if not a or not b:
        return False
    if a == b:
        return True
    return a.startswith(f"{b}_") or b.startswith(f"{a}_")


def _stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    payload = {
        "min": float(min(values)),
        "max": float(max(values)),
        "mean": float(sum(values) / len(values)),
    }
    median = median_of(values)
    if median is not None:
        payload["median"] = float(median)
    return payload


def ref_exists(case: dict[str, Any] | None, text: Any) -> bool:
    """True when ``text`` parses and names something in the case."""
    payload, err = resolve_ref(case, text)
    if payload is not None and err is None:
        return True
    return is_known_ref(case, str(text or "").strip())


__all__ = [
    "GRAMMAR_ALLOWED",
    "GRAMMAR_EXAMPLE",
    "allowed_refs",
    "allowed_for_scheme",
    "refs_overview",
    "refs_that_resolve",
    "ref_exists",
    "resolve_ref",
    "resolve_refs",
    "rule_is_not_evaluable",
]
