"""Read tools over the frozen case store (STA-116 / R5).

Payload functions never raise on bad input: they return
``Error: <field>: <why>. Allowed: <valid values>.`` Ids in every result use
the ref form in ``reasoning.refs``.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from langchain_core.tools import tool

from reasoning.case_id import redact_model_text
from reasoning.conflict_resolutions import patient_status as clinician_patient_status
from reasoning.diagnosis_delivery import DiagnosisDelivery, content_hash
from reasoning.case_reads import (
    _feature_rows,
    candidate_ids,
    candidate_row,
    case_reads,
    document_names,
    feature_ids,
    is_known_ref,
    patient_field_ids,
    rule_ids,
    split_feature_id,
    window_ordinals,
)
from reasoning.case_builder import MATH_STATUS_PENDING, candidate_math_status, missing_patient_for_math
from reasoning.frozen_rows import _numeric_values, _outputs_from_frozen
from reasoning.qualifiers import AGENT_QUALIFIER_FIELDS, active_qualifiers_for, qualifier_agent_row
from reasoning.errors import tool_error
from reasoning.preclose import _expression_cutoffs
from reasoning.report_measurements import feature_display_value, median_of
from symptom_detection.ecg_features import unit_for_feature
from reasoning.refs import (
    BEATS_ALL,
    SCHEME_DOC,
    SCHEME_FEATURE,
    SCHEME_PATIENT,
    SCHEME_RULE,
    canonicalize_lead,
    compact_ordinals,
    diagnosis_link,
    expand_beat_spec,
    format_ref,
    parse_beat_spec,
    parse_ref,
)
from reasoning.run_state import CASE_STORE, LEDGER_STORE, ReasoningRunState

_BAD_INPUT = (TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError)


def inspect_diagnosis(
    case: dict[str, Any],
    diagnoses: Any,
    *,
    ledger: dict[str, Any] | None = None,
    detail: Any = None,
    delivery: DiagnosisDelivery | None = None,
) -> str:
    """For one or more candidates, everything that decides each one.

    Default (same order as diagnoses): math_status, one scope line, compact
    rule lines that keep the rule ref and fired / not fired / not evaluable,
    and each applying qualifier under its targets, with effect, condition, and
    the fact (applies, reason, source). detail="rules" or a list of rule ids
    returns rule formula/internals.

    Example: {"diagnoses": ["Right_Bundle_Branch_Block", "Long_QT"]}
    Example: {"diagnoses": ["Right_Bundle_Branch_Block"], "detail": "rules"}
    Example: {"diagnoses": ["Right_Bundle_Branch_Block"], "detail": ["Wide_QRS_Rule"]}
    """
    try:
        names, err = _coerce_id_list(diagnoses, field="diagnoses")
        allowed = candidate_ids(case)
        if err:
            return tool_error("diagnoses", err, allowed)
        if not names:
            return tool_error(
                "diagnoses",
                "at least one diagnosis id is required",
                allowed,
            )
        unknown = [name for name in names if name not in set(allowed)]
        if unknown:
            return tool_error(
                "diagnoses",
                f"{unknown[0]} is not a candidate",
                allowed,
            )
        detail_mode, detail_ids = _parse_detail(detail)
        rows = [
            _diagnosis_payload(
                case,
                name,
                ledger=ledger,
                detail_mode=detail_mode,
                detail_ids=detail_ids,
            )
            for name in names
        ]
        asked_detail = bool(detail_mode or detail_ids)
        if delivery is not None and not asked_detail:
            rows = [delivery.deliver(name, row) for name, row in zip(names, rows)]
        return _dumps({"diagnoses": rows})
    except _BAD_INPUT as exc:
        return tool_error("diagnoses", str(exc) or "invalid diagnoses", candidate_ids(case))


def inspect_diagnosis_detail(
    case: dict[str, Any],
    diagnosis: Any,
    *,
    ledger: dict[str, Any] | None = None,
    delivery: DiagnosisDelivery | None = None,
) -> str:
    """The full current row of ONE diagnosis, whatever was delivered before.

    Same schema as a first ``inspect_diagnosis`` row (qualifier definitions inline,
    plus its content_hash). Deterministic: no summary. Use it when a result
    pointed to an earlier delivery of an unchanged diagnosis.

    Example: {"diagnosis": "Right_Bundle_Branch_Block"}
    """
    try:
        allowed = candidate_ids(case)
        if isinstance(diagnosis, (list, tuple, set)):
            return tool_error("diagnosis", "exactly one diagnosis id is required", allowed)
        name = str(diagnosis or "").strip()
        if not name:
            return tool_error("diagnosis", "a diagnosis id is required", allowed)
        if name not in set(allowed):
            return tool_error("diagnosis", f"{name} is not a candidate", allowed)
        row = _diagnosis_payload(case, name, ledger=ledger)
        if delivery is not None:
            row = delivery.full_row(name, row)
        else:
            row = {"diagnosis": name, **row}
            row = {**row, "content_hash": content_hash(row)}
        return _dumps(row)
    except _BAD_INPUT as exc:
        return tool_error("diagnosis", str(exc) or "invalid diagnosis", candidate_ids(case))


def inspect_rule(case: dict[str, Any], rule: Any, beats: Any = BEATS_ALL, detail: Any = None) -> str:
    """Formula, input summaries and output runs for one rule.

    Per beat input: feature, unit, min, median, max, n, threshold and closest
    margin. Per patient input: value and description. Output as runs
    ("beats 1-4, 8-12 true; 5, 7 not evaluable" or "recording true").
    detail="beats" adds the per-beat table.

    Example: {"rule": "Wide_QRS_Rule", "beats": "all"}
    Example: {"rule": "Wide_QRS_Rule", "detail": "beats"}
    """
    try:
        name = str(rule or "").strip()
        allowed = rule_ids(case)
        if not name:
            return tool_error("rule", "a rule id is required", allowed)
        parsed = parse_ref(name)
        if parsed is not None:
            if parsed.scheme != SCHEME_RULE:
                return tool_error("rule", f"{name} is not a rule ref", allowed)
            name = parsed.id
            if beats in (None, "", BEATS_ALL) and parsed.beats:
                beats = parsed.beats
        reads = case_reads(case)
        row = (reads.get("rules") or {}).get(name)
        eval_row = ((case.get("evaluability") or {}).get("rules") or {}).get(name)
        if row is None and not isinstance(eval_row, dict):
            return tool_error("rule", f"{name} is not a rule", allowed)
        window = window_ordinals(case)
        ordinals, beat_err = expand_beat_spec(beats, window)
        if beat_err or ordinals is None:
            allowed_beats = compact_ordinals(window) if window else "(none)"
            return tool_error("beats", beat_err or "invalid beat range", f"all, {allowed_beats}")
        beat_text = BEATS_ALL if str(beats or BEATS_ALL).strip().lower() == BEATS_ALL else compact_ordinals(ordinals)
        detail_mode, detail_ids = _parse_detail(detail)
        payload = _rule_payload(
            row if isinstance(row, dict) else {},
            eval_row if isinstance(eval_row, dict) else {},
            name,
            ordinals,
            beat_text,
            case=case,
            detail_mode=detail_mode,
            detail_ids=detail_ids,
        )
        return _dumps(payload)
    except _BAD_INPUT as exc:
        return tool_error("rule", str(exc) or "invalid rule", rule_ids(case))


def inspect_feature(
    case: dict[str, Any],
    feature: Any,
    range: Any = BEATS_ALL,
    leads: Any = None,
) -> str:
    """Summary per lead over a beat range, plus the trend across cached slots.

    Example: {"feature": "qrs_duration", "range": "2-8", "leads": ["V1", "V2"]}
    """
    try:
        name = str(feature or "").strip()
        allowed = feature_ids(case)
        if not name:
            return tool_error("feature", "a feature id is required", allowed)
        parsed = parse_ref(name)
        requested_leads, lead_err = _coerce_leads(leads)
        if parsed is not None:
            if parsed.scheme != SCHEME_FEATURE:
                return tool_error("feature", f"{name} is not a feature ref", allowed)
            name = parsed.id
            if parsed.leads and not requested_leads:
                requested_leads = list(parsed.leads)
            if range in (None, "", BEATS_ALL) and parsed.beats:
                range = parsed.beats
        if lead_err:
            return tool_error("leads", lead_err, STANDARD_LEAD_HINT)
        rows = _feature_rows(case, name, requested_leads)
        if not rows:
            unfiltered = _feature_rows(case, name, None)
            if unfiltered and requested_leads:
                have = {
                    canonicalize_lead(str(row.get("lead") or ""))
                    for row in unfiltered
                    if row.get("lead")
                }
                return tool_error(
                    "leads",
                    f"{requested_leads[0]} is not a lead of {name}",
                    sorted(have) or allowed,
                )
            return tool_error("feature", f"{name} is not a feature", allowed)
        if requested_leads:
            have = {
                canonicalize_lead(str(row.get("lead") or ""))
                for row in rows
                if row.get("lead")
            }
            missing = [lead for lead in requested_leads if canonicalize_lead(lead) not in have]
            if missing:
                return tool_error(
                    "leads",
                    f"{missing[0]} is not a lead of {name}",
                    sorted(have) or allowed,
                )
            by_lead = {
                canonicalize_lead(str(row.get("lead") or "")): row
                for row in rows
                if row.get("lead")
            }
            rows = [by_lead[canonicalize_lead(lead)] for lead in requested_leads if canonicalize_lead(lead) in by_lead]
        window = window_ordinals(case)
        range_kind, range_ordinals, range_slots, range_err = _parse_feature_range(case, range, window)
        if range_err:
            allowed_range = compact_ordinals(window) if window else "(none)"
            return tool_error("range", range_err, f"all, {allowed_range}, windows:0-1")
        beat_text = BEATS_ALL if range_kind == "all" else compact_ordinals(range_ordinals or [])
        lead_payloads = []
        for row in rows:
            lead_payloads.append(
                _feature_lead_payload(
                    case,
                    row,
                    name=name,
                    beat_text=beat_text,
                    ordinals=range_ordinals,
                    slot_filter=range_slots,
                    range_kind=range_kind,
                )
            )
        stem = str(rows[0].get("stem") or split_feature_id(name)[0] or name)
        lead_names = [item["lead"] for item in lead_payloads if item.get("lead")]
        payload = {
            "feature": stem,
            "ref": format_ref(SCHEME_FEATURE, stem, beats=beat_text, leads=lead_names),
            "range": beat_text if range_kind != "windows" else str(range or "").strip(),
            "leads": lead_payloads,
        }
        return _dumps(payload)
    except _BAD_INPUT as exc:
        return tool_error("feature", str(exc) or "invalid feature", feature_ids(case))


def read_patient(case: dict[str, Any], fields: Any = None) -> str:
    """Values for named patient fields, or available and missing fields when empty.

    Example: {"fields": ["age", "sex"]}
    """
    try:
        names, err = _coerce_id_list(fields, field="fields", empty_ok=True)
        allowed = [format_ref(SCHEME_PATIENT, item) for item in patient_field_ids(case)]
        if err:
            return tool_error("fields", err, allowed or ["(none)"])
        patient = case_reads(case).get("patient") or {}
        eval_fields = (case.get("evaluability") or {}).get("patient_fields") or {}
        available = list(eval_fields.get("available") or [])
        missing = list(eval_fields.get("missing") or [])
        if not names:
            from reasoning.context_notes import mapping_notes, scrub_note
            from reasoning.mapped_context import mapped_context_only, model_item

            notes = (
                [model_item(note, case) for note in mapping_notes(case)]
                if mapped_context_only(case)
                else [scrub_note(note, case) for note in mapping_notes(case)]
            )
            return _dumps(
                {
                    "available": [_patient_field_with_status(case, _patient_field_payload(patient, name, present=True)) for name in available or [
                        key for key, row in patient.items() if isinstance(row, dict) and row.get("present")
                    ]],
                    "missing": [_patient_field_with_status(case, _patient_field_payload(patient, name, present=False)) for name in missing or [
                        key for key, row in patient.items() if isinstance(row, dict) and not row.get("present")
                    ]],
                    "notes": notes,
                }
            )
        rows = []
        known = set(patient_field_ids(case)) | set(patient)
        for name in names:
            parsed = parse_ref(name)
            field = parsed.id if parsed is not None and parsed.scheme == SCHEME_PATIENT else name
            if field not in known:
                return tool_error("fields", f"{name} is not a patient field", allowed or ["(none)"])
            row = patient.get(field) if isinstance(patient.get(field), dict) else {}
            present = bool(row.get("present")) if row else field in set(available)
            rows.append(_patient_field_with_status(case, _patient_field_payload(patient, field, present=present)))
        return _dumps({"fields": rows})
    except _BAD_INPUT as exc:
        allowed = [format_ref(SCHEME_PATIENT, item) for item in patient_field_ids(case)]
        return tool_error("fields", str(exc) or "invalid fields", allowed or ["(none)"])


def read_mapping_evidence(case: dict[str, Any]) -> str:
    """Mapping documents, notes, alternatives, verdicts, and resolutions on this case."""
    from reasoning.case_reads import case_reads

    from reasoning.context_notes import scrub_note

    reads = case_reads(case)
    bundle = reads.get("mapping") if isinstance(reads.get("mapping"), dict) else {}
    documents = reads.get("documents") if isinstance(reads.get("documents"), dict) else {}
    notes = [
        scrub_note(row, case)
        for row in (bundle.get("notes") or [])
        if isinstance(row, dict)
    ]
    resolved = (
        {"conflict_resolutions": list(bundle.get("conflict_resolutions") or [])}
        if bundle.get("conflict_resolutions")
        else {}
    )
    return _dumps({
        **resolved,
        "documents": [
            {
                "document_id": key,
                "name": row.get("name"),
                "text": row.get("text"),
            }
            for key, row in documents.items()
            if isinstance(row, dict)
        ],
        "notes": notes,
        "note_verdicts": list(bundle.get("note_verdicts") or []),
        "resolutions": list(bundle.get("resolutions") or []),
        "conflicts": list(bundle.get("conflicts") or []),
        "assignments": list(bundle.get("assignments") or []),
        "worker_results": list(bundle.get("worker_results") or []),
        "alternatives": list(
            ((bundle.get("rules_projection") or {}).get("alternatives") if isinstance(bundle.get("rules_projection"), dict) else None)
            or bundle.get("alternatives")
            or []
        ),
    })


def read_document(case: dict[str, Any], name: Any) -> str:
    """One uploaded patient-context document.

    Example: {"name": "referral_note"}
    """
    try:
        requested = str(name or "").strip()
        allowed = [format_ref(SCHEME_DOC, item) for item in document_names(case)] or ["(none)"]
        if not requested:
            return tool_error("name", "a document name is required", allowed)
        parsed = parse_ref(requested)
        key = parsed.id if parsed is not None and parsed.scheme == SCHEME_DOC else requested
        docs = case_reads(case).get("documents") or {}
        match = docs.get(key) if isinstance(docs.get(key), dict) else None
        if match is None:
            named = [
                item
                for item in docs.values()
                if isinstance(item, dict)
                and (
                    str(item.get("document_id") or "") == key
                    or str(item.get("name") or "") == key
                    or str(item.get("link") or "").endswith(key)
                )
            ]
            if len(named) > 1:
                return tool_error("name", f"{requested} matches more than one document", allowed)
            match = named[0] if named else None
        if not isinstance(match, dict):
            return tool_error("name", f"{requested} is not a document", allowed)
        return redact_model_text(
            _dumps(
                {
                    "document_id": match.get("document_id") or key,
                    "name": match.get("name"),
                    "ref": match.get("ref") or format_ref(SCHEME_DOC, str(match.get("name") or key)),
                    "link": match.get("link") or "",
                    "text": match.get("text") or "",
                }
            ),
            case,
        )
    except _BAD_INPUT as exc:
        allowed = [format_ref(SCHEME_DOC, item) for item in document_names(case)] or ["(none)"]
        return tool_error("name", str(exc) or "invalid name", allowed)


def missing_info(case: dict[str, Any], diagnosis: Any) -> str:
    """The smallest sets of missing patient values that would change this diagnosis, and how.

    Field ids are ``patient:<field>`` refs, the form ``decide`` accepts.

    Example: {"diagnosis": "Left_Ventricular_Hypertrophy"}
    """
    try:
        name = str(diagnosis or "").strip()
        allowed = candidate_ids(case)
        if not name:
            return tool_error("diagnosis", "a diagnosis id is required", allowed)
        parsed = parse_ref(name)
        if parsed is not None and parsed.scheme == SCHEME_PATIENT:
            return tool_error("diagnosis", f"{name} is not a diagnosis", allowed)
        if name.startswith("[[") and name.endswith("]]"):
            name = name[2:-2].strip()
        if name not in set(allowed):
            return tool_error("diagnosis", f"{name} is not a candidate", allowed)
        from reasoning.case_builder import MATH_STATUS_PENDING, candidate_math_status

        if candidate_math_status(case, name) != MATH_STATUS_PENDING:
            return _dumps(
                {
                    "diagnosis": name,
                    "diagnosis_link": diagnosis_link(name),
                    "sets": [],
                }
            )
        names: list[str] = []
        for item in case.get("candidates") or []:
            if not isinstance(item, dict):
                continue
            ident = str(item.get("id") or item.get("diagnosis") or "").strip()
            if ident != name:
                continue
            listed = item.get("missing_patient")
            if isinstance(listed, list):
                names = [str(field).strip() for field in listed if str(field).strip()]
            break
        if not names:
            reads = case_reads(case)
            dx_row = (reads.get("diagnoses") or {}).get(name) or {}
            for ref in dx_row.get("missing_patient") or []:
                parsed_ref = parse_ref(ref)
                field_id = parsed_ref.id if parsed_ref is not None else str(ref).split(":")[-1]
                if field_id and field_id not in names:
                    names.append(field_id)
        refs = [format_ref(SCHEME_PATIENT, item) for item in names]
        fields = []
        for ref in refs:
            parsed_ref = parse_ref(ref)
            field_id = parsed_ref.id if parsed_ref is not None else str(ref)
            fields.append(
                {
                    "id": field_id,
                    "ref": parsed_ref and str(parsed_ref) or format_ref(SCHEME_PATIENT, field_id),
                }
            )
        how = _missing_how(case, name)
        sets = []
        if fields:
            sets.append({"fields": fields, "how": how})
        from reasoning.context_notes import notes_for_diagnosis, scrub_note
        from reasoning.mapped_context import mapped_context_only, model_item

        linked = (
            [model_item(note, case) for note in notes_for_diagnosis(case, name)]
            if mapped_context_only(case)
            else [scrub_note(note, case) for note in notes_for_diagnosis(case, name)]
        )
        return _dumps(
            {
                "diagnosis": name,
                "diagnosis_link": diagnosis_link(name),
                "sets": sets,
                "notes": linked,
            }
        )
    except _BAD_INPUT as exc:
        return tool_error("diagnosis", str(exc) or "invalid diagnosis", candidate_ids(case))


def read_context_note(case: dict[str, Any], note_id: Any) -> str:
    """One mapping note, byte for byte with what was stored, after identity redaction.

    Context editing may shorten a worker's start message. This tool is the
    recovery path. There is no length cap.

    Example: {"id": "note_abc"}
    """
    from reasoning.context_notes import mapping_notes, note_by_id, scrub_note
    from reasoning.refs import SCHEME_NOTE, format_ref

    try:
        requested = str(note_id or "").strip()
        notes = mapping_notes(case)
        allowed = [format_ref(SCHEME_NOTE, str(row.get("note_id") or "")) for row in notes]
        if not allowed:
            problem = f"{requested} is not a context note" if requested else "a note id is required"
            return f"Error: id: {problem}. This case has no context notes."
        if not requested:
            return tool_error("id", "a note id is required", allowed)
        found = note_by_id(case, requested)
        if found is None:
            return tool_error("id", f"{requested} is not a context note", allowed)
        from reasoning.mapped_context import mapped_context_only, model_item

        if mapped_context_only(case):
            return _dumps(model_item(found, case))
        return _dumps(scrub_note(found, case))
    except _BAD_INPUT as exc:
        return f"Error: id: {str(exc) or 'invalid note id'}."


def make_read_tools(state: ReasoningRunState, *, deliver_once: bool = False) -> list[Any]:
    """LangChain tools that read ``state``'s case (and ledger) store.

    ``deliver_once`` is for the lead: ``inspect_diagnosis`` then sends each
    diagnosis row and each qualifier definition once and keeps a durable
    per-id map in the run directory (see ``reasoning.diagnosis_delivery``).
    """

    def get_case() -> dict[str, Any]:
        return state.read().payload(CASE_STORE)

    def get_ledger() -> dict[str, Any]:
        return state.read().payload(LEDGER_STORE)

    delivery = DiagnosisDelivery.for_run_dir(state.run_dir) if deliver_once else None
    return _bind_read_tools(get_case, get_ledger, delivery=delivery)


def make_read_tools_from_case(
    case: dict[str, Any],
    *,
    ledger: dict[str, Any] | None = None,
    mapped_context_only: bool | None = None,
    delivery: DiagnosisDelivery | None = None,
) -> list[Any]:
    """LangChain tools over a case dict (tests, or before a run is mounted)."""
    holder = {"case": case, "ledger": ledger}

    def get_case() -> dict[str, Any]:
        return holder["case"]

    def get_ledger() -> dict[str, Any]:
        return holder["ledger"] or {}

    return _bind_read_tools(get_case, get_ledger, mapped_only=mapped_context_only, delivery=delivery)


def _bind_read_tools(
    get_case: Callable[[], dict[str, Any]],
    get_ledger: Callable[[], dict[str, Any]],
    *,
    mapped_only: bool | None = None,
    delivery: DiagnosisDelivery | None = None,
) -> list[Any]:
    def _emit(text: str) -> str:
        return redact_model_text(text, get_case())

    @tool("inspect_diagnosis")
    def inspect_diagnosis_call(diagnoses: list[str], detail: str | list[str] = "") -> str:
        """For one or more candidates, everything that decides each one.

        Default (same order as diagnoses): math_status, one scope line, compact
        rule lines that keep the rule ref and fired / not fired / not evaluable,
        and each applying qualifier under its targets, with effect, condition, and
        the fact (applies, reason, source). detail="rules" or a list of rule ids
        returns rule formula/internals.

        Example: {"diagnoses": ["Right_Bundle_Branch_Block", "Long_QT"]}
        Example: {"diagnoses": ["Right_Bundle_Branch_Block"], "detail": "rules"}
        Example: {"diagnoses": ["Right_Bundle_Branch_Block"], "detail": ["Wide_QRS_Rule"]}
        """
        return _emit(
            inspect_diagnosis(
                get_case(), diagnoses, ledger=get_ledger(), detail=detail, delivery=delivery
            )
        )

    @tool("inspect_diagnosis_detail")
    def inspect_diagnosis_detail_call(diagnosis: str) -> str:
        """The full current row of ONE diagnosis, whatever was delivered before.

        Same schema as a first inspect_diagnosis row (qualifier definitions inline,
        plus its content_hash). Use it when an inspect_diagnosis result pointed to an
        earlier delivery of an unchanged diagnosis, or after the earlier rows were
        cleared from the conversation.

        Example: {"diagnosis": "Right_Bundle_Branch_Block"}
        """
        return _emit(
            inspect_diagnosis_detail(
                get_case(), diagnosis, ledger=get_ledger(), delivery=delivery
            )
        )

    @tool("inspect_rule")
    def inspect_rule_call(rule: str, beats: str = "all", detail: str = "") -> str:
        """Formula, input summaries and output runs for one rule.

        Per beat input: feature, unit, min, median, max, n, threshold and closest
        margin. Per patient input: value and description. Output as runs
        ("beats 1-4, 8-12 true; 5, 7 not evaluable" or "recording true").
        detail="beats" adds the per-beat table.

        Example: {"rule": "Wide_QRS_Rule", "beats": "all"}
        Example: {"rule": "Wide_QRS_Rule", "detail": "beats"}
        """
        return _emit(inspect_rule(get_case(), rule, beats=beats, detail=detail))

    @tool("inspect_feature")
    def inspect_feature_call(
        feature: str,
        range: str = "all",
        leads: list[str] | None = None,
    ) -> str:
        """Summary per lead over a beat range, plus the trend across cached slots.

        Example: {"feature": "qrs_duration", "range": "2-8", "leads": ["V1", "V2"]}
        """
        return _emit(inspect_feature(get_case(), feature, range=range, leads=leads))

    @tool("read_patient")
    def read_patient_call(fields: list[str] | None = None) -> str:
        """Values for named patient fields, or available and missing fields when empty.

        Example: {"fields": ["age", "sex"]}
        """
        return _emit(read_patient(get_case(), fields))

    @tool("read_mapping_evidence")
    def read_mapping_evidence_call() -> str:
        """Mapping notes, alternatives, resolutions, verdicts, assignments, and source spans.

        Example: {}
        """
        return _emit(read_mapping_evidence(get_case()))

    @tool("read_context_note")
    def read_context_note_call(id: str) -> str:
        """One context note in full. Use this when the start message was shortened.

        Example: {"id": "note_abc"}
        """
        return _emit(read_context_note(get_case(), id))

    @tool("read_document")
    def read_document_call(name: str) -> str:
        """One uploaded patient-context document.

        Example: {"name": "referral_note"}
        """
        return _emit(read_document(get_case(), name))

    @tool("missing_info")
    def missing_info_call(diagnosis: str) -> str:
        """The smallest sets of missing patient values that would change this diagnosis, and how.

        Example: {"diagnosis": "Left_Ventricular_Hypertrophy"}
        """
        return _emit(missing_info(get_case(), diagnosis))

    from reasoning.mapped_context import mapped_context_only as _mapped

    flag = bool(mapped_only) if mapped_only is not None else _mapped(get_case())
    tools = [
        inspect_diagnosis_call,
        inspect_diagnosis_detail_call,
        inspect_rule_call,
        inspect_feature_call,
        read_patient_call,
    ]
    if not flag:
        tools.extend([read_document_call, read_mapping_evidence_call])
    tools.extend([read_context_note_call, missing_info_call])
    return tools


STANDARD_LEAD_HINT = "I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6"


def _qualifier_inspect_rows(case: dict[str, Any], diagnosis_id: str) -> list[dict[str, Any]]:
    """Applying facts with K3 fields when phase 1 has run; else activated qualifiers."""
    from reasoning.qualifier_eval import OUTCOME_APPLIES, OUTCOME_UNDETERMINED, fact_outcome, facts_from_case

    reads = case_reads(case)
    catalog = reads.get("qualifiers") if isinstance(reads.get("qualifiers"), dict) else {}
    facts = facts_from_case(case)
    if facts is not None:
        tree_hosts = _diagnosis_host_ids(case, diagnosis_id)
        applying: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        for qid, row in facts.items():
            if not isinstance(row, dict) or fact_outcome(row) not in (OUTCOME_APPLIES, OUTCOME_UNDETERMINED):
                continue
            hosts = {str(item) for item in (row.get("targets") or []) if str(item).strip()}
            frozen = catalog.get(qid) if isinstance(catalog.get(qid), dict) else {}
            hosts |= {str(item) for item in (frozen.get("qualifies") or frozen.get("targets") or [])}
            if hosts & tree_hosts or str(diagnosis_id) in hosts:
                applying.append((str(qid), row, frozen if isinstance(frozen, dict) else {}))
        applying.sort(key=lambda item: item[0])
        return [
            _agent_qualifier_item(qid, frozen, fact=row)
            for qid, row, frozen in applying
        ]
    listed: list[dict[str, Any]] = []
    for item in active_qualifiers_for(case, diagnosis_id):
        qid = str(item.get("id") or "").strip()
        if not qid:
            continue
        listed.append(_agent_qualifier_item(qid, item, fact=None))
    return listed


def _agent_qualifier_item(
    qid: str,
    payload: dict[str, Any],
    *,
    fact: dict[str, Any] | None,
) -> dict[str, Any]:
    row = qualifier_agent_row(qid, payload, fact=fact)
    row["text"] = _trim_text(str(row.get("text") or ""))
    return {key: row[key] for key in AGENT_QUALIFIER_FIELDS if key in row}


def _diagnosis_host_ids(case: dict[str, Any], diagnosis_id: str) -> set[str]:
    from reasoning.case_reads import diagnosis_rule_ids

    hosts = {str(diagnosis_id)}
    hosts.update(diagnosis_rule_ids(case, diagnosis_id))
    frozen = (case_reads(case).get("diagnoses") or {}).get(diagnosis_id) or {}
    for item in frozen.get("chain") or []:
        if isinstance(item, dict) and item.get("id"):
            hosts.add(str(item.get("id")))
        elif item:
            hosts.add(str(item))
    for name in frozen.get("rules") or []:
        hosts.add(str(name))
    return hosts


def _dumps(payload: Any) -> str:
    return json.dumps(payload, default=str, ensure_ascii=False)


def _parse_detail(value: Any) -> tuple[str | None, set[str]]:
    if value is None or value == "" or value is False:
        return None, set()
    if isinstance(value, (list, tuple, set)):
        return None, {str(item).strip() for item in value if str(item).strip()}
    text = str(value).strip()
    if not text:
        return None, set()
    lower = text.lower()
    if lower in {"full", "beats", "qualifiers", "rules"}:
        return lower, set()
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            return None, {str(item).strip() for item in parsed if str(item).strip()}
    if "," in text:
        return None, {part.strip() for part in text.split(",") if part.strip()}
    return None, {text}


def _id_requested(wanted: set[str], ident: str) -> bool:
    if not wanted or not ident:
        return False
    if ident in wanted:
        return True
    for item in wanted:
        parsed = parse_ref(item)
        if parsed is not None and parsed.id == ident:
            return True
    return False


def _int_list(raw: Any) -> list[int]:
    out: list[int] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        try:
            out.append(int(item))
        except (TypeError, ValueError):
            continue
    return out


def _status_label(status: Any) -> str:
    text = str(status or "").strip()
    if text == "not_fired":
        return "not fired"
    if text == "not_evaluable":
        return "not evaluable"
    return text or "not evaluable"


def _rule_fired_status(status: Any, satisfied: Any) -> str:
    """fired / not fired / not evaluable from stored status and satisfied."""
    raw = str(status or "").strip()
    if raw in {"not_evaluable", "not evaluable"}:
        return "not evaluable"
    if raw == "fired" or satisfied is True:
        return "fired"
    if raw in {"not_fired", "not fired"} or satisfied is False:
        return "not fired"
    if raw:
        return _status_label(raw)
    return "not evaluable"


def _rule_scope(row: dict[str, Any]) -> str:
    if row.get("recording_output") is not None:
        return "recording"
    outputs = _outputs_from_frozen(row)
    if not outputs and row.get("ecg_dependent") is False:
        return "recording"
    return "beat"


def _diagnosis_scope(
    cand: dict[str, Any],
    frozen: dict[str, Any],
    *,
    recording_fired_ids: list[str],
    has_recording: bool,
    has_beat: bool,
    analysable: int,
) -> str:
    if recording_fired_ids:
        return "recording-level rule fired: " + ", ".join(recording_fired_ids)
    if has_recording and not has_beat:
        return "recording-level rule not fired"
    active = _int_list(frozen.get("active_ordinals") or cand.get("active_ordinals") or [])
    total = analysable if analysable else len(active)
    if active:
        return f"active beats {compact_ordinals(active)} ({len(active)}/{total} analysable)"
    return f"active beats none (0/{total} analysable)"


def _skipped_ordinals(
    requested: list[int],
    evaluable: list[int],
    *,
    scope: str,
    status: str | None = None,
) -> list[int]:
    if scope == "recording":
        return []
    if not requested:
        return []
    known = set(evaluable)
    if not known:
        if status == "not evaluable":
            return list(requested)
        return []
    return sorted(item for item in requested if item not in known)


def _format_beat_list(ordinals: list[int]) -> str:
    nums = sorted({int(item) for item in ordinals})
    if not nums:
        return ""
    runs: list[str] = []
    start = prev = nums[0]
    for value in nums[1:]:
        if value == prev + 1:
            prev = value
            continue
        runs.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = value
    runs.append(str(start) if start == prev else f"{start}-{prev}")
    return ", ".join(runs)


def _with_skipped(runs: str, skipped: list[int]) -> str:
    if not skipped:
        return runs
    return f"{runs}; {_format_beat_list(skipped)} not evaluable"


def _trim_text(text: str) -> str:
    return " ".join(str(text or "").split())


def _display_number(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return str(number)
    if abs(number) >= 1 and abs(number - round(number)) <= 1e-9:
        return str(int(round(number)))
    text = f"{number:.3g}"
    if "e" in text.lower():
        text = f"{number:.4f}".rstrip("0").rstrip(".")
    return text or "0"


def _format_input_value(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return _display_number(value)
    return value


def _feature_unit_from_case(case: dict[str, Any], feature_id: str) -> str:
    features = case_reads(case).get("features") or {}
    direct = features.get(feature_id)
    if isinstance(direct, dict) and direct.get("unit"):
        return str(direct["unit"])
    stem, _lead = split_feature_id(feature_id)
    for item in features.values():
        if not isinstance(item, dict):
            continue
        if str(item.get("id") or "") == feature_id or str(item.get("stem") or "") == stem:
            if item.get("unit"):
                return str(item["unit"])
    return unit_for_feature(feature_id)


def _threshold_for_feature(formula: str | None, feature_id: str, unit: str) -> tuple[str | None, float | None]:
    cutoffs = _expression_cutoffs(formula or "")
    if not cutoffs:
        return None, None
    stem, _lead = split_feature_id(feature_id)
    for name, op, cutoff in cutoffs:
        name_stem, _ = split_feature_id(name)
        if name == feature_id or name_stem == stem or stem.startswith(name) or name in feature_id:
            unit_s = f" {unit}" if unit else ""
            return f"{op} {_display_number(cutoff)}{unit_s}", float(cutoff)
    return None, None


def _closest_margin(values: list[float], cutoff: float, unit: str) -> str:
    closest = min(values, key=lambda item: abs(item - cutoff))
    margin = closest - cutoff
    unit_s = f" {unit}" if unit else ""
    return f"{_display_number(margin)}{unit_s}"


def _beat_input_summaries(
    case: dict[str, Any],
    row: dict[str, Any],
    ordinals: list[int],
) -> list[dict[str, Any]]:
    inputs_per_beat = row.get("inputs_per_beat") or {}
    by_feature: dict[str, list[float]] = defaultdict(list)
    wanted = set(ordinals)
    for key, extra in inputs_per_beat.items():
        try:
            beat = int(key)
        except (TypeError, ValueError):
            continue
        if beat not in wanted or not isinstance(extra, dict):
            continue
        for name, value in extra.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            by_feature[str(name)].append(float(value))
    formula = row.get("formula")
    summaries: list[dict[str, Any]] = []
    for feature, values in by_feature.items():
        unit = _feature_unit_from_case(case, feature)
        median = feature_display_value({"median": median_of(values)})
        summary: dict[str, Any] = {
            "feature": feature,
            "unit": unit,
            "min": _display_number(min(values)),
            "median": _display_number(median if median is not None else median_of(values)),
            "max": _display_number(max(values)),
            "n": len(values),
        }
        threshold, cutoff = _threshold_for_feature(formula if isinstance(formula, str) else None, feature, unit)
        if threshold:
            summary["threshold"] = threshold
            summary["margin"] = _closest_margin(values, cutoff if cutoff is not None else 0.0, unit)
        summaries.append(summary)
    summaries.sort(key=lambda item: str(item.get("feature") or ""))
    return summaries


def _patient_input_rows(case: dict[str, Any], scalars: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(scalars, dict) or not scalars:
        return []
    patient = case_reads(case).get("patient") or {}
    rows: list[dict[str, Any]] = []
    for name, value in scalars.items():
        field = str(name)
        meta = patient.get(field) if isinstance(patient.get(field), dict) else {}
        row: dict[str, Any] = {
            "id": field,
            "value": _format_input_value(value),
        }
        row.update(clinician_patient_status(case, field))
        description = str(meta.get("description") or meta.get("label") or "")
        if description:
            row["description"] = description
        rows.append(row)
    return rows


def _coerce_id_list(
    value: Any,
    *,
    field: str,
    empty_ok: bool = False,
) -> tuple[list[str] | None, str | None]:
    if value is None or value == "":
        return ([], None) if empty_ok else ([], f"at least one {field} id is required" if not empty_ok else None)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ([], None) if empty_ok else ([], f"at least one {field} id is required")
        if text.startswith("["):
            try:
                value = json.loads(text)
            except json.JSONDecodeError as exc:
                return None, f"{field} is not valid JSON: {exc}"
        else:
            return [text], None
    if isinstance(value, tuple):
        value = list(value)
    if not isinstance(value, list):
        return None, f"{field} must be a list of ids"
    names: list[str] = []
    for item in value:
        if isinstance(item, dict):
            name = str(item.get("id") or item.get("name") or "").strip()
        else:
            name = str(item or "").strip()
        if name:
            names.append(name)
    return names, None


def _coerce_leads(value: Any) -> tuple[list[str], str | None]:
    if value is None or value == "" or value == []:
        return [], None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return [], None
        if text.startswith("["):
            try:
                value = json.loads(text)
            except json.JSONDecodeError as exc:
                return [], f"leads is not valid JSON: {exc}"
        else:
            value = [part.strip() for part in text.split(",") if part.strip()]
    if not isinstance(value, list):
        return [], "leads must be a list of lead names"
    leads = [canonicalize_lead(str(item)) for item in value if str(item or "").strip()]
    return leads, None


def _parse_feature_range(
    case: dict[str, Any],
    spec: Any,
    window: list[int],
) -> tuple[str, list[int] | None, set[int] | None, str | None]:
    text = str(spec or "").strip() or BEATS_ALL
    lower = text.lower()
    if lower == BEATS_ALL:
        return "all", list(window), None, None
    if lower.startswith("windows:"):
        rest = text.split(":", 1)[1]
        canonical, err = parse_beat_spec(rest)
        if err or canonical is None:
            return "windows", None, None, err or "invalid windows range"
        from reasoning.report_model import parse_beats_spec

        indexes, parse_err = parse_beats_spec(canonical)
        if parse_err or indexes is None:
            return "windows", None, None, parse_err
        n_slots = len(case_reads(case).get("slots") or [])
        if n_slots <= 0:
            return "windows", None, None, "no cached slots"
        bad = sorted(item for item in indexes if item < 0 or item >= n_slots)
        if bad:
            return "windows", None, None, f"slot {bad[0]} is outside the cached slots"
        return "windows", list(window), set(indexes), None
    ordinals, err = expand_beat_spec(text, window)
    if err or ordinals is None:
        return "beats", None, None, err
    return "beats", ordinals, None, None


def _diagnosis_payload(
    case: dict[str, Any],
    diagnosis_id: str,
    *,
    ledger: dict[str, Any] | None = None,
    detail_mode: str | None = None,
    detail_ids: set[str] | None = None,
) -> dict[str, Any]:
    cand = candidate_row(case, diagnosis_id) or {}
    reads = case_reads(case)
    frozen = (reads.get("diagnoses") or {}).get(diagnosis_id) or {}
    eval_rules = (case.get("evaluability") or {}).get("rules") or {}
    rule_names = list(frozen.get("rules") or cand.get("rules") or [])
    window = window_ordinals(case)
    rule_rows = []
    analysable = 0
    wanted_ids = detail_ids or set()
    want_rules = detail_mode in {"full", "rules"}
    recording_fired_ids: list[str] = []
    has_recording = False
    has_beat = False
    for rule_id in rule_names:
        rule_id = str(rule_id)
        frozen_rule = (reads.get("rules") or {}).get(rule_id) or {}
        eval_row = eval_rules.get(rule_id) if isinstance(eval_rules.get(rule_id), dict) else {}
        evaluable = _int_list(
            frozen_rule.get("evaluable_ordinals") or eval_row.get("evaluable_ordinals") or []
        )
        count = int(frozen_rule.get("analysable_beats") or eval_row.get("analysable_beats") or len(evaluable) or 0)
        analysable = max(analysable, count)
        outputs = _outputs_from_frozen(frozen_rule)
        scope = _rule_scope(frozen_rule)
        satisfied = (
            frozen_rule.get("satisfied") if "satisfied" in frozen_rule else eval_row.get("satisfied")
        )
        status = _rule_fired_status(frozen_rule.get("status") or eval_row.get("status"), satisfied)
        skipped = _skipped_ordinals(window, evaluable, scope=scope, status=status)
        output_beats = {beat: value for beat, value in outputs.items() if beat not in set(skipped)}
        runs = format_output_runs(output_beats) if output_beats else _recording_run(frozen_rule)
        if scope == "recording":
            has_recording = True
            if status == "fired":
                recording_fired_ids.append(rule_id)
        else:
            has_beat = True
        row = {
            "ref": format_ref(SCHEME_RULE, rule_id, beats=BEATS_ALL),
            "scope": scope,
            "status": status,
            "output_runs": _with_skipped(runs, skipped),
        }
        if want_rules or _id_requested(wanted_ids, rule_id):
            row["formula"] = frozen_rule.get("formula")
            row["analysable_beats"] = count
            row["evaluable_ordinals"] = evaluable
            row["satisfied"] = satisfied
        rule_rows.append(row)
    if not rule_rows:
        analysable = int((case.get("evaluability") or {}).get("analysable_beats") or 0)
    missing = list(frozen.get("missing_patient") or [])
    preclose = frozen.get("preclose_reason") or cand.get("preclose_reason")
    if preclose is None and isinstance(ledger, dict):
        ledger_row = (ledger.get("rows") or {}).get(diagnosis_id) or {}
        preclose = ledger_row.get("preclose_reason")
    listed: list[dict[str, Any]] = []
    seen_qualifiers: set[str] = set()
    for item in _qualifier_inspect_rows(case, diagnosis_id):
        qid = str(item.get("id") or "").strip()
        if not qid or qid in seen_qualifiers:
            continue
        seen_qualifiers.add(qid)
        listed.append(item)
    math_status = candidate_math_status(case, diagnosis_id)
    payload: dict[str, Any] = {
        "math_status": math_status,
        "scope": _diagnosis_scope(
            cand,
            frozen,
            recording_fired_ids=recording_fired_ids,
            has_recording=has_recording,
            has_beat=has_beat,
            analysable=analysable,
        ),
        "rules": rule_rows,
    }
    if preclose:
        payload["preclose_reason"] = preclose
    if listed:
        payload["qualifiers"] = listed
    if not missing and math_status == MATH_STATUS_PENDING:
        missing = missing_patient_for_math(case, diagnosis_id)
    if missing:
        payload["missing_patient"] = missing
    return payload


def _rule_payload(
    row: dict[str, Any],
    eval_row: dict[str, Any],
    name: str,
    ordinals: list[int],
    beat_text: str,
    *,
    case: dict[str, Any],
    detail_mode: str | None = None,
    detail_ids: set[str] | None = None,
) -> dict[str, Any]:
    outputs = _outputs_from_frozen(row)
    inputs_per_beat = row.get("inputs_per_beat") or {}
    scalars = row.get("scalars") or {}
    recording = row.get("recording_output")
    scope = _rule_scope(row)
    satisfied = row.get("satisfied") if "satisfied" in row else eval_row.get("satisfied")
    status = _rule_fired_status(row.get("status") or eval_row.get("status"), satisfied)
    evaluable = _int_list(row.get("evaluable_ordinals") or eval_row.get("evaluable_ordinals") or [])
    skipped = _skipped_ordinals(ordinals, evaluable, scope=scope, status=status)
    skipped_set = set(skipped)
    selected_outputs = {
        beat: outputs[beat] for beat in ordinals if beat in outputs and beat not in skipped_set
    }
    usable = [beat for beat in ordinals if beat not in skipped_set]
    runs = format_output_runs(selected_outputs) if selected_outputs else _recording_run(row)
    payload: dict[str, Any] = {
        "id": name,
        "ref": format_ref(SCHEME_RULE, name, beats=beat_text),
        "formula": row.get("formula"),
        "status": status,
        "scope": scope,
        "output_runs": _with_skipped(runs, skipped),
        "beat_inputs": _beat_input_summaries(case, row, usable),
        "patient_inputs": _patient_input_rows(case, scalars),
    }
    if recording is not None and not selected_outputs:
        payload["output"] = recording
    want_beats = detail_mode == "beats" or detail_mode == "full" or name in (detail_ids or set())
    if want_beats:
        beats: list[dict[str, Any]] = []
        for beat in ordinals:
            inputs = {key: _format_input_value(value) for key, value in dict(scalars).items()}
            extra = inputs_per_beat.get(str(beat)) or inputs_per_beat.get(beat) or {}
            if isinstance(extra, dict):
                for key, value in extra.items():
                    inputs[key] = _format_input_value(value)
            beats.append(
                {
                    "ordinal": beat,
                    "output": selected_outputs.get(beat, outputs.get(beat)),
                    "inputs": inputs,
                }
            )
        payload["beats"] = beats
    return payload


def _recording_run(row: dict[str, Any]) -> str:
    recording = row.get("recording_output")
    if recording is None:
        return "no beats"
    rendered = json.dumps(recording) if not isinstance(recording, str) else recording
    if isinstance(recording, bool):
        rendered = "true" if recording else "false"
    return f"recording {rendered}"


def format_output_runs(outputs: dict[int, Any]) -> str:
    """Compact consecutive beat outputs: ``beats 0-7 true, 8 false``."""
    if not outputs:
        return "no beats"
    items = sorted(outputs.items())
    runs: list[tuple[int, int, Any]] = []
    start = prev_ord = items[0][0]
    prev_val = items[0][1]
    for ordinal, value in items[1:]:
        if ordinal == prev_ord + 1 and value == prev_val:
            prev_ord = ordinal
            continue
        runs.append((start, prev_ord, prev_val))
        start = prev_ord = ordinal
        prev_val = value
    runs.append((start, prev_ord, prev_val))
    parts = []
    for lo, hi, value in runs:
        span = str(lo) if lo == hi else f"{lo}-{hi}"
        parts.append(f"{span} {_render_run_value(value)}")
    return "beats " + ", ".join(parts)


def _render_run_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return json.dumps(value, default=str)


def _feature_lead_payload(
    case: dict[str, Any],
    row: dict[str, Any],
    *,
    name: str,
    beat_text: str,
    ordinals: list[int] | None,
    slot_filter: set[int] | None,
    range_kind: str,
) -> dict[str, Any]:
    stem = str(row.get("stem") or split_feature_id(str(row.get("id") or name))[0] or name)
    lead = row.get("lead")
    leads = [str(lead)] if lead else []
    values = _numeric_values(row.get("values") or {}, ordinals)
    stats = _stats(list(values.values()))
    payload: dict[str, Any] = {
        "lead": lead,
        "id": row.get("id"),
        "ref": format_ref(SCHEME_FEATURE, stem, beats=beat_text, leads=leads),
        "unit": row.get("unit") or "",
        "n": len(values),
    }
    if stats:
        payload.update(stats)
    trend = _feature_trend(
        case,
        row_id=str(row.get("id") or ""),
        ordinals=ordinals,
        slot_filter=slot_filter,
        range_kind=range_kind,
        stem=stem,
        lead=lead,
    )
    if trend:
        payload["trend"] = trend
    return payload


def _stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "min": float(min(values)),
        "max": float(max(values)),
        "mean": float(sum(values) / len(values)),
    }


def _feature_trend(
    case: dict[str, Any],
    *,
    row_id: str,
    ordinals: list[int] | None,
    slot_filter: set[int] | None,
    range_kind: str,
    stem: str,
    lead: Any,
) -> list[dict[str, Any]] | None:
    slots = case_reads(case).get("slots") or []
    if not isinstance(slots, list) or len(slots) < 2:
        return None
    leads = [str(lead)] if lead else []
    rows: list[dict[str, Any]] = []
    for item in slots:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("slot_index") or 0)
        except (TypeError, ValueError):
            index = 0
        if slot_filter is not None and index not in slot_filter:
            continue
        features = item.get("features") or {}
        feat = features.get(row_id) if isinstance(features, dict) else None
        if not isinstance(feat, dict):
            continue
        values = _numeric_values(feat.get("values") or {}, ordinals if range_kind == "beats" else None)
        if not values:
            continue
        stats = _stats(list(values.values())) or {}
        rows.append(
            {
                "slot_index": index,
                "n": len(values),
                "ref": format_ref(SCHEME_FEATURE, stem, beats=compact_ordinals(values), leads=leads),
                **stats,
            }
        )
    if len(rows) < 2 and range_kind != "windows":
        return None
    return rows or None


def _patient_field_payload(patient: dict[str, Any], name: str, *, present: bool) -> dict[str, Any]:
    row = patient.get(name) if isinstance(patient.get(name), dict) else {}
    payload = {
        "id": name,
        "ref": row.get("ref") or format_ref(SCHEME_PATIENT, name),
        "present": bool(row.get("present")) if row else present,
    }
    if row.get("present") or present:
        if "value" in row:
            payload["value"] = row.get("value")
    return payload


def _patient_field_with_status(case: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    payload.update(clinician_patient_status(case, str(payload.get("id") or "")))
    return payload


def _missing_how(case: dict[str, Any], diagnosis_id: str) -> str:
    reads = case_reads(case)
    dx_row = (reads.get("diagnoses") or {}).get(diagnosis_id) or {}
    eval_rules = (case.get("evaluability") or {}).get("rules") or {}
    for rule_id in dx_row.get("rules") or []:
        frozen = (reads.get("rules") or {}).get(rule_id) or {}
        eval_row = eval_rules.get(rule_id) if isinstance(eval_rules.get(rule_id), dict) else {}
        status = frozen.get("status") or eval_row.get("status")
        if status == "not_evaluable":
            return "becomes evaluable"
    return "would change the conclusion"


__all__ = [
    "format_output_runs",
    "inspect_diagnosis",
    "inspect_diagnosis_detail",
    "inspect_feature",
    "inspect_rule",
    "is_known_ref",
    "make_read_tools",
    "make_read_tools_from_case",
    "missing_info",
    "read_document",
    "read_patient",
]
