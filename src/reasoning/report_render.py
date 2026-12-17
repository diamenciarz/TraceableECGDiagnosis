"""Code-owned report sections and full report assembly (R7 / §2.8)."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import networkx as nx

from ecgpipeline.content_hash import NO_QRS_STATUS
from symptom_detection.delineation_cache import DELINEATION_MISSING_STATUS, delineation_is_non_evaluable
from reasoning.case_builder import (
    MATH_STATUS_PENDING,
    MATH_STATUS_UNKNOWN,
    MATH_STATUS_UNKNOWN_NO_RULE,
    candidate_math_status,
    missing_patient_for_math,
)
from reasoning.case_reads import case_reads, candidate_ids
from reasoning.embed_grammar import VALUE_EMBED, find_embeds, scan_markdown_refs, validate_embed
from reasoning.errors import tool_error
from reasoning.preclose import (
    NOTE_NOT_EVALUABLE,
    STATUS_ABSENT,
    STATUS_OPEN,
    STATUS_PRESENT,
    STATUS_UNDETERMINED,
)
from reasoning.report_measurements import (
    NOT_MEASURED,
    build_measurement_sections,
    feature_display_value,
)
from reasoning.report_wiki import (
    annotate_change_item,
    annotate_section_wiki,
    affected_result_nodes,
    entries_touching_changed_result,
    format_change_line,
    format_changed_result_heading,
    override_entry_changed_result,
    reached_result_nodes_for_entry,
    recorded_diagnosis_status,
    wiki_target_for_changed_result,
    with_beat_artifact_counts,
)
from reasoning.ledger_view import render_signal_check_lines
from reasoning.report_widgets import attach_widgets
from reasoning.resolve import resolve_ref
from reasoning.value_tokens import format_stored_number, render_value_attrs
from reasoning.run_overrides import (
    KIND_QUALIFIER,
    effect_for_entry,
    effective_entries,
)
from reasoning.run_state import EVIDENCE_ITEMS_KEY, LEDGER_ROWS_KEY
from reasoning.kb_attributes import (
    category_of,
    kb_display_enabled,
    node_attrs,
    seriousness_mark,
)

_LOG = logging.getLogger(__name__)

MODEL_SECTIONS = frozenset({"findings", "conclusion"})

REPORT_LAYOUT: tuple[tuple[str, str], ...] = (
    ("header_note", "Header note"),
    ("technical_quality", "Technical quality"),
    ("changes_during_review", "Changes made during review"),
    ("findings", "Findings"),
    ("conclusion", "Conclusion"),
    ("within_normal_limits", "Within normal limits"),
    ("measurements", "Measurements"),
    ("needs_confirmation", "Needs confirmation"),
    ("questions_for_doctor", "Questions for the doctor"),
    ("not_assessed", "Not assessed"),
    ("considered_excluded", "Considered and excluded"),
)

FINDINGS_CATEGORY_ORDER: tuple[tuple[str, str], ...] = (
    ("rhythm", "Rhythm and rate"),
    ("conduction_intervals", "Conduction and intervals"),
    ("axis", "Axis"),
    ("st_t", "ST-T and ischemia"),
    ("hypertrophy_other", "Hypertrophy and other"),
)

_FINDINGS_BUCKET: dict[str, str] = {
    "Rhythm and rate": "rhythm",
    "P and PR": "conduction_intervals",
    "QRS": "conduction_intervals",
    "QT and U": "conduction_intervals",
    "Axis": "axis",
    "ST-T": "st_t",
    "Other": "hypertrophy_other",
}

HEADER_NOTE = (
    "Automated ECG interpretation for physician review. "
    "Confirm clinically before acting on this report."
)
HEADER_FOLD_BODY = (
    "This system applies graph rules and measured features to candidate diagnoses. "
    "It can miss context outside the recording window, patient fields, or stored sources."
)

_EVIDENCE_RE = re.compile(r"\[E(\d+)\]")


def _candidate_labels(case: Mapping[str, Any]) -> dict[str, str]:
    labels: dict[str, str] = {}
    for item in case.get("candidates") or []:
        if not isinstance(item, dict):
            continue
        dx_id = str(item.get("id") or "").strip()
        if not dx_id:
            continue
        labels[dx_id] = str(item.get("label") or item.get("name") or dx_id)
    return labels


def _ledger_rows(ledger: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    rows = ledger.get(LEDGER_ROWS_KEY) if isinstance(ledger.get(LEDGER_ROWS_KEY), dict) else {}
    if not rows and isinstance(ledger.get("rows"), dict):
        rows = ledger.get("rows") or {}
    return {str(key): dict(value) for key, value in rows.items() if isinstance(value, dict)}


def _evidence_items(evidence: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    items = evidence.get(EVIDENCE_ITEMS_KEY) if isinstance(evidence.get(EVIDENCE_ITEMS_KEY), dict) else {}
    if not items and isinstance(evidence.get("items"), dict):
        items = evidence.get("items") or {}
    return {str(key): dict(value) for key, value in items.items() if isinstance(value, dict)}


def serious_diagnosis_ids(
    case: Mapping[str, Any],
    graph: nx.DiGraph | None,
    config: Mapping[str, Any] | None,
) -> set[str]:
    if kb_display_enabled(config):
        serious: set[str] = set()
        for dx_id in candidate_ids(case):
            attrs = node_attrs(graph, dx_id)
            if seriousness_mark(attrs, config):
                serious.add(dx_id)
        return serious
    configured: set[str] = set()
    if isinstance(config, Mapping):
        configured = {
            str(item).strip()
            for item in (config.get("serious_diagnoses") or [])
            if str(item).strip()
        }
    serious = set(configured)
    if graph is not None:
        for dx_id in candidate_ids(case):
            if dx_id not in graph:
                continue
            attrs = graph.nodes[dx_id]
            if isinstance(attrs, Mapping) and attrs.get("severity"):
                serious.add(dx_id)
    return serious


def format_evidence_preview(evidence_id: str, item: Mapping[str, Any]) -> str:
    resolved = item.get("resolved")
    chunks: list[str] = []
    if isinstance(resolved, list):
        for row in resolved:
            if isinstance(row, dict):
                chunks.append(_summarize_resolved(row))
    elif isinstance(resolved, dict):
        rules = resolved.get("rules")
        if isinstance(rules, list):
            for row in rules:
                if isinstance(row, dict):
                    chunks.append(_summarize_resolved(row))
        else:
            chunks.append(_summarize_resolved(resolved))
    summary = "; ".join(part for part in chunks if part) or str(item.get("claim") or "evidence")
    return f"[{evidence_id}: {summary}]"


def _summarize_resolved(row: Mapping[str, Any]) -> str:
    scheme = str(row.get("scheme") or "")
    if scheme == "feature":
        by_lead = row.get("by_lead") if isinstance(row.get("by_lead"), dict) else {}
        if by_lead:
            lead_name, stats = next(iter(by_lead.items()))
            lead_stats = stats if isinstance(stats, dict) else {}
            value = feature_display_value(lead_stats)
            unit = lead_stats.get("unit") or row.get("unit") or ""
            cutoff = row.get("cutoff")
            if value is not None and cutoff is not None:
                return f"{row.get('id')} {lead_name} = {value} {unit}, cut-off {cutoff}".strip()
        value = feature_display_value(row)
        unit = row.get("unit") or ""
        cutoff = row.get("cutoff")
        if value is not None and cutoff is not None:
            return f"{row.get('id')} = {value} {unit}, cut-off {cutoff}".strip()
    if scheme == "rule":
        return f"{row.get('id')} {row.get('status') or 'rule'} on {row.get('beats') or 'all'}"
    if scheme == "quote":
        return f"quote {row.get('id') or ''}".strip()
    if scheme == "patient":
        present = "present" if row.get("present") else "missing"
        return f"{row.get('id')} {present}"
    return str(row.get("ref") or row.get("id") or "")


def preview_model_markdown(
    markdown: str,
    *,
    case: Mapping[str, Any],
    evidence: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
) -> tuple[str, list[str]]:
    text = str(markdown or "")
    items = _evidence_items(evidence)
    unresolved: list[str] = []
    for match in sorted(_EVIDENCE_RE.finditer(text), key=lambda item: item.start(), reverse=True):
        eid = f"E{match.group(1)}"
        raw = match.group(0)
        item = items.get(eid)
        if not item or item.get("retired"):
            unresolved.append(eid)
            replacement = f"{raw} (missing)"
        else:
            replacement = format_evidence_preview(eid, item)
        text = text[: match.start()] + replacement + text[match.end() :]
    tokens = find_embeds(text)
    rebuilt = text
    offset = 0
    for token in tokens:
        err = validate_embed(token, case=case, config=config)
        if err:
            unresolved.append(token.raw)
            preview = f"{token.raw} (invalid)"
        else:
            preview = preview_embed(token, case=case)
        start = token.start + offset
        end = token.end + offset
        rebuilt = rebuilt[:start] + preview + rebuilt[end:]
        offset += len(preview) - (token.end - token.start)
    return rebuilt, unresolved


def preview_embed(token: Any, *, case: Mapping[str, Any]) -> str:
    if token.name == VALUE_EMBED:
        return _preview_value_embed(token, case=case)
    if token.name == "gauge":
        feature = str(token.attrs.get("feature") or "").strip()
        lead = str(token.attrs.get("lead") or "").strip()
        ref = f"feature:{feature}@all"
        if lead:
            ref = f"{ref}:{lead}"
        payload, err = resolve_ref(dict(case), ref)
        if err or payload is None:
            return f"{token.raw} ({NOT_MEASURED})"
        try:
            n = int(payload.get("n") or 0)
        except (TypeError, ValueError):
            n = 0
        if n <= 0:
            return f"{token.raw} ({NOT_MEASURED})"
        return f"{token.raw} [{_summarize_resolved(payload)}]"
    if token.name == "missing":
        dx = str(token.attrs.get("diagnosis") or "")
        return f"{token.raw} [{dx} missing inputs]"
    return token.raw


def _preview_value_embed(token: Any, *, case: Mapping[str, Any]) -> str:
    return render_value_attrs(token.attrs, case).text


def render_code_sections(
    *,
    case: Mapping[str, Any],
    ledger: Mapping[str, Any],
    evidence: Mapping[str, Any] | None = None,
    graph: nx.DiGraph | None = None,
    config: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | None = None,
    facts_before: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    evaluability = case.get("evaluability") if isinstance(case.get("evaluability"), dict) else {}
    try:
        beats = int(evaluability.get("analysable_beats") or 0)
    except (TypeError, ValueError):
        beats = 0
    delineation_status = str(evaluability.get("delineation_status") or "").strip()
    delineation_missing = delineation_is_non_evaluable(delineation_status)
    rows = _ledger_rows(ledger)
    labels = _candidate_labels(case)
    serious = serious_diagnosis_ids(case, graph, config)

    sections: dict[str, dict[str, Any]] = {}
    sections["header_note"] = {
        "owner": "code",
        "title": "Header note",
        "body": HEADER_NOTE,
        "folds": [
            {
                "id": "system_limits",
                "title": "System limits",
                "body": HEADER_FOLD_BODY,
                "open": False,
            }
        ],
    }

    if delineation_missing:
        tech_status = (
            NO_QRS_STATUS
            if delineation_status == NO_QRS_STATUS
            else DELINEATION_MISSING_STATUS
        )
        tech = (
            f"{tech_status}; "
            "beat-based criteria could not be checked."
        )
        if delineation_status == NO_QRS_STATUS:
            tech_fold = "No QRS was found, so beat-based criteria could not be checked."
        else:
            tech_fold = (
                "Delineation is missing for this window, so beat-based criteria "
                "could not be checked."
            )
        skip_not_assessed = True
    elif beats <= 0:
        tech = "The recording window cannot be interpreted (0 analysable beats)."
        tech_fold = "No beats in the selected window were suitable for rule evaluation."
        skip_not_assessed = True
    else:
        tech = f"{beats} analysable beats in the window."
        noisy = evaluability.get("noisy_leads") or []
        if noisy:
            tech += f" Noisy or missing leads: {', '.join(str(item) for item in noisy)}."
        tech_fold = "Per-lead quality detail is taken from delineation flags on each beat."
        skip_not_assessed = False
    sections["technical_quality"] = {
        "owner": "code",
        "title": "Technical quality",
        "body": tech,
        "folds": [{"id": "lead_quality", "title": "Lead quality", "body": tech_fold, "open": False}],
        "skip_to_not_assessed": skip_not_assessed,
    }

    sections["changes_during_review"] = render_changes_during_review(
        overrides,
        case=case,
        graph=graph,
        facts_before=facts_before,
    )

    absent_rows = [
        (dx_id, row)
        for dx_id, row in sorted(rows.items())
        if str(row.get("status") or "") == STATUS_ABSENT
    ]
    undetermined_rows = [
        (dx_id, row)
        for dx_id, row in sorted(rows.items())
        if str(row.get("status") or "") == STATUS_UNDETERMINED
    ]
    undetermined_rows.extend(
        (dx_id, row)
        for dx_id, row in sorted(rows.items())
        if str(row.get("status") or "") == STATUS_OPEN
        and candidate_math_status(case, dx_id) in {MATH_STATUS_UNKNOWN, MATH_STATUS_UNKNOWN_NO_RULE}
    )

    if beats > 0:
        wnl, measurements = build_measurement_sections(
            case,
            beats=beats,
            entries=list((overrides or {}).get("entries") or []),
        )
        sections["within_normal_limits"] = wnl
        sections["measurements"] = measurements

    from reasoning.context_notes import linked_notes, note_by_id
    from reasoning.mapped_context import confirmation_note_ids, mapped_context_only

    confirmation_rows: list[tuple[str, dict[str, Any]]] = []
    plain_undetermined: list[tuple[str, dict[str, Any]]] = []
    for dx_id, row in undetermined_rows:
        if mapped_context_only(case):
            notes = [note_by_id(case, note_id) for note_id in confirmation_note_ids(case, dx_id, graph)]
            notes = [note for note in notes if note]
        else:
            notes = linked_notes(case, dx_id, graph)
        if notes:
            confirmation_rows.append((dx_id, row))
        else:
            plain_undetermined.append((dx_id, row))
    sections["needs_confirmation"] = _needs_confirmation_section(
        confirmation_rows,
        case,
        labels,
        serious,
        graph,
    )
    # STA-495 design: no targeted question exists before the ECG. The list is built
    # only from the post-delineation, post-rules case state, never from mapping alone.
    questions = (
        []
        if delineation_missing or not _rules_pass_done(case, beats)
        else _questions_for_doctor(rows, case, labels, graph)
    )
    if questions:
        sections["questions_for_doctor"] = {
            "owner": "code",
            "title": "Questions for the doctor",
            "body": "\n".join(
                f"[{item['relevance']}] {item['question']} (would unlock {_unlock_list(item)})"
                for item in questions
            ),
            "items": questions,
        }
    not_assessed_lines: list[str] = []
    not_assessed_items: list[dict[str, Any]] = []
    for dx_id, row in plain_undetermined:
        label = labels.get(dx_id, dx_id)
        reason = not_assessed_reason(dx_id, row, case, evidence)
        prefix = "[serious] " if dx_id in serious else ""
        not_assessed_lines.append(f"{prefix}{label} not assessed: {reason}")
        missing = _filled_missing_fields(dx_id, row, case)
        not_assessed_items.append(
            {
                "diagnosis": dx_id,
                "label": label,
                "reason": reason,
                "serious": dx_id in serious,
                "missing_fields": missing,
                "fields_collapsed": True,
            }
        )
    sections["not_assessed"] = {
        "owner": "code",
        "title": "Not assessed",
        "folded": True,
        "foldable": True,
        "fields_collapsed": True,
        "body": "; ".join(not_assessed_lines) if not_assessed_lines else "None.",
        "items": not_assessed_items,
        "folds": [
            {
                "id": f"not_assessed_{dx_id}",
                "title": labels.get(dx_id, dx_id),
                "body": _not_assessed_fold_body(dx_id, row, case, evidence),
                "open": False,
                "fields_collapsed": True,
            }
            for dx_id, row in plain_undetermined
        ],
    }

    ruled_out_count = len(absent_rows)
    sections["considered_excluded"] = {
        "owner": "code",
        "title": "Considered and excluded",
        "body": f"{ruled_out_count} ruled out" if ruled_out_count else "None ruled out.",
        "folds": [
            {
                "id": "ruled_out_by_category",
                "title": "Ruled-out diagnoses",
                "body": _ruled_out_fold(
                    absent_rows,
                    labels,
                    case=case,
                    evidence=evidence or {},
                    graph=graph,
                    config=config,
                ),
                "open": False,
            }
        ],
    }
    from reasoning.mapped_context import mapped_context_only as _mapped_only

    if _mapped_only(case):
        sections["other_context"] = _other_context_section(case, evidence or {}, ledger, graph)
    return sections


def _rules_pass_done(case: Mapping[str, Any], beats: int) -> bool:
    """True once delineation produced beats and the rule-only pass left rule results on the case."""
    evaluability = case.get("evaluability") if isinstance(case.get("evaluability"), dict) else {}
    rules = evaluability.get("rules") if isinstance(evaluability.get("rules"), dict) else {}
    return beats > 0 and bool(rules)


def _unlock_list(item: Mapping[str, Any]) -> str:
    return ", ".join(d["diagnosis_label"] for d in item["diagnoses"])


def _fired_rules(case: Mapping[str, Any]) -> list[str]:
    evaluability = case.get("evaluability") if isinstance(case.get("evaluability"), dict) else {}
    rules = evaluability.get("rules") if isinstance(evaluability.get("rules"), dict) else {}
    return sorted(
        str(name)
        for name, meta in rules.items()
        if isinstance(meta, dict) and str(meta.get("status") or "") == "fired"
    )


def _question_text(field: str, graph: Any) -> str:
    label = field.replace("_", " ")
    try:
        label = str(graph.nodes[field].get("label") or label) if graph is not None and field in graph else label
    except Exception:
        pass
    label = label.strip()
    return label if label.endswith("?") else f"{label}?"


_POSTMORTEM = re.compile(r"autops|post[-_ ]?mortem|necropsy", re.I)


def _answerable_for_living_patient(field: str, graph: Any) -> bool:
    """False for a criterion that only exists after death (autopsy / post-mortem).

    Judged on the leaf's own id, Name and label only. The description is never
    matched: living-patient leaves mention "autopsy" there as one way to confirm.
    """
    parts = [field]
    try:
        if graph is not None and field in graph:
            data = graph.nodes[field]
            parts += [str(data.get(key) or "") for key in ("Name", "name", "label")]
    except Exception:
        pass
    return not _POSTMORTEM.search(" ".join(parts))


def _questions_for_doctor(
    rows: Mapping[str, Mapping[str, Any]],
    case: Mapping[str, Any],
    labels: Mapping[str, str],
    graph: Any,
) -> list[dict[str, Any]]:
    """One question per missing Patient input, listing the diagnoses it would unlock.

    Relevance is code, not a prompt. Per diagnosis it is **high** if and only if
    the askable missing Patient inputs are the pending diagnosis's only unmet
    requirements, whatever their count: every ECG-dependent rule feeding its
    pending rules is already satisfied; otherwise **normal**. A merged question
    is **high** if any diagnosis it unlocks is high. Post-mortem / autopsy
    criteria cannot be answered for a living patient and are never asked.
    The question's identity is its ``field``, the key an answers JSON uses.
    """
    by_field: dict[str, dict[str, Any]] = {}
    fired = _fired_rules(case)
    for dx_id, row in sorted(rows.items()):
        if str(row.get("status") or "") in {STATUS_ABSENT, STATUS_PRESENT}:
            continue
        if candidate_math_status(case, dx_id) != MATH_STATUS_PENDING:
            continue
        fields = [
            f
            for f in dict.fromkeys(_filled_missing_fields(dx_id, row, case))
            if _answerable_for_living_patient(f, graph)
        ]
        only_patient_unmet = bool(fields) and not _unmet_ecg_side_rules(dx_id, case, graph)
        relevance = "high" if only_patient_unmet else "normal"
        for field in fields:
            item = by_field.setdefault(
                field,
                {
                    "field": field,
                    "question": _question_text(field, graph),
                    "relevance": "normal",
                    "diagnoses": [],
                    "basis_fired_rules": fired,
                },
            )
            item["diagnoses"].append(
                {"diagnosis": dx_id, "diagnosis_label": labels.get(dx_id, dx_id), "relevance": relevance}
            )
            if relevance == "high":
                item["relevance"] = "high"
    out = list(by_field.values())
    out.sort(key=lambda item: (item["relevance"] != "high", item["field"]))
    return out


def _unmet_ecg_side_rules(dx_id: str, case: Mapping[str, Any], graph: Any) -> list[str]:
    """ECG-dependent rules upstream of a diagnosis's pending rules that are not satisfied.

    Reads the engine's evaluated rule state (``evaluability.rules``) over the
    graph ancestry of the diagnosis's rules. Rules that wait on a missing Patient
    input are the Patient side, not the ECG side, and are skipped.
    """
    evaluability = case.get("evaluability") if isinstance(case.get("evaluability"), dict) else {}
    evaluated = evaluability.get("rules") if isinstance(evaluability.get("rules"), dict) else {}
    start: list[str] = []
    for item in case.get("candidates") or []:
        if isinstance(item, dict) and str(item.get("id") or item.get("diagnosis") or "").strip() == dx_id:
            start = [str(n).strip() for n in (item.get("rules") or []) if str(n).strip()]
            break
    upstream: set[str] = set(start)
    if graph is not None:
        for name in start:
            if name in graph:
                upstream |= set(nx.ancestors(graph, name))
    unmet: list[str] = []
    for name in sorted(upstream):
        meta = evaluated.get(name)
        if not isinstance(meta, dict) or not meta.get("ecg_dependent"):
            continue
        if meta.get("missing_patient") or meta.get("satisfied"):
            continue
        unmet.append(name)
    return unmet


def _filled_missing_fields(
    dx_id: str,
    row: Mapping[str, Any],
    case: Mapping[str, Any],
) -> list[str]:
    missing = [str(name).strip() for name in (row.get("missing_fields") or []) if str(name).strip()]
    if missing:
        return missing
    return missing_patient_for_math(case, dx_id)


def _other_context_section(
    case: Mapping[str, Any],
    evidence: Mapping[str, Any],
    ledger: Mapping[str, Any],
    graph: Any,
) -> dict[str, Any]:
    """Included items no other section shows. Quotes stay in the fold, not the body."""
    from reasoning.context_notes import render_note
    from reasoning.mapped_context import other_context_notes

    notes = other_context_notes(case, evidence=evidence, ledger=ledger, graph=graph)
    return {
        "owner": "code",
        "title": "Other context from documents",
        "folded": True,
        "foldable": True,
        "body": "",
        "folds": [
            {
                "id": f"other_context_{note.get('note_id')}",
                "title": str(note.get("note_id") or "item"),
                "body": str(note.get("text") or ""),
                "open": False,
                "notes": [render_note(note)],
            }
            for note in notes
        ],
    }


def _needs_confirmation_section(
    rows: list[tuple[str, dict[str, Any]]],
    case: Mapping[str, Any],
    labels: Mapping[str, str],
    serious: set[str],
    graph: Any,
) -> dict[str, Any]:
    from reasoning.context_notes import linked_notes, note_by_id, render_note
    from reasoning.mapped_context import confirmation_note_ids, mapped_context_only

    deferred = _deferred_subjects(case)
    items: list[dict[str, Any]] = []
    for dx_id, row in rows:
        if mapped_context_only(case):
            source = [note_by_id(case, note_id) for note_id in confirmation_note_ids(case, dx_id, graph)]
            source = [note for note in source if note]
        else:
            source = linked_notes(case, dx_id, graph)
        notes = [render_note(note) for note in source]
        step = str(row.get("next_step") or "").strip()
        missing = _filled_missing_fields(dx_id, row, case)
        citations = [f"note:{note.get('note_id')}" for note in notes if note.get("note_id")]
        items.append(
            {
                "diagnosis": dx_id,
                "label": labels.get(dx_id, dx_id),
                "serious": dx_id in serious,
                "notes": notes,
                "note_citations": citations,
                "next_step": step,
                "missing_fields": missing,
                "deferred": any(name in deferred for name in missing) or bool(row.get("deferred")),
                "widgets": True,
            }
        )
    lines = [
        f"{item['label']}: {item['next_step'] or 'needs confirmation'}"
        for item in items
    ]
    return {
        "owner": "code",
        "title": "Needs confirmation",
        "folded": False,
        "foldable": True,
        "body": "; ".join(lines) if lines else "None.",
        "items": items,
        "folds": [
            {
                "id": f"needs_confirmation_{item['diagnosis']}",
                "title": item["label"],
                "body": item["next_step"] or "Needs confirmation.",
                "open": True,
                "notes": item["notes"],
            }
            for item in items
        ],
    }


def _deferred_subjects(case: Mapping[str, Any]) -> set[str]:
    found: set[str] = set()
    raw = case.get("deferred_items")
    if not isinstance(raw, list):
        evaluability = case.get("evaluability") if isinstance(case.get("evaluability"), dict) else {}
        raw = evaluability.get("deferred_items") if isinstance(evaluability, dict) else []
    if not isinstance(raw, list):
        return found
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        for key in ("node_name", "subject_key", "field"):
            text = str(item.get(key) or "").strip()
            if text:
                found.add(text)
    return found


def lead_undetermined_reason(
    row: Mapping[str, Any],
    evidence: Mapping[str, Any] | None,
) -> str:
    """``undetermined: <reason>`` for a row the lead closed as undetermined, else "".

    Code-closed rows (the engine found nothing evaluable) keep ``not evaluable``.
    The reason is the lead's own evidence claims for the row.
    """
    if str(row.get("status") or "") != STATUS_UNDETERMINED or str(row.get("decided_by") or "") != "agent":
        return ""
    items = _evidence_items(evidence or {})
    claims: list[str] = []
    for eid in row.get("evidence_ids") or []:
        item = items.get(str(eid)) or {}
        if item.get("retired"):
            continue
        claim = str(item.get("claim") or "").strip()
        if claim and claim not in claims:
            claims.append(claim)
    return "undetermined: " + ("; ".join(claims) if claims else "decided by the lead, no reason recorded")


def not_assessed_reason(
    dx_id: str,
    row: Mapping[str, Any],
    case: Mapping[str, Any],
    evidence: Mapping[str, Any] | None = None,
) -> str:
    """Clinician-facing Not assessed line, including unresolved mapping conflicts."""
    conflict = unresolved_conflict_reason(dx_id, row, case)
    if conflict:
        return conflict
    decided = lead_undetermined_reason(row, evidence)
    if decided:
        return decided
    return str(row.get("note") or NOTE_NOT_EVALUABLE).strip() or NOTE_NOT_EVALUABLE


def unresolved_conflict_reason(
    dx_id: str,
    row: Mapping[str, Any],
    case: Mapping[str, Any],
) -> str:
    """Reason when a pending diagnosis hinges on an unresolved mapping conflict."""
    evaluability = case.get("evaluability") if isinstance(case.get("evaluability"), dict) else {}
    conflicts = [
        item
        for item in (evaluability.get("unresolved_patient_conflicts") or [])
        if isinstance(item, Mapping)
    ]
    if not conflicts:
        return ""
    missing = [
        str(name).strip()
        for name in (row.get("missing_fields") or [])
        if str(name).strip()
    ]
    if not missing:
        missing = missing_patient_for_math(case, dx_id)
    wanted = {name.lower() for name in missing}
    matched = []
    for conflict in conflicts:
        name = str(conflict.get("node_name") or conflict.get("subject_key") or "").strip()
        if name and name.lower() in wanted:
            matched.append(conflict)
    if not matched:
        return ""
    return "; ".join(_format_unresolved_conflict(item) for item in matched)


def _format_unresolved_conflict(conflict: Mapping[str, Any]) -> str:
    label = str(conflict.get("label") or conflict.get("node_name") or "value").strip()
    values = [item for item in (conflict.get("values") or []) if item is not None]
    unit = str(conflict.get("unit") or "").strip()
    if len(values) >= 2:
        span = " vs ".join(str(item) for item in values)
        if unit:
            span = f"{span} {unit}"
        return f"depends on unresolved conflict {label} ({span})"
    return f"depends on unresolved conflict {label}"


def _not_assessed_fold_body(
    _dx_id: str,
    row: Mapping[str, Any],
    case: Mapping[str, Any],
    evidence: Mapping[str, Any] | None = None,
) -> str:
    conflict = unresolved_conflict_reason(_dx_id, row, case)
    if conflict:
        return conflict
    decided = lead_undetermined_reason(row, evidence)
    if decided:
        return decided
    missing = _filled_missing_fields(_dx_id, row, case)
    if missing:
        return "Missing inputs: " + ", ".join(missing)
    reads = case_reads(case)
    rules = reads.get("rules") or {}
    rule_lines = []
    for rule_id, payload in rules.items():
        if not isinstance(payload, dict):
            continue
        diagnoses = payload.get("resulting_diagnoses") or payload.get("diagnoses") or []
        if _dx_id in diagnoses:
            rule_lines.append(f"{rule_id}: {payload.get('status') or 'unknown'}")
    if rule_lines:
        return "; ".join(rule_lines)
    return str(row.get("note") or NOTE_NOT_EVALUABLE)


_FEATURE_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("heart_rate", "Rhythm and rate"),
    ("hr_min", "Rhythm and rate"),
    ("hr_max", "Rhythm and rate"),
    ("pr_interval", "P and PR"),
    ("p_amplitude", "P and PR"),
    ("qrs_axis", "Axis"),
    ("axis", "Axis"),
    ("qrs_duration", "QRS"),
    ("r_amplitude", "QRS"),
    ("s_amplitude", "QRS"),
    ("st_deviation", "ST-T"),
    ("t_amplitude", "ST-T"),
    ("qt_interval", "QT and U"),
    ("qtc", "QT and U"),
    ("jt_interval", "QT and U"),
)

_DX_NAME_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("stemi", "ST-T"),
    ("ischemia", "ST-T"),
    ("bundle_branch", "QRS"),
    ("rbbb", "QRS"),
    ("lbbb", "QRS"),
    ("qt", "QT and U"),
    ("av_block", "P and PR"),
    ("axis", "Axis"),
    ("tachycardia", "Rhythm and rate"),
    ("bradycardia", "Rhythm and rate"),
    ("fibrillation", "Rhythm and rate"),
)


def diagnosis_category(
    dx_id: str,
    *,
    graph: nx.DiGraph | None = None,
    case: Mapping[str, Any] | None = None,
    evidence_item: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
) -> str:
    if kb_display_enabled(config):
        title = category_of(node_attrs(graph, dx_id), config)
        if title:
            return title
        _LOG.info("kb category missing for node %s", dx_id)
        return "Other"
    if graph is not None and dx_id in graph:
        attrs = graph.nodes[dx_id]
        if isinstance(attrs, Mapping):
            for key in ("category", "group", "family"):
                text = str(attrs.get(key) or "").strip()
                if text:
                    return text
    needle = dx_id.lower()
    for token, title in _DX_NAME_CATEGORIES:
        if token in needle:
            return title
    feature_names: list[str] = []
    if isinstance(evidence_item, Mapping):
        resolved = evidence_item.get("resolved") if isinstance(evidence_item.get("resolved"), dict) else {}
        for sample in resolved.get("deciding_values") or []:
            if isinstance(sample, dict) and sample.get("feature"):
                feature_names.append(str(sample["feature"]))
        for ref in evidence_item.get("refs") or []:
            text = str(ref or "")
            if text.startswith("feature:"):
                feature_names.append(text.split(":", 1)[1].split("@", 1)[0])
    reads = case_reads(case)
    dx_row = (reads.get("diagnoses") or {}).get(dx_id) if isinstance(reads.get("diagnoses"), dict) else {}
    for rule_id in (dx_row or {}).get("rules") or []:
        rule = (reads.get("rules") or {}).get(rule_id) or {}
        formula = str(rule.get("formula") or "")
        if formula:
            feature_names.append(formula)
        for name in (rule.get("diagnoses") or []):
            if name:
                feature_names.append(str(name))
    blob = " ".join(feature_names).lower()
    for token, title in _FEATURE_CATEGORIES:
        if token in blob:
            return title
    return "Other"


def findings_report_bucket(
    dx_id: str,
    *,
    graph: nx.DiGraph | None = None,
    case: Mapping[str, Any] | None = None,
    evidence_item: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
) -> str:
    title = diagnosis_category(
        dx_id,
        graph=graph,
        case=case,
        evidence_item=evidence_item,
        config=config,
    )
    return _FINDINGS_BUCKET.get(title, "hypertrophy_other")


def report_section_title(section_id: str) -> str:
    for key, title in REPORT_LAYOUT:
        if key == section_id:
            return title
    return section_id.replace("_", " ").title()


def _qualifier_judge_fold(case: Mapping[str, Any]) -> dict[str, Any] | None:
    """Failed and undetermined qualifier judges, listed with their counts (spec item 6)."""
    from reasoning.qualifier_eval import OUTCOME_UNDETERMINED, facts_from_case, fact_outcome
    from reasoning.qualifier_judge import SOURCE_JUDGED, judge_counts

    facts = facts_from_case(case) or {}
    counts = judge_counts(facts)
    if not counts["judges_failed"] and not counts["judges_undetermined"]:
        return None
    lines: list[str] = []
    for qid in sorted(facts):
        row = facts[qid]
        if row.get("source") != SOURCE_JUDGED:
            continue
        failed = bool(row.get("failed"))
        if not failed and fact_outcome(row) != OUTCOME_UNDETERMINED:
            continue
        kind = "failed" if failed else "undetermined"
        detail = str(row.get("error") or "").strip() if failed else ""
        detail = detail or str(row.get("reason") or "").strip()
        lines.append(f"- {qid}: {kind}" + (f" ({detail})" if detail else ""))
    heading = f"Qualifier judges: {counts['judges_failed']} failed, {counts['judges_undetermined']} undetermined"
    return {
        "id": "qualifier_judges",
        "title": heading,
        "body": "\n".join([heading, *lines]),
        "open": True,
        "counts": counts,
    }


def render_changes_during_review(
    overrides: Mapping[str, Any] | None,
    *,
    case: Mapping[str, Any] | None = None,
    graph: nx.DiGraph | None = None,
    facts_before: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    del facts_before
    payload = case if isinstance(case, Mapping) else {}
    effects = list((overrides or {}).get("effects") or []) if isinstance(overrides, Mapping) else []
    entries = effective_entries((overrides or {}).get("entries") or [])
    annotated: list[dict[str, Any]] = []
    for raw in entries:
        item = dict(raw)
        effect = effect_for_entry(str(item.get("id") or ""), effects)
        with_beat_artifact_counts(item, effect)
        reached = reached_result_nodes_for_entry(
            item, effects=effects, case=payload, graph=graph
        )
        flag = override_entry_changed_result(
            item,
            case=payload,
            graph=graph,
            effects=effects,
        )
        if flag is not None:
            item["changed_result"] = flag
        if reached:
            item["affected"] = list(reached)
        if str(item.get("kind") or "") == KIND_QUALIFIER and effect is not None:
            old_status, new_status = recorded_diagnosis_status(item, effect)
            if old_status is not None or new_status is not None:
                item["old"] = old_status
                item["new"] = new_status
        row = annotate_change_item(item, case=payload, graph=graph, effects=effects)
        annotated.append(row)
    primary = [row for row in annotated if row.get("changed_result") is True]
    other = [row for row in annotated if row.get("changed_result") is not True]
    result_groups: list[dict[str, Any]] = []
    body_parts: list[str] = []
    for effect in effects:
        if not isinstance(effect, Mapping):
            continue
        for node in affected_result_nodes(effect):
            if any(group.get("node") == node for group in result_groups):
                continue
            members = entries_touching_changed_result(
                annotated, node, effects=effects, case=payload, graph=graph
            )
            heading = format_changed_result_heading(
                node, case=payload, graph=graph, effect=effect
            )
            wiki = wiki_target_for_changed_result(
                node, case=payload, graph=graph, effect=effect
            )
            group: dict[str, Any] = {"node": node, "title": heading, "items": members}
            if wiki:
                group["wiki"] = wiki
                group["wiki_targets"] = [wiki]
            result_groups.append(group)
            lines = [f"- {format_change_line(item)}" for item in members]
            body_parts.append("\n".join([heading, *lines]) if lines else heading)
    if not body_parts and not other:
        body = "No changes during review."
    elif not body_parts:
        body = "No changes during review that altered a result."
    else:
        body = "\n\n".join(body_parts)
    edits = payload.get("review_edits") if isinstance(payload.get("review_edits"), list) else []
    edit_lines = []
    for item in edits:
        if not isinstance(item, Mapping):
            continue
        label = str(item.get("label") or item.get("name") or "value")
        edit_lines.append(f"- {label}: {item.get('value')}")
    if edit_lines:
        extra = "Clinician entries:\n" + "\n".join(edit_lines)
        body = extra if body.startswith("No changes") else f"{body}\n\n{extra}"
    folds: list[dict[str, Any]] = []
    if other:
        other_lines = [format_change_line(item) for item in other]
        folds.append(
            {
                "id": "other_recorded_corrections",
                "title": "Other recorded corrections",
                "body": "\n".join(f"- {line}" for line in other_lines),
                "open": False,
                "items": other,
            }
        )
    judge_fold = _qualifier_judge_fold(payload)
    if judge_fold is not None:
        folds.append(judge_fold)
    signal_lines = render_signal_check_lines(overrides)
    if signal_lines:
        flags = [dict(item) for item in ((overrides or {}).get("flags") or []) if isinstance(item, Mapping)]
        folds.insert(
            0,
            {
                "id": "signal_check_flags",
                "title": "Signal check",
                "body": "\n".join(signal_lines),
                "open": bool(flags),
                "items": flags,
            },
        )
    return {
        "owner": "code",
        "title": report_section_title("changes_during_review"),
        "body": body,
        "items": primary if primary else annotated if not other else [],
        "result_groups": result_groups,
        "folds": folds,
    }


def _excluded_line(
    dx_id: str,
    row: Mapping[str, Any],
    *,
    label: str,
    case: Mapping[str, Any],
    evidence: Mapping[str, Any],
) -> str:
    items = _evidence_items(evidence)
    eids = [str(eid) for eid in (row.get("evidence_ids") or []) if str(eid).strip()]
    criterion = ""
    beats = ""
    value_text = ""
    for eid in eids:
        item = items.get(eid) or {}
        resolved = item.get("resolved") if isinstance(item.get("resolved"), dict) else {}
        samples = resolved.get("deciding_values") if isinstance(resolved.get("deciding_values"), list) else []
        rules = resolved.get("rules") if isinstance(resolved.get("rules"), dict) else {}
        if samples:
            sample = samples[0] if isinstance(samples[0], dict) else {}
            feature = str(sample.get("feature") or "")
            op = str(sample.get("op") or "")
            cutoff = sample.get("cutoff")
            value = sample.get("value")
            beat = sample.get("beat")
            if feature and op and cutoff is not None:
                criterion = f"{feature} {op} {cutoff:g}" if isinstance(cutoff, (int, float)) else f"{feature} {op} {cutoff}"
            if value is not None and cutoff is not None:
                value_text = (
                    f"{feature} = {value:g} vs cut-off {cutoff:g}"
                    if isinstance(value, (int, float)) and isinstance(cutoff, (int, float))
                    else f"{feature} = {value} vs cut-off {cutoff}"
                )
            if beat is not None:
                beats = f"beat {beat}"
        if not beats:
            for meta in rules.values():
                if not isinstance(meta, dict):
                    continue
                ordinals = meta.get("evaluable_ordinals") or []
                if ordinals:
                    beats = f"beats {compact_span(ordinals)}"
                    break
                count = meta.get("analysable_beats")
                if count:
                    beats = f"{count} beats"
                    break
        if not criterion:
            reads = case_reads(case)
            for rule_id in rules:
                formula = str(((reads.get("rules") or {}).get(rule_id) or {}).get("formula") or "")
                if formula:
                    criterion = formula
                    break
        if criterion or value_text:
            break
    if not criterion:
        criterion = str(row.get("note") or "ruled out")
    parts = [label]
    if criterion:
        parts.append(criterion)
    if beats:
        parts.append(beats)
    if value_text:
        parts.append(value_text)
    return " — ".join(parts[:1] + ["; ".join(parts[1:])]) if len(parts) > 1 else label


def compact_span(ordinals: list[Any]) -> str:
    nums: list[int] = []
    for item in ordinals:
        try:
            nums.append(int(item))
        except (TypeError, ValueError):
            continue
    nums = sorted(set(nums))
    if not nums:
        return ""
    if nums[0] == nums[-1]:
        return str(nums[0])
    return f"{nums[0]}-{nums[-1]}"


def _ruled_out_fold(
    absent_rows: list[tuple[str, dict[str, Any]]],
    labels: dict[str, str],
    *,
    case: Mapping[str, Any],
    evidence: Mapping[str, Any],
    graph: nx.DiGraph | None = None,
    config: Mapping[str, Any] | None = None,
) -> str:
    if not absent_rows:
        return "No diagnoses were ruled out."
    items = _evidence_items(evidence)
    grouped: dict[str, list[str]] = defaultdict(list)
    for dx_id, row in absent_rows:
        first_item = None
        for eid in row.get("evidence_ids") or []:
            candidate = items.get(str(eid))
            if isinstance(candidate, dict):
                first_item = candidate
                break
        category = diagnosis_category(
            dx_id,
            graph=graph,
            case=case,
            evidence_item=first_item,
            config=config,
        )
        grouped[category].append(
            _excluded_line(
                dx_id,
                row,
                label=labels.get(dx_id, dx_id),
                case=case,
                evidence=evidence,
            )
        )
    blocks: list[str] = []
    for category in sorted(grouped):
        blocks.append(f"{category}")
        for line in grouped[category]:
            blocks.append(f"- {line}")
    return "\n".join(blocks)


def _candidate_math_status(case: Mapping[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in case.get("candidates") or []:
        if not isinstance(item, dict):
            continue
        dx_id = str(item.get("id") or item.get("diagnosis") or "").strip()
        if dx_id:
            out[dx_id] = candidate_math_status(case, dx_id)
    return out


def build_ledger_fallback_markdown(
    *,
    case: Mapping[str, Any],
    ledger: Mapping[str, Any],
    fallback_reason: str,
    include_evidence_ids: bool = False,
) -> tuple[str, str]:
    """Model-owned sections for the ledger-only fallback (§2.11).

    Evidence ids on present rows are cost-limit only (STA-309). Open ledger
    rows are always listed. Turn-cap and no-submit fallbacks keep the V5/V6
    present-row line.
    """
    rows = _ledger_rows(ledger)
    labels = _candidate_labels(case)
    math = _candidate_math_status(case)
    present_lines: list[str] = []
    open_lines: list[str] = []
    for dx_id in sorted(rows):
        row = rows.get(dx_id) or {}
        status = str(row.get("status") or STATUS_OPEN)
        label = labels.get(dx_id, dx_id)
        if status == STATUS_PRESENT:
            evidence_bit = ""
            if include_evidence_ids:
                eids = [str(eid).strip() for eid in (row.get("evidence_ids") or []) if str(eid).strip()]
                evidence_bit = (
                    f"; evidence {', '.join(f'[{eid}]' for eid in eids)}" if eids else ""
                )
            present_lines.append(f"- [[{dx_id}]] ({label}){evidence_bit}")
        elif status == STATUS_OPEN:
            note = str(row.get("note") or "").strip()
            extra = f"; {note}" if note else ""
            math_status = math.get(dx_id, "?")
            if math_status == MATH_STATUS_PENDING:
                missing = missing_patient_for_math(case, dx_id)
                pending = f" (missing {', '.join(missing)})" if missing else " (not decided)"
                extra = f"{pending}{extra}"
            open_lines.append(
                f"- {label} ([[{dx_id}]]): ledger open, math={math_status}{extra}"
            )
    findings = (
        "**Incomplete report (automated fallback).** "
        f"The run ended without `submit_report` ({fallback_reason}). "
        "Code assembled Findings and Conclusion from the diagnosis ledger."
    )
    conclusion_parts = [
        "**Incomplete automated conclusion.** Present ledger rows:",
    ]
    if present_lines:
        conclusion_parts.extend(present_lines)
    else:
        conclusion_parts.append("- none")
    conclusion_parts.append("")
    conclusion_parts.append("Still-open rows (math status):")
    if open_lines:
        conclusion_parts.extend(open_lines)
    else:
        conclusion_parts.append("- none")
    return findings, "\n".join(conclusion_parts)


def _quote_excerpt(case: Mapping[str, Any], quote_id: str) -> str:
    quotes = case_reads(case).get("quotes") or {}
    row = quotes.get(quote_id) if isinstance(quotes, dict) else None
    if not isinstance(row, dict):
        for item in (quotes or {}).values() if isinstance(quotes, dict) else []:
            if isinstance(item, dict) and str(item.get("id") or item.get("ref") or "") in {
                quote_id,
                f"quote:{quote_id}",
            }:
                row = item
                break
    if not isinstance(row, dict):
        return ""
    return str(row.get("text") or row.get("excerpt") or row.get("sentence") or "").strip()


def _rule_trace_lines(case: Mapping[str, Any], rule_ids: list[str]) -> list[str]:
    rules = case_reads(case).get("rules") or {}
    lines: list[str] = []
    for rule_id in rule_ids:
        row = rules.get(rule_id) if isinstance(rules, dict) else None
        if not isinstance(row, dict):
            lines.append(rule_id)
            continue
        formula = str(row.get("formula") or "").strip()
        status = str(row.get("status") or "").strip()
        ordinals = row.get("evaluable_ordinals") or []
        span = compact_span(list(ordinals)) if ordinals else ""
        parts = [rule_id]
        if formula:
            parts.append(formula)
        if status:
            parts.append(status)
        if span:
            parts.append(f"beats {span}")
        outputs = row.get("outputs") if isinstance(row.get("outputs"), dict) else {}
        if outputs:
            fired = [key for key, value in outputs.items() if value]
            parts.append(f"true on {compact_span([int(k) for k in fired])}" if fired else "true on none")
        lines.append(" — ".join(parts))
    return lines


def conclusion_evidence_folds(
    markdown: str,
    *,
    case: Mapping[str, Any],
    ledger: Mapping[str, Any],
    evidence: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """One fold per Conclusion diagnosis, with a nested source/trace fold."""
    _refs, linked = scan_markdown_refs(markdown)
    rows = _ledger_rows(ledger)
    labels = _candidate_labels(case)
    items = _evidence_items(evidence)
    seen: set[str] = set()
    folds: list[dict[str, Any]] = []
    for dx_id in linked:
        if not dx_id or dx_id in seen:
            continue
        seen.add(dx_id)
        row = rows.get(dx_id) or {}
        eids = [str(eid) for eid in (row.get("evidence_ids") or []) if str(eid).strip()]
        evidence_lines: list[str] = []
        quote_ids: list[str] = []
        rule_ids: list[str] = []
        note_ids: list[str] = []
        for eid in eids:
            item = items.get(eid) or {}
            preview = format_evidence_preview(eid, item)
            evidence_lines.append(preview)
            for ref in item.get("refs") or []:
                text = str(ref or "")
                if text.startswith("quote:"):
                    quote_ids.append(text.split(":", 1)[1].split("@", 1)[0])
                elif text.startswith("rule:"):
                    rule_ids.append(text.split(":", 1)[1].split("@", 1)[0])
                elif text.startswith("note:"):
                    note_ids.append(text.split(":", 1)[1].split("@", 1)[0])
        if not evidence_lines:
            evidence_lines.append("No cited evidence on this ledger row.")
        inner_lines: list[str] = []
        for quote_id in quote_ids:
            excerpt = _quote_excerpt(case, quote_id)
            if excerpt:
                inner_lines.append(f"quote:{quote_id}: {excerpt}")
            else:
                inner_lines.append(f"quote:{quote_id}")
        inner_lines.extend(_rule_trace_lines(case, rule_ids))
        from reasoning.context_notes import note_by_id

        for note_id in note_ids:
            note = note_by_id(case, note_id)
            quotes = [str(item) for item in ((note or {}).get("quotes") or []) if str(item)]
            if quotes:
                inner_lines.append(f"note:{note_id}: " + " | ".join(quotes))
            elif note_id:
                inner_lines.append(f"note:{note_id}")
        if not inner_lines:
            inner_lines.append("No stored source excerpt or rule trace.")
        folds.append(
            {
                "id": f"conclusion_{dx_id}",
                "title": labels.get(dx_id, dx_id),
                "body": "\n".join(evidence_lines),
                "open": False,
                "folds": [
                    {
                        "id": f"conclusion_{dx_id}_trace",
                        "title": "Source excerpt and rule trace",
                        "body": "\n".join(inner_lines),
                        "open": False,
                    }
                ],
            }
        )
    return folds


def assemble_report_document(
    *,
    case: Mapping[str, Any],
    ledger: Mapping[str, Any],
    evidence: Mapping[str, Any],
    report_store: Mapping[str, Any],
    graph: nx.DiGraph | None = None,
    config: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | None = None,
    run_dir: Path | None = None,
    facts_before: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    code_sections = render_code_sections(
        case=case,
        ledger=ledger,
        evidence=evidence,
        graph=graph,
        config=config,
        overrides=overrides,
        facts_before=facts_before,
    )
    model_written = report_store.get("sections") if isinstance(report_store.get("sections"), dict) else {}
    model_blocks: dict[str, Any] = {}
    for section_id in ("findings", "conclusion"):
        payload = model_written.get(section_id)
        markdown = ""
        stored_blocks: list[dict[str, Any]] = []
        not_rendered: list[dict[str, str]] = []
        if isinstance(payload, dict):
            markdown = str(payload.get("markdown") or "")
            raw_blocks = payload.get("blocks")
            if isinstance(raw_blocks, list):
                stored_blocks = [dict(item) for item in raw_blocks if isinstance(item, dict)]
        elif isinstance(payload, str):
            markdown = payload
        fallback = isinstance(payload, dict) and payload.get("owner") == "code_fallback"
        if section_id == "findings" and not fallback:
            # D1: Findings is derived from the live ledger, evidence and slots on every read.
            from reasoning.report_scaffold import derive_findings

            derived = derive_findings(
                case=case,
                ledger=ledger,
                evidence=evidence,
                report_store=report_store,
                graph=graph,
                config=config,
            )
            markdown, stored_blocks, not_rendered = derived.markdown, derived.blocks, derived.not_rendered
        if not markdown.strip():
            continue
        preview, unresolved = preview_model_markdown(markdown, case=case, evidence=evidence)
        model_blocks[section_id] = {
            "owner": "model",
            "markdown": markdown,
            "preview": preview,
            "unresolved_refs": unresolved,
            "word_count": len(markdown.split()),
            "blocks": stored_blocks,
            "not_rendered": not_rendered,
        }

    ordered: list[dict[str, Any]] = []
    skip_normals = code_sections.get("technical_quality", {}).get("skip_to_not_assessed")
    for section_id, layout_title in REPORT_LAYOUT:
        if section_id in {"findings", "conclusion"}:
            block = model_blocks.get(section_id)
            if not block:
                continue
            section = {
                "id": section_id,
                "owner": "model",
                "title": layout_title,
                "body": block["preview"],
                "markdown": block["markdown"],
                "word_count": block["word_count"],
                "unresolved_refs": block["unresolved_refs"],
            }
            if block.get("blocks"):
                section["blocks"] = block["blocks"]
            if block.get("not_rendered"):
                section["not_rendered"] = block["not_rendered"]
            if section_id == "conclusion":
                section["folds"] = conclusion_evidence_folds(
                    block["markdown"],
                    case=case,
                    ledger=ledger,
                    evidence=evidence,
                )
            ordered.append(
                annotate_section_wiki(
                    attach_widgets(section, case, evidence),
                    case=case,
                    evidence=evidence,
                    graph=graph,
                    overrides=overrides,
                )
            )
            continue
        if skip_normals and section_id in {"within_normal_limits", "measurements"}:
            continue
        block = code_sections.get(section_id)
        if not block:
            continue
        row = {"id": section_id, **block}
        if str(row.get("title") or "") != layout_title:
            row["title"] = layout_title
        ordered.append(
            annotate_section_wiki(
                attach_widgets(row, case, evidence),
                case=case,
                evidence=evidence,
                graph=graph,
                overrides=overrides,
            )
        )
    extra = code_sections.get("other_context")
    if isinstance(extra, dict):
        ordered.append(
            {
                "id": "other_context",
                "title": "Other context from documents",
                **{key: value for key, value in extra.items() if key != "title"},
            }
        )

    md_lines = [
        f"## {section['title']}\n\n{section.get('body') or section.get('markdown') or ''}"
        for section in ordered
    ]
    updated = report_store.get("values_updated") if isinstance(report_store, Mapping) else None
    if isinstance(updated, Mapping) and updated:
        lines = ["## Values updated after this report", ""]
        for key, value in updated.items():
            lines.append(f"- {key}: {value}")
        md_lines.append("\n".join(lines))
    document: dict[str, Any] = {
        "schema_version": 1,
        "sections": ordered,
        "code_sections": code_sections,
        "model_sections": model_blocks,
        "decision_changes": list(report_store.get("decision_changes") or []),
        "markdown": "\n\n".join(md_lines).strip() + "\n",
        "layout": [{"id": key, "title": title} for key, title in REPORT_LAYOUT],
    }
    for key in ("submitted", "incomplete", "fallback_reason"):
        if key in report_store:
            document[key] = report_store.get(key)
    return document


def validate_model_section(
    section: str,
    markdown: str,
    *,
    case: Mapping[str, Any],
    evidence: Mapping[str, Any],
    ledger: Mapping[str, Any],
) -> str | None:
    del case, evidence, ledger
    if section == "findings":
        return tool_error(
            "section",
            "findings is rendered by code from the ledger and evidence; "
            "write one interpretation per row with write_interpretation",
            "conclusion",
        )
    if section not in MODEL_SECTIONS:
        return tool_error(
            "section",
            f"{section} is rendered by code",
            "conclusion",
        )
    text = str(markdown or "")
    if not text.strip():
        return tool_error("markdown", "markdown cannot be empty", "one or more lines of report text")
    return None
