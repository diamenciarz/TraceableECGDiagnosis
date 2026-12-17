"""Frozen inspect payloads attached to the case store (STA-116 / R5).

STA-114's ``build_case_store`` holds candidates, evaluability, beat index,
patient field names, and document names. Read tools also need formulas, traces,
quote excerpts, patient values, and document bodies. Those go in ``case["reads"]``
via ``attach_case_reads``, without changing ``build_case_store`` (STA-115 is
editing that file in parallel).
"""

from __future__ import annotations

from typing import Any, Iterable

import networkx as nx

from ecgpipeline.beat_values import beat_values
from reasoning.pack import (
    is_cited_ecg,
    is_numeric_value,
    iter_traces,
    patient_from_labels,
    trace_pairs,
    build_case_pack,
)
from symptom_detection.ecg_features import unit_for_feature
from kb.qualifier_context import incoming_math_tree, node_payload
from kb.qualifier_fields import (
    hydrate_qualifier,
    parse_condition,
    parse_effect,
    resolved_condition,
)
from kb.quote_spans import (
    copy_stated_figures,
    format_span_display,
    is_span_payload,
    spans_from,
)
from reasoning.report_model import STANDARD_LEADS, _LEAD_IN_ID
from reasoning.refs import (
    BEATS_ALL,
    SCHEME_DOC,
    SCHEME_NOTE,
    SCHEME_FEATURE,
    SCHEME_PATIENT,
    SCHEME_QUOTE,
    SCHEME_RULE,
    canonicalize_lead,
    compact_ordinals,
    diagnosis_link,
    format_ref,
    parse_ref,
)

READS_KEY = "reads"


def attach_case_reads(
    case: dict[str, Any],
    graph: nx.DiGraph,
    *,
    visualization: list[dict] | None = None,
    ranking: list[dict] | None = None,
    beats: list[dict] | None = None,
    labels: dict | None = None,
    documents: list[dict] | None = None,
    node_history: Any = None,
    slots: list[dict] | None = None,
) -> dict[str, Any]:
    """Return a copy of ``case`` with a frozen ``reads`` section for the inspect tools."""
    attached = dict(case)
    attached[READS_KEY] = freeze_case_reads(
        case,
        graph,
        visualization=visualization,
        ranking=ranking,
        beats=beats,
        labels=labels,
        documents=documents,
        node_history=node_history,
        slots=slots,
    )
    return attached


def freeze_case_reads(
    case: dict[str, Any],
    graph: nx.DiGraph,
    *,
    visualization: list[dict] | None = None,
    ranking: list[dict] | None = None,
    beats: list[dict] | None = None,
    labels: dict | None = None,
    documents: list[dict] | None = None,
    node_history: Any = None,
    slots: list[dict] | None = None,
) -> dict[str, Any]:
    """Build the inspect index from the same inputs as ``build_case_store``."""
    viz = [rule for rule in (visualization or []) if isinstance(rule, dict)]
    pack = build_case_pack(
        graph,
        visualization=viz,
        ranking=ranking,
        beats=beats,
        labels=labels,
        documents=documents,
        node_history=node_history,
    )
    patient_values = pack.get("patient") if isinstance(pack.get("patient"), dict) else patient_from_labels(labels)
    if not isinstance(patient_values, dict):
        patient_values = {}
    eval_block = case.get("evaluability") if isinstance(case.get("evaluability"), dict) else {}
    rule_eval = eval_block.get("rules") if isinstance(eval_block.get("rules"), dict) else {}
    patient_fields = (
        eval_block.get("patient_fields") if isinstance(eval_block.get("patient_fields"), dict) else {}
    )
    missing_names = [str(item) for item in (patient_fields.get("missing") or []) if str(item).strip()]
    available_names = [str(item) for item in (patient_fields.get("available") or []) if str(item).strip()]

    quotes = _freeze_quotes(graph, pack)
    quote_by_node: dict[str, list[str]] = {}
    for quote in quotes.values():
        node = str(quote.get("node") or "")
        if node:
            quote_by_node.setdefault(node, []).append(str(quote["ref"]))

    rules = _freeze_rules(graph, viz, rule_eval)
    features = _freeze_features(graph, viz)
    slot_rows = _freeze_slots(graph, slots)
    from reasoning.qualifiers import classify_case_qualifiers

    classified = classify_case_qualifiers(
        graph,
        case,
        viz,
        patient=patient_values,
        labels=labels if isinstance(labels, dict) else None,
    )
    qualifiers = _freeze_qualifiers(graph, pack, quote_by_node, classified)
    diagnoses = _freeze_diagnoses(
        graph,
        case,
        pack,
        rules,
        qualifiers,
        quote_by_node,
        missing_names,
        patient_values,
        visualization=viz,
        labels=labels if isinstance(labels, dict) else None,
    )
    patient = _freeze_patient(patient_values, available_names, missing_names, graph)
    docs = _freeze_documents(documents, eval_block.get("documents") or [])
    return {
        "diagnoses": diagnoses,
        "rules": rules,
        "features": features,
        "quotes": quotes,
        "qualifiers": qualifiers,
        "patient": patient,
        "documents": docs,
        "slots": slot_rows,
        "missing_by_diagnosis": {
            dx_id: list(row.get("missing_patient") or [])
            for dx_id, row in diagnoses.items()
        },
    }


def case_reads(case: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(case, dict):
        return {}
    reads = case.get(READS_KEY)
    return reads if isinstance(reads, dict) else {}


def candidate_ids(case: dict[str, Any] | None) -> list[str]:
    ids: list[str] = []
    for row in (case or {}).get("candidates") or []:
        if isinstance(row, dict) and row.get("id"):
            ids.append(str(row["id"]))
    reads = case_reads(case)
    for dx_id in (reads.get("diagnoses") or {}):
        if dx_id not in ids:
            ids.append(str(dx_id))
    return ids


def candidate_row(case: dict[str, Any] | None, diagnosis_id: str) -> dict[str, Any] | None:
    name = str(diagnosis_id or "").strip()
    for row in (case or {}).get("candidates") or []:
        if isinstance(row, dict) and str(row.get("id") or "") == name:
            return row
    return None


def diagnosis_rule_ids(case: dict[str, Any] | None, diagnosis_id: str) -> list[str]:
    """Rule ids the diagnosis itself depends on, from candidates then frozen reads."""
    names: list[str] = []
    seen: set[str] = set()

    def add(value: Any) -> None:
        text = str(value or "").strip()
        if text and text not in seen:
            seen.add(text)
            names.append(text)

    row = candidate_row(case, diagnosis_id)
    if isinstance(row, dict):
        for item in row.get("rules") or []:
            add(item)
    reads = case_reads(case)
    dx = (reads.get("diagnoses") or {}).get(str(diagnosis_id or "").strip())
    if isinstance(dx, dict):
        for item in dx.get("rules") or []:
            add(item)
        for item in dx.get("chain") or []:
            if isinstance(item, dict) and str(item.get("type") or "") == "Rule":
                add(item.get("id"))
    return names


def diagnosis_criterion_rows(case: dict[str, Any] | None, diagnosis_id: str) -> list[dict[str, Any]]:
    """The diagnosis's own Rule evaluability rows in the case store.

    Prefers the frozen ``reads`` rule, then ``evaluability.rules`` from
    ``build_case_store``. These are the rows ``rule_is_not_evaluable`` consumes;
    they do not depend on which refs an agent cited.
    """
    reads_rules = case_reads(case).get("rules")
    reads_rules = reads_rules if isinstance(reads_rules, dict) else {}
    evaluability = (case or {}).get("evaluability") if isinstance((case or {}).get("evaluability"), dict) else {}
    eval_rules = evaluability.get("rules") if isinstance(evaluability.get("rules"), dict) else {}
    rows: list[dict[str, Any]] = []
    for name in diagnosis_rule_ids(case, diagnosis_id):
        frozen = reads_rules.get(name)
        meta = eval_rules.get(name)
        payload: dict[str, Any] = {}
        if isinstance(frozen, dict):
            payload.update(frozen)
        if isinstance(meta, dict):
            for key, value in meta.items():
                if payload.get(key) is None:
                    payload[key] = value
        if payload:
            payload.setdefault("id", name)
            rows.append(payload)
    return rows


def window_ordinals(case: dict[str, Any] | None) -> list[int]:
    beat_index = (case or {}).get("beat_index") if isinstance((case or {}).get("beat_index"), dict) else {}
    ordinals = beat_index.get("ordinals") if isinstance(beat_index, dict) else None
    if isinstance(ordinals, list):
        out: list[int] = []
        for item in ordinals:
            try:
                out.append(int(item))
            except (TypeError, ValueError):
                continue
        return out
    return []


def rule_ids(case: dict[str, Any] | None) -> list[str]:
    found: list[str] = []
    eval_rules = ((case or {}).get("evaluability") or {}).get("rules") or {}
    if isinstance(eval_rules, dict):
        found.extend(str(name) for name in eval_rules if str(name).strip())
    reads = case_reads(case)
    for name in (reads.get("rules") or {}):
        if name not in found:
            found.append(str(name))
    return found


def feature_ids(case: dict[str, Any] | None) -> list[str]:
    found: list[str] = []
    reads = case_reads(case)
    for row in (reads.get("features") or {}).values():
        if not isinstance(row, dict):
            continue
        stem = str(row.get("stem") or row.get("id") or "").strip()
        if stem and stem not in found:
            found.append(stem)
        node_id = str(row.get("id") or "").strip()
        if node_id and node_id not in found:
            found.append(node_id)
    return found


def quote_ids(case: dict[str, Any] | None) -> list[str]:
    reads = case_reads(case)
    quotes = reads.get("quotes") if isinstance(reads.get("quotes"), dict) else {}
    return [str(key) for key in quotes]


def document_names(case: dict[str, Any] | None) -> list[str]:
    found: list[str] = []
    reads = case_reads(case)
    for name in (reads.get("documents") or {}):
        found.append(str(name))
    eval_docs = ((case or {}).get("evaluability") or {}).get("documents") or []
    for item in eval_docs:
        if isinstance(item, dict):
            name = str(item.get("name") or "").strip()
            if name and name not in found:
                found.append(name)
    return found


def patient_field_ids(case: dict[str, Any] | None) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()

    def add(name: str) -> None:
        text = str(name or "").strip()
        if text and text not in seen:
            seen.add(text)
            found.append(text)

    fields = ((case or {}).get("evaluability") or {}).get("patient_fields") or {}
    if isinstance(fields, dict):
        for name in fields.get("available") or []:
            add(str(name))
        for name in fields.get("missing") or []:
            add(str(name))
    reads = case_reads(case)
    for name in (reads.get("patient") or {}):
        add(str(name))
    return found


def known_refs(case: dict[str, Any] | None) -> list[str]:
    """Every ref the case currently accepts (including missing patient fields)."""
    found: list[str] = []
    seen: set[str] = set()

    def add(ref: str) -> None:
        text = str(ref or "").strip()
        if text and text not in seen and parse_ref(text) is not None:
            seen.add(text)
            found.append(text)

    window = window_ordinals(case)
    beat_text = BEATS_ALL if not window else compact_ordinals(window)
    for rule_id in rule_ids(case):
        add(format_ref(SCHEME_RULE, rule_id, beats=BEATS_ALL))
        add(format_ref(SCHEME_RULE, rule_id, beats=beat_text))
    reads = case_reads(case)
    for row in (reads.get("features") or {}).values():
        if not isinstance(row, dict):
            continue
        stem = str(row.get("stem") or row.get("id") or "").strip()
        lead = row.get("lead")
        leads = [str(lead)] if lead else []
        add(format_ref(SCHEME_FEATURE, stem, beats=BEATS_ALL, leads=leads))
        add(format_ref(SCHEME_FEATURE, stem, beats=beat_text, leads=leads))
    for quote in (reads.get("quotes") or {}).values():
        if isinstance(quote, dict) and quote.get("ref"):
            add(str(quote["ref"]))
        elif isinstance(quote, dict) and quote.get("id"):
            add(format_ref(SCHEME_QUOTE, str(quote["id"])))
    for field in patient_field_ids(case):
        add(format_ref(SCHEME_PATIENT, field))
    from reasoning.mapped_context import mapped_context_only

    if not mapped_context_only(case):
        for name in document_names(case):
            add(format_ref(SCHEME_DOC, name))
    bundle = reads.get("mapping") if isinstance(reads.get("mapping"), dict) else {}
    for note in bundle.get("notes") or []:
        if isinstance(note, dict) and note.get("note_id"):
            add(format_ref(SCHEME_NOTE, str(note["note_id"])))
    return found


def is_known_ref(case: dict[str, Any] | None, ref: str) -> bool:
    parsed = parse_ref(ref)
    if parsed is None:
        return False
    if parsed.scheme == SCHEME_RULE:
        return parsed.id in set(rule_ids(case))
    if parsed.scheme == SCHEME_FEATURE:
        return _feature_row(case, parsed.id, parsed.leads) is not None or bool(
            _feature_rows(case, parsed.id, parsed.leads)
        )
    if parsed.scheme == SCHEME_QUOTE:
        quotes = case_reads(case).get("quotes") or {}
        return parsed.id in quotes or str(ref) in {
            str(row.get("ref") or "") for row in quotes.values() if isinstance(row, dict)
        }
    if parsed.scheme == SCHEME_PATIENT:
        return parsed.id in set(patient_field_ids(case))
    if parsed.scheme == SCHEME_DOC:
        from reasoning.mapped_context import mapped_context_only

        if mapped_context_only(case):
            return False
        names = set(document_names(case))
        return parsed.id in names or any(parsed.id == name for name in names)
    if parsed.scheme == SCHEME_NOTE:
        bundle = case_reads(case).get("mapping") if isinstance(case_reads(case).get("mapping"), dict) else {}
        return any(
            isinstance(note, dict) and str(note.get("note_id") or "") == parsed.id
            for note in (bundle.get("notes") or [])
        )
    return False


def split_feature_id(node_id: str) -> tuple[str, str | None]:
    text = str(node_id or "").strip()
    match = _LEAD_IN_ID.search(text)
    if match:
        lead = canonicalize_lead(match.group(1))
        stem = text[: match.start()].rstrip("_") or text
        return stem, lead
    for lead in sorted(STANDARD_LEADS, key=len, reverse=True):
        suffix = f"_{lead}"
        if text.endswith(suffix) or text.endswith(suffix.lower()):
            return text[: -len(suffix)], lead
    return text, None


def _feature_rows(
    case: dict[str, Any] | None,
    feature: str,
    leads: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    name = str(feature or "").strip()
    wanted_leads = {canonicalize_lead(item) for item in (leads or []) if str(item).strip()}
    rows: list[dict[str, Any]] = []
    features = case_reads(case).get("features") or {}
    if not isinstance(features, dict):
        return rows
    direct = features.get(name)
    if isinstance(direct, dict) and (direct.get("values") or direct.get("lead")):
        lead = direct.get("lead")
        if not wanted_leads or (lead and canonicalize_lead(str(lead)) in wanted_leads):
            rows.append(direct)
            return rows
    stem, lead_from_id = split_feature_id(name)
    name_l = name.lower()
    stem_l = stem.lower()
    for row in features.values():
        if not isinstance(row, dict):
            continue
        row_stem = str(row.get("stem") or row.get("id") or "")
        row_id = str(row.get("id") or "")
        row_lead = row.get("lead")
        row_lead_c = canonicalize_lead(str(row_lead)) if row_lead else None
        matches_name = (
            row_id.lower() == name_l
            or row_stem.lower() == name_l
            or row_stem.lower() == stem_l
        )
        if not matches_name:
            continue
        if wanted_leads:
            if row_lead_c in wanted_leads:
                rows.append(row)
            continue
        if lead_from_id and row_lead_c and row_lead_c != canonicalize_lead(lead_from_id):
            continue
        if lead_from_id and row_lead_c == canonicalize_lead(lead_from_id):
            rows.append(row)
            continue
        if not lead_from_id:
            rows.append(row)
    return rows


def _feature_row(
    case: dict[str, Any] | None,
    feature: str,
    leads: Iterable[str] | None = None,
) -> dict[str, Any] | None:
    rows = _feature_rows(case, feature, leads)
    return rows[0] if len(rows) == 1 else None


def _freeze_rules(
    graph: nx.DiGraph,
    visualization: list[dict[str, Any]],
    rule_eval: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rule in visualization:
        rule_id = str(rule.get("rule_name") or "").strip()
        if not rule_id:
            continue
        per_beat, scalars, unattributed_inputs = _rule_inputs(rule)
        outputs, unattributed_outputs = _output_by_beat(rule)
        recording_output = None
        raw = rule.get("value")
        if not isinstance(raw, list) and raw is not None:
            recording_output = raw
        meta = rule_eval.get(rule_id) if isinstance(rule_eval.get(rule_id), dict) else {}
        missing_patient = bool(rule.get("missing_patient") or meta.get("missing_patient"))
        if not missing_patient:
            missing_patient = any(bool(trace.get("missing_patient")) for trace in iter_traces(rule))
        out[rule_id] = {
            "id": rule_id,
            "ref": format_ref(SCHEME_RULE, rule_id, beats=BEATS_ALL),
            "formula": _rule_formula(rule, graph, rule_id),
            "status": meta.get("status"),
            "analysable_beats": meta.get("analysable_beats"),
            "evaluable_ordinals": list(meta.get("evaluable_ordinals") or []),
            "ecg_dependent": meta.get("ecg_dependent"),
            "satisfied": bool(rule.get("satisfied")),
            "unavailable": bool(rule.get("unavailable") or meta.get("unavailable")),
            "missing_inputs": list(rule.get("missing_inputs") or meta.get("missing_inputs") or []),
            "missing_patient": missing_patient,
            "outputs": {str(key): value for key, value in outputs.items()},
            "inputs_per_beat": {
                str(beat): dict(values) for beat, values in per_beat.items()
            },
            "unattributed_outputs": unattributed_outputs,
            "unattributed_inputs": unattributed_inputs,
            "scalars": scalars,
            "recording_output": recording_output,
            "diagnoses": [str(item) for item in (rule.get("resulting_diagnoses") or []) if item],
        }
    for rule_id, meta in rule_eval.items():
        if rule_id in out or not isinstance(meta, dict):
            continue
        out[str(rule_id)] = {
            "id": str(rule_id),
            "ref": format_ref(SCHEME_RULE, str(rule_id), beats=BEATS_ALL),
            "formula": _rule_formula({}, graph, str(rule_id)),
            "status": meta.get("status"),
            "analysable_beats": meta.get("analysable_beats"),
            "evaluable_ordinals": list(meta.get("evaluable_ordinals") or []),
            "ecg_dependent": meta.get("ecg_dependent"),
            "satisfied": bool(meta.get("satisfied")),
            "outputs": {},
            "inputs_per_beat": {},
            "unattributed_outputs": [],
            "unattributed_inputs": {},
            "scalars": {},
            "recording_output": None,
            "diagnoses": [],
        }
    return out


def _freeze_features(graph: nx.DiGraph, visualization: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rule in visualization:
        for trace in iter_traces(rule):
            node_id = str(trace.get("node_name") or "").strip()
            if not node_id or not is_cited_ecg(graph, node_id):
                continue
            stem, lead = split_feature_id(node_id)
            values: dict[str, float] = {}
            for ordinal, value in trace_pairs(trace):
                if not is_numeric_value(value):
                    continue
                values[str(int(ordinal))] = float(value)
            loose = (
                [float(v) for v in beat_values(trace).unattributed if is_numeric_value(v)]
                if isinstance(trace.get("value"), list)
                else []
            )
            existing = out.get(node_id)
            if existing is None:
                out[node_id] = {
                    "id": node_id,
                    "stem": stem,
                    "lead": lead,
                    "unit": _feature_unit(graph, node_id, trace),
                    "values": values,
                    "unattributed_values": loose,
                }
            else:
                existing["values"].update(values)
                existing["unattributed_values"].extend(loose)
    return out


def _freeze_slots(graph: nx.DiGraph, slots: list[dict] | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in slots or []:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("slot_index") if item.get("slot_index") is not None else item.get("index") or 0)
        except (TypeError, ValueError):
            index = 0
        rules = item.get("visualization") or item.get("rules") or []
        if not isinstance(rules, list):
            rules = []
        features = _freeze_features(graph, [rule for rule in rules if isinstance(rule, dict)])
        rows.append({"slot_index": index, "features": features})
    rows.sort(key=lambda row: int(row.get("slot_index") or 0))
    return rows


def _freeze_quotes(graph: nx.DiGraph, pack: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows: list[tuple[str, str, str, str, str, bool, list[dict[str, str]] | None]] = []
    seen: dict[tuple[str, str, str], int] = {}

    def add(
        node: str,
        source_id: str,
        excerpt: str,
        title: str,
        section: str,
        *,
        states_certainty: bool = False,
        stated_figures: Any = None,
    ) -> None:
        node_id = str(node or "").strip()
        text = str(excerpt or "").strip()
        source = str(source_id or "").strip()
        if not node_id or not text:
            return
        key = (node_id, source, text)
        figures = copy_stated_figures(stated_figures)
        if key in seen:
            index = seen[key]
            current = rows[index]
            if figures and current[6] is None:
                rows[index] = (*current[:6], figures)
            if states_certainty and not current[5]:
                rows[index] = (*rows[index][:5], True, rows[index][6])
            return
        seen[key] = len(rows)
        rows.append((node_id, source, text, title, section, bool(states_certainty), figures))

    excerpts = pack.get("excerpts") if isinstance(pack.get("excerpts"), dict) else {}
    for node, items in excerpts.items():
        for item in items or []:
            if not isinstance(item, dict):
                continue
            source_id = str(item.get("source_id") or "")
            title, section = _source_parts(source_id)
            add(
                str(node),
                source_id,
                str(item.get("sentence") or ""),
                title,
                section,
                states_certainty=bool(item.get("states_certainty")),
                stated_figures=item.get("stated_figures"),
            )

    if graph is not None and getattr(graph, "nodes", None):
        try:
            pairs = list(graph.nodes(data=True))
        except TypeError:
            pairs = []
        for node_id, data in pairs:
            if not isinstance(data, dict):
                continue
            quote = data.get("quote")
            if not is_span_payload(quote):
                continue
            for span in spans_from(quote):
                source_id = str(span.get("section_id") or span.get("source_id") or "")
                title, section = _source_parts(source_id)
                if span.get("section"):
                    section = str(span.get("section") or section)
                add(
                    str(node_id),
                    source_id,
                    format_span_display(span),
                    title,
                    section,
                    states_certainty=bool(span.get("states_certainty")),
                    stated_figures=span.get("stated_figures"),
                )

    rows.sort(key=lambda item: (item[0], item[1], item[2]))
    quotes: dict[str, dict[str, Any]] = {}
    for index, (node, source_id, excerpt, title, section, states_certainty, figures) in enumerate(
        rows, start=1
    ):
        quote_id = f"q_{index}"
        row: dict[str, Any] = {
            "id": quote_id,
            "ref": format_ref(SCHEME_QUOTE, quote_id),
            "node": node,
            "source_id": source_id,
            "source_title": title,
            "section": section,
            "excerpt": excerpt,
            "states_certainty": states_certainty,
        }
        if figures:
            row["stated_figures"] = figures
        quotes[quote_id] = row
    return quotes


def _freeze_qualifiers(
    graph: nx.DiGraph,
    pack: dict[str, Any],
    quote_by_node: dict[str, list[str]],
    classified: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    states = classified if isinstance(classified, dict) else {}
    ids = set(states)
    if graph is not None and getattr(graph, "nodes", None):
        try:
            for node, data in graph.nodes(data=True):
                if isinstance(data, dict) and str(data.get("type") or "").lower() == "qualifier":
                    ids.add(str(node))
        except TypeError:
            pass
    for item in pack.get("qualifiers") or []:
        if isinstance(item, dict) and item.get("id"):
            ids.add(str(item.get("id")))
    for qid in sorted(ids):
        payload = node_payload(graph, qid) if graph is not None else {}
        pack_row = next(
            (
                item
                for item in (pack.get("qualifiers") or [])
                if isinstance(item, dict) and str(item.get("id")) == qid
            ),
            {},
        )
        if graph is not None and graph.has_node(qid):
            hydrate_qualifier(graph, qid)
            payload = node_payload(graph, qid)
        if not payload:
            payload = dict(pack_row) if isinstance(pack_row, dict) else {}
        state = states.get(qid) if isinstance(states.get(qid), dict) else {}
        text = str(payload.get("text") or payload.get("description") or pack_row.get("text") or "")
        row = {
            "id": qid,
            "active": state.get("active") is True,
            "text": text,
            "qualifies": list(payload.get("qualifies") or pack_row.get("qualifies") or []),
            "triggered_by": list(payload.get("triggered_by") or []),
            "quotes": list(quote_by_node.get(qid) or []),
        }
        targets = list(payload.get("targets") or row["qualifies"] or pack_row.get("targets") or [])
        names = [str(item).strip() for item in targets if str(item).strip()]
        if names:
            row["targets"] = names
        effect, _err = parse_effect(payload.get("effect") or pack_row.get("effect"))
        if effect:
            row["effect"] = effect
        condition = None
        if graph is not None and graph.has_node(qid):
            condition = resolved_condition(graph, qid)
        if condition is None:
            parsed, _cerr = parse_condition(payload.get("condition") or pack_row.get("condition"))
            condition = parsed
        if isinstance(condition, dict) and condition.get("type") == "boolean":
            triggers = [
                str(item).strip()
                for item in (condition.get("trigger") or payload.get("triggered_by") or [])
                if str(item).strip()
            ]
            row["condition"] = {"type": "boolean", "trigger": triggers}
        elif isinstance(condition, dict) and condition.get("type") == "text":
            row["condition"] = {"type": "text", "text": str(condition.get("text") or text)}
        else:
            activation = str(payload.get("activation") or pack_row.get("activation") or "").strip().lower()
            if activation == "triggered":
                row["condition"] = {
                    "type": "boolean",
                    "trigger": [str(item).strip() for item in (payload.get("triggered_by") or []) if str(item).strip()],
                }
            elif activation in {"always", "text"}:
                row["condition"] = {"type": "text", "text": text}
        out[qid] = row
    return out


def _freeze_diagnoses(
    graph: nx.DiGraph,
    case: dict[str, Any],
    pack: dict[str, Any],
    rules: dict[str, dict[str, Any]],
    qualifiers: dict[str, dict[str, Any]],
    quote_by_node: dict[str, list[str]],
    missing_names: list[str],
    patient_values: dict[str, Any],
    *,
    visualization: list[dict] | None = None,
    labels: dict | None = None,
) -> dict[str, dict[str, Any]]:
    pack_by_id = {
        str(item.get("id")): item
        for item in (pack.get("diagnoses") or [])
        if isinstance(item, dict) and item.get("id")
    }
    out: dict[str, dict[str, Any]] = {}
    for cand in case.get("candidates") or []:
        if not isinstance(cand, dict) or not cand.get("id"):
            continue
        dx_id = str(cand["id"])
        pack_row = pack_by_id.get(dx_id) or {}
        rule_names = [str(item) for item in (cand.get("rules") or []) if item]
        if not rule_names:
            rule_names = [
                str(item.get("id") or "")
                for item in (pack_row.get("rules") or [])
                if isinstance(item, dict) and item.get("id")
            ]
        tree = incoming_math_tree(graph, dx_id) if graph is not None else set()
        missing = _missing_for_diagnosis(graph, tree, missing_names, patient_values)
        quote_refs: list[str] = []
        for node in sorted(tree | {dx_id}):
            for ref in quote_by_node.get(node) or []:
                if ref not in quote_refs:
                    quote_refs.append(ref)
        from reasoning.qualifiers import active_qualifiers_for

        activated_rows = active_qualifiers_for(
            case,
            dx_id,
            graph=graph,
            visualization=visualization or [],
            patient=patient_values,
            labels=labels,
        )
        active_qualifiers = []
        seen_active: set[str] = set()
        for item in activated_rows:
            qid = str(item.get("id") or "").strip()
            if qid and qid not in seen_active:
                seen_active.add(qid)
                active_qualifiers.append(qid)
        related_qualifiers = []
        allowed_targets = {dx_id, *rule_names}
        for qid, qrow in qualifiers.items():
            qualifies = {str(item) for item in (qrow.get("qualifies") or [])}
            triggered_by = {str(item) for item in (qrow.get("triggered_by") or [])}
            attached = bool(qualifies & allowed_targets) or bool(triggered_by & set(rule_names))
            if not attached:
                continue
            related_qualifiers.append(qid)
            for ref in qrow.get("quotes") or []:
                if ref not in quote_refs:
                    quote_refs.append(ref)
        chain = _diagnosis_chain(dx_id, rule_names, related_qualifiers, qualifiers)
        confidence_value = _diagnosis_confidence_value(graph, dx_id)
        out[dx_id] = {
            "id": dx_id,
            "link": diagnosis_link(dx_id),
            "label": str(cand.get("label") or pack_row.get("label") or dx_id),
            "math_status": cand.get("math_status"),
            "preclose_reason": cand.get("preclose_reason"),
            "active_ordinals": list(cand.get("active_ordinals") or pack_row.get("active_ordinals") or []),
            "inactive_ordinals": list(cand.get("inactive_ordinals") or pack_row.get("inactive_ordinals") or []),
            "rules": rule_names,
            "chain": chain,
            "qualifiers": active_qualifiers,
            "related_qualifiers": related_qualifiers,
            "quotes": quote_refs,
            "missing_patient": missing,
            "confidence_value": confidence_value,
        }
    return out


def _diagnosis_confidence_value(graph: nx.DiGraph | None, dx_id: str) -> Any:
    if graph is None or not getattr(graph, "has_node", None) or not graph.has_node(dx_id):
        return None
    data = graph.nodes[dx_id]
    if not isinstance(data, dict):
        return None
    for key in ("confidence_value", "confidence"):
        raw = data.get(key)
        if raw is None:
            continue
        if isinstance(raw, str) and not raw.strip():
            continue
        return raw
    return None


def _diagnosis_chain(
    dx_id: str,
    rule_names: list[str],
    qualifier_ids: list[str],
    qualifiers: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    chain: list[dict[str, Any]] = []
    for rule_id in rule_names:
        chain.append(
            {
                "id": rule_id,
                "type": "Rule",
                "via": "results_in",
                "ref": format_ref(SCHEME_RULE, rule_id, beats=BEATS_ALL),
            }
        )
    for qid in qualifier_ids:
        qrow = qualifiers.get(qid) or {}
        chain.append(
            {
                "id": qid,
                "type": "Qualifier",
                "via": "qualifies",
                "active": qrow.get("active") is True,
                "quotes": list(qrow.get("quotes") or []),
            }
        )
    chain.append(
        {
            "id": dx_id,
            "type": "Diagnosis",
            "via": "diagnosis",
            "link": diagnosis_link(dx_id),
        }
    )
    return chain


def _missing_for_diagnosis(
    graph: nx.DiGraph,
    tree: set[str],
    missing_names: list[str],
    patient_values: dict[str, Any],
) -> list[str]:
    missing_set = {str(item) for item in missing_names}
    present = {str(key) for key in patient_values}
    found: list[str] = []
    seen: set[str] = set()
    patient_nodes: list[str] = []
    if graph is not None:
        for node in sorted(tree):
            data = graph.nodes[node] if graph.has_node(node) else {}
            if data.get("type") == "Patient":
                patient_nodes.append(str(node))
                subject_key = str(data.get("subject_key") or node)
                if subject_key not in patient_nodes:
                    patient_nodes.append(subject_key)
    # Only fields of this diagnosis's own tree. The global missing list is never
    # attached wholesale: a name qualifies only when the tree holds it.
    in_tree = {str(node) for node in tree}
    for name in [*patient_nodes, *(item for item in missing_names if str(item) in in_tree)]:
        field = str(name or "").strip()
        if not field or field in seen:
            continue
        if field in missing_set or field not in present:
            seen.add(field)
            found.append(format_ref(SCHEME_PATIENT, field))
    return found


def _graph_node_text(graph: nx.DiGraph, name: str) -> str:
    if graph is None or not graph.has_node(name):
        return ""
    data = graph.nodes[name]
    if not isinstance(data, dict):
        return ""
    return str(data.get("description") or data.get("Name") or data.get("text") or "").strip()


def _patient_row(field: str, *, value: Any, present: bool, graph: nx.DiGraph) -> dict[str, Any]:
    row = {
        "id": field,
        "ref": format_ref(SCHEME_PATIENT, field),
        "value": value,
        "present": present,
    }
    description = _graph_node_text(graph, field)
    if description:
        row["description"] = description
    return row


def _freeze_patient(
    values: dict[str, Any],
    available_names: list[str],
    missing_names: list[str],
    graph: nx.DiGraph,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, value in values.items():
        field = str(name).strip()
        if not field:
            continue
        out[field] = _patient_row(field, value=value, present=True, graph=graph)
    for name in available_names:
        field = str(name).strip()
        if field and field not in out:
            out[field] = _patient_row(field, value=None, present=True, graph=graph)
    for name in missing_names:
        field = str(name).strip()
        if field and field not in out:
            out[field] = _patient_row(field, value=None, present=False, graph=graph)
    if graph is not None:
        for node, data in graph.nodes(data=True):
            if not isinstance(data, dict) or data.get("type") != "Patient":
                continue
            field = str(node).strip()
            if field and field not in out and field not in values:
                out[field] = _patient_row(field, value=None, present=False, graph=graph)
    return out


def _freeze_documents(
    documents: list[dict] | None,
    eval_docs: list[Any],
) -> dict[str, dict[str, Any]]:
    from ecgpipeline.source_ids import assign_document_ids, document_text

    out: dict[str, dict[str, Any]] = {}
    stamped = assign_document_ids([item for item in (documents or []) if isinstance(item, dict)])
    for item in stamped:
        ident = str(item.get("document_id") or "").strip()
        if not ident:
            continue
        name = str(item.get("name") or "").strip()
        link = str(item.get("link") or "").strip()
        out[ident] = {
            "document_id": ident,
            "name": name or ident,
            "ref": format_ref(SCHEME_DOC, ident),
            "link": link,
            "text": document_text(item),
        }
    for item in eval_docs:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        if any(str(row.get("name") or "") == name for row in out.values()):
            continue
        out[name] = {
            "document_id": name,
            "name": name,
            "ref": format_ref(SCHEME_DOC, name),
            "link": str(item.get("link") or ""),
            "text": "",
        }
    return out


def _source_parts(source_id: str) -> tuple[str, str]:
    text = str(source_id or "").strip()
    if not text:
        return "", ""
    parts = [part for part in text.split("/") if part]
    if not parts:
        return text, ""
    title = parts[0]
    section = parts[-1] if len(parts) > 1 else ""
    return title, section


def _feature_unit(graph: nx.DiGraph, node_id: str, trace: dict[str, Any]) -> str:
    defined = unit_for_feature(node_id)
    if defined:
        return defined
    for source in (trace, graph.nodes[node_id] if graph.has_node(node_id) else {}):
        if not isinstance(source, dict):
            continue
        unit = source.get("unit")
        if unit:
            return str(unit)
    return ""


def _align_trace_values(trace: dict[str, Any]) -> tuple[dict[int, Any], list[Any]]:
    """``(beat -> value, unattributed values)`` for a list-valued trace."""
    if not isinstance(trace.get("value"), list):
        return {}, []
    split = beat_values(trace)
    return dict(split.attributed), list(split.unattributed)


def _rule_inputs(
    rule: dict[str, Any],
) -> tuple[dict[int, dict[str, Any]], dict[str, Any], dict[str, list[Any]]]:
    per_beat: dict[int, dict[str, Any]] = {}
    scalars: dict[str, Any] = {}
    unattributed: dict[str, list[Any]] = {}

    def walk(trace: dict[str, Any]) -> None:
        name = str(trace.get("node_name") or "").strip()
        raw = trace.get("value")
        if name:
            if isinstance(raw, list):
                aligned, loose = _align_trace_values(trace)
                for beat, value in aligned.items():
                    per_beat.setdefault(beat, {})[name] = value
                if loose:
                    unattributed.setdefault(name, []).extend(loose)
            elif raw is not None:
                scalars[name] = raw
        for child in trace.get("components") or []:
            if isinstance(child, dict):
                walk(child)

    for trace in rule.get("triggered_symptoms") or []:
        if isinstance(trace, dict):
            walk(trace)
    return per_beat, scalars, unattributed


align_trace_values = _align_trace_values
rule_inputs = _rule_inputs


def _output_by_beat(rule: dict[str, Any]) -> tuple[dict[int, Any], list[Any]]:
    """``(beat -> output, unattributed outputs)`` for a list-valued rule."""
    if not isinstance(rule.get("value"), list):
        return {}, []
    split = beat_values(rule)
    return dict(split.attributed), list(split.unattributed)


def _rule_formula(rule: dict[str, Any], graph: Any, rule_id: str) -> str | None:
    for key in ("formula", "expression"):
        text = rule.get(key) if isinstance(rule, dict) else None
        if isinstance(text, str) and text.strip():
            return text.strip()
    if graph is None or not getattr(graph, "has_node", None) or not graph.has_node(rule_id):
        return None
    data = graph.nodes[rule_id]
    if not isinstance(data, dict):
        return None
    for key in ("formula", "expression"):
        text = data.get(key)
        if isinstance(text, str) and text.strip():
            return text.strip()
    return None
