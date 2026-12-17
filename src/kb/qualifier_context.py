"""Walk Qualifier structure for the visualizer reasoning agent.

Unlimited hops. The math engine evaluates ECG + Patient → Rule → Diagnosis.
Reasoning is applied to every Diagnosis that has Qualifier nodes, including
diagnoses that did not fire, so missed true positives can still be recovered.
"""

from __future__ import annotations

from typing import Any, Iterable

import networkx as nx

from kb.quote_spans import format_span_display, is_span_payload, spans_from
from kb.qualifier_fields import (
    is_legacy_always,
    qualifier_needs_judgement,
    qualifier_needs_trigger,
)


def incoming_math_tree(graph: nx.DiGraph, diagnosis_id: str) -> set[str]:
    """Diagnosis plus Rules that result in it and their ECG/Patient/Symptom inputs."""
    if not graph.has_node(diagnosis_id):
        return set()
    nodes = {diagnosis_id}
    for predecessor in graph.predecessors(diagnosis_id):
        pred_type = graph.nodes[predecessor].get("type")
        rel = _edge_rel(graph, predecessor, diagnosis_id)
        if pred_type == "Rule" and (rel in (None, "results_in")):
            nodes.add(predecessor)
            for upstream in graph.predecessors(predecessor):
                up_type = graph.nodes[upstream].get("type")
                if up_type in {"ECG", "Patient", "Symptom", "Rule"}:
                    nodes.add(upstream)
        elif pred_type in {"ECG", "Patient", "Symptom"}:
            nodes.add(predecessor)
    return nodes


def diagnoses_with_qualifier_nodes(graph: nx.DiGraph) -> list[str]:
    """Diagnosis ids that have at least one Qualifier on the diagnosis or its math tree.

    Used to decide where the reasoning agent runs: any such diagnosis, including
    ones the math engine did not fire, so missed true positives can still be recovered.
    """
    qualifies_targets: dict[str, list[str]] = {}
    triggered_from: dict[str, list[str]] = {}
    for source, target in graph.edges():
        rel = _edge_rel(graph, source, target)
        if rel == "qualifies" and graph.nodes.get(source, {}).get("type") == "Qualifier":
            qualifies_targets.setdefault(target, []).append(source)
        elif rel == "triggers" and graph.nodes.get(target, {}).get("type") == "Qualifier":
            triggered_from.setdefault(source, []).append(target)

    found: list[str] = []
    for node, data in graph.nodes(data=True):
        if data.get("type") != "Diagnosis":
            continue
        tree = incoming_math_tree(graph, node)
        has_qualifier = False
        for member in tree:
            if qualifies_targets.get(member) or triggered_from.get(member):
                has_qualifier = True
                break
        if has_qualifier:
            found.append(node)
    return found


def classify_qualifiers(
    graph: nx.DiGraph,
    *,
    present_diagnoses: Iterable[str] = (),
    active_diagnoses: Iterable[str] = (),
    fired_rules: Iterable[str] = (),
    true_symptoms: Iterable[str] = (),
    true_ecg: Iterable[str] = (),
    true_patients: Iterable[str] = (),
    seed_nodes: Iterable[str] = (),
    missing_patients: Iterable[str] = (),
    not_evaluable_rules: Iterable[str] = (),
    missing_ecg: Iterable[str] = (),
    missing_labels: Any = None,
) -> dict[str, dict[str, Any]]:
    """Active or not for every Qualifier node.

    Seeds are diagnoses the math found present, fired rules, and true
    patient/ECG facts. An ``always`` qualifier attached only to an absent
    diagnosis stays inactive. A ``triggered`` qualifier whose input is
    missing is not activated.
    """
    _ = (missing_patients, not_evaluable_rules, missing_ecg, missing_labels)
    present = {str(item) for item in (present_diagnoses or active_diagnoses) if str(item).strip()}
    fired = {str(item) for item in fired_rules if str(item).strip()}
    true_ecg_set = {str(item) for item in true_ecg if str(item).strip()} | {
        str(item) for item in true_symptoms if str(item).strip()
    }
    true_pat = {str(item) for item in true_patients if str(item).strip()}
    extra = {str(item) for item in seed_nodes if str(item).strip()}
    always_seeds = present | fired | true_ecg_set | true_pat | extra

    states: dict[str, dict[str, Any]] = {}
    for node, data in graph.nodes(data=True):
        if data.get("type") != "Qualifier":
            continue
        qid = str(node)
        row: dict[str, Any] = {"active": False}
        if qualifier_needs_judgement(graph, qid, data):
            row["needs_judgement"] = True
        states[qid] = row

    def _mark(qid: str) -> bool:
        row = states[qid]
        if row["active"] is True:
            return False
        row["active"] = True
        return True

    def _pred_true(pred: str, pred_type: Any) -> bool:
        if pred_type == "Rule":
            return pred in fired
        if pred_type == "Patient":
            return pred in true_pat
        if pred_type in {"ECG", "Symptom"}:
            return pred in true_ecg_set
        if pred_type == "Diagnosis":
            return pred in present
        if pred_type == "Qualifier":
            row = states.get(pred) or {}
            if row.get("needs_judgement"):
                return False
            return bool(row.get("active") is True)
        return pred in always_seeds

    changed = True
    while changed:
        changed = False
        for node, data in list(graph.nodes(data=True)):
            qid = str(node)
            if data.get("type") != "Qualifier" or qid not in states:
                continue
            if states[qid]["active"] is True:
                continue
            if states[qid].get("needs_judgement"):
                continue
            activation = data.get("activation")
            if activation == "always" or is_legacy_always(data):
                for successor in graph.successors(node):
                    if _edge_rel(graph, node, successor) != "qualifies":
                        continue
                    succ = str(successor)
                    if succ in always_seeds:
                        changed = _mark(qid) or changed
                        break
                    if (states.get(succ) or {}).get("active") is True:
                        changed = _mark(qid) or changed
                        break
            elif qualifier_needs_trigger(graph, qid, data):
                for predecessor in graph.predecessors(node):
                    if _edge_rel(graph, predecessor, node) != "triggers":
                        continue
                    pred = str(predecessor)
                    pred_type = graph.nodes[predecessor].get("type")
                    if _pred_true(pred, pred_type):
                        changed = _mark(qid) or changed
                        break
    return states


def collect_active_qualifiers(
    graph: nx.DiGraph,
    *,
    active_diagnoses: Iterable[str] = (),
    present_diagnoses: Iterable[str] = (),
    fired_rules: Iterable[str] = (),
    true_symptoms: Iterable[str] = (),
    true_ecg: Iterable[str] = (),
    true_patients: Iterable[str] = (),
    seed_nodes: Iterable[str] = (),
    missing_patients: Iterable[str] = (),
    not_evaluable_rules: Iterable[str] = (),
    missing_ecg: Iterable[str] = (),
    missing_labels: Any = None,
) -> set[str]:
    classified = classify_qualifiers(
        graph,
        present_diagnoses=present_diagnoses or active_diagnoses,
        fired_rules=fired_rules,
        true_symptoms=true_symptoms,
        true_ecg=true_ecg,
        true_patients=true_patients,
        seed_nodes=seed_nodes,
        missing_patients=missing_patients,
        not_evaluable_rules=not_evaluable_rules,
        missing_ecg=missing_ecg,
        missing_labels=missing_labels,
    )
    return {qid for qid, row in classified.items() if row.get("active") is True}


def _edge_rel(graph: nx.DiGraph, source: str, target: str) -> str | None:
    data = graph.get_edge_data(source, target) or {}
    if isinstance(data, dict) and 0 in data and isinstance(data[0], dict):
        data = data[0]
    return data.get("relationship")


def node_payload(graph: nx.DiGraph, node_id: str) -> dict[str, Any]:
    data = dict(graph.nodes[node_id]) if graph.has_node(node_id) else {}
    qualifies = []
    triggered = []
    for successor in graph.successors(node_id) if graph.has_node(node_id) else []:
        rel = _edge_rel(graph, node_id, successor)
        if rel == "qualifies":
            qualifies.append(successor)
        elif rel == "triggers":
            triggered.append(successor)
    triggered_by = []
    for predecessor in graph.predecessors(node_id) if graph.has_node(node_id) else []:
        if _edge_rel(graph, predecessor, node_id) == "triggers":
            triggered_by.append(predecessor)
    return {
        "id": node_id,
        "type": data.get("type"),
        "activation": data.get("activation"),
        "text": data.get("text") or data.get("description") or "",
        "description": data.get("description") or "",
        "quote": data.get("quote") or {},
        "sources": data.get("sources") or [],
        "targets": list(data.get("targets") or qualifies),
        "effect": data.get("effect") or {},
        "condition": data.get("condition") or {},
        "qualifies": qualifies,
        "triggers": triggered,
        "triggered_by": triggered_by,
    }


def format_qualifier_graph(
    graph: nx.DiGraph,
    qualifier_ids: Iterable[str],
    *,
    roots: Iterable[str] = (),
) -> str:
    # Active ids arrive as a set; dict-from-set order is PYTHONHASHSEED-dependent.
    ordered_ids = sorted(qid for qid in qualifier_ids if graph.has_node(qid))
    qualifiers = {qid: node_payload(graph, qid) for qid in ordered_ids}
    if isinstance(roots, (set, frozenset)):
        root_set = sorted(r for r in roots if r in graph)
    else:
        root_set = [r for r in roots if r in graph]
    if not root_set:
        root_set = sorted(
            qid
            for qid, payload in qualifiers.items()
            if not payload["triggered_by"] or not any(t in qualifiers for t in payload["triggered_by"])
        )

    lines: list[str] = []
    seen: set[str] = set()

    def render(qid: str, indent: int) -> None:
        pad = "  " * indent
        if qid not in qualifiers:
            return
        payload = qualifiers[qid]
        if qid in seen:
            lines.append(f"{pad}- (see above) {qid}")
            return
        seen.add(qid)
        activation = payload.get("activation") or "?"
        lines.append(f"{pad}- [{activation}] {qid}")
        if payload["text"]:
            lines.append(f"{pad}  text: {payload['text']}")
        if payload.get("description"):
            lines.append(f"{pad}  description: {payload['description']}")
        quote = payload.get("quote") or []
        if is_span_payload(quote):
            lines.append(f"{pad}  quote:")
            for span in spans_from(quote):
                lines.append(f"{pad}    {span.get('section_id')}: {format_span_display(span)}")
        lines.append(f"{pad}  sources: {payload['sources']}")
        if payload["qualifies"]:
            lines.append(f"{pad}  qualifies: {', '.join(payload['qualifies'])}")
        if payload["triggered_by"]:
            lines.append(f"{pad}  triggered_by: {', '.join(payload['triggered_by'])}")
        for child in payload["triggers"]:
            if child in qualifiers:
                render(child, indent + 1)

    attached: dict[str, list[str]] = {}
    for qid, payload in qualifiers.items():
        for target in payload["qualifies"]:
            attached.setdefault(target, []).append(qid)

    for root in root_set:
        if graph.nodes[root].get("type") == "Qualifier":
            render(root, 0)
            continue
        lines.append(f"{graph.nodes[root].get('type', 'Node')} {root}")
        for qid in sorted(attached.get(root, [])):
            render(qid, 1)

    for qid in sorted(qualifiers):
        if qid not in seen:
            render(qid, 0)

    return "\n".join(lines) if lines else "(no qualifiers)"


def build_reasoning_context_pack(
    graph: nx.DiGraph,
    *,
    candidate_diagnoses: list[str],
    fired_rules: list[str],
    true_symptoms: list[str],
    patient_context: str = "",
    true_ecg: list[str] | None = None,
    true_patients: list[str] | None = None,
) -> dict[str, Any]:
    ecg_nodes = list(true_ecg) if true_ecg is not None else list(true_symptoms)
    patient_nodes = list(true_patients or [])
    active = collect_active_qualifiers(
        graph,
        present_diagnoses=candidate_diagnoses,
        fired_rules=fired_rules,
        true_ecg=ecg_nodes,
        true_patients=patient_nodes,
    )
    qualifier_payloads = [node_payload(graph, qid) for qid in sorted(active)]
    structure = format_qualifier_graph(
        graph,
        active,
        roots=list(candidate_diagnoses) + list(fired_rules) + ecg_nodes + patient_nodes,
    )
    return {
        "candidate_diagnoses": list(candidate_diagnoses),
        "fired_rules": list(fired_rules),
        "true_symptoms": list(true_symptoms),
        "true_ecg": ecg_nodes,
        "true_patients": patient_nodes,
        "qualifiers": qualifier_payloads,
        "qualifier_graph": structure,
        "patient_context": patient_context or "",
        "citation_rule": (
            "Any modification of the diagnosis list must cite the exact items "
            "from this pack that justified it: qualifier id, its text/quote/sources, "
            "the diagnosis/rule/symptom it was attached to, and any patient_context "
            "span that was used. Wrap each cited name or value in {curly braces} in "
            "the motivation text so the UI can turn it into a hyperlink. "
            "Do not invent literature."
        ),
    }


# Demographics written to context.txt. Converters and the label migration write
# only these keys. The reasoning agent then receives that file as written.
PATIENT_CONTEXT_KEYS: frozenset[str] = frozenset(
    {
        "age",
        "sex",
        "height",
        "weight",
    }
)

# label.json keys code may copy toward any agent. Every other label.json key
# stays on disk for scoring and display.
AGENT_LABEL_KEYS: tuple[str, ...] = ("fs", "n_samples", "channels")
# Alias kept for one release.
REASONING_LABEL_KEYS = AGENT_LABEL_KEYS

# label.json keys that reach an agent only through another route (named here so
# a reader can see the route; they are never copied by ``agent_label_view``).
AGENT_INDIRECT_LABEL_KEYS: dict[str, str] = {
    "delineation": "ground-truth delineator, read by the delineation strategy",
}

# Cardiologist or dataset annotations of this recording. ``diagnoses`` and
# ``delineation`` stay top-level in label.json (the ground-truth delineator
# reads ``delineation`` there). The other keys are stored under ``ground_truth``.
# ``demo_difficulty`` is user-only demo metadata. It is ground truth, so it is
# not written to context.txt and is not in the reasoning opt-in.
GROUND_TRUTH_KEYS: frozenset[str] = frozenset(
    {
        "demo_difficulty",
        "report",
        "human_validated",
        "validated_by_human",
        "heart_axis",
        "infarct_stage",
        "infarct_stage_2",
        "infarction_stadium1",
        "infarction_stadium2",
        "strat_fold",
        "events",
        "regions",
        "territories",
        "artery",
        "occlusion",
        "occluded_artery",
        "occluded_artery_raw",
        "patient_id",
        "is_norm",
        "phase",
        "phase_slot",
        "duration_s",
        "ecg_id",
        "diagnoses",
        "delineation",
    }
)

_PATIENT_CONTEXT_LOWER = {key.lower() for key in PATIENT_CONTEXT_KEYS}
_GROUND_TRUTH_LOWER = {key.lower() for key in GROUND_TRUTH_KEYS}

# Top-level label.json keys that move under ``ground_truth`` on write.
# ``diagnoses`` and ``delineation`` are ground truth but stay where they are.
_TOP_LEVEL_GROUND_TRUTH_KEYS = frozenset(
    {
        "demo_difficulty",
        "report",
        "human_validated",
        "validated_by_human",
        "heart_axis",
        "infarct_stage",
        "infarct_stage_2",
        "infarction_stadium1",
        "infarction_stadium2",
        "strat_fold",
        "events",
        "regions",
        "territories",
        "artery",
        "occlusion",
        "occluded_artery",
        "occluded_artery_raw",
        "patient_id",
        "is_norm",
        "phase",
        "phase_slot",
        "duration_s",
        "ecg_id",
    }
)
def is_patient_context_key(name: str) -> bool:
    return str(name).strip().lower() in _PATIENT_CONTEXT_LOWER


def is_ground_truth_key(name: str) -> bool:
    return str(name).strip().lower() in _GROUND_TRUTH_LOWER


def reasoning_label_fields(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Exactly ``AGENT_LABEL_KEYS`` intersected with the payload."""
    if not isinstance(payload, dict):
        return {}
    return {key: payload[key] for key in AGENT_LABEL_KEYS if key in payload}


def _scalar_context_value(value: Any) -> bool:
    if value is None or isinstance(value, (dict, list, tuple)):
        return False
    if isinstance(value, str) and not value.strip():
        return False
    return True


def _keep_label_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str) and not value.strip():
        return False
    if isinstance(value, (list, dict, tuple)) and len(value) == 0:
        return False
    return True


def allowed_patient_fields(subject: dict[str, Any] | None) -> dict[str, Any]:
    """Age, sex, height, and weight. No other subject key is patient context."""
    if not isinstance(subject, dict) or not subject:
        return {}
    fields: dict[str, Any] = {}
    for key, value in subject.items():
        name = str(key)
        if not is_patient_context_key(name):
            continue
        if not _scalar_context_value(value):
            continue
        fields[name] = value
    return fields


def format_patient_context(fields: dict[str, Any] | None) -> str:
    """``key: value`` pairs for a case pack. Non-scalars are omitted."""
    parts: list[str] = []
    for key, value in (fields or {}).items():
        name = str(key).strip()
        if not name or not _scalar_context_value(value):
            continue
        text = str(value).strip()
        if text:
            parts.append(f"{name}: {text}")
    return "; ".join(parts)


def patient_context_from_subject(subject: dict[str, Any] | None) -> str:
    return format_patient_context(allowed_patient_fields(subject))


def context_text_from_subject(subject: dict[str, Any] | None) -> str:
    """One ``key: value`` line per patient field, for a recording context file."""
    parts: list[str] = []
    for key, value in allowed_patient_fields(subject).items():
        text = str(value).strip()
        if text:
            parts.append(f"{key}: {text}")
    return "\n".join(parts)


def leftover_subject(subject: dict[str, Any] | None) -> dict[str, Any]:
    """Subject keys that are not written to context.txt."""
    if not isinstance(subject, dict):
        return {}
    allowed = allowed_patient_fields(subject)
    leftover: dict[str, Any] = {}
    for key, value in subject.items():
        if key in allowed:
            continue
        leftover[key] = value
    return leftover


def _patient_line_keys(text: str) -> set[str]:
    """Patient keys that already have a ``key: value`` line. Values are not read."""
    present: set[str] = set()
    for raw in str(text or "").splitlines():
        key, sep, value = raw.partition(":")
        name = key.strip()
        if sep and name and value.strip() and is_patient_context_key(name):
            present.add(name.lower())
    return present


def append_missing_patient_lines(text: str, generated: str) -> str:
    """Return ``text`` unchanged, plus patient lines from ``generated`` it lacks.

    Uploaded context is not filtered. Demographics that exist only on the label
    payload are appended so a context file does not drop them.
    """
    present = _patient_line_keys(text)
    extra: list[str] = []
    for line in str(generated or "").splitlines():
        key, sep, _value = line.partition(":")
        name = key.strip()
        if not sep or not name or name.lower() in present:
            continue
        if not is_patient_context_key(name):
            continue
        extra.append(line)
        present.add(name.lower())
    base = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    if base and not base.endswith("\n"):
        base += "\n"
    if not extra:
        return base
    addition = "\n".join(extra)
    if not addition.endswith("\n"):
        addition += "\n"
    return base + addition


def _document_rows(raw: Any) -> list[Any]:
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, dict) and _keep_label_value(item.get("link"))]


def split_recording_label(payload: dict[str, Any] | None) -> tuple[dict[str, Any], str]:
    """Separate one label object into on-disk JSON and context.txt text.

    Age, sex, height, and weight become context lines. They may arrive on
    ``subject`` or in ``context_fields``; neither place keeps them in the JSON.
    ``subject`` is not written. ``id`` and ``subject_id`` are dropped.
    Document links are a top-level ``documents`` list.
    Other subject fields and the top-level annotation keys move under
    ``ground_truth``. ``diagnoses`` and ``delineation`` stay top-level.
    ``context_fields`` is not written.
    """
    body = dict(payload or {})
    explicit_context = body.pop("context_fields", None)
    raw_subject = body.pop("subject", None)
    subject = raw_subject if isinstance(raw_subject, dict) else {}
    ground_truth = body.get("ground_truth") if isinstance(body.get("ground_truth"), dict) else {}
    ground_truth = dict(ground_truth)
    carried_documents = subject.get("documents") if isinstance(subject, dict) else None

    for key in list(body):
        if str(key).lower() not in {item.lower() for item in _TOP_LEVEL_GROUND_TRUTH_KEYS}:
            continue
        if key not in ground_truth and _keep_label_value(body.get(key)):
            ground_truth[key] = body[key]
        body.pop(key, None)

    if isinstance(raw_subject, dict):
        for key, value in subject.items():
            name = str(key)
            lowered = name.lower()
            if lowered in {"id", "subject_id", "documents"}:
                continue
            if is_patient_context_key(name) and _scalar_context_value(value):
                continue
            if name not in ground_truth and _keep_label_value(value):
                ground_truth[name] = value

    cleaned_truth = {
        key: value for key, value in ground_truth.items() if _keep_label_value(value)
    }
    if cleaned_truth:
        body["ground_truth"] = cleaned_truth
    else:
        body.pop("ground_truth", None)

    documents = _document_rows(body.get("documents"))
    if not documents:
        documents = _document_rows(carried_documents)
    if documents:
        body["documents"] = documents
    else:
        body.pop("documents", None)

    text = "" if isinstance(raw_subject, str) else context_text_from_subject(subject)
    extra = context_text_from_subject(explicit_context if isinstance(explicit_context, dict) else None)
    return body, append_missing_patient_lines(text, extra)


_node_payload = node_payload
