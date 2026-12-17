"""Per-diagnosis KB-quality counts. Separate from the pooled semi-as-match metric.

Unknown and no-path positives stay in support. They are not false negatives.
Every count is given twice. ``strict`` credits only labels the label map gives
as ``exact``. ``lenient`` also credits ``broader`` ones. A ``broader`` hit is a
true positive when lenient, a false negative when strict, and never a false
positive for the broader KB diagnosis.
"""

from __future__ import annotations

from typing import Any, Mapping

from evaluation.label_map import BROADER, EXACT, UNAVAILABLE_NO_MAP
from evaluation.scoring import ExpectedLabel, SubtypeIndex
from symptom_detection.kleene_logic import kleene_or_scalar

SCHEMA = "kbq2"


def project_paths(paths: list[bool | None]) -> str:
    """Kleene OR of applicable paths. No path is uncovered, not absent."""
    if not paths:
        return "uncovered"
    reduced: bool | None = False
    for item in paths:
        reduced = kleene_or_scalar(reduced, item)
        if reduced is True:
            return "present"
    if reduced is False:
        return "absent"
    return "unknown"


class LabelMapUnavailable(RuntimeError):
    """A dataset label needs a label map and the KB has none."""


def _resolved(status: str, node: str | None, relation: str, via: str) -> dict[str, Any]:
    return {
        "status": status,
        "node_id": node,
        "relation": relation,
        "via": via,
        "strict": relation == EXACT,
        "lenient": relation in {EXACT, BROADER},
    }


def resolve_label(text: str, index: SubtypeIndex, *, group: str = "", dataset: str = "") -> list[dict[str, Any]]:
    """Every KB diagnosis a label maps to, each with how it counts.

    A dataset label (one of the mapped datasets) goes through the KB's label
    map only: exact ``(dataset, group, label)`` entries, each ``exact`` or
    ``broader``. Any other label is an exact id or a unique Name/label alias
    (``via`` is ``node`` or ``alias``, relation ``exact``). Ambiguous and unknown
    stay unmapped. A dataset label with no map for the KB is ``unavailable``.
    """
    name = str(text or "").strip()
    if not name:
        return [_resolved("unmapped", None, "absent", "none")]
    if index.needs_label_map(dataset):
        if index.label_map is None:
            return [_resolved("unavailable", None, "absent", "none")]
        targets = index.label_targets(ExpectedLabel(name, group, dataset))
        if not targets:
            return [_resolved("unmapped", None, "absent", "none")]
        return [_resolved("mapped", node, relation, "label_map") for node, relation in targets]
    node = index.resolve(name)
    if node is None:
        return [_resolved("unmapped", None, "absent", "none")]
    return [_resolved("mapped", node, EXACT, "node" if node == name else "alias")]


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator


def _reading(rows: list[Mapping[str, Any]], *, lenient: bool) -> dict[str, Any]:
    """Confusion counts and ratios for one reading (strict or lenient)."""
    tp = fp = fn = tn = 0
    unknown_prediction = 0
    positive_support = 0
    for row in rows:
        truth = str(row.get("truth") or "unknown")
        prediction = str(row.get("prediction") or "unknown")
        broader = str(row.get("relation") or EXACT) == BROADER
        if truth == "positive":
            positive_support += 1
        if truth == "unknown" or prediction == "error":
            continue
        if prediction == "uncovered" and truth == "positive":
            continue
        if prediction in {"unknown", "uncovered"}:
            unknown_prediction += 1
        elif truth == "positive" and prediction == "present":
            if broader and not lenient:
                fn += 1
            else:
                tp += 1
        elif truth == "positive" and prediction == "absent":
            fn += 1
        elif truth == "negative" and prediction == "present":
            if broader:
                # The KB diagnosis is broader than the label: calling it is not a false positive.
                unknown_prediction += 1
            else:
                fp += 1
        elif truth == "negative" and prediction == "absent":
            tn += 1
        else:
            unknown_prediction += 1
    evaluable = tp + fp + fn + tn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "unknown_prediction": unknown_prediction,
        "evaluable_pairs": evaluable,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "accuracy": _ratio(tp + tn, evaluable),
        "detection": _ratio(tp, positive_support),
        "coverage": _ratio(evaluable, len(rows)),
    }


def table(
    observations: list[Mapping[str, Any]],
    *,
    include_rows: bool = True,
    label_map_digest: str = "",
) -> dict[str, Any]:
    """One observation per record and diagnosis. Undefined ratios stay null.

    Each diagnosis carries ``strict`` and ``lenient`` readings. The support
    columns do not depend on the reading.
    """
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in observations:
        grouped.setdefault(str(row.get("diagnosis") or ""), []).append(row)
    diagnoses = []
    for name in sorted(grouped):
        rows = grouped[name]
        truths = [str(row.get("truth") or "unknown") for row in rows]
        predictions = [str(row.get("prediction") or "unknown") for row in rows]
        diagnoses.append({
            "id": name,
            "positive_support": truths.count("positive"),
            "unknown_truth": truths.count("unknown"),
            "uncovered_positive": sum(
                1 for truth, prediction in zip(truths, predictions)
                if truth == "positive" and prediction == "uncovered"
            ),
            "errors": sum(
                1 for truth, prediction in zip(truths, predictions)
                if truth != "unknown" and prediction == "error"
            ),
            "cohort": len(rows),
            "strict": _reading(rows, lenient=False),
            "lenient": _reading(rows, lenient=True),
            "rows": [dict(row) for row in rows] if include_rows else [],
        })
    return {
        "schema": SCHEMA,
        "status": "ok",
        "label_map_digest": label_map_digest,
        "pooled_metric_name": "semi_as_match",
        "note": (
            "strict credits exact label-map entries only; lenient also credits broader ones. "
            "detection counts unknown and no-path positives as undetected; they are not false negatives"
        ),
        "diagnoses": diagnoses,
    }


def unavailable_table(reason: str = UNAVAILABLE_NO_MAP) -> dict[str, Any]:
    """The KB-quality section when the KB has no label map. Says so; has no rows."""
    return {
        "schema": SCHEMA,
        "status": reason,
        "label_map_digest": "",
        "pooled_metric_name": "semi_as_match",
        "diagnoses": [],
    }


def observations_from_rules(
    rules_output: Mapping[str, Any] | None,
    labels: list[Mapping[str, Any]],
    index: SubtypeIndex,
    *,
    record_id: str,
    dataset: str = "",
    failed: bool = False,
) -> list[dict[str, Any]]:
    """Project ``rules.visualization``. A failed attempt stays in the cohort.

    Each observation carries ``relation``: ``exact`` or ``broader`` from the
    label map, ``exact`` for a label that names a KB diagnosis itself. A label
    that maps to several KB diagnoses gives one observation per diagnosis.

    There is one observation per record, KB diagnosis and truth, not one per
    label: several labels of one record that map to the same node are one
    expectation of that node. Its relation is ``exact`` when any of those labels
    maps to it as ``exact``, otherwise ``broader``.
    """
    from symptom_detection.AnomalyDetector import AnomalyDetector
    from symptom_detection.kleene_logic import kleene_or_scalar

    def _one(
        text: str,
        group: str,
        prediction: str,
        trace: dict[str, Any],
        unmapped: bool,
        relation: str = EXACT,
    ) -> dict[str, Any]:
        truth = "negative" if group == "must_not_call" else "positive"
        return {
            "record_id": record_id,
            "diagnosis": text,
            "truth": truth,
            "prediction": prediction,
            "relation": relation,
            "unmapped": unmapped,
            "trace": trace,
        }

    labelled = []
    for item in labels:
        text = str(item.get("label") or item.get("id") or "").strip()
        group = str(item.get("group") or "")
        if text:
            labelled.append((text, group, item))
    if failed or not isinstance(rules_output, Mapping):
        return [
            _one(text, group, "error", {"explanation": "attempt incomplete"}, False)
            for text, group, _item in labelled
        ]
    block = rules_output.get("rules") if isinstance(rules_output.get("rules"), Mapping) else rules_output
    rows = block.get("visualization") if isinstance(block, Mapping) else None
    visual = [row for row in rows or [] if isinstance(row, Mapping)]
    by_node: dict[str, bool | None] = {}
    details: dict[str, list[dict[str, Any]]] = {}
    for rule in visual:
        state = AnomalyDetector.reduce_stored_rule_value(rule.get("value"), unavailable=rule.get("unavailable") is True)
        detail = {
            "rule_name": rule.get("rule_name"),
            "value": rule.get("value"),
            "unavailable": rule.get("unavailable") is True,
            "formula": rule.get("formula"),
            "missing_inputs": list(rule.get("missing_inputs") or []),
            "beat_ids": list(rule.get("beat_ids") or []),
            "quote": None if not rule.get("quote") else rule.get("quote"),
        }
        for node in rule.get("resulting_diagnoses") or []:
            key = str(node)
            by_node[key] = state if key not in by_node else kleene_or_scalar(by_node[key], state)
            details.setdefault(key, []).append(detail)
    observations: dict[tuple[str, str], dict[str, Any]] = {}

    def _add(row: dict[str, Any]) -> None:
        key = (str(row["diagnosis"]), str(row["truth"]))
        held = observations.get(key)
        if held is None:
            observations[key] = row
        elif row["relation"] == EXACT:
            held["relation"] = EXACT

    for text, group, _item in labelled:
        for resolved in resolve_label(text, index, group=group, dataset=dataset):
            if resolved["status"] == "unavailable":
                raise LabelMapUnavailable(index.label_map_status)
            if resolved["status"] != "mapped":
                _add(_one(
                    text or "unmapped",
                    group,
                    "uncovered",
                    {"explanation": "no KB path available"},
                    True,
                ))
                continue
            node = str(resolved["node_id"])
            relation = str(resolved["relation"])
            if node not in by_node:
                _add(_one(
                    node,
                    group,
                    "uncovered",
                    {"explanation": "no KB path available"},
                    False,
                    relation,
                ))
                continue
            state = by_node[node]
            prediction = "present" if state is True else "absent" if state is False else "unknown"
            _add(_one(
                node,
                group,
                prediction,
                {"rules": details.get(node) or [], "explanation": "rules evaluated for this diagnosis"},
                False,
                relation,
            ))
    return list(observations.values())


def states_from_rules(rules_output: Mapping[str, Any] | None) -> dict[str, str]:
    """Call state per diagnosis from the stored rules visualization."""
    from symptom_detection.AnomalyDetector import AnomalyDetector
    from symptom_detection.kleene_logic import kleene_or_scalar

    if not isinstance(rules_output, Mapping):
        return {}
    block = rules_output.get("rules") if isinstance(rules_output.get("rules"), Mapping) else rules_output
    rows = block.get("visualization") if isinstance(block, Mapping) else None
    by_node: dict[str, bool | None] = {}
    for rule in rows or []:
        if not isinstance(rule, Mapping):
            continue
        state = AnomalyDetector.reduce_stored_rule_value(rule.get("value"), unavailable=rule.get("unavailable") is True)
        for node in rule.get("resulting_diagnoses") or []:
            key = str(node)
            by_node[key] = state if key not in by_node else kleene_or_scalar(by_node[key], state)
    return {
        name: "present" if state is True else "absent" if state is False else "unknown"
        for name, state in by_node.items()
    }


def states_from_reasoning(reasoning_output: Mapping[str, Any] | None) -> tuple[dict[str, str] | None, str]:
    """Positive calls from the reasoning stage.

    A positive-only set is set agreement: a missing call is not absence.
    Anything else is not implemented, and the caller must not copy the rules row.
    """
    if not isinstance(reasoning_output, Mapping):
        return None, "not_implemented"
    log = reasoning_output.get("log") if isinstance(reasoning_output.get("log"), Mapping) else {}
    rows = log.get("diagnoses")
    if not isinstance(rows, list):
        rows = reasoning_output.get("diagnosis_ranking")
    if not isinstance(rows, list):
        return None, "not_implemented"
    states: dict[str, str] = {}
    for item in rows:
        if isinstance(item, str):
            name = item.strip()
            decision = "present"
        elif isinstance(item, Mapping):
            name = str(item.get("name") or item.get("id") or "").strip()
            decision = str(item.get("decision") or item.get("status") or "present").strip().lower()
        else:
            continue
        if not name:
            continue
        if decision in {"ruled_out", "absent", "cannot_determine", "unknown"}:
            return None, "not_implemented"
        states[name] = "present"
    return states, "set agreement (positive calls only)"


def label_policy_digest(graph: Any) -> str:
    """Hash the KB's diagnosis ids and names. A formula edit is not a label-policy edit."""
    from ecgpipeline.portable_paths import full_digest

    rows = []
    nodes = getattr(graph, "nodes", None)
    if nodes is None:
        return full_digest({"labels": []})
    try:
        pairs = list(graph.nodes(data=True))
    except Exception:
        return full_digest({"labels": []})
    for node, data in pairs:
        if not isinstance(data, Mapping) or str(data.get("type") or "") != "Diagnosis":
            continue
        rows.append({"id": str(node), "name": str(data.get("Name") or "")})
    rows.sort(key=lambda item: item["id"])
    return full_digest({"labels": rows})


def rule_formulas(graph: Any) -> dict[str, str]:
    """Every rule formula on the graph, not only the ones a labelled trace mentioned."""
    found: dict[str, str] = {}
    try:
        pairs = list(graph.nodes(data=True))
    except Exception:
        return found
    for node, data in pairs:
        if not isinstance(data, Mapping) or str(data.get("type") or "") != "Rule":
            continue
        found[str(node)] = str(data.get("formula") or "")
    return found


def cohort_compatible(left: Mapping[str, Any], right: Mapping[str, Any]) -> str | None:
    """Refuse a comparison when cohort, mode, or label policy differ.

    Delineator identity is not checked here. ``compare_kb`` refuses that with
    the single digest from ``delineator_identity``.
    """
    for field in (
        "dataset_namespace", "import_fingerprint", "split_fingerprint", "mode", "label_policy", "label_map_digest",
    ):
        if str(left.get(field) or "") != str(right.get(field) or ""):
            return f"{field} does not match"
    return None


def _rules_of(summary: Mapping[str, Any]) -> dict[str, str]:
    stored = (summary.get("metadata") or {}).get("rule_formulas") if isinstance(summary.get("metadata"), Mapping) else None
    if isinstance(stored, Mapping) and stored:
        return {str(name): str(formula or "") for name, formula in stored.items()}
    found: dict[str, str] = {}
    for test in summary.get("tests") or []:
        if not isinstance(test, Mapping):
            continue
        for obs in test.get("kb_observations") or []:
            rules = (obs.get("trace") or {}).get("rules") if isinstance(obs.get("trace"), Mapping) else None
            for rule in rules or []:
                if isinstance(rule, Mapping) and rule.get("rule_name"):
                    found[str(rule["rule_name"])] = str(rule.get("formula") or "")
    return found


def _tests_by_record(summary: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows: dict[str, Mapping[str, Any]] = {}
    for test in summary.get("tests") or []:
        if isinstance(test, Mapping):
            ident = str(test.get("signal_id") or test.get("id") or "")
            if ident:
                rows[ident] = test
    return rows


def input_digest_refusal(
    left: Mapping[str, Any], right: Mapping[str, Any], *, skip: frozenset[str] = frozenset()
) -> str | None:
    """Refuse when the same record was mapped from different documents or reviewed differently.

    Rows published before the digests existed carry neither key and are not
    checked. Once a row carries them, an empty document digest is unknown and
    a changed one is a different input.
    """
    left_rows = _tests_by_record(left)
    right_rows = _tests_by_record(right)
    for record_id in sorted((set(left_rows) & set(right_rows)) - set(skip)):
        a, b = left_rows[record_id], right_rows[record_id]
        if "document_digest" not in a and "document_digest" not in b:
            continue
        if "document_digest" not in a or "document_digest" not in b:
            return f"document_inputs_unknown ({record_id})"
        doc_a, doc_b = str(a.get("document_digest") or ""), str(b.get("document_digest") or "")
        if not doc_a or not doc_b:
            return f"document_inputs_unknown ({record_id})"
        if doc_a != doc_b:
            return f"document_inputs_differ ({record_id})"
        if "review_digest" not in a or "review_digest" not in b:
            return f"review_inputs_unknown ({record_id})"
        if str(a.get("review_digest") or "") != str(b.get("review_digest") or ""):
            return f"review_inputs_differ ({record_id})"
    return None


def delineation_input_check(
    left: Mapping[str, Any], right: Mapping[str, Any]
) -> tuple[str | None, list[dict[str, str]]]:
    """STA-291: a KB comparison never mixes two delineations of the same record.

    Compares ``cells.delineation.cache_key`` per shared id. Returns
    ``(refusal, skipped_records)``. ``differ`` wins over ``unknown``.

    - keys differ: ``delineation_inputs_differ``
    - exactly one side has no ``cells`` object, or an empty key: ``delineation_inputs_unknown``
    - only one side has a delineation cell, or neither: the id is skipped
    """
    left_rows = _tests_by_record(left)
    right_rows = _tests_by_record(right)
    differ: str | None = None
    unknown: str | None = None
    skipped: list[dict[str, str]] = []
    for record_id in sorted(set(left_rows) & set(right_rows)):
        a, b = left_rows[record_id], right_rows[record_id]
        cells_a, cells_b = isinstance(a.get("cells"), dict), isinstance(b.get("cells"), dict)
        if cells_a != cells_b:
            unknown = unknown or f"delineation_inputs_unknown ({record_id})"
            continue
        if not cells_a:
            # Neither row carries cells (rows published before cells existed).
            skipped.append({"id": record_id, "reason": "no delineation cell on either side"})
            continue
        cell_a = a["cells"].get("delineation")
        cell_b = b["cells"].get("delineation")
        has_a, has_b = isinstance(cell_a, Mapping), isinstance(cell_b, Mapping)
        if not has_a and not has_b:
            skipped.append({"id": record_id, "reason": "no delineation cell on either side"})
            continue
        if has_a != has_b:
            side = "right" if has_a else "left"
            skipped.append({"id": record_id, "reason": f"delineation did not complete on the {side} side"})
            continue
        key_a = str(cell_a.get("cache_key") or "")
        key_b = str(cell_b.get("cache_key") or "")
        if not key_a or not key_b:
            unknown = unknown or f"delineation_inputs_unknown ({record_id})"
        elif key_a != key_b:
            differ = differ or f"delineation_inputs_differ ({record_id})"
    return differ or unknown, skipped


def compare_kb(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    """Per-diagnosis deltas and changed rule formulas. A mismatch is a refusal."""
    identity_left = {
        "dataset_namespace": left.get("dataset_namespace") or (left.get("metadata") or {}).get("dataset_namespace"),
        "import_fingerprint": left.get("import_fingerprint") or (left.get("metadata") or {}).get("import_fingerprint"),
        "split_fingerprint": left.get("split_fingerprint") or (left.get("metadata") or {}).get("split_fingerprint"),
        "mode": left.get("mode") or (left.get("metadata") or {}).get("mode"),
        "label_policy": left.get("label_policy") or (left.get("metadata") or {}).get("label_policy"),
        "label_map_digest": left.get("label_map_digest") or (left.get("metadata") or {}).get("label_map_digest"),
        "delineator": left.get("delineator") or (left.get("metadata") or {}).get("delineator") or {},
    }
    identity_right = {
        "dataset_namespace": right.get("dataset_namespace") or (right.get("metadata") or {}).get("dataset_namespace"),
        "import_fingerprint": right.get("import_fingerprint") or (right.get("metadata") or {}).get("import_fingerprint"),
        "split_fingerprint": right.get("split_fingerprint") or (right.get("metadata") or {}).get("split_fingerprint"),
        "mode": right.get("mode") or (right.get("metadata") or {}).get("mode"),
        "label_policy": right.get("label_policy") or (right.get("metadata") or {}).get("label_policy"),
        "label_map_digest": right.get("label_map_digest") or (right.get("metadata") or {}).get("label_map_digest"),
        "delineator": right.get("delineator") or (right.get("metadata") or {}).get("delineator") or {},
    }
    reason = cohort_compatible(identity_left, identity_right)
    if reason:
        return {"status": "refused", "reason": reason, "deltas": [], "changed_rules": []}
    delineation_reason, skipped_records = delineation_input_check(left, right)
    if delineation_reason:
        return {"status": "refused", "reason": delineation_reason, "deltas": [], "changed_rules": []}
    # A record whose delineation did not complete on one side never reached mapping there.
    unfinished = frozenset(
        item["id"] for item in skipped_records if item["reason"].startswith("delineation did not complete")
    )
    inputs_reason = input_digest_refusal(left, right, skip=unfinished)
    if inputs_reason:
        return {"status": "refused", "reason": inputs_reason, "deltas": [], "changed_rules": []}
    from delineation.delineator_identity import identity_refusal

    mismatch = identity_refusal(left, right)
    if mismatch is not None:
        return {
            "status": "refused",
            "reason": str(mismatch),
            "refusal": mismatch.as_dict(),
            "deltas": [],
            "changed_rules": [],
        }
    left_rows = {
        str(row.get("id")): row
        for row in ((left.get("totals") or {}).get("kb_quality") or {}).get("diagnoses") or []
        if isinstance(row, Mapping)
    }
    right_rows = {
        str(row.get("id")): row
        for row in ((right.get("totals") or {}).get("kb_quality") or {}).get("diagnoses") or []
        if isinstance(row, Mapping)
    }
    deltas = []
    for name in sorted(set(left_rows) | set(right_rows)):
        if name not in left_rows or name not in right_rows:
            deltas.append({
                "id": name,
                "unmatched": "left" if name not in right_rows else "right",
            })
            continue
        delta: dict[str, Any] = {"id": name, "unmatched": ""}
        for reading in ("strict", "lenient"):
            for side, rows in (("left", left_rows), ("right", right_rows)):
                counts = rows[name].get(reading)
                counts = counts if isinstance(counts, Mapping) else {}
                for column in ("detection", "tp", "fn"):
                    delta[f"{side}_{reading}_{column}"] = counts.get(column)
        deltas.append(delta)
    left_rules = _rules_of(left)
    right_rules = _rules_of(right)
    changed = []
    for name in sorted(set(left_rules) | set(right_rules)):
        if left_rules.get(name) != right_rules.get(name):
            changed.append({
                "rule_name": name,
                "left_formula": left_rules.get(name),
                "right_formula": right_rules.get(name),
            })
    from delineation.delineator_identity import identity_caveats

    compared = {"status": "compared", "reason": "", "deltas": deltas, "changed_rules": changed}
    if skipped_records:
        compared["skipped_records"] = skipped_records
    flags = identity_caveats(left, right)
    if flags:
        compared["flags"] = flags
    return compared
