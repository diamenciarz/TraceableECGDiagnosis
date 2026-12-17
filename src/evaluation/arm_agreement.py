"""Paired call-state agreement against an expert-delineation arm.

Expert predictions are a reference arm, not clinical ground truth. Missing
output is not absence.
"""

from __future__ import annotations

from typing import Any, Mapping

EXPLICIT = frozenset({"present", "absent"})


def paired_agreement(pairs: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Count explicit pairs only. One unknown member yields no evaluable pair."""
    both_present = 0
    both_absent = 0
    expert_only = 0
    algorithm_only = 0
    excluded = 0
    for pair in pairs:
        left = str(pair.get("reference") or "")
        right = str(pair.get("other") or "")
        if left not in EXPLICIT or right not in EXPLICIT:
            excluded += 1
            continue
        if left == "present" and right == "present":
            both_present += 1
        elif left == "absent" and right == "absent":
            both_absent += 1
        elif left == "present":
            expert_only += 1
        else:
            algorithm_only += 1
    evaluable = both_present + both_absent + expert_only + algorithm_only
    agreed = both_present + both_absent
    return {
        "schema": "arm-agree-1",
        "both_present": both_present,
        "both_absent": both_absent,
        "expert_only": expert_only,
        "algorithm_only": algorithm_only,
        "excluded": excluded,
        "evaluable_pairs": evaluable,
        "cohort_pairs": len(pairs),
        "agreement": None if evaluable == 0 else agreed / evaluable,
        "label": "agreement with the expert-delineation arm, not clinical accuracy",
    }


def _stage_output(payload: Mapping[str, Any] | None, stage: str) -> Mapping[str, Any] | None:
    if not isinstance(payload, Mapping):
        return None
    output = (((payload.get("result") or {}).get("stages") or {}).get(stage) or {}).get("output")
    return output if isinstance(output, Mapping) else None


def _stamp_identity(payload: Mapping[str, Any] | None) -> dict[str, Any] | None:
    output = _stage_output(payload, "delineation")
    if not isinstance(output, Mapping):
        return None
    stamp = output.get("delineator_identity")
    if not isinstance(stamp, Mapping):
        return None
    return dict(stamp)


def _within_arm_flag(spec: Mapping[str, Any], payloads: list[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Flag an arm whose selected attempts do not wear that setup's frozen identity."""
    from delineation.delineator_identity import identity_refusal

    for payload in payloads:
        stamp = _stamp_identity(payload)
        if stamp is None:
            continue
        mismatch = identity_refusal(spec, stamp)
        if mismatch is not None:
            payload_flag = mismatch.as_dict()
            payload_flag["arm"] = str((spec.get("delineator") or {}).get("strategy") or spec.get("arm") or "")
            payload_flag["setup_id"] = str(spec.get("setup_id") or "")
            return payload_flag
    return None


def _cross_arm_reason(left: Mapping[str, Any], right: Mapping[str, Any]) -> str | None:
    """Arms may use different delineators. Cohort, KB, agents, preclose, and profile may not."""
    from ecgpipeline.canonical_json import canonical_json

    if str(left.get("kb_hash") or "") != str(right.get("kb_hash") or ""):
        return "kb_hash does not match"
    if list(left.get("cohort_record_ids") or []) != list(right.get("cohort_record_ids") or []):
        return "cohort does not match"
    if str(left.get("import_fingerprint") or "") != str(right.get("import_fingerprint") or ""):
        return "cohort fingerprint does not match"
    if str(left.get("split_fingerprint") or "") != str(right.get("split_fingerprint") or ""):
        return "cohort fingerprint does not match"
    if canonical_json(dict(left.get("agents") or {})) != canonical_json(dict(right.get("agents") or {})):
        return "agents do not match"
    if canonical_json(dict(left.get("preclose") or {})) != canonical_json(dict(right.get("preclose") or {})):
        return "preclose does not match"
    if str(left.get("execution_profile") or "") != str(right.get("execution_profile") or ""):
        return "execution profile does not match"
    return None


def _set_agreement_row(reference: dict[str, str], other: dict[str, str]) -> dict[str, Any]:
    """Positive-call set agreement. A name missing from a set is not an absent call."""
    ref_names = set(reference)
    other_names = set(other)
    both = ref_names & other_names
    expert = ref_names - other_names
    algorithm = other_names - ref_names
    evaluable = len(both) + len(expert) + len(algorithm)
    return {
        "schema": "arm-agree-1",
        "both_present": len(both),
        "both_absent": 0,
        "expert_only": len(expert),
        "algorithm_only": len(algorithm),
        "excluded": 0,
        "evaluable_pairs": evaluable,
        "cohort_pairs": evaluable,
        "agreement": None if evaluable == 0 else len(both) / evaluable,
        "label": "set agreement (positive calls only)",
        "status": "compared",
    }


def _same_strategy_identity_flag(spec: Mapping[str, Any], setups: list[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Flag two setups of one strategy whose identity fields differ."""
    from delineation.delineator_identity import identity_refusal

    strategy = str((spec.get("delineator") or {}).get("strategy") or spec.get("arm") or "")
    if not strategy:
        return None
    for other in setups:
        if other is spec:
            continue
        other_strategy = str((other.get("delineator") or {}).get("strategy") or other.get("arm") or "")
        if other_strategy != strategy:
            continue
        mismatch = identity_refusal(spec, other)
        if mismatch is None:
            continue
        payload = mismatch.as_dict()
        payload["arm"] = strategy
        payload["setup_id"] = str(spec.get("setup_id") or "")
        payload["other_setup_id"] = str(other.get("setup_id") or "")
        return payload
    return None


def compare_selected_arms(root: Any, setups: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-diagnosis, per-mode agreement from selected attempts. Reference is GroundTruthLudb.

    Delineator identity is checked inside one arm, against that arm's frozen setup.
    Two setups that name the same strategy and differ in identity, including CPU
    class or onnxruntime version, are flagged and the flag names the fields.
    """
    from pathlib import Path

    from evaluation.attempt_store import attempt_is_answered, latest_attempt_status, selected_attempt
    from evaluation.diagnosis_metrics import states_from_reasoning, states_from_rules

    store = Path(root)
    prepared = []
    for spec in setups:
        delineator = spec.get("delineator") if isinstance(spec.get("delineator"), Mapping) else {}
        prepared.append({
            "setup_id": str(spec.get("setup_id") or ""),
            "digest": str(spec.get("setup_digest") or ""),
            "arm": str(spec.get("arm") or delineator.get("strategy") or ""),
            "mode": str(spec.get("mode") or ""),
            "strategy": str(delineator.get("strategy") or ""),
            "namespace": str(spec.get("dataset_namespace") or ""),
            "kb_hash": str(spec.get("kb_hash") or ""),
            "cohort": [str(item) for item in (spec.get("cohort_record_ids") or [])],
            "import_fingerprint": str(spec.get("import_fingerprint") or ""),
            "split_fingerprint": str(spec.get("split_fingerprint") or ""),
            "spec": spec,
        })
    references = [item for item in prepared if item["strategy"] == "GroundTruthLudb"]
    if not references:
        return {"status": "refused", "reason": "expert arm is missing", "rows": [], "attempt_ids": {}, "refusal": None}
    attempt_ids: dict[str, dict[str, str]] = {}
    buckets: dict[tuple[str, str, str], dict[str, Any]] = {}
    identity_flags: list[dict[str, Any]] = []
    stopped_records = 0
    answered_excluded: list[dict[str, str]] = []

    for reference in references:
        for other in prepared:
            if other["strategy"] == "GroundTruthLudb" or other["mode"] != reference["mode"]:
                continue
            reason = _cross_arm_reason(reference["spec"], other["spec"])
            if reason:
                return {"status": "refused", "reason": reason, "rows": [], "attempt_ids": {}, "refusal": None}
            ref_payloads: list[Mapping[str, Any]] = []
            other_payloads: list[Mapping[str, Any]] = []
            missing = 0
            pair_rows: list[dict[str, str]] = []
            reasoning_note = ""
            for record in reference["cohort"]:
                ref_payload = selected_attempt(
                    store, reference["digest"], dataset_namespace=reference["namespace"],
                    record_id=record, actual_kb_hash=reference["kb_hash"],
                )
                other_payload = selected_attempt(
                    store, other["digest"], dataset_namespace=other["namespace"],
                    record_id=record, actual_kb_hash=other["kb_hash"],
                )
                attempt_ids.setdefault(reference["setup_id"], {})
                attempt_ids.setdefault(other["setup_id"], {})
                if ref_payload is None or other_payload is None:
                    missing += 1
                    continue
                answered_side = [
                    side for side, item in (("reference", ref_payload), ("other", other_payload))
                    if attempt_is_answered(item)
                ]
                if answered_side:
                    # STA-495: a doctor-answered attempt is not model output; flagged, not scored.
                    missing += 1
                    answered_excluded.append({"setup_id": other["setup_id"], "record_id": record, "side": ",".join(answered_side)})
                    continue
                ref_payloads.append(ref_payload)
                other_payloads.append(other_payload)
                attempt_ids[reference["setup_id"]][record] = str(ref_payload.get("attempt_id") or "")
                attempt_ids[other["setup_id"]][record] = str(other_payload.get("attempt_id") or "")
                if other["mode"] == "reasoning":
                    ref_states, ref_kind = states_from_reasoning(_stage_output(ref_payload, "reasoning"))
                    other_states, other_kind = states_from_reasoning(_stage_output(other_payload, "reasoning"))
                    if ref_states is None or other_states is None:
                        reasoning_note = "not_implemented"
                        continue
                    for diagnosis in sorted(set(ref_states) | set(other_states)):
                        pair_rows.append({
                            "diagnosis": diagnosis,
                            "reference": "present" if diagnosis in ref_states else "",
                            "other": "present" if diagnosis in other_states else "",
                            "kind": ref_kind if ref_kind == other_kind else "not_implemented",
                        })
                    continue
                ref_states_rules = states_from_rules(_stage_output(ref_payload, "rules"))
                other_states_rules = states_from_rules(_stage_output(other_payload, "rules"))
                for diagnosis in sorted(set(ref_states_rules) | set(other_states_rules)):
                    pair_rows.append({
                        "diagnosis": diagnosis,
                        "reference": ref_states_rules.get(diagnosis, "unknown"),
                        "other": other_states_rules.get(diagnosis, "unknown"),
                        "kind": "rules",
                    })
            flag = (
                _within_arm_flag(reference["spec"], ref_payloads)
                or _within_arm_flag(other["spec"], other_payloads)
                or _same_strategy_identity_flag(other["spec"], [item["spec"] for item in prepared])
            )
            if isinstance(flag, dict) and flag.get("differing_fields") and flag not in identity_flags:
                identity_flags.append(flag)
            grouped: dict[str, list[dict[str, str]]] = {}
            for item in pair_rows:
                grouped.setdefault(item["diagnosis"], []).append(item)
            if reasoning_note == "not_implemented" and not grouped:
                key = ("", other["mode"], other["setup_id"])
                buckets[key] = {"kind": "not_implemented", "pairs": [], "incomplete": missing, "flag": flag, "arm": other["strategy"]}
            for diagnosis, items in grouped.items():
                key = (diagnosis, other["mode"], other["setup_id"])
                slot = buckets.setdefault(key, {"kind": items[0]["kind"], "pairs": [], "incomplete": 0, "flag": None, "arm": other["strategy"]})
                slot["pairs"].extend(items)
                slot["incomplete"] += missing
                if flag is not None:
                    slot["flag"] = flag
                if any(item["kind"] == "not_implemented" for item in items):
                    slot["kind"] = "not_implemented"
    for reference in references:
        for record in reference["cohort"]:
            if latest_attempt_status(
                store,
                reference["digest"],
                dataset_namespace=reference["namespace"],
                record_id=record,
            ) == "stopped_cost_cap":
                stopped_records += 1
    rows = []
    for (diagnosis, mode, _setup_id), slot in sorted(buckets.items()):
        if slot["kind"] == "not_implemented":
            row = {
                "schema": "arm-agree-1",
                "status": "not_implemented",
                "diagnosis": diagnosis,
                "mode": mode,
                "arm": slot["arm"],
                "incomplete": slot["incomplete"],
                "identity_flag": slot["flag"],
                "label": "not_implemented",
                "both_present": 0,
                "both_absent": 0,
                "expert_only": 0,
                "algorithm_only": 0,
                "evaluable_pairs": 0,
                "agreement": None,
            }
            rows.append(row)
            continue
        if slot["kind"] == "set agreement (positive calls only)":
            both = expert = algorithm = 0
            for item in slot["pairs"]:
                ref_called = item.get("reference") == "present"
                other_called = item.get("other") == "present"
                if ref_called and other_called:
                    both += 1
                elif ref_called:
                    expert += 1
                elif other_called:
                    algorithm += 1
            evaluable = both + expert + algorithm
            row = {
                "schema": "arm-agree-1",
                "both_present": both,
                "both_absent": 0,
                "expert_only": expert,
                "algorithm_only": algorithm,
                "excluded": 0,
                "evaluable_pairs": evaluable,
                "cohort_pairs": evaluable,
                "agreement": None if evaluable == 0 else both / evaluable,
                "label": "set agreement (positive calls only)",
            }
        else:
            row = paired_agreement(slot["pairs"])
        row["diagnosis"] = diagnosis
        row["mode"] = mode
        row["arm"] = slot["arm"]
        row["incomplete"] = slot["incomplete"]
        row["identity_flag"] = slot["flag"]
        row["status"] = "flagged" if slot["flag"] else "compared"
        rows.append(row)
    from delineation.delineator_identity import identity_caveats

    flags: list[str] = []
    for spec in setups:
        for flag in identity_caveats(spec, None):
            if flag not in flags:
                flags.append(flag)
    return {
        "status": "compared",
        "reason": "",
        "rows": rows,
        "attempt_ids": attempt_ids,
        "answered_excluded": answered_excluded,
        "incomplete": sum(int(slot["incomplete"]) for slot in buckets.values()),
        "stopped": stopped_records,
        "stopped_note": f"stopped: {stopped_records}",
        "refusal": None,
        "identity_flags": identity_flags,
        "flags": flags,
    }
