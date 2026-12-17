"""Automatic diagnosis ranking from rule visualization traces."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from ecgpipeline.beat_values import beat_values


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _truthy(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (int, float)) and value == 0:
        return False
    return bool(value)


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (list, tuple)):
        return _as_int(value[0]) if value else None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_bool_like(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        return True
    return type(value).__name__ in {"bool_", "bool8"}


def _boolean_values(value: Any) -> list[Any] | None:
    values = _as_list(value)
    if not values or not all(_is_bool_like(item) for item in values):
        return None
    return values


def _presence_keys(trace: dict[str, Any]) -> list[int]:
    """Beat ids of an attributed trace. Unattributed values have no beat keys."""
    return [beat for beat, _value in beat_values(trace).attributed]


def collect_boolean_truthy_beats(trace: dict[str, Any]) -> set[int]:
    """Beats where this node is boolean-True. Ignores numeric metrics and children."""
    values = _boolean_values(trace.get("value"))
    if not values:
        return set()
    keys = _presence_keys(trace)
    beats: set[int] = set()
    for index, value in enumerate(values):
        if not _truthy(value) or index >= len(keys):
            continue
        beats.add(int(keys[index]))
    return beats


def rule_is_recording_scoped(rule: dict[str, Any]) -> bool:
    """A rule with a scalar value and no beat ids covers the whole tracing.

    Missing ``value`` is not recording-scoped: older traces keep beats on children.
    """
    beat_ids = [sample for sample in (_as_int(b) for b in (rule.get("beat_ids") or [])) if sample is not None]
    if beat_ids:
        return False
    value = rule.get("value")
    if value is None or isinstance(value, list):
        return False
    return True


def rule_index_fraction(rule: dict[str, Any]) -> float:
    if rule_is_recording_scoped(rule):
        return 1.0 if _truthy(rule.get("value")) else 0.0
    own = _boolean_values(rule.get("value"))
    if own:
        true_count = sum(1 for item in own if _truthy(item))
        return true_count / float(len(own))
    best = 0.0
    traces = rule.get("triggered_symptoms") or []
    for trace in traces:
        if not isinstance(trace, dict):
            continue
        values = _boolean_values(trace.get("value"))
        if not values:
            continue
        true_count = sum(1 for item in values if _truthy(item))
        best = max(best, true_count / float(len(values)))
    if not traces and not own and rule.get("satisfied"):
        return 1.0
    return best


def rule_truthy_beats(rule: dict[str, Any]) -> set[int]:
    """Beats where the rule formula is True, not where a child metric is non-zero.

    A recording-scoped scalar is true for the whole card and has no beat ids.
    """
    if rule_is_recording_scoped(rule):
        return set()
    own_values = _boolean_values(rule.get("value"))
    if own_values is not None:
        return collect_boolean_truthy_beats(rule)
    beats: set[int] = set()
    for trace in rule.get("triggered_symptoms") or []:
        if isinstance(trace, dict):
            beats.update(collect_boolean_truthy_beats(trace))
    return beats


def rank_diagnoses(visualization: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order diagnoses by concurrent rule support, then index fraction."""
    groups: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for rule in visualization:
        diagnoses = rule.get("resulting_diagnoses") or ["(no diagnosis)"]
        for name in diagnoses:
            key = str(name).strip() or "(no diagnosis)"
            if key not in groups:
                groups[key] = []
                order.append(key)
            if not any(item.get("rule_name") == rule.get("rule_name") for item in groups[key]):
                groups[key].append(rule)

    scored: list[dict[str, Any]] = []
    for name in order:
        rules = groups[name]
        satisfied = [rule for rule in rules if rule.get("satisfied") is not False]
        beat_to_rules: dict[int, set[str]] = {}
        recording_names: list[str] = []
        for rule in satisfied:
            rule_name = str(rule.get("rule_name") or "")
            if rule_is_recording_scoped(rule):
                if _truthy(rule.get("value")):
                    recording_names.append(rule_name)
                continue
            for beat in rule_truthy_beats(rule):
                beat_to_rules.setdefault(beat, set()).add(rule_name)
        for names in beat_to_rules.values():
            names.update(recording_names)
        concurrent = max((len(names) for names in beat_to_rules.values()), default=1 if satisfied else 0)
        if satisfied and concurrent == 0:
            concurrent = 1
        fraction = max((rule_index_fraction(rule) for rule in satisfied), default=0.0)
        active = bool(satisfied)
        scored.append(
            {
                "name": name,
                "active": active,
                "concurrent_support": int(concurrent),
                "index_fraction": float(fraction),
                "source": "auto",
                "modified": False,
                "rationale": None,
                "citations": [],
                "motivations": [],
                "active_r_peaks": [],
            }
        )

    scored.sort(
        key=lambda item: (
            0 if item["active"] else 1,
            -int(item["concurrent_support"]),
            -float(item["index_fraction"]),
            str(item["name"]),
        )
    )
    for index, item in enumerate(scored):
        item["rank"] = index
    return scored


def inactive_diagnosis_entry(name: str) -> dict[str, Any]:
    return {
        "name": str(name),
        "active": False,
        "concurrent_support": 0,
        "index_fraction": 0.0,
        "source": "auto",
        "modified": False,
        "rationale": None,
        "citations": [],
        "motivations": [],
        "active_r_peaks": [],
        "rank": 0,
    }


def apply_math_ranking(
    visualization: Iterable[dict[str, Any]] | None,
    window_peaks: Sequence[int],
    diagnosis_names: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Rank one combined window the way the prerecorded evaluator does.

    Diagnoses the math list missed are appended as inactive rows. Each row's
    ``active_r_peaks`` are the beats where a rule for that diagnosis is true.
    """
    rules = [rule for rule in (visualization or []) if isinstance(rule, dict)]
    ranking = expand_ranking_with_names(rank_diagnoses(rules), list(diagnosis_names or []))
    peaks = [int(peak) for peak in window_peaks]
    for item in ranking:
        math_peaks: set[int] = set()
        for rule in rules:
            if item["name"] not in (rule.get("resulting_diagnoses") or []):
                continue
            if rule.get("satisfied") is False:
                continue
            for ordinal in rule_truthy_beats(rule):
                if 0 <= int(ordinal) < len(peaks):
                    math_peaks.add(peaks[int(ordinal)])
        item["active_r_peaks"] = sorted(math_peaks)
    return ranking


def expand_ranking_with_names(
    ranking: list[dict[str, Any]],
    names: Iterable[str],
) -> list[dict[str, Any]]:
    """Append diagnoses the math list missed, as inactive rows (end of list)."""
    existing = {str(item.get("name") or "") for item in ranking}
    extra = [
        inactive_diagnosis_entry(name)
        for name in names
        if str(name).strip() and str(name) not in existing
    ]
    if not extra:
        return ranking
    merged = list(ranking) + extra
    for index, item in enumerate(merged):
        item["rank"] = index
    return merged
