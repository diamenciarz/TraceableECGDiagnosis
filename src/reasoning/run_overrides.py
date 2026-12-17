"""Run-level fiducial, feature, rule, and qualifier overrides.

Entries live on the reasoning run (``overrides`` store), never in the KB or
the shared delineation / rule caches. Last write for the same target wins.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from graph_building.run_state import thaw
from reasoning.errors import tool_error
from reasoning.run_state import OVERRIDES_STORE, ReasoningRunState
from symptom_detection.beat_ir import FIDUCIAL_KEYS
from symptom_detection.ecg_features import MM_PER_MV

SCHEMA_VERSION = 1
KIND_FIDUCIAL = "fiducial"
KIND_FEATURE = "feature"
KIND_RULE = "rule"
KIND_QUALIFIER = "qualifier"
KIND_BEAT_ARTIFACT = "beat_artifact"
BY_SIGNAL_CHECK = "signal_check"
OVERRIDE_KINDS = (KIND_FIDUCIAL, KIND_FEATURE, KIND_RULE, KIND_QUALIFIER, KIND_BEAT_ARTIFACT)
BEATS_RECORDING = "recording"

SIGNAL_CHECK_WORKER_ID = "signal_check"


def fiducial_label(key: str) -> str:
    """``P_onsets`` → ``p_onset``; absent keys stay empty."""
    text = str(key or "").strip()
    if not text:
        return ""
    lower = text.lower()
    return lower[:-1] if lower.endswith("s") else lower


FIDUCIAL_LABELS: dict[str, str] = {key: fiducial_label(key) for key in FIDUCIAL_KEYS}
LABEL_TO_FIDUCIAL: dict[str, str] = {label: key for key, label in FIDUCIAL_LABELS.items()}


def blank_overrides() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "entries": [],
        "effects": [],
        "summary": "",
        "finished": False,
        "reran": False,
        "flags": [],
        "checks": {"run": 0, "flagged": 0},
        "agent_called": False,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, str):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def next_entry_id(entries: Iterable[Mapping[str, Any]]) -> str:
    taken: set[str] = set()
    for item in entries:
        if not isinstance(item, Mapping):
            continue
        text = str(item.get("id") or "").strip()
        if text:
            taken.add(text)
    index = 1
    while f"e{index}" in taken:
        index += 1
    return f"e{index}"


def ensure_entry_ids(entries: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for raw in entries:
        if not isinstance(raw, Mapping):
            continue
        item = dict(raw)
        if not str(item.get("id") or "").strip():
            item["id"] = next_entry_id(out)
        out.append(item)
    return out


def _effect_rows(rows: Iterable[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for raw in rows or []:
        if not isinstance(raw, Mapping):
            continue
        row = {
            "entry_ids": [str(item).strip() for item in (raw.get("entry_ids") or []) if str(item).strip()],
            "changed": [
                _json_safe(dict(item))
                for item in (raw.get("changed") or [])
                if isinstance(item, Mapping)
            ],
        }
        for key, value in raw.items():
            if key in {"entry_ids", "changed"}:
                continue
            row[str(key)] = _json_safe(value)
        out.append(row)
    return out


def _flag_fields(payload: Mapping[str, Any]) -> dict[str, Any]:
    """The code-check state the signal-check phase stores next to the entries."""
    checks = payload.get("checks") if isinstance(payload.get("checks"), Mapping) else {}
    return {
        "flags": [_json_safe(dict(item)) for item in (payload.get("flags") or []) if isinstance(item, Mapping)],
        "checks": {
            "run": int(checks.get("run") or 0),
            "flagged": int(checks.get("flagged") or 0),
        },
        "agent_called": bool(payload.get("agent_called")),
    }


def load_overrides(state: ReasoningRunState) -> dict[str, Any]:
    payload = thaw(state.read().payload(OVERRIDES_STORE))
    if not isinstance(payload, dict):
        return blank_overrides()
    entries = [dict(item) for item in (payload.get("entries") or []) if isinstance(item, dict)]
    return {
        "schema_version": int(payload.get("schema_version") or SCHEMA_VERSION),
        "entries": entries,
        "effects": _effect_rows(payload.get("effects")),
        "summary": str(payload.get("summary") or ""),
        "finished": bool(payload.get("finished")),
        "reran": bool(payload.get("reran")),
        **_flag_fields(payload),
    }


def save_overrides(state: ReasoningRunState, payload: Mapping[str, Any], *, label: str = "overrides") -> dict[str, Any]:
    body = {
        "schema_version": SCHEMA_VERSION,
        "entries": [dict(item) for item in (payload.get("entries") or []) if isinstance(item, dict)],
        "effects": _effect_rows(payload.get("effects")),
        "summary": str(payload.get("summary") or ""),
        "finished": bool(payload.get("finished")),
        "reran": bool(payload.get("reran")),
        **_flag_fields(payload),
    }
    with state.write(label) as tx:
        tx.replace(OVERRIDES_STORE, body)
    return body


def record_override_effect(
    state: ReasoningRunState,
    entry_ids: Iterable[Any],
    changed: Iterable[Mapping[str, Any]] | None,
    *,
    label: str = "override_effect",
    graph: Any = None,
    beat_artifacts: Iterable[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    current = load_overrides(state)
    current["entries"] = ensure_entry_ids(current.get("entries") or [])
    ids = [str(item).strip() for item in entry_ids if str(item).strip()]
    changed_rows = [_json_safe(dict(row)) for row in (changed or []) if isinstance(row, Mapping)]
    _ = graph
    effect: dict[str, Any] = {
        "entry_ids": ids,
        "changed": changed_rows,
    }
    artifact_rows = [_json_safe(dict(row)) for row in (beat_artifacts or []) if isinstance(row, Mapping)]
    if artifact_rows:
        effect["beat_artifacts"] = artifact_rows
    current["effects"] = list(current.get("effects") or []) + [effect]
    return save_overrides(state, current, label=label)


def effect_for_entry(entry_id: str, effects: Iterable[Mapping[str, Any]] | None) -> dict[str, Any] | None:
    wanted = str(entry_id or "").strip()
    if not wanted:
        return None
    for raw in effects or []:
        if not isinstance(raw, Mapping):
            continue
        ids = [str(item).strip() for item in (raw.get("entry_ids") or [])]
        if wanted in ids:
            return dict(raw)
    return None


def reason_error(reason: Any) -> str | None:
    """Require a non-empty reason (same job as V2 edit motivation: say why)."""
    if str(reason or "").strip():
        return None
    return "a reason is required"


def reason_tool_error(field: str = "reason") -> str:
    return tool_error(
        field,
        "a reason is required",
        "one sentence that locates the mistake",
    )


def canonical_fiducial(name: Any) -> str | None:
    text = str(name or "").strip()
    if not text:
        return None
    if text in FIDUCIAL_KEYS:
        return text
    lower = text.lower()
    for key in FIDUCIAL_KEYS:
        if key.lower() == lower:
            return key
    mapped = LABEL_TO_FIDUCIAL.get(lower)
    return mapped


def allowed_fiducials() -> list[str]:
    return list(FIDUCIAL_KEYS)


def units_payload() -> dict[str, Any]:
    return {"signal": "mV", "mm_per_mV": MM_PER_MV}


def _entry_key(item: Mapping[str, Any]) -> tuple[Any, ...]:
    kind = str(item.get("kind") or "")
    lead = str(item.get("lead") or "")
    if kind == KIND_FIDUCIAL:
        return (kind, lead, item.get("beat"), str(item.get("fiducial") or ""))
    if kind == KIND_FEATURE:
        return (kind, lead, str(item.get("feature") or ""), str(item.get("beats") or "all"))
    if kind == KIND_RULE:
        return (kind, str(item.get("rule") or ""), str(item.get("beats") or "all"))
    if kind == KIND_QUALIFIER:
        return (kind, str(item.get("qualifier") or ""))
    if kind == KIND_BEAT_ARTIFACT:
        return (kind, item.get("r_peak_sample"))
    return (kind, lead, str(item.get("feature") or item.get("rule") or ""), str(item.get("beats") or "all"))


def effective_entries(entries: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Last write for the same target wins."""
    last: dict[tuple[Any, ...], dict[str, Any]] = {}
    order: list[tuple[Any, ...]] = []
    for raw in entries:
        if not isinstance(raw, Mapping):
            continue
        item = dict(raw)
        key = _entry_key(item)
        if key not in last:
            order.append(key)
        last[key] = item
    return [last[key] for key in order]


def qualifier_entry_before(
    state: ReasoningRunState,
    qid: str,
    *,
    prior_facts: Mapping[str, Any] | None = None,
) -> Any:
    """Qualifier fact row before a new judgement, or ``None`` when still pending."""
    if prior_facts is not None:
        prior = prior_facts.get(qid)
    else:
        from reasoning.qualifier_eval import load_facts

        prior = load_facts(state).get(qid) if qid else None
    return dict(prior) if isinstance(prior, Mapping) else None


def attach_qualifier_before(
    state: ReasoningRunState,
    entry: Mapping[str, Any],
    *,
    prior_facts: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    item = dict(entry)
    if str(item.get("kind") or "") == KIND_QUALIFIER and "before" not in item:
        qid = str(item.get("qualifier") or "").strip()
        item["before"] = qualifier_entry_before(state, qid, prior_facts=prior_facts)
    return item


def append_entry(state: ReasoningRunState, entry: Mapping[str, Any]) -> dict[str, Any]:
    current = load_overrides(state)
    item = attach_qualifier_before(state, entry)
    existing = list(current.get("entries") or [])
    if not str(item.get("id") or "").strip():
        item["id"] = next_entry_id(existing)
    current["entries"] = existing + [item]
    return save_overrides(state, current, label="signal_check_override")


def mark_finished(state: ReasoningRunState, summary: str) -> dict[str, Any]:
    current = load_overrides(state)
    current["summary"] = str(summary or "").strip()
    current["finished"] = True
    return save_overrides(state, current, label="signal_check_finish")


def mark_reran(state: ReasoningRunState) -> dict[str, Any]:
    current = load_overrides(state)
    current["reran"] = True
    return save_overrides(state, current, label="signal_check_rerun")


def has_edits(payload: Mapping[str, Any] | None) -> bool:
    entries = payload.get("entries") if isinstance(payload, Mapping) else None
    return bool(entries)


def fiducial_entries(payload: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    return [
        dict(item)
        for item in effective_entries((payload or {}).get("entries") or [])
        if str(item.get("kind") or "") == KIND_FIDUCIAL
    ]


def feature_entries(payload: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    return [
        dict(item)
        for item in effective_entries((payload or {}).get("entries") or [])
        if str(item.get("kind") or "") == KIND_FEATURE
    ]


def rule_entries(payload: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    return [
        dict(item)
        for item in effective_entries((payload or {}).get("entries") or [])
        if str(item.get("kind") or "") == KIND_RULE
    ]


def qualifier_entries(payload: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    return [
        dict(item)
        for item in effective_entries((payload or {}).get("entries") or [])
        if str(item.get("kind") or "") == KIND_QUALIFIER
    ]


def beat_artifact_entries(payload: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    return [
        dict(item)
        for item in effective_entries((payload or {}).get("entries") or [])
        if str(item.get("kind") or "") == KIND_BEAT_ARTIFACT
    ]


def artifact_peak_samples(entries: Iterable[Mapping[str, Any]] | None) -> frozenset[int]:
    """Window R-peak samples the signal check flagged as artifact."""
    out: set[int] = set()
    for item in effective_entries(entries or []):
        if str(item.get("kind") or "") != KIND_BEAT_ARTIFACT:
            continue
        try:
            out.add(int(item.get("r_peak_sample")))
        except (TypeError, ValueError):
            continue
    return frozenset(out)
