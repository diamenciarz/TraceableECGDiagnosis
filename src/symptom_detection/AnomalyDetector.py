import json
from delineation.delineation_utils import Signal
from symptom_detection.array_utils import _get_index_ranges, _normalize_indexes
from symptom_detection.beat_ir import DelineationIR
from ecgpipeline.beat_values import beat_values
from symptom_detection.graph_loading import load_graphml
from symptom_detection.ecg_features import compute_ecg_metrics
from kb.formula_compare import compared_constants as _compared_constants
from kb.patient_datatypes import ALLOWED_VALUES_ATTR, decode_allowed_values
from symptom_detection.patient_values import (
    UNAVAILABLE,
    coerce_patient_value,
    lookup_subject,
    normalize_patient_datatype,
)
from symptom_detection.formula_engine import FormulaRejected
from symptom_detection.formula_engine import evaluate_formula as interpret_formula


def _formula_names(formula: str) -> list[str]:
    """Names in a formula. A rejected formula names nothing and stays unknown."""
    from graph_building.GraphBuilder import formula_variable_names

    try:
        return formula_variable_names(str(formula or ""))
    except ValueError:
        return []
from symptom_detection.kleene_logic import (
    is_missing_scalar as _is_missing_scalar,
    kleene_or_scalar as _kleene_or_scalar,
)
from symptom_detection.provenance import SymptomEvaluation, to_json_value
from typing import Any, Dict, List, Mapping, Sequence
from pathlib import Path
import networkx as nx
import numpy as np
import re


def _listing_number_candidates(constants: list[float]) -> list[float]:
    """Just below and just above each cut, and the cut itself.

    Cuts come from the formula. The cut is included so ``==``, ``>=``, and
    ``<=`` can match; either side alone cannot. A field the formula does not
    compare with a number is tried at ``0`` and ``1`` (falsy and truthy).
    """
    if not constants:
        return [0.0, 1.0]
    values: list[float] = []
    seen: set[float] = set()

    def add(value: float) -> None:
        key = round(float(value), 9)
        if key in seen:
            return
        seen.add(key)
        values.append(float(value))

    for constant in constants:
        delta = max(abs(constant) * 1e-6, 1e-6)
        add(constant - delta)
        add(constant)
        add(constant + delta)
    return values


def _number_candidates(constants: list[float]) -> list[float]:
    """Just below, the constant, and just above each cut, plus one neutral value.

    The constant itself is included so ``==`` can match. When the formula does
    not compare the field to a number, ``0`` and ``1`` stand in for falsy and
    truthy. Neutral is ``0`` unless that collides with a cut, then the next
    integer.
    """
    values: list[float] = []
    seen: set[float] = set()

    def add(value: float) -> None:
        key = round(float(value), 9)
        if key in seen:
            return
        seen.add(key)
        values.append(float(value))

    if constants:
        for constant in constants:
            delta = max(abs(constant) * 1e-6, 1e-6)
            add(constant - delta)
            add(constant)
            add(constant + delta)
        neutral = 0.0
        guard = 0
        while any(abs(item - neutral) <= 1e-9 for item in values) and guard < 20:
            neutral += 1.0
            guard += 1
        add(neutral)
        return values
    add(0.0)
    add(1.0)
    return values


def _rule_outcome_signature(row: dict[str, Any]) -> str:
    if row.get("unavailable"):
        return "unavailable"
    return json.dumps(
        {"satisfied": bool(row.get("satisfied")), "value": row.get("value")},
        sort_keys=True,
        default=str,
    )


def _rule_outputs_can_change(rows: list[dict[str, Any]]) -> bool:
    """True when candidates disagree, or any candidate makes the rule fire.

    Under Kleene logic, a missing operand can still leave a rule evaluable
    with value ``None``. Candidates that all match the same outcome signature
    do not count unless one satisfies a rule that was not satisfied before.
    """
    if not rows:
        return False
    signatures = [_rule_outcome_signature(row) for row in rows]
    satisfied = any(not row.get("unavailable") and bool(row.get("satisfied")) for row in rows)
    if len(set(signatures)) > 1:
        return True
    return satisfied


def _probe_would_change(baseline: dict[str, Any], probes: list[dict[str, Any]]) -> bool:
    """Probe rows change the conclusion, and they are not identical to baseline.

    Identical firing rows count as a change only when the baseline was not
    already satisfied. Evaluable-but-unknown baselines compare by signature.
    """
    if not probes or not _rule_outputs_can_change(probes):
        return False
    base = _rule_outcome_signature(baseline)
    if all(_rule_outcome_signature(row) == base for row in probes):
        return False
    return True


def _probe_change_kind(baseline: dict[str, Any], probes: list[dict[str, Any]]) -> str:
    signatures = {_rule_outcome_signature(row) for row in probes}
    if len(signatures) > 1:
        return "output"
    if baseline.get("unavailable") and any(row.get("satisfied") for row in probes):
        return "unavailable_to_satisfied"
    return "output"


def _plain_probe_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return to_json_value(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _public_probe_value(row: dict[str, Any]) -> Any:
    if row.get("unavailable"):
        return None
    return row.get("value")


def _distinct_probe_values(rows: list[dict[str, Any]]) -> Any:
    found: list[Any] = []
    for row in rows:
        value = _public_probe_value(row)
        if any(value == earlier for earlier in found):
            continue
        found.append(value)
    if len(found) == 1:
        return found[0]
    return found


# One inspect_missing call names at most this many fields. The cartesian
# product of formula candidates is capped so a probe stays a read, not a search.
MAX_MISSING_FIELDS = 4
MAX_MISSING_ASSIGNMENTS = 32

# Listing walks one diagnosis at a time and keeps only minimal sets. Three is
# an own choice, in line with the three missing blocks a report may carry.
MAX_VALUE_SET_SIZE = 3
# Stop after this many conclusion checks for one diagnosis. Wider cones report
# truncated instead of searching every combination.
MAX_VALUE_SET_ASSIGNMENTS = 256
# A single set whose candidate product is larger than this is not expanded.
MAX_VALUE_SET_PRODUCT = 64

_VALUE_SET_EFFECTS = (
    "becomes met",
    "no longer met",
    "becomes evaluable",
    "no longer evaluable",
)
_VALUE_SET_EFFECT_RANK = {name: index for index, name in enumerate(_VALUE_SET_EFFECTS)}


def _missing_ids_message(catalog: list[dict[str, Any]]) -> str:
    ids = [str(row["id"]) for row in catalog if row.get("id")]
    if not ids:
        return "Missing fields: (none)."
    return "Missing fields: " + ", ".join(ids) + "."


def _unavailable_probe_row() -> dict[str, Any]:
    return {"unavailable": True, "satisfied": False, "value": None}


def _decided_probe_row(item: Any) -> dict[str, Any]:
    flag = bool(item)
    if isinstance(item, (bool, np.bool_)):
        value: Any = flag
    else:
        value = _plain_probe_value(item)
    return {"unavailable": False, "satisfied": flag, "value": value}


def _mini_from_rule(rule: dict[str, Any] | None, beat: int | None) -> dict[str, Any]:
    if not rule or rule.get("unavailable"):
        return _unavailable_probe_row()
    value = rule.get("value")
    if isinstance(value, list) and beat is not None:
        item = None
        found = False
        for raw_beat, raw_item in beat_values(rule).attributed:
            if raw_beat == int(beat):
                item = raw_item
                found = True
                break
        if not found or item is None:
            if not rule.get("unavailable"):
                return {"unavailable": False, "satisfied": False, "value": None}
            return _unavailable_probe_row()
        return _decided_probe_row(item)
    if value is None:
        if rule.get("unavailable"):
            return _unavailable_probe_row()
        return {
            "unavailable": False,
            "satisfied": bool(rule.get("satisfied")),
            "value": None,
        }
    if isinstance(value, list):
        if not value or all(item is None for item in value):
            return _unavailable_probe_row()
        return {
            "unavailable": False,
            "satisfied": bool(rule.get("satisfied")),
            "value": [_plain_probe_value(item) for item in value],
        }
    return {
        "unavailable": False,
        "satisfied": bool(rule.get("satisfied")),
        "value": _plain_probe_value(value),
    }


def _mini_from_diagnosis(snap: dict[str, Any] | None, beat: int | None) -> dict[str, Any]:
    if not snap:
        return _unavailable_probe_row()
    value = snap.get("value")
    if isinstance(value, list) and beat is not None:
        item = None
        found = False
        for raw_beat, raw_item in beat_values(snap).attributed:
            if raw_beat == int(beat):
                item = raw_item
                found = True
                break
        if not found or item is None:
            return _unavailable_probe_row()
        return _decided_probe_row(item)
    if beat is not None and not isinstance(value, list):
        if value is None or not snap.get("available"):
            return _unavailable_probe_row()
        return _decided_probe_row(value)
    if value is None or not snap.get("available"):
        return _unavailable_probe_row()
    if isinstance(value, list):
        if not value or all(item is None for item in value):
            return _unavailable_probe_row()
        return _decided_probe_row(any(bool(item) for item in value if item is not None))
    return _decided_probe_row(value)


def _diagnosis_snap(ev: SymptomEvaluation) -> dict[str, Any]:
    raw = ev.value
    if isinstance(raw, np.ndarray):
        value = to_json_value(raw)
    else:
        value = _plain_probe_value(raw)
    beats: list[int] = []
    if ev.beat_ids is not None and getattr(ev.beat_ids, "size", 0):
        beats = [int(beat) for beat in np.asarray(ev.beat_ids).tolist()]
    return {
        "value": value,
        "beat_ids": beats,
        "available": bool(ev.trace.get("available")),
    }


def _change_record(
    node_id: str,
    baseline: dict[str, Any],
    probes: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not _probe_would_change(baseline, probes):
        return None
    return {
        "id": node_id,
        "change": _probe_change_kind(baseline, probes),
        "before": _public_probe_value(baseline),
        "after": _distinct_probe_values(probes),
    }


def _coerce_candidate(row: dict[str, Any], raw: Any) -> tuple[Any, str | None]:
    if raw is None or isinstance(raw, (dict, list, tuple)):
        return None, (
            f"Value for {row['id']!r} must be a {row['datatype']}, not a list or object."
        )
    coerced = coerce_patient_value(
        raw,
        row["datatype"],
        allowed_values=row.get(ALLOWED_VALUES_ATTR),
        node_id=str(row.get("id") or row.get("node_name") or ""),
    )
    if coerced is UNAVAILABLE:
        return None, f"Value for {row['id']!r} must be a {row['datatype']}."
    return coerced, None


def _public_patient_field(row: dict[str, Any]) -> dict[str, str]:
    return {
        "id": str(row.get("id") or ""),
        "label": str(row.get("label") or ""),
        "datatype": str(row.get("datatype") or ""),
        "unit": str(row.get("unit") or ""),
        "subject_key": str(row.get("subject_key") or ""),
        "description": str(row.get("description") or ""),
    }


def _public_candidate(value: Any) -> Any:
    """JSON value for a candidate that was actually probed."""
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        rounded = round(value, 9)
        nearest = round(rounded)
        if abs(rounded - nearest) <= 1e-9:
            return int(nearest)
        return rounded
    return value


def _effect_between(baseline: dict[str, Any], probe: dict[str, Any]) -> str | None:
    """How one beat's diagnosis conclusion moved, or None when it did not."""
    if _rule_outcome_signature(baseline) == _rule_outcome_signature(probe):
        return None
    base_unavailable = bool(baseline.get("unavailable"))
    probe_unavailable = bool(probe.get("unavailable"))
    base_met = (not base_unavailable) and bool(baseline.get("satisfied"))
    probe_met = (not probe_unavailable) and bool(probe.get("satisfied"))
    if probe_met and not base_met:
        return "becomes met"
    if base_met and not probe_met:
        return "no longer met"
    if base_unavailable and not probe_unavailable:
        return "becomes evaluable"
    if not base_unavailable and probe_unavailable:
        return "no longer evaluable"
    return None


def _recording_effects(
    baseline: dict[str, Any] | None,
    probe: dict[str, Any] | None,
    n_beats: int,
) -> set[str]:
    """Effects across the recording. Any changed beat counts."""
    ordinals: list[int | None] = list(range(n_beats)) if n_beats else [None]
    effects: set[str] = set()
    for ordinal in ordinals:
        effect = _effect_between(
            _mini_from_diagnosis(baseline, ordinal),
            _mini_from_diagnosis(probe, ordinal),
        )
        if effect:
            effects.add(effect)
    return effects


def _primary_effect(effects: set[str]) -> str:
    """Strongest change when beats disagree. Met outranks merely evaluable."""
    return min(effects, key=lambda name: _VALUE_SET_EFFECT_RANK.get(name, 9))


def _note_missing_input(bucket: dict[str, list[str]], rule: str, var: str) -> None:
    names = bucket.setdefault(rule, [])
    if var not in names:
        names.append(var)


def _none_positions(values: Any, beat_ids: list[Any]) -> list[int]:
    if not isinstance(values, np.ndarray) or values.dtype != object or not beat_ids:
        return []
    items = np.atleast_1d(values).tolist()
    if len(items) != len(beat_ids):
        return []
    return [int(beat) for beat, item in zip(beat_ids, items) if item is None]


def _value_array_from_items(items: list[Any]) -> np.ndarray:
    if not items:
        return np.array([], dtype=object)
    if any(item is None for item in items):
        return np.array(items, dtype=object)
    if all(isinstance(item, (bool, np.bool_)) for item in items):
        return np.asarray([bool(item) for item in items], dtype=bool)
    try:
        arr = np.asarray(items)
    except (TypeError, ValueError):
        return np.array(items, dtype=object)
    if arr.dtype == object:
        return np.array(items, dtype=object)
    return arr


def _normalize_rule_overrides(raw: Mapping[str, Any] | Sequence[Any] | None) -> list[dict[str, Any]]:
    """Turn a dict or list of rule overrides into ``[{rule, value, beat_ids}]``."""
    if raw is None:
        return []
    items: list[Any]
    if isinstance(raw, Mapping):
        if "entries" in raw:
            items = list(raw.get("entries") or [])
        elif "rule" in raw or "name" in raw:
            items = [raw]
        else:
            items = []
            for key, value in raw.items():
                if isinstance(value, Mapping):
                    items.append({"rule": key, **dict(value)})
                elif isinstance(value, bool):
                    items.append({"rule": key, "value": value, "beat_ids": None})
            return [_coerce_rule_override(item) for item in items if _coerce_rule_override(item)]
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        return []
    out: list[dict[str, Any]] = []
    for item in items:
        coerced = _coerce_rule_override(item)
        if coerced:
            out.append(coerced)
    return out


def _coerce_rule_override(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, Mapping):
        return None
    kind = str(item.get("kind") or "rule").strip().lower()
    if kind not in {"", "rule"}:
        return None
    rule = str(item.get("rule") or item.get("name") or "").strip()
    if not rule:
        return None
    if "value" not in item:
        return None
    flag = item.get("value")
    if not isinstance(flag, bool):
        text = str(flag or "").strip().lower()
        if text in {"true", "yes", "1"}:
            flag = True
        elif text in {"false", "no", "0"}:
            flag = False
        else:
            return None
    beat_ids = item.get("beat_ids")
    if beat_ids is not None:
        parsed: list[int] = []
        for raw in beat_ids if isinstance(beat_ids, (list, tuple)) else [beat_ids]:
            try:
                parsed.append(int(raw))
            except (TypeError, ValueError):
                continue
        beat_ids = parsed
    return {"rule": rule, "value": bool(flag), "beat_ids": beat_ids}


def _ir_beat_ids(ir: Any) -> list[int]:
    beats = getattr(ir, "beats", None) or []
    out: list[int] = []
    for beat in beats:
        try:
            out.append(int(getattr(beat, "beat_id")))
        except (TypeError, ValueError, AttributeError):
            continue
    return out


def _apply_rule_overlays(
    items: Sequence[Mapping[str, Any]],
    values: Any,
    indexes: Any,
    beat_ids: Any,
    ir: Any,
) -> tuple[Any, Any, Any]:
    ir_ids = _ir_beat_ids(ir)
    current_values, current_indexes, current_ids = values, indexes, beat_ids
    for item in items:
        flag = bool(item.get("value"))
        targets = item.get("beat_ids")
        if targets is None:
            if ir_ids:
                current_values = np.array([flag] * len(ir_ids), dtype=bool)
                current_ids = np.asarray(ir_ids, dtype=int)
                current_indexes = np.array([], dtype=int)
            else:
                current_values = flag
                current_ids = np.array([], dtype=int)
                current_indexes = np.array([], dtype=int)
            continue
        current_values, current_indexes, current_ids = _overlay_rule_beats(
            current_values,
            current_indexes,
            current_ids,
            ir_ids,
            {int(item) for item in targets},
            flag,
        )
    return current_values, current_indexes, current_ids


def _overlay_rule_beats(
    values: Any,
    indexes: Any,
    beat_ids: Any,
    ir_ids: Sequence[int],
    targets: set[int],
    flag: bool,
) -> tuple[Any, Any, Any]:
    ids: list[int] = []
    if getattr(beat_ids, "size", 0):
        ids = [int(item) for item in np.asarray(beat_ids).tolist()]
    elif ir_ids:
        ids = [int(item) for item in ir_ids]
    vals: list[Any] = []
    if isinstance(values, np.ndarray):
        vals = list(np.atleast_1d(values).tolist())
    elif ids:
        vals = [bool(values)] * len(ids)
    by_id: dict[int, Any] = {}
    if ids and len(vals) == len(ids):
        by_id = {beat: value for beat, value in zip(ids, vals)}
    elif ids and len(vals) == 1:
        by_id = {beat: vals[0] for beat in ids}
    elif ids:
        by_id = {beat: False for beat in ids}
    for beat in targets:
        by_id[int(beat)] = flag
    ordered = [beat for beat in ids if beat in by_id]
    for beat in sorted(targets):
        if beat not in ordered:
            ordered.append(beat)
    if not ordered:
        return flag, np.array([], dtype=int), np.array([], dtype=int)
    new_vals = [by_id[beat] for beat in ordered]
    if any(item is None for item in new_vals):
        array = np.array(new_vals, dtype=object)
    else:
        array = np.array([bool(item) for item in new_vals], dtype=bool)
    return array, np.array([], dtype=int) if indexes is None else indexes, np.asarray(ordered, dtype=int)


class AnomalyDetector:
    def __init__(self, graph: nx.DiGraph | None = None, script_root: Path | str | None = None):
        self.graph = graph
        self.script_root = Path(script_root) if script_root else None

    @staticmethod
    def load_graph(graph_path: Path) -> nx.DiGraph:
        """Load a directed graph from GraphML."""
        graph = load_graphml(graph_path)
        return nx.DiGraph(graph)

    @classmethod
    def from_graphml(cls, graph_path: Path) -> "AnomalyDetector":
        """Create an AnomalyDetector instance from a GraphML file path."""
        path = Path(graph_path)
        return cls(cls.load_graph(path), script_root=path.parent)

    @staticmethod
    def _as_bool(value: Any) -> Any:
        """Element-wise truthiness for arrays; Python ``bool`` for scalars."""
        if isinstance(value, np.ndarray) and value.ndim > 0:
            items = [
                None if _is_missing_scalar(item) else bool(item)
                for item in np.asarray(value, dtype=object).ravel().tolist()
            ]
            shape = tuple(int(n) for n in np.asarray(value).shape)
            arr = np.array(items, dtype=object).reshape(shape)
            if any(_is_missing_scalar(item) for item in items):
                return arr
            return arr.astype(bool)
        if _is_missing_scalar(value):
            return None
        return bool(value)

    def evaluate_formula(
        self,
        formula: str,
        context: Dict[str, tuple[float | np.ndarray, np.ndarray]],
    ) -> Any:
        """Evaluate one formula with the closed-grammar interpreter.

        Context values are ``(value, index)`` pairs. A missing operand stays
        unknown unless Kleene ``and`` / ``or`` decides it. Arrays are
        length-aligned when more than one length is present. Index ranges are
        still taken from the aligned inputs. ``FormulaRejected`` propagates.
        """
        variables = {k: v[0] for k, v in context.items()}

        array_lengths = {
            name: int(np.atleast_1d(val).shape[0])
            for name, val in variables.items()
            if isinstance(val, np.ndarray)
        }
        if array_lengths:
            unique_lengths = set(array_lengths.values())
            if len(unique_lengths) > 1:
                if 0 in unique_lengths:
                    for name in list(variables.keys()):
                        val = variables[name]
                        if isinstance(val, np.ndarray):
                            variables[name] = AnomalyDetector._empty_like_value(val)
                else:
                    min_len = min(unique_lengths)
                    for name, val in list(variables.items()):
                        if isinstance(val, np.ndarray):
                            variables[name] = np.atleast_1d(val)[:min_len]

        context_indexes = []
        for name, (val, idx) in context.items():
            if name in variables and isinstance(variables[name], np.ndarray):
                aligned_len = int(np.atleast_1d(variables[name]).shape[0])
                idx_arr = np.asarray(idx)
                if idx_arr.size == 0 or aligned_len == 0:
                    continue
                if AnomalyDetector._indexes_are_per_beat(idx_arr, aligned_len):
                    context_indexes.append(idx_arr[:aligned_len])
            elif isinstance(idx, np.ndarray) and len(idx) > 0:
                context_indexes.append(idx)

        index_ranges = (
            _get_index_ranges(context_indexes) if context_indexes else np.array([], dtype=int)
        )
        values = interpret_formula(formula, variables)
        return values, index_ranges

    @staticmethod
    def _bounding_index_range(indexes_list: list[Any]) -> np.ndarray:
        samples: list[int] = []
        for raw in indexes_list:
            arr = np.asarray(raw)
            if arr.size == 0:
                continue
            if arr.ndim == 2 and arr.shape[1] == 2:
                samples.extend(int(item) for item in arr.ravel() if np.isfinite(item))
            else:
                samples.extend(int(item) for item in np.atleast_1d(arr).ravel() if np.isfinite(item))
        if not samples:
            return np.array([], dtype=int)
        lo, hi = min(samples), max(samples)
        if lo == hi:
            return np.array([lo], dtype=int)
        return np.array([[lo, hi]], dtype=int)

    @staticmethod
    def _coerce_indexes(indexes: np.ndarray | list[Any]) -> np.ndarray:
        arr = np.asarray(indexes)
        if arr.size == 0:
            return np.array([], dtype=int)
        if arr.dtype.kind == "f":
            if arr.ndim == 1:
                finite = arr[np.isfinite(arr)]
                return np.round(finite).astype(int) if finite.size else np.array([], dtype=int)
            if arr.ndim == 2 and arr.shape[1] == 2:
                rows = []
                for row in arr:
                    if np.all(np.isfinite(row)):
                        rows.append(np.round(row).astype(int))
                return np.asarray(rows, dtype=int) if rows else np.array([], dtype=int).reshape(0, 2)
        try:
            return arr.astype(int)
        except (TypeError, ValueError):
            return np.array([], dtype=int)

    @staticmethod
    def _coerce_beat_ids(beat_ids: np.ndarray | list[Any] | None) -> np.ndarray:
        if beat_ids is None:
            return np.array([], dtype=int)
        arr = np.asarray(beat_ids)
        if arr.size == 0:
            return np.array([], dtype=int)
        try:
            return np.asarray(arr, dtype=int).ravel()
        except (TypeError, ValueError):
            return np.array([], dtype=int)

    @staticmethod
    def _value_is_true(values: float | np.ndarray | None) -> bool:
        if values is None:
            return False
        if isinstance(values, np.ndarray):
            if values.dtype == object:
                return any(item is not None and bool(item) for item in values.tolist())
            return bool(np.any(values))
        return bool(values)

    @staticmethod
    def reduce_stored_rule_value(value: Any, *, unavailable: bool = False) -> bool | None:
        """Reduce one stored rule value the way this engine does.

        ``None`` is unknown. NaN is true, because ``_value_is_true`` uses
        ``bool`` / ``np.any``. An empty list is false. Any true beat is true.
        """
        if unavailable or value is None:
            return None
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            if not value:
                return False
            flags: list[bool | None] = []
            for item in value:
                if item is None:
                    flags.append(None)
                else:
                    flags.append(bool(AnomalyDetector._value_is_true(item)))
            if any(item is True for item in flags):
                return True
            if any(item is None for item in flags):
                return None
            return False
        return bool(AnomalyDetector._value_is_true(value))

    @staticmethod
    def _empty_like_value(value: np.ndarray) -> np.ndarray:
        sample = np.atleast_1d(value)
        if sample.dtype == object:
            return np.array([], dtype=object)
        if np.issubdtype(sample.dtype, np.bool_):
            return np.array([], dtype=bool)
        return np.array([], dtype=sample.dtype if sample.size else float)

    @staticmethod
    def _indexes_are_per_beat(indexes: np.ndarray, n_values: int) -> bool:
        idx = np.asarray(indexes)
        if n_values <= 0 or idx.size == 0 or idx.ndim == 0:
            return False
        return int(idx.shape[0]) == int(n_values)

    @staticmethod
    def _slice_indexes(
        indexes: np.ndarray,
        positions: list[int] | None = None,
        n_values: int | None = None,
    ) -> np.ndarray:
        idx = np.asarray(indexes)
        if idx.size == 0:
            return np.array([], dtype=int)
        if positions is None:
            return idx
        if not positions:
            if idx.ndim == 2 and idx.shape[-1] == 2:
                return np.array([], dtype=int).reshape(0, 2)
            return np.array([], dtype=int)
        value_count = int(n_values) if n_values is not None else int(idx.shape[0])
        if not AnomalyDetector._indexes_are_per_beat(idx, value_count):
            return idx
        if any(position < 0 or position >= idx.shape[0] for position in positions):
            return idx
        return idx[positions]

    @staticmethod
    def _component_is_beat_scoped(comp: SymptomEvaluation) -> bool:
        """An array value or explicit beat ids belongs to heartbeats.

        Patient scalars and constant formulas are recording-scoped. An empty
        array still counts so a beat-scoped child with no surviving beats does
        not collapse into a recording scalar.
        """
        if isinstance(comp.value, np.ndarray):
            return True
        beats = comp.beat_ids
        return beats is not None and int(getattr(beats, "size", 0) or 0) > 0

    @staticmethod
    def _as_recording_scalar(values: Any) -> Any:
        """Drop a length-1 array left by a formula with no beat-scoped inputs."""
        if isinstance(values, np.ndarray):
            if values.ndim == 0 or values.size == 1:
                item = values.reshape(-1)[0] if values.size == 1 else values.item()
                return item.item() if isinstance(item, np.generic) else item
            return values
        if isinstance(values, np.generic):
            return values.item()
        return values

    @staticmethod
    def _join_components_on_beat_id(
        component_results: Dict[str, SymptomEvaluation],
    ) -> tuple[
        Dict[str, tuple[np.ndarray, np.ndarray]],
        np.ndarray,
    ]:
        """Align ndarray formula components on beat_id intersection.

        Empty arrays participate: they force an empty intersection so formulas
        never broadcast mismatched shapes like ``(4,)`` vs ``(0,)``.
        Scalar components are omitted from the returned map.
        """
        array_components: Dict[str, SymptomEvaluation] = {}
        for name, comp in component_results.items():
            if isinstance(comp.value, np.ndarray):
                array_components[name] = comp

        if not array_components:
            return {}, np.array([], dtype=int)

        def _beat_ids_usable(comp: SymptomEvaluation) -> bool:
            if comp.beat_ids is None:
                return False
            values = np.atleast_1d(comp.value)
            beats = np.asarray(comp.beat_ids)
            # Empty value with empty beat_ids is usable (empty set).
            if values.size == 0 and beats.size == 0:
                return True
            return beats.size > 0 and beats.size == len(values)

        all_usable = all(_beat_ids_usable(comp) for comp in array_components.values())

        beat_sets: list[set[int]] = []
        if all_usable:
            for comp in array_components.values():
                values = np.atleast_1d(comp.value)
                if values.size == 0:
                    beat_sets.append(set())
                else:
                    beat_sets.append({int(b) for b in np.asarray(comp.beat_ids).tolist()})  # type: ignore[arg-type]
        common = sorted(set.intersection(*beat_sets)) if beat_sets else []
        common_arr = np.asarray(common, dtype=int)

        aligned = {}
        for name, comp in array_components.items():
            val = np.atleast_1d(comp.value)
            if not common:
                aligned[name] = (
                    AnomalyDetector._empty_like_value(val),
                    AnomalyDetector._slice_indexes(comp.indexes, positions=[]),
                )
                continue
            beat_to_pos = {int(b): i for i, b in enumerate(np.asarray(comp.beat_ids).tolist())}  # type: ignore[arg-type]
            positions = [beat_to_pos[b] for b in common]
            aligned[name] = (
                val[positions],
                AnomalyDetector._slice_indexes(
                    comp.indexes,
                    positions=positions,
                    n_values=int(val.shape[0]),
                ),
            )
        return aligned, common_arr

    def _build_metric_trace(
        self,
        node_name: str,
        metric_name: str,
        lead_name: str,
        value: float | np.ndarray,
        indexes: np.ndarray,
        delineation_features: List[str] | None = None,
        beat_ids: np.ndarray | None = None,
        baseline_refs: List[str] | None = None,
    ) -> Dict[str, Any]:
        trace: Dict[str, Any] = {
            "node_name": node_name,
            "source": "metric",
            "metric_name": metric_name,
            "lead": lead_name,
            "delineation_features": delineation_features or [],
            "index_policy": "component_preserved_no_cross_lead_merge",
            "value": to_json_value(value),
            "indexes": _normalize_indexes(indexes),
            "components": [],
            "beat_ids": (beat_ids.tolist() if beat_ids is not None and getattr(beat_ids, "size", 0) else []),
        }
        if baseline_refs is not None:
            trace["baseline_refs"] = list(baseline_refs)
            counts: Dict[str, int] = {}
            for ref in baseline_refs:
                counts[ref] = counts.get(ref, 0) + 1
            trace["baseline_ref_counts"] = counts
        return trace

    def _resolve_ir(
        self,
        ecg_signals: Dict[str, np.ndarray],
        fs: int,
        delineations: DelineationIR,
    ) -> DelineationIR:
        return delineations

    @staticmethod
    def _extract_metric_values_from_results(
        metric_results: Dict[tuple[str, str], Dict[str, Any]],
        lead_name: str,
        metric_name: str,
    ) -> tuple[float | np.ndarray, np.ndarray, np.ndarray]:
        payload = metric_results.get((lead_name, metric_name))
        if payload is None:
            # Leadless metrics may be keyed under the empty lead name.
            payload = metric_results.get(("", metric_name))

        if not payload:
            return np.array([], dtype=float), np.array([], dtype=int), np.array([], dtype=int)

        if "number" in payload:
            number = payload.get("number")
            if number is None:
                return np.array([], dtype=float), np.array([], dtype=int), np.array([], dtype=int)
            scalar = number.item() if hasattr(number, "item") else number
            return float(scalar), np.array([], dtype=int), np.array([], dtype=int)

        values = payload.get("values", [])
        if values is None:
            values = []
        values_arr = np.asarray(values)
        if values_arr.size == 0:
            return np.array([], dtype=float), np.array([], dtype=int), np.array([], dtype=int)

        indexes = np.asarray(payload.get("intervals", []))
        try:
            beat_ids = np.asarray(payload.get("heartbeat_indexes", []), dtype=int)
        except (TypeError, ValueError):
            beat_ids = np.array([], dtype=int)

        return values_arr, indexes, beat_ids

    @staticmethod
    def _metric_payload(
        metric_results: Dict[tuple[str, str], Dict[str, Any]],
        lead_name: str,
        metric_name: str,
    ) -> Dict[str, Any] | None:
        payload = metric_results.get((lead_name, metric_name))
        if payload is None:
            payload = metric_results.get(("", metric_name))
        return payload

    @staticmethod
    def _feature_names_from_leads_features(leads_features: Any) -> List[str]:
        """Unique delineation feature names from metric ``leads_features`` tuples."""
        if not leads_features:
            return []

        features: List[str] = []
        for item in leads_features:
            feature = None
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                feature = item[1]
            elif isinstance(item, str):
                feature = item
            if feature is None:
                continue
            name = str(feature).strip()
            if name and name not in features:
                features.append(name)
        return features

    def _unavailable_patient(
        self,
        node_name: str,
        *,
        formula: str = "",
        datatype: str = "",
        components: list[SymptomEvaluation] | None = None,
        cycle: bool = False,
    ) -> SymptomEvaluation:
        trace: Dict[str, Any] = {
            "node_name": node_name,
            "source": "patient_formula" if formula else "patient",
            "available": False,
            "missing_patient": True,
            "value": None,
            "datatype": datatype,
            "indexes": [],
            "beat_ids": [],
        }
        if formula:
            trace["formula"] = formula
        if cycle:
            trace["cycle"] = True
        if components:
            trace["components"] = [item.as_trace_dict() for item in components]
        return SymptomEvaluation(
            node_name=node_name,
            value=np.array([], dtype=float),
            indexes=np.array([], dtype=int),
            trace=trace,
            beat_ids=np.array([], dtype=int),
        )

    def _patient_formula_operand(
        self,
        comp: SymptomEvaluation,
    ) -> tuple[Any, np.ndarray]:
        if not comp.trace.get("available"):
            return None, np.array([], dtype=int)
        value = comp.value
        if isinstance(value, np.ndarray) and value.size == 0:
            return None, comp.indexes
        return value, comp.indexes

    def _evaluate_patient_formula(
        self,
        node_name: str,
        attrs: Dict[str, Any],
        formula: str,
        subject: Dict[str, Any] | None,
        _cache: Dict[str, SymptomEvaluation],
        _visiting: set[str] | None,
    ) -> SymptomEvaluation:
        visiting = _visiting if _visiting is not None else set()
        datatype = str(attrs.get("datatype") or "")
        if node_name in visiting:
            return self._unavailable_patient(
                node_name, formula=formula, datatype=datatype, cycle=True
            )
        visiting.add(node_name)
        components: list[SymptomEvaluation] = []
        context: Dict[str, tuple[float | np.ndarray, np.ndarray]] = {}
        missing_inputs = False
        for var in _formula_names(formula):
            if var not in self.graph.nodes or self.graph.nodes[var].get("type") != "Patient":
                context[var] = (None, np.array([], dtype=int))
                missing_inputs = True
                continue
            child = self._evaluate_patient(var, subject, _cache, visiting)
            components.append(child)
            if not child.trace.get("available"):
                missing_inputs = True
            operand, indexes = self._patient_formula_operand(child)
            context[var] = (operand, indexes)
        components.sort(key=lambda item: str(item.node_name))
        visiting.discard(node_name)
        try:
            values, _indexes = self.evaluate_formula(formula, context)
        except FormulaRejected as exc:
            evaluation = self._unavailable_patient(
                node_name, formula=formula, datatype=datatype, components=components
            )
            evaluation.trace["error"] = str(exc)
            _cache[node_name] = evaluation
            return evaluation
        except Exception:
            evaluation = self._unavailable_patient(
                node_name, formula=formula, datatype=datatype, components=components
            )
            _cache[node_name] = evaluation
            return evaluation
        evaluation = SymptomEvaluation(
            node_name=node_name,
            value=values,
            indexes=np.array([], dtype=int),
            trace={
                "node_name": node_name,
                "source": "patient_formula",
                "formula": formula,
                "available": True,
                "missing_patient": missing_inputs,
                "datatype": datatype,
                "value": to_json_value(values),
                "indexes": [],
                "beat_ids": [],
                "components": [item.as_trace_dict() for item in components],
            },
            beat_ids=np.array([], dtype=int),
        )
        _cache[node_name] = evaluation
        return evaluation

    def _evaluate_patient(
        self,
        node_name: str,
        subject: Dict[str, Any] | None,
        _cache: Dict[str, SymptomEvaluation],
        _visiting: set[str] | None = None,
    ) -> SymptomEvaluation:
        if node_name in _cache:
            return _cache[node_name]
        attrs = self.graph.nodes[node_name]
        formula = str(attrs.get("formula") or "").strip()
        if formula:
            return self._evaluate_patient_formula(
                node_name, attrs, formula, subject, _cache, _visiting
            )
        key = str(attrs.get("subject_key") or node_name)
        raw = lookup_subject(subject, key)
        datatype = normalize_patient_datatype(attrs.get("datatype"))
        coerced = coerce_patient_value(
            raw,
            datatype,
            allowed_values=attrs.get(ALLOWED_VALUES_ATTR),
            node_id=node_name,
        )
        available = coerced is not UNAVAILABLE
        value: Any = coerced if available else np.array([], dtype=float)
        trace = {
            "node_name": node_name,
            "source": "patient",
            "subject_key": key,
            "available": available,
            "missing_patient": raw is None,
            "type_mismatch": raw is not None and not available,
            "value": to_json_value(coerced) if available else None,
            "datatype": datatype,
            "indexes": [],
            "beat_ids": [],
        }
        evaluation = SymptomEvaluation(
            node_name=node_name,
            value=value,
            indexes=np.array([], dtype=int),
            trace=trace,
            beat_ids=np.array([], dtype=int),
        )
        _cache[node_name] = evaluation
        return evaluation

    def _resolve_script_file(self, relative: str) -> tuple[Path | None, str]:
        if self.script_root is None:
            return None, "Script root is not set."
        rel = str(relative or "").strip().replace("\\", "/")
        if not rel or rel.startswith("/") or ".." in Path(rel).parts:
            return None, f"Script path is not inside the run folder: {relative}"
        root = Path(self.script_root).resolve()
        candidate = (root / rel).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            return None, f"Script path is not inside the run folder: {relative}"
        if not candidate.is_file():
            return None, f"Script file is missing: {rel}"
        return candidate, ""

    @staticmethod
    def _script_value_array(values: list[Any]) -> np.ndarray:
        if not values:
            return np.array([], dtype=float)
        if all(isinstance(item, bool) for item in values):
            return np.asarray(values, dtype=bool)
        if all(isinstance(item, int) and not isinstance(item, bool) for item in values):
            return np.asarray(values, dtype=int)
        return np.asarray(values, dtype=float)

    def _evaluate_script(
        self,
        node_name: str,
        attrs: Dict[str, Any],
        ecg_signals: Dict[str, np.ndarray],
        fs: int,
        delineations: DelineationIR,
    ) -> SymptomEvaluation:
        """Run one ECG script leaf. A failure makes this node unavailable."""
        from delineation.signal_utils import _STANDARD_12_LEAD_ORDER
        from symptom_detection.ecg_scripts import (
            EVAL_TIMEOUT_S,
            ScriptError,
            load_compute,
            run_script,
            script_inputs_from_ir,
            stack_lead_signals,
        )

        scope = str(attrs.get("feature_scope") or "").strip().lower()
        relative = str(attrs.get("feature_script") or "").strip()

        def unavailable(error: str) -> SymptomEvaluation:
            return SymptomEvaluation(
                node_name=node_name,
                value=None,  # type: ignore[arg-type]
                indexes=np.array([], dtype=int),
                trace={
                    "node_name": node_name,
                    "source": "script",
                    "feature_script": relative,
                    "feature_scope": scope,
                    "available": False,
                    "error": error,
                    "lead": "derived",
                    "value": None,
                    "indexes": [],
                    "beat_ids": [],
                },
                beat_ids=np.array([], dtype=int),
            )

        from symptom_detection.ecg_script_sandbox import SCRIPTS_DISABLED_ERROR, scripts_enabled

        if not scripts_enabled():
            return unavailable(SCRIPTS_DISABLED_ERROR)
        path, path_error = self._resolve_script_file(relative)
        if path is None:
            return unavailable(path_error)
        try:
            signal, lead_names = stack_lead_signals(
                ecg_signals, list(_STANDARD_12_LEAD_ORDER)
            )
            ecg = script_inputs_from_ir(signal, lead_names, int(fs), delineations)
            value = run_script(load_compute(path), ecg, scope, EVAL_TIMEOUT_S)
        except ScriptError as exc:
            return unavailable(str(exc))
        except Exception as exc:
            return unavailable(f"{type(exc).__name__}: {exc}")

        if scope == "recording":
            return SymptomEvaluation(
                node_name=node_name,
                value=value,
                indexes=np.array([], dtype=int),
                trace={
                    "node_name": node_name,
                    "source": "script",
                    "feature_script": relative,
                    "feature_scope": scope,
                    "available": True,
                    "lead": "derived",
                    "value": to_json_value(value),
                    "indexes": [],
                    "beat_ids": [],
                },
                beat_ids=np.array([], dtype=int),
            )

        by_id = {int(beat.beat_id): beat for beat in delineations.beats}
        ordered_ids: list[int] = []
        ordered_values: list[Any] = []
        ordered_indexes: list[int] = []
        for beat_id, beat in ((int(beat.beat_id), beat) for beat in delineations.beats):
            if beat_id not in value:
                continue
            ordered_ids.append(beat_id)
            ordered_values.append(value[beat_id])
            ordered_indexes.append(int(by_id[beat_id].boundary.start))
        array = self._script_value_array(ordered_values)
        indexes = np.asarray(ordered_indexes, dtype=int)
        beat_ids = np.asarray(ordered_ids, dtype=int)
        return SymptomEvaluation(
            node_name=node_name,
            value=array,
            indexes=indexes,
            trace={
                "node_name": node_name,
                "source": "script",
                "feature_script": relative,
                "feature_scope": scope,
                "available": True,
                "lead": "derived",
                "value": to_json_value(array),
                "indexes": _normalize_indexes(indexes),
                "beat_ids": beat_ids.tolist(),
            },
            beat_ids=beat_ids,
        )

    def _evaluate_symptom(
        self,
        node_name: str,
        ecg_signals: Dict[str, np.ndarray],
        fs: int,
        delineations: DelineationIR,
        _cache: Dict[str, SymptomEvaluation],
        subject: Dict[str, Any] | None = None,
    ) -> SymptomEvaluation:
        if node_name in _cache:
            return _cache[node_name]
        if node_name not in self.graph.nodes:
            raise KeyError(f"Node '{node_name}' not found in graph")

        attrs = self.graph.nodes[node_name]
        if attrs.get("type") != "ECG":
            raise ValueError(
                f"Node '{node_name}' is type '{self.graph.nodes[node_name].get('type')}', expected 'ECG'"
            )

        ir = self._resolve_ir(ecg_signals, fs, delineations)
        if str(attrs.get("feature_script") or "").strip():
            evaluation = self._evaluate_script(node_name, attrs, ecg_signals, fs, ir)
            _cache[node_name] = evaluation
            return evaluation
        formula: str | None = attrs.get("formula")
        if formula:
            variable_names = _formula_names(str(formula))
            component_results: Dict[str, SymptomEvaluation] = {}
            missing_patient = False
            for var in variable_names:
                if var not in self.graph.nodes:
                    continue
                kind = self.graph.nodes[var].get("type")
                if kind == "ECG":
                    component_results[var] = self._evaluate_symptom(
                        var,
                        ecg_signals,
                        fs,
                        ir,
                        _cache=_cache,
                        subject=subject,
                    )
                elif kind == "Patient":
                    ev = self._evaluate_patient(var, subject, _cache=_cache)
                    component_results[var] = ev
                    if not ev.trace.get("available"):
                        missing_patient = True

            joined_values_indexes, joined_beat_ids = self._join_components_on_beat_id(
                component_results
            )

            formula_context: Dict[str, tuple[float | np.ndarray, np.ndarray]] = {}
            for name, comp in component_results.items():
                if name in joined_values_indexes:
                    joined_value, joined_idx = joined_values_indexes[name]
                    formula_context[name] = (joined_value, joined_idx)
                else:
                    # Scalars or non-array components.
                    formula_context[name] = (comp.value, comp.indexes)

            formula_error = ""
            try:
                values, indexes = self.evaluate_formula(formula, formula_context)
            except FormulaRejected as exc:
                values, indexes = None, np.array([], dtype=int)
                formula_error = str(exc)

            component_leads = {
                str(comp.trace.get("lead"))
                for comp in component_results.values()
                if comp.trace.get("lead") not in (None, "", "derived")
            }
            formula_lead = attrs.get("lead_scope", "derived")
            if len(component_leads) == 1:
                formula_lead = next(iter(component_leads))
                if len(component_results) == 1:
                    only = next(iter(component_results.values()))
                    child_indexes = joined_values_indexes.get(next(iter(component_results.keys())), (None, only.indexes))[1]
                    coerced_indexes = self._coerce_indexes(child_indexes)
                    output_index_strategy = "inherit_single_child"
                else:
                    child_indexes = [
                        joined_values_indexes.get(name, (None, comp.indexes))[1]
                        for name, comp in component_results.items()
                    ]
                    coerced_indexes = self._bounding_index_range(child_indexes)
                    output_index_strategy = "same_lead_bounding_range"
            elif len(component_leads) > 1:
                formula_lead = "derived"
                coerced_indexes = np.array([], dtype=int)
                output_index_strategy = "omitted_multilead"
            else:
                coerced_indexes = self._coerce_indexes(indexes)
                output_index_strategy = "single_source_or_single_lead"

            component_traces: List[Dict[str, Any]] = []
            for name in sorted(component_results.keys()):
                comp = component_results[name]
                component_traces.append(comp.as_trace_dict())

            out_beat_ids = joined_beat_ids
            if isinstance(values, np.ndarray) and values.size and out_beat_ids.size == values.size:
                pass
            elif isinstance(values, np.ndarray) and values.size == 0:
                out_beat_ids = np.array([], dtype=int)

            trace = {
                "node_name": node_name,
                "source": "formula",
                "formula": formula,
                "lead": formula_lead,
                "metric_name": None,
                "index_policy": "component_preserved_no_cross_lead_merge",
                "output_index_strategy": output_index_strategy,
                "available": not formula_error,
                "missing_patient": missing_patient,
                "value": to_json_value(values),
                "indexes": _normalize_indexes(coerced_indexes),
                "components": component_traces,
                "beat_ids": out_beat_ids.tolist() if getattr(out_beat_ids, "size", 0) else [],
            }
            if formula_error:
                trace["error"] = formula_error

            evaluation = SymptomEvaluation(
                node_name=node_name,
                value=values,
                indexes=coerced_indexes,
                trace=trace,
                beat_ids=out_beat_ids,
            )
            _cache[node_name] = evaluation
            return evaluation

        feature_info: Dict[str, str] = attrs.get("ecg_feature")  # type: ignore
        metric_name: str = feature_info.get("name")  # type: ignore
        lead_name: str = feature_info.get("lead")  # type: ignore
        signal: Signal = {
            "sampling_rate": int(fs),
            "channels": {lead: np.asarray(values) for lead, values in ecg_signals.items()},
        }
        metric_results = compute_ecg_metrics(
            signal,
            ir.beats,
            [(lead_name, metric_name)],
        )
        value, indexes, beat_ids = self._extract_metric_values_from_results(
            metric_results,
            lead_name,
            metric_name,
        )
        metric_payload = self._metric_payload(metric_results, lead_name, metric_name)
        delineation_features = self._feature_names_from_leads_features(
            metric_payload.get("leads_features") if metric_payload else None
        )
        coerced_indexes = self._coerce_indexes(indexes)
        coerced_beats = self._coerce_beat_ids(beat_ids)
        # Keep beat_ids aligned with values when both are arrays of equal length.
        if isinstance(value, np.ndarray) and value.size and coerced_beats.size != value.size:
            # Prefer truncating beat_ids rather than inventing ids.
            if coerced_beats.size > value.size:
                coerced_beats = coerced_beats[: value.size]
            else:
                coerced_beats = np.array([], dtype=int)

        # ST metrics also say which baseline rule each value used. Treat the
        # refs like beat ids: keep them row-aligned with the values or drop them.
        baseline_refs: List[str] | None = None
        if metric_payload and "baseline_refs" in metric_payload:
            raw_refs = [str(ref) for ref in (metric_payload.get("baseline_refs") or [])]
            size = int(value.size) if isinstance(value, np.ndarray) else 0
            if len(raw_refs) > size:
                raw_refs = raw_refs[:size]
            elif len(raw_refs) < size:
                raw_refs = []
            baseline_refs = raw_refs

        trace = self._build_metric_trace(
            node_name,
            metric_name,
            lead_name,
            value,
            coerced_indexes,
            delineation_features=delineation_features,
            beat_ids=coerced_beats,
            baseline_refs=baseline_refs,
        )

        evaluation = SymptomEvaluation(
            node_name=node_name,
            value=value,
            indexes=coerced_indexes,
            trace=trace,
            beat_ids=coerced_beats,
        )
        _cache[node_name] = evaluation
        return evaluation

    def calculate_symptom_value(
        self,
        node_name: str,
        ecg_signals: Dict[str, np.ndarray],
        fs: int,
        delineations: DelineationIR,
        _cache: Dict[str, Any] | None = None,
        include_trace: bool = False,
        subject: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """
        Calculate one ECG node value from graph formulas and/or METRIC_REGISTRY.

        Supports:
        - custom formula nodes: evaluates recursively from referenced ECG and Patient variables
        - base metric nodes (global or *_lead_*): computes value from delineated ECG data
        """
        if _cache is None:
            _cache = {}

        typed_cache: Dict[str, SymptomEvaluation] = {}
        for key, value in _cache.items():
            if isinstance(value, SymptomEvaluation):
                typed_cache[key] = value

        evaluation = self._evaluate_symptom(
            node_name,
            ecg_signals,
            fs,
            delineations,
            _cache=typed_cache,
            subject=subject,
        )

        _cache.update(typed_cache)
        if include_trace:
            return evaluation.as_trace_dict()
        return evaluation.as_basic_dict()

    def evaluate_rules(
        self,
        ecg_signals: Dict[str, np.ndarray],
        fs: int,
        delineations: DelineationIR,
        include_trace: bool = False,
        subject: Dict[str, Any] | None = None,
        *,
        only_rules: set[str] | None = None,
        _cache: Dict[str, SymptomEvaluation] | None = None,
        overrides: Mapping[str, Any] | Sequence[Any] | None = None,
    ) -> Dict[str, Any]:
        """Evaluate Rule formulas over ECG, Patient, and Diagnosis nodes.

        Diagnoses are decided in dependency order before the rules that name
        them. A Diagnosis name is that diagnosis's boolean on each heartbeat.
        An undecided beat is a missing input, never a silent false. A rule is
        satisfied when its formula is truthy and every Patient input could be
        cast. Missing patient fields and a fully undecided diagnosis input fail
        closed (not satisfied).

        ``overrides`` forces a Rule's result (recording-wide or per beat) so
        downstream rules and diagnoses recompute from that value.
        """
        cache: Dict[str, SymptomEvaluation] = _cache if _cache is not None else {}
        rule_values: Dict[str, Any] = {}
        rule_unavailable: set[str] = set()
        rule_missing_inputs: Dict[str, list[str]] = {}
        visiting: set[str] = set()
        satisfied_rules: List[str] = []
        triggered_symptoms: set[str] = set()
        resulting_diagnoses: set[str] = set()
        traced_rules: List[Dict[str, Any]] = []

        ir = self._resolve_ir(ecg_signals, fs, delineations)
        rule_overlays = _normalize_rule_overrides(overrides)
        print(
            f"[evaluate_rules] heartbeats: {len(getattr(ir, 'beats', []) or [])}",
            flush=True,
        )

        def eval_named(name: str) -> SymptomEvaluation | None:
            if name not in self.graph.nodes:
                return None
            kind = self.graph.nodes[name].get("type")
            if kind == "ECG":
                return self._evaluate_symptom(
                    name, ecg_signals, fs, ir, _cache=cache, subject=subject
                )
            if kind == "Patient":
                return self._evaluate_patient(name, subject, _cache=cache)
            if kind == "Rule":
                compute_rule(name)
                return cache.get(name)
            if kind == "Diagnosis":
                cached = cache.get(name)
                if cached is not None:
                    return cached
                missing = self._diagnosis_evaluation(name, None, np.array([], dtype=int))
                cache[name] = missing
                return missing
            return None

        def overlays_for(name: str) -> list[dict[str, Any]]:
            return [item for item in rule_overlays if item.get("rule") == name]

        def commit_rule(
            node_name: str,
            formula: str,
            values: Any,
            indexes: Any,
            joined_beat_ids: Any,
            *,
            source: str,
        ) -> None:
            rule_unavailable.discard(node_name)
            rule_values[node_name] = values
            beat_id_list = joined_beat_ids.tolist() if getattr(joined_beat_ids, "size", 0) else []
            missing_beat_ids = _none_positions(values, beat_id_list)
            rule_trace: Dict[str, Any] = {
                "node_name": node_name,
                "source": source,
                "formula": formula,
                "value": to_json_value(values),
                "indexes": _normalize_indexes(indexes),
                "beat_ids": beat_id_list,
                "components": [],
            }
            if missing_beat_ids:
                rule_trace["missing_beat_ids"] = missing_beat_ids
            cache[node_name] = SymptomEvaluation(
                node_name=node_name,
                value=values,
                indexes=self._coerce_indexes(indexes),
                trace=rule_trace,
                beat_ids=joined_beat_ids,
            )

        def compute_rule(node_name: str) -> None:
            if node_name in rule_values or node_name in rule_unavailable:
                return
            if node_name in visiting:
                rule_unavailable.add(node_name)
                return
            visiting.add(node_name)
            attrs = self.graph.nodes[node_name]
            formula = str(attrs.get("formula") or "").strip()
            items = overlays_for(node_name)
            has_full = any(item.get("beat_ids") is None for item in items)
            if has_full:
                values, indexes, joined_beat_ids = _apply_rule_overlays(
                    items, False, np.array([], dtype=int), np.array([], dtype=int), ir
                )
                commit_rule(
                    node_name,
                    formula,
                    values,
                    indexes,
                    joined_beat_ids,
                    source="override",
                )
                visiting.discard(node_name)
                return
            if not formula:
                if items:
                    values, indexes, joined_beat_ids = _apply_rule_overlays(
                        items, False, np.array([], dtype=int), np.array([], dtype=int), ir
                    )
                    commit_rule(
                        node_name,
                        formula,
                        values,
                        indexes,
                        joined_beat_ids,
                        source="override",
                    )
                    visiting.discard(node_name)
                    return
                rule_unavailable.add(node_name)
                visiting.discard(node_name)
                return
            variable_names = sorted(set(re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", formula)))
            component_results: Dict[str, SymptomEvaluation] = {}
            for var in variable_names:
                if var not in self.graph.nodes:
                    continue
                kind = self.graph.nodes[var].get("type")
                if kind == "Rule":
                    compute_rule(var)
                ev = eval_named(var)
                if ev is None:
                    continue
                component_results[var] = ev
                if kind == "Diagnosis" and self._diagnosis_input_blocks(ev):
                    _note_missing_input(rule_missing_inputs, node_name, var)
            evaluated = self._eval_rule_formula(
                formula,
                component_results,
                node_name,
                rule_missing_inputs,
            )
            if evaluated is None:
                if items:
                    values, indexes, joined_beat_ids = _apply_rule_overlays(
                        items, False, np.array([], dtype=int), np.array([], dtype=int), ir
                    )
                    commit_rule(
                        node_name,
                        formula,
                        values,
                        indexes,
                        joined_beat_ids,
                        source="override",
                    )
                    visiting.discard(node_name)
                    return
                rule_unavailable.add(node_name)
                visiting.discard(node_name)
                return
            values, indexes, joined_beat_ids, formula_error = evaluated
            source = "rule_formula"
            if items:
                values, indexes, joined_beat_ids = _apply_rule_overlays(
                    items, values, indexes, joined_beat_ids, ir
                )
                source = "override"
            rule_values[node_name] = values
            beat_id_list = joined_beat_ids.tolist() if getattr(joined_beat_ids, "size", 0) else []
            missing_beat_ids = _none_positions(values, beat_id_list)
            rule_trace: Dict[str, Any] = {
                "node_name": node_name,
                "source": source,
                "formula": formula,
                "value": to_json_value(values),
                "indexes": _normalize_indexes(indexes),
                "beat_ids": beat_id_list,
                "components": [comp.as_trace_dict() for _, comp in sorted(component_results.items())],
            }
            if missing_beat_ids:
                rule_trace["missing_beat_ids"] = missing_beat_ids
            if formula_error:
                rule_trace["error"] = formula_error
                rule_trace["available"] = False
            script_failed = any(
                self.graph.nodes[name].get("type") == "ECG"
                and comp.trace.get("source") == "script"
                and comp.trace.get("available") is False
                for name, comp in component_results.items()
            )
            if script_failed and AnomalyDetector.reduce_stored_rule_value(values) is None:
                rule_unavailable.add(node_name)
            cache[node_name] = SymptomEvaluation(
                node_name=node_name,
                value=values,
                indexes=self._coerce_indexes(indexes),
                trace=rule_trace,
                beat_ids=joined_beat_ids,
            )
            visiting.discard(node_name)

        self._decide_diagnoses(cache, rule_values, rule_unavailable, compute_rule, ir)

        for node_name, attrs in self.graph.nodes(data=True):
            if attrs.get("type") != "Rule":
                continue
            if only_rules is not None and str(node_name) not in only_rules:
                continue
            compute_rule(node_name)
            rule_satisfied = (
                node_name not in rule_unavailable
                and node_name in rule_values
                and self._value_is_true(rule_values[node_name])
            )
            input_traces: List[Dict[str, Any]] = []
            for predecessor in self.graph.predecessors(node_name):
                edge_data = self.graph.get_edge_data(predecessor, node_name) or {}
                if edge_data.get("relationship") != "triggers":
                    continue
                ev = eval_named(predecessor)
                if ev is None:
                    continue
                if include_trace:
                    input_traces.append(ev.as_trace_dict())
                if rule_satisfied and self.graph.nodes[predecessor].get("type") == "ECG":
                    triggered_symptoms.add(predecessor)

            diagnosis_hits: List[str] = []
            for successor in self.graph.successors(node_name):
                edge_data = self.graph.get_edge_data(node_name, successor) or {}
                if edge_data.get("relationship") == "results_in" and self.graph.nodes[successor].get("type") == "Diagnosis":
                    diagnosis_hits.append(successor)
                    if rule_satisfied:
                        resulting_diagnoses.add(successor)

            if rule_satisfied:
                satisfied_rules.append(node_name)

            if include_trace:
                rule_ev = cache.get(node_name)
                rule_beat_ids = []
                if rule_ev is not None and rule_ev.beat_ids is not None and getattr(rule_ev.beat_ids, "size", 0):
                    rule_beat_ids = [int(item) for item in rule_ev.beat_ids.tolist()]
                rule_indexes = (
                    _normalize_indexes(rule_ev.indexes) if rule_ev is not None else {"kind": "empty", "points": [], "ranges": []}
                )
                traced_rules.append(
                    {
                        "rule_name": node_name,
                        "satisfied": rule_satisfied,
                        "formula": str(attrs.get("formula") or ""),
                        "unavailable": node_name in rule_unavailable,
                        "value": to_json_value(rule_values[node_name]) if node_name in rule_values else None,
                        "beat_ids": rule_beat_ids,
                        "indexes": rule_indexes,
                        "triggered_symptoms": input_traces,
                        "resulting_diagnoses": sorted(diagnosis_hits),
                    }
                )
                if rule_ev is not None and rule_ev.trace.get("missing_beat_ids"):
                    traced_rules[-1]["missing_beat_ids"] = list(rule_ev.trace["missing_beat_ids"])
                if rule_ev is not None and rule_ev.trace.get("error"):
                    traced_rules[-1]["error"] = rule_ev.trace["error"]
                if rule_missing_inputs.get(node_name):
                    traced_rules[-1]["missing_inputs"] = list(rule_missing_inputs[node_name])

        result: Dict[str, Any] = {
            "satisfied_rules": sorted(satisfied_rules),
            "triggered_symptoms": sorted(triggered_symptoms),
            "resulting_diagnoses": sorted(resulting_diagnoses),
        }
        if include_trace:
            diagnoses = {
                name: to_json_value(ev.value)
                for name, ev in cache.items()
                if name in self.graph.nodes and self.graph.nodes[name].get("type") == "Diagnosis"
            }
            result["trace"] = {
                "scope": "all_rules",
                "rules": traced_rules,
                "diagnoses": diagnoses,
            }
        return result

    def _decide_diagnoses(
        self,
        cache: Dict[str, SymptomEvaluation],
        rule_values: Dict[str, Any],
        rule_unavailable: set[str],
        compute_rule: Any,
        ir: Any,
    ) -> None:
        """Decide every diagnosis before rules that name one are read as inputs."""
        order, leftover = self._diagnosis_order()
        empty = np.array([], dtype=int)
        for name in leftover:
            cache[name] = self._diagnosis_evaluation(name, None, empty, cycle=True)
        for name in order:
            rules = self._rules_resulting_in(name)
            for rule in rules:
                compute_rule(rule)
            value, beat_ids = self._diagnosis_value(
                rules, cache, rule_values, rule_unavailable, ir,
            )
            cache[name] = self._diagnosis_evaluation(name, value, beat_ids)

    def _diagnosis_order(self) -> tuple[list[str], list[str]]:
        diagnoses = sorted(
            str(node)
            for node, attrs in self.graph.nodes(data=True)
            if attrs.get("type") == "Diagnosis"
        )
        pending = {name: self._diagnosis_dependencies(name) for name in diagnoses}
        ready = sorted(name for name, need in pending.items() if not need)
        order: list[str] = []
        seen: set[str] = set()
        while ready:
            current = ready.pop(0)
            if current in seen:
                continue
            seen.add(current)
            order.append(current)
            for other, need in pending.items():
                if current in need:
                    need.discard(current)
                    if not need and other not in seen and other not in ready:
                        ready.append(other)
                        ready.sort()
        leftover = [name for name in diagnoses if name not in seen]
        return order, leftover

    def _diagnosis_dependencies(self, diagnosis: str) -> set[str]:
        deps: set[str] = set()
        for rule, hits in self._diagnosis_rules().items():
            if diagnosis not in hits:
                continue
            formula = str(self.graph.nodes[rule].get("formula") or "")
            deps |= self._named_diagnoses(formula, set())
        return deps

    def _named_diagnoses(self, formula: str, seen: set[str]) -> set[str]:
        found: set[str] = set()
        for var in _formula_names(str(formula or "")):
            if var in seen or var not in self.graph.nodes:
                continue
            seen.add(var)
            attrs = self.graph.nodes[var]
            kind = attrs.get("type")
            if kind == "Diagnosis":
                found.add(str(var))
                continue
            if kind in {"Patient", "Rule", "ECG"}:
                child = str(attrs.get("formula") or "").strip()
                if child:
                    found |= self._named_diagnoses(child, seen)
        return found

    def _rules_resulting_in(self, diagnosis: str) -> list[str]:
        if diagnosis not in self.graph:
            return []
        rules: list[str] = []
        for pred in self.graph.predecessors(diagnosis):
            edge = self.graph.get_edge_data(pred, diagnosis) or {}
            rel = edge.get("relationship") or edge.get("relation")
            if rel != "results_in":
                continue
            if self.graph.nodes[pred].get("type") != "Rule":
                continue
            rules.append(str(pred))
        return sorted(rules)

    def _diagnosis_value(
        self,
        rules: list[str],
        cache: Dict[str, SymptomEvaluation],
        rule_values: Dict[str, Any],
        rule_unavailable: set[str],
        ir: Any,
    ) -> tuple[Any, np.ndarray]:
        n_beats = len(getattr(ir, "beats", []) or [])
        if not rules:
            if n_beats > 0:
                return np.array([None] * n_beats, dtype=object), np.arange(n_beats, dtype=int)
            return None, np.array([], dtype=int)
        states = [
            self._rule_state(rule, cache, rule_values, rule_unavailable)
            for rule in rules
        ]
        if n_beats > 0:
            axis = list(range(n_beats))
        else:
            beats: set[int] = set()
            for kind, payload in states:
                if kind == "beats":
                    beats.update(payload)
            axis = sorted(beats)
        if not axis:
            return self._combine_scalar(states), np.array([], dtype=int)
        values = [self._combine_beat(beat, states) for beat in axis]
        if any(item is None for item in values):
            return np.array(values, dtype=object), np.asarray(axis, dtype=int)
        return np.array([bool(item) for item in values], dtype=bool), np.asarray(axis, dtype=int)

    def _rule_state(
        self,
        rule: str,
        cache: Dict[str, SymptomEvaluation],
        rule_values: Dict[str, Any],
        rule_unavailable: set[str],
    ) -> tuple[str, Any]:
        if rule in rule_unavailable or rule not in rule_values:
            return ("unavailable", None)
        value = rule_values[rule]
        ev = cache.get(rule)
        beats = ev.beat_ids if ev is not None else None
        if isinstance(value, np.ndarray):
            flat = np.atleast_1d(value)
            beat_arr = np.asarray(beats) if beats is not None else np.array([], dtype=int)
            if beat_arr.size > 0 and beat_arr.size == flat.shape[0]:
                mapping = {
                    int(beat): None if item is None else bool(item)
                    for beat, item in zip(beat_arr.tolist(), flat.tolist())
                }
                return ("beats", mapping)
            scalar = AnomalyDetector._as_recording_scalar(value)
            if isinstance(scalar, np.ndarray):
                if scalar.size == 0:
                    return ("scalar", False)
                mapping = {
                    index: None if item is None else bool(item)
                    for index, item in enumerate(np.atleast_1d(scalar).tolist())
                }
                return ("beats", mapping)
            if scalar is None:
                return ("unavailable", None)
            return ("scalar", bool(scalar))
        if value is None:
            return ("unavailable", None)
        return ("scalar", bool(value))

    @staticmethod
    def _combine_beat(beat: int, states: list[tuple[str, Any]]) -> bool | None:
        reduced: bool | None = False
        for kind, payload in states:
            if kind == "unavailable":
                reduced = _kleene_or_scalar(reduced, None)
                continue
            if kind == "scalar":
                reduced = _kleene_or_scalar(reduced, bool(payload))
                if reduced is True:
                    return True
                continue
            item = payload.get(beat, False)
            if item is None:
                reduced = _kleene_or_scalar(reduced, None)
            else:
                reduced = _kleene_or_scalar(reduced, bool(item))
            if reduced is True:
                return True
        return reduced

    @staticmethod
    def _combine_scalar(states: list[tuple[str, Any]]) -> bool | None:
        reduced: bool | None = False
        for kind, payload in states:
            if kind == "scalar":
                reduced = _kleene_or_scalar(reduced, bool(payload))
                if reduced is True:
                    return True
                continue
            if kind == "unavailable":
                reduced = _kleene_or_scalar(reduced, None)
            elif kind == "beats":
                if any(item is True for item in payload.values()):
                    return True
                if any(item is None for item in payload.values()):
                    reduced = _kleene_or_scalar(reduced, None)
        return reduced

    def _diagnosis_evaluation(
        self,
        name: str,
        value: Any,
        beat_ids: np.ndarray,
        *,
        cycle: bool = False,
    ) -> SymptomEvaluation:
        items = value.tolist() if isinstance(value, np.ndarray) else None
        fully = value is None or (
            isinstance(items, list) and len(items) > 0 and all(item is None for item in items)
        )
        beat_list = (
            [int(beat) for beat in np.asarray(beat_ids).tolist()]
            if beat_ids is not None and np.asarray(beat_ids).size
            else []
        )
        missing_beats: list[int] = []
        if isinstance(items, list) and len(items) == len(beat_list):
            missing_beats = [beat for beat, item in zip(beat_list, items) if item is None]
        trace: Dict[str, Any] = {
            "node_name": name,
            "source": "diagnosis",
            "available": not fully,
            "missing_patient": fully,
            "indexes": [],
            "beat_ids": beat_list,
            "missing_beat_ids": missing_beats,
        }
        if cycle:
            trace["cycle"] = True
        return SymptomEvaluation(
            node_name=name,
            value=value if value is not None else None,  # type: ignore[arg-type]
            indexes=np.array([], dtype=int),
            trace=trace,
            beat_ids=np.asarray(beat_list, dtype=int),
        )

    def _diagnosis_input_blocks(self, ev: SymptomEvaluation) -> bool:
        """A fully undecided diagnosis fails the rule closed. A partial one does not."""
        if ev.trace.get("available") is False or ev.trace.get("missing_patient"):
            return True
        value = ev.value
        if value is None:
            return True
        if isinstance(value, np.ndarray) and value.dtype == object:
            items = value.tolist()
            return bool(items) and all(item is None for item in items)
        return False

    def _eval_rule_formula(
        self,
        formula: str,
        component_results: Dict[str, SymptomEvaluation],
        node_name: str,
        rule_missing_inputs: Dict[str, list[str]],
    ) -> tuple[Any, np.ndarray, np.ndarray] | None:
        """Evaluate one rule. None means the rule is unavailable.

        Missing lead or diagnosis values stay in the beat axis and go through
        the shared Kleene evaluator. They are never coerced to false.
        """
        beat_components = {
            name: comp
            for name, comp in component_results.items()
            if self.graph.nodes[name].get("type") != "Patient"
            and AnomalyDetector._component_is_beat_scoped(comp)
        }
        aligned = beat_components
        if beat_components:
            axes = [self._component_beat_axis(comp) for comp in beat_components.values()]
            beat_sets = [axis for axis in axes if axis is not None]
            union = sorted(set.union(*beat_sets)) if beat_sets else []
            for name, comp in beat_components.items():
                if (
                    self._none_beat_ids(comp)
                    and self.graph.nodes[name].get("type") == "Diagnosis"
                ):
                    _note_missing_input(rule_missing_inputs, node_name, name)
            if union:
                aligned = {
                    name: self._expand_beats(comp, union)
                    for name, comp in beat_components.items()
                }
        joined_values_indexes, joined_beat_ids = self._join_components_on_beat_id(aligned)
        formula_context: Dict[str, tuple[float | np.ndarray, np.ndarray]] = {}
        for name, comp in component_results.items():
            if name in joined_values_indexes:
                formula_context[name] = joined_values_indexes[name]
            elif name in aligned:
                use = aligned[name]
                formula_context[name] = (use.value, use.indexes)
            elif self.graph.nodes[name].get("type") == "Patient":
                operand, indexes = self._patient_formula_operand(comp)
                formula_context[name] = (operand, indexes)
            else:
                formula_context[name] = (comp.value, comp.indexes)
        formula_error = ""
        try:
            values, indexes = self.evaluate_formula(formula, formula_context)
        except FormulaRejected as exc:
            values, indexes = None, np.array([], dtype=int)
            formula_error = str(exc)
        except Exception:
            return None
        if not beat_components:
            values = AnomalyDetector._as_recording_scalar(values)
            return values, np.array([], dtype=int), np.array([], dtype=int), formula_error
        return values, indexes, joined_beat_ids, formula_error

    def _note_missing_diagnoses(
        self,
        component_results: Dict[str, SymptomEvaluation],
        node_name: str,
        rule_missing_inputs: Dict[str, list[str]],
    ) -> None:
        for name in component_results:
            if self.graph.nodes[name].get("type") == "Diagnosis":
                _note_missing_input(rule_missing_inputs, node_name, name)

    @staticmethod
    def _component_beat_axis(comp: SymptomEvaluation) -> set[int] | None:
        if not isinstance(comp.value, np.ndarray) or comp.beat_ids is None:
            return None
        flat = np.atleast_1d(comp.value)
        beats = np.asarray(comp.beat_ids)
        if flat.size == 0 and beats.size == 0:
            return set()
        if beats.size == 0 or beats.size != flat.shape[0]:
            return None
        return {int(beat) for beat in beats.tolist()}

    @staticmethod
    def _none_beat_ids(comp: SymptomEvaluation) -> set[int]:
        found: set[int] = set()
        for raw in comp.trace.get("missing_beat_ids") or []:
            try:
                found.add(int(raw))
            except (TypeError, ValueError):
                continue
        value = comp.value
        beats = comp.beat_ids
        if isinstance(value, np.ndarray) and beats is not None:
            flat = np.atleast_1d(value)
            beat_list = np.asarray(beats).tolist()
            if flat.shape[0] == len(beat_list):
                for beat, item in zip(beat_list, flat.tolist()):
                    if item is None:
                        found.add(int(beat))
        return found

    @staticmethod
    def _drop_beats(comp: SymptomEvaluation, drop: set[int]) -> SymptomEvaluation:
        if not isinstance(comp.value, np.ndarray) or comp.beat_ids is None or not drop:
            return comp
        beats = [int(beat) for beat in np.asarray(comp.beat_ids).tolist()]
        flat = np.atleast_1d(comp.value)
        if len(beats) != flat.shape[0]:
            return comp
        keep = [index for index, beat in enumerate(beats) if beat not in drop]
        sliced = flat[keep]
        items = sliced.tolist()
        if items and all(isinstance(item, (bool, np.bool_)) for item in items):
            sliced = np.asarray([bool(item) for item in items], dtype=bool)
        indexes = AnomalyDetector._slice_indexes(
            comp.indexes,
            positions=keep,
            n_values=int(flat.shape[0]),
        )
        return SymptomEvaluation(
            node_name=comp.node_name,
            value=sliced,
            indexes=indexes,
            trace=comp.trace,
            beat_ids=np.asarray([beats[index] for index in keep], dtype=int),
        )

    @staticmethod
    def _expand_beats(comp: SymptomEvaluation, axis: list[int]) -> SymptomEvaluation:
        """Put a component on ``axis``, inserting None for beats it does not have."""
        if not axis:
            return AnomalyDetector._drop_beats(
                comp,
                set(AnomalyDetector._component_beat_axis(comp) or set()),
            )
        if not isinstance(comp.value, np.ndarray):
            return comp
        beats = (
            [int(beat) for beat in np.asarray(comp.beat_ids).tolist()]
            if comp.beat_ids is not None
            else []
        )
        flat = np.atleast_1d(comp.value)
        if beats and len(beats) != flat.shape[0]:
            return comp
        if beats == axis:
            return comp
        pos = {beat: index for index, beat in enumerate(beats)}
        raw_items = flat.tolist()
        items = [raw_items[pos[beat]] if beat in pos else None for beat in axis]
        if all(beat in pos for beat in axis):
            indexes = AnomalyDetector._slice_indexes(
                comp.indexes,
                positions=[pos[beat] for beat in axis],
                n_values=int(flat.shape[0]),
            )
        else:
            indexes = np.array([], dtype=int)
        return SymptomEvaluation(
            node_name=comp.node_name,
            value=_value_array_from_items(items),
            indexes=indexes,
            trace=comp.trace,
            beat_ids=np.asarray(axis, dtype=int),
        )

    def _formula_cone(self, formula: str, seen: set[str]) -> list[str]:
        """This formula plus formulas of Patient, Rule, and ECG nodes it names."""
        formulas: list[str] = []
        text = str(formula or "").strip()
        if text:
            formulas.append(text)
        for var in _formula_names(text):
            if var in seen or var not in self.graph.nodes:
                continue
            seen.add(var)
            attrs = self.graph.nodes[var]
            if attrs.get("type") not in {"Patient", "Rule", "ECG"}:
                continue
            child = str(attrs.get("formula") or "").strip()
            if child:
                formulas.extend(self._formula_cone(child, seen))
        return formulas

    def _patient_leaves(self, formula: str, seen: set[str]) -> set[str]:
        """Patient leaves named by this formula, through formulas and child rules."""
        leaves: set[str] = set()
        for var in _formula_names(str(formula or "")):
            if var in seen or var not in self.graph.nodes:
                continue
            seen.add(var)
            attrs = self.graph.nodes[var]
            kind = attrs.get("type")
            child = str(attrs.get("formula") or "").strip()
            if kind == "Patient" and not child:
                leaves.add(str(var))
                continue
            if kind in {"Patient", "Rule", "ECG"} and child:
                leaves |= self._patient_leaves(child, seen)
        return leaves

    def _diagnosis_rules(self) -> dict[str, list[str]]:
        """Rules that ``results_in`` a Diagnosis, mapped to those diagnosis ids."""
        mapping: dict[str, list[str]] = {}
        for node, attrs in self.graph.nodes(data=True):
            if attrs.get("type") != "Rule":
                continue
            hits: list[str] = []
            for successor in self.graph.successors(node):
                edge = self.graph.get_edge_data(node, successor) or {}
                if edge.get("relationship") != "results_in":
                    continue
                if self.graph.nodes[successor].get("type") != "Diagnosis":
                    continue
                hits.append(str(successor))
            if hits:
                mapping[str(node)] = sorted(set(hits))
        return mapping

    def _patient_leaf_row(self, node_name: str) -> dict[str, Any]:
        data = self.graph.nodes[node_name]
        name = str(node_name)
        row: dict[str, Any] = {
            "node_name": name,
            "label": str(data.get("Name") or data.get("name") or name),
            "datatype": normalize_patient_datatype(data.get("datatype")),
            "subject_key": str(data.get("subject_key") or name).strip() or name,
            "description": str(data.get("description") or "").strip(),
            "unit": str(data.get("unit") or data.get("Unit") or "").strip(),
        }
        if row["datatype"] == "enum":
            row[ALLOWED_VALUES_ATTR] = decode_allowed_values(data.get(ALLOWED_VALUES_ATTR)) or []
        return row

    def _candidates_for(
        self,
        datatype: str,
        node_name: str,
        formulas: list[str],
    ) -> list[Any]:
        kind = normalize_patient_datatype(datatype)
        if kind == "bool":
            return [True, False]
        numbers: list[float] = []
        strings: list[str] = []
        for formula in formulas:
            found_numbers, found_strings = _compared_constants(formula, node_name)
            numbers.extend(found_numbers)
            strings.extend(found_strings)
        if kind == "number":
            return _number_candidates(numbers)
        if kind == "enum":
            allowed = decode_allowed_values(self.graph.nodes[node_name].get(ALLOWED_VALUES_ATTR))
            if allowed:
                return list(allowed)
        unique: list[str] = []
        seen: set[str] = set()
        for text in strings:
            if text in seen:
                continue
            seen.add(text)
            unique.append(text)
        return unique

    def probe_missing_patient_fields(
        self,
        ecg_signals: Dict[str, np.ndarray],
        fs: int,
        delineations: DelineationIR,
        subject: Dict[str, Any] | None,
        fields: list[str] | None = None,
        values: Any = None,
        *,
        list_sets: bool = False,
        catalog_only: bool = False,
        _state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Probe one missing patient field or a combination, or list value sets.

        ``fields`` empty, or ``list_sets``, lists the missing patient fields and
        the minimal sets of missing values that would change each diagnosis.
        ``catalog_only`` lists the fields and does not search sets. Otherwise
        each assignment is ``evaluate_rules`` on a copy of the warmed ECG cache
        with those subject keys set. A rule or diagnosis is reported on a
        heartbeat when the probe rows would change the conclusion: the outputs
        disagree, or an unavailable rule becomes satisfied. No score is computed.
        Patient values reuse the warmed ECG cache.
        """
        state = _state if isinstance(_state, dict) else {}
        if not state.get("ready"):
            self._fill_missing_probe_state(ecg_signals, fs, delineations, subject, state)
        if catalog_only:
            return {"ok": True, "missing_fields": list(state["catalog"])}
        names = [str(item).strip() for item in (fields or []) if str(item).strip()]
        if list_sets or not names:
            return self._list_missing_value_sets(
                state,
                ecg_signals,
                fs,
                delineations,
                subject,
            )
        return self._probe_named_fields(
            state,
            ecg_signals,
            fs,
            delineations,
            subject,
            names,
            values,
        )

    def _fill_missing_probe_state(
        self,
        ecg_signals: Dict[str, np.ndarray],
        fs: int,
        delineations: DelineationIR,
        subject: Dict[str, Any] | None,
        state: dict[str, Any],
    ) -> None:
        from kb.qualifier_context import is_ground_truth_key

        diagnosis_rules = self._diagnosis_rules()
        n_beats = len(getattr(delineations, "beats", []) or [])
        baseline_cache: Dict[str, SymptomEvaluation] = {}
        baseline: Dict[str, Any] = {"trace": {"rules": []}}
        if diagnosis_rules:
            baseline = self.evaluate_rules(
                ecg_signals,
                fs,
                delineations,
                include_trace=True,
                subject=subject,
                only_rules=set(diagnosis_rules),
                _cache=baseline_cache,
            )
        ecg_cache: Dict[str, SymptomEvaluation] = {}
        for name, evaluation in baseline_cache.items():
            if name not in self.graph.nodes or self.graph.nodes[name].get("type") != "ECG":
                continue
            formula = str(self.graph.nodes[name].get("formula") or "")
            if self._patient_leaves(formula, set()):
                continue
            ecg_cache[name] = evaluation
        formulas_for_rule: dict[str, list[str]] = {}
        leaves_for_rule: dict[str, set[str]] = {}
        for rule in diagnosis_rules:
            formula = str(self.graph.nodes[rule].get("formula") or "")
            formulas_for_rule[rule] = self._formula_cone(formula, set())
            leaves_for_rule[rule] = self._patient_leaves(formula, set())
        rules_for_leaf: dict[str, list[str]] = {}
        for rule, leaves in leaves_for_rule.items():
            for leaf in leaves:
                rules_for_leaf.setdefault(leaf, []).append(rule)
        leaves: list[dict[str, Any]] = []
        catalog: list[dict[str, Any]] = []
        for leaf in sorted(rules_for_leaf):
            row = self._patient_leaf_row(leaf)
            ground = is_ground_truth_key(row["subject_key"]) or is_ground_truth_key(row["node_name"])
            evaluation = baseline_cache.get(leaf)
            if evaluation is None:
                evaluation = self._evaluate_patient(leaf, subject, {})
            trace = evaluation.trace
            missing = (not trace.get("available")) and bool(
                trace.get("missing_patient") or trace.get("type_mismatch")
            )
            public = {
                "id": row["node_name"],
                "label": row["label"],
                "datatype": row["datatype"],
                "unit": row["unit"],
                "subject_key": row["subject_key"],
                "description": row["description"],
            }
            fed = sorted(rules_for_leaf[leaf])
            formulas: list[str] = []
            for rule in fed:
                formulas.extend(formulas_for_rule.get(rule) or [])
            leaves.append({
                **public,
                "node_name": row["node_name"],
                "ground_truth": ground,
                "missing": bool(missing) and not ground,
                "formulas": formulas,
            })
            if missing and not ground:
                catalog.append(public)
        catalog.sort(key=lambda item: item["id"])
        baseline_rules = {
            str(item.get("rule_name")): item
            for item in baseline.get("trace", {}).get("rules", [])
            if isinstance(item, dict) and item.get("rule_name")
        }
        baseline_diags = {
            str(name): _diagnosis_snap(evaluation)
            for name, evaluation in baseline_cache.items()
            if name in self.graph.nodes and self.graph.nodes[name].get("type") == "Diagnosis"
        }
        rules_for_diagnosis: dict[str, list[str]] = {}
        for rule, diagnoses in diagnosis_rules.items():
            for diagnosis in diagnoses:
                rules_for_diagnosis.setdefault(diagnosis, []).append(rule)
        diagnosis_cones: dict[str, dict[str, Any]] = {}
        for diagnosis, rules in rules_for_diagnosis.items():
            formulas: list[str] = []
            leaf_ids: set[str] = set()
            for rule in rules:
                formulas.extend(formulas_for_rule.get(rule) or [])
                leaf_ids.update(leaves_for_rule.get(rule) or ())
            diagnosis_cones[diagnosis] = {
                "rules": sorted(rules),
                "leaves": sorted(leaf_ids),
                "formulas": formulas,
            }
        state.clear()
        state.update({
            "ready": True,
            "ecg_cache": ecg_cache,
            "diagnosis_rules": diagnosis_rules,
            "diagnosis_cones": diagnosis_cones,
            "n_beats": n_beats,
            "leaves": leaves,
            "catalog": catalog,
            "baseline_rules": baseline_rules,
            "baseline_diags": baseline_diags,
        })

    def _resolve_missing_leaf(self, token: str, leaves: list[dict[str, Any]]) -> dict[str, Any] | None:
        needle = str(token).strip()
        for row in leaves:
            if needle in {row.get("id"), row.get("node_name"), row.get("subject_key")}:
                return row
        return None

    def _assignments_for(
        self,
        rows: list[dict[str, Any]],
        values: Any,
    ) -> tuple[list[dict[str, Any]] | None, str | None]:
        from itertools import product

        if isinstance(values, list):
            if not values or not all(isinstance(item, dict) for item in values):
                return None, "values must be an object or a list of objects."
            assignments: list[dict[str, Any]] = []
            for item in values:
                assignment: dict[str, Any] = {}
                for row in rows:
                    if row["id"] in item:
                        raw = item[row["id"]]
                    elif row["subject_key"] in item:
                        raw = item[row["subject_key"]]
                    else:
                        return None, (
                            f"Each values object must include {row['id']!r}."
                        )
                    coerced, err = _coerce_candidate(row, raw)
                    if err:
                        return None, err
                    assignment[row["subject_key"]] = coerced
                assignments.append(assignment)
            if len(assignments) > MAX_MISSING_ASSIGNMENTS:
                return None, (
                    f"Too many candidate combinations ({len(assignments)}). Pass fewer values."
                )
            return assignments, None

        provided = values if isinstance(values, dict) else None
        if values is not None and provided is None:
            return None, "values must be an object mapping field ids to candidate values."
        if provided is not None:
            known = {row["id"] for row in rows} | {row["subject_key"] for row in rows}
            extra = [str(key) for key in provided if str(key) not in known]
            if extra:
                return None, f"values names {extra[0]!r}, which is not one of the probed fields."
        lists: list[list[Any]] = []
        for row in rows:
            raw = None
            present = False
            if provided is not None:
                if row["id"] in provided:
                    raw = provided[row["id"]]
                    present = True
                elif row["subject_key"] in provided:
                    raw = provided[row["subject_key"]]
                    present = True
            if not present:
                candidates = self._candidates_for(row["datatype"], row["node_name"], row["formulas"])
                if not candidates:
                    return None, (
                        f"No candidate values for {row['id']!r}. Pass values."
                    )
                lists.append(list(candidates))
                continue
            raw_values = raw if isinstance(raw, list) else [raw]
            if not raw_values:
                return None, f"values for {row['id']!r} is empty. Pass at least one value."
            coerced_values: list[Any] = []
            for item in raw_values:
                coerced, err = _coerce_candidate(row, item)
                if err:
                    return None, err
                coerced_values.append(coerced)
            lists.append(coerced_values)
        combos = list(product(*lists)) if lists else [()]
        if len(combos) > MAX_MISSING_ASSIGNMENTS:
            return None, (
                f"Too many candidate combinations ({len(combos)}). Pass values for these fields."
            )
        assignments = []
        for combo in combos:
            assignment = {
                row["subject_key"]: value
                for row, value in zip(rows, combo)
            }
            assignments.append(assignment)
        return assignments, None

    def _probe_named_fields(
        self,
        state: dict[str, Any],
        ecg_signals: Dict[str, np.ndarray],
        fs: int,
        delineations: DelineationIR,
        subject: Dict[str, Any] | None,
        names: list[str],
        values: Any,
    ) -> dict[str, Any]:
        catalog = state["catalog"]
        suffix = _missing_ids_message(catalog)

        def fail(message: str) -> dict[str, Any]:
            text = message if message.endswith(suffix) else f"{message.rstrip()} {suffix}"
            return {"ok": False, "error": text}

        if len(names) > MAX_MISSING_FIELDS:
            return fail(
                f"An entry can name at most {MAX_MISSING_FIELDS} patient fields "
                f"(found {len(names)}). Split this combination."
            )
        if len(names) != len(set(names)):
            return fail("This probe repeats a field. Name each field once.")
        rows: list[dict[str, Any]] = []
        for name in names:
            row = self._resolve_missing_leaf(name, state["leaves"])
            if row is None:
                return fail(f"Unknown patient field {name!r}.")
            if row["ground_truth"]:
                return fail(
                    f"Patient field {name!r} is a ground-truth key and cannot be requested."
                )
            if not row["missing"]:
                return fail(f"Patient field {name!r} is not missing.")
            rows.append(row)
        assignments, err = self._assignments_for(rows, values)
        if err or assignments is None:
            return fail(err or "values are not usable.")
        diagnosis_rules = state["diagnosis_rules"]
        only_rules = set(diagnosis_rules)
        probe_rules: list[dict[str, dict[str, Any]]] = []
        probe_diags: list[dict[str, dict[str, Any]]] = []
        for assignment in assignments:
            probe_subject = dict(subject or {})
            probe_subject.update(assignment)
            cache: Dict[str, SymptomEvaluation] = dict(state["ecg_cache"])
            result = self.evaluate_rules(
                ecg_signals,
                fs,
                delineations,
                include_trace=True,
                subject=probe_subject,
                only_rules=only_rules,
                _cache=cache,
            )
            probe_rules.append({
                str(item.get("rule_name")): item
                for item in result.get("trace", {}).get("rules", [])
                if isinstance(item, dict) and item.get("rule_name")
            })
            probe_diags.append({
                str(name): _diagnosis_snap(evaluation)
                for name, evaluation in cache.items()
                if name in self.graph.nodes and self.graph.nodes[name].get("type") == "Diagnosis"
            })
        n_beats = int(state["n_beats"])
        ordinals: list[int | None] = list(range(n_beats)) if n_beats else [None]
        rule_names = set(state["baseline_rules"])
        diag_names = set(state["baseline_diags"])
        for item in probe_rules:
            rule_names.update(item)
        for item in probe_diags:
            diag_names.update(item)
        heartbeats: list[dict[str, Any]] = []
        for ordinal in ordinals:
            rules_out: list[dict[str, Any]] = []
            for rule_id in sorted(rule_names):
                record = _change_record(
                    rule_id,
                    _mini_from_rule(state["baseline_rules"].get(rule_id), ordinal),
                    [_mini_from_rule(item.get(rule_id), ordinal) for item in probe_rules],
                )
                if record:
                    rules_out.append(record)
            diags_out: list[dict[str, Any]] = []
            for diag_id in sorted(diag_names):
                record = _change_record(
                    diag_id,
                    _mini_from_diagnosis(state["baseline_diags"].get(diag_id), ordinal),
                    [_mini_from_diagnosis(item.get(diag_id), ordinal) for item in probe_diags],
                )
                if record:
                    diags_out.append(record)
            if rules_out or diags_out:
                heartbeats.append({
                    "ordinal": ordinal,
                    "rules": rules_out,
                    "diagnoses": diags_out,
                })
        public_fields = [
            {
                "id": row["id"],
                "label": row["label"],
                "datatype": row["datatype"],
                "unit": row["unit"],
                "subject_key": row["subject_key"],
                "description": row["description"],
            }
            for row in rows
        ]
        return {
            "ok": True,
            "changed": any(item["rules"] or item["diagnoses"] for item in heartbeats),
            "fields": public_fields,
            "heartbeats": heartbeats,
            "assignments_tried": len(assignments),
        }

    def _listing_candidates(self, row: dict[str, Any], formulas: list[str]) -> list[Any]:
        """Values to try for one missing leaf inside one diagnosis.

        Booleans try both allowed values. Categories try every string the
        diagnosis formulas compare that field against. Numbers try just either
        side of each compared constant, and the constant itself.
        """
        kind = normalize_patient_datatype(row.get("datatype"))
        name = str(row.get("node_name") or row.get("id") or "")
        if kind == "bool":
            return [True, False]
        numbers: list[float] = []
        strings: list[str] = []
        for formula in formulas:
            found_numbers, found_strings = _compared_constants(formula, name)
            numbers.extend(found_numbers)
            strings.extend(found_strings)
        if kind == "number":
            return _listing_number_candidates(numbers)
        if kind == "enum":
            allowed = decode_allowed_values(row.get(ALLOWED_VALUES_ATTR))
            if allowed:
                return list(allowed)
        unique: list[str] = []
        seen: set[str] = set()
        for text in strings:
            if text in seen:
                continue
            seen.add(text)
            unique.append(text)
        return unique

    def _diagnosis_effects_for_assignment(
        self,
        state: dict[str, Any],
        ecg_signals: Dict[str, np.ndarray],
        fs: int,
        delineations: DelineationIR,
        subject: Dict[str, Any] | None,
        diagnosis: str,
        assignment: dict[str, Any],
    ) -> set[str]:
        """Conclusion changes for one diagnosis after filling ``assignment``.

        The copy of the warmed ECG cache is the only ECG state. Nodes already
        in that cache are not evaluated again.
        """
        probe_subject = dict(subject or {})
        probe_subject.update(assignment)
        cache: Dict[str, SymptomEvaluation] = dict(state["ecg_cache"])
        self.evaluate_rules(
            ecg_signals,
            fs,
            delineations,
            include_trace=False,
            subject=probe_subject,
            only_rules=set(state["diagnosis_rules"]),
            _cache=cache,
        )
        probe = None
        evaluation = cache.get(diagnosis)
        if evaluation is not None and self.graph.nodes[diagnosis].get("type") == "Diagnosis":
            probe = _diagnosis_snap(evaluation)
        return _recording_effects(
            state["baseline_diags"].get(diagnosis),
            probe,
            int(state["n_beats"]),
        )

    def _list_missing_value_sets(
        self,
        state: dict[str, Any],
        ecg_signals: Dict[str, np.ndarray],
        fs: int,
        delineations: DelineationIR,
        subject: Dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Minimal missing-value sets that change each diagnosis, fewest first.

        Leaves come from that diagnosis's formula cone only. A set that changes
        the conclusion suppresses its supersets. Sets larger than
        ``MAX_VALUE_SET_SIZE`` are not considered. No formulas or scores.
        """
        from itertools import combinations, product

        leaves_by_id = {
            str(row.get("id")): row
            for row in state.get("leaves") or []
            if isinstance(row, dict) and row.get("id")
        }
        cones = state.get("diagnosis_cones") or {}
        found: list[dict[str, Any]] = []
        truncated = False
        for diagnosis in sorted(cones):
            info = cones[diagnosis]
            missing_ids = [
                leaf_id
                for leaf_id in info.get("leaves") or []
                if leaves_by_id.get(leaf_id, {}).get("missing")
            ]
            if not missing_ids:
                continue
            formulas = list(info.get("formulas") or [])
            minimal: list[frozenset[str]] = []
            budget = MAX_VALUE_SET_ASSIGNMENTS
            for size in range(1, MAX_VALUE_SET_SIZE + 1):
                plans: list[tuple[int, tuple[str, ...], list[list[Any]]]] = []
                for combo in combinations(missing_ids, size):
                    chosen = frozenset(combo)
                    if any(earlier < chosen for earlier in minimal):
                        continue
                    rows = [leaves_by_id[leaf_id] for leaf_id in combo]
                    candidate_lists = [self._listing_candidates(row, formulas) for row in rows]
                    if any(not candidates for candidates in candidate_lists):
                        continue
                    product_len = 1
                    for candidates in candidate_lists:
                        product_len *= len(candidates)
                    plans.append((product_len, combo, candidate_lists))
                plans.sort(key=lambda item: (item[0], item[1]))
                for product_len, combo, candidate_lists in plans:
                    if product_len > MAX_VALUE_SET_PRODUCT or product_len > budget:
                        truncated = True
                        continue
                    rows = [leaves_by_id[leaf_id] for leaf_id in combo]
                    best: dict[str, dict[str, Any]] = {}
                    for combo_values in product(*candidate_lists):
                        assignment = {
                            row["subject_key"]: value
                            for row, value in zip(rows, combo_values)
                        }
                        effects = self._diagnosis_effects_for_assignment(
                            state,
                            ecg_signals,
                            fs,
                            delineations,
                            subject,
                            diagnosis,
                            assignment,
                        )
                        budget -= 1
                        if not effects:
                            continue
                        public_values = {
                            row["id"]: _public_candidate(value)
                            for row, value in zip(rows, combo_values)
                        }
                        effect = _primary_effect(effects)
                        key = json.dumps(public_values, sort_keys=True, default=str)
                        previous = best.get(key)
                        if previous is None or (
                            _VALUE_SET_EFFECT_RANK[effect] < _VALUE_SET_EFFECT_RANK[previous["effect"]]
                        ):
                            best[key] = {"values": public_values, "effect": effect}
                    if not best:
                        continue
                    minimal.append(frozenset(combo))
                    changes = sorted(
                        best.values(),
                        key=lambda item: (
                            _VALUE_SET_EFFECT_RANK.get(str(item["effect"]), 9),
                            json.dumps(item["values"], sort_keys=True, default=str),
                        ),
                    )
                    found.append({
                        "diagnosis": diagnosis,
                        "fields": [_public_patient_field(row) for row in rows],
                        "changes": changes,
                    })
        found.sort(key=lambda item: (
            len(item["fields"]),
            str(item["diagnosis"]),
            [field["id"] for field in item["fields"]],
        ))
        return {
            "ok": True,
            "missing_fields": list(state["catalog"]),
            "value_sets": found,
            "max_set_size": MAX_VALUE_SET_SIZE,
            "truncated": truncated,
        }
