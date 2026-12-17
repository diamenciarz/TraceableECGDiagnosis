"""What one ``{{value ...}}`` token renders (STA-475 D6).

One token, one meaning:

* ``{{value feature=F [lead=L] [beats=B]}}``: the stored feature at ``B`` (not
  the ``@all`` median when ``beats`` is given), with its unit.
* ``{{value rule=R beats=B}}``: the rule's numeric per-beat output on ``B``.
* ``{{value rule=R}}``: the rule's numeric ``recording_output``.
* ``{{value rule=R cutoff=true}}``: the rule's single cut-off. Never the output.

An unresolved token renders ``NOT_MEASURED``. The preview, the unit-after-token
check and the scaffold all read this one function, so they cannot disagree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from reasoning.case_reads import case_reads, window_ordinals
from reasoning.frozen_rows import _outputs_from_frozen
from reasoning.refs import BEATS_ALL, expand_beat_spec
from reasoning.report_measurements import NOT_MEASURED, feature_display_value, median_of
from reasoning.resolve import resolve_ref


@dataclass(frozen=True)
class ValueRender:
    text: str
    number: float | None = None
    unit: str = ""

    @property
    def measured(self) -> bool:
        return self.number is not None


_UNRESOLVED = ValueRender(NOT_MEASURED)


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def format_stored_number(value: Any, unit: str = "") -> str:
    """Render a stored measurement for the value embed (``140 ms``)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return NOT_MEASURED
    if abs(number - round(number)) <= 1e-9:
        shown = str(int(round(number)))
    else:
        shown = f"{number:g}"
    unit_text = str(unit or "").strip()
    return f"{shown} {unit_text}".strip() if unit_text else shown


def _measured(number: float, unit: str = "") -> ValueRender:
    return ValueRender(format_stored_number(number, unit), float(number), str(unit or "").strip())


def rule_row(case: Mapping[str, Any] | None, rule: str) -> dict[str, Any]:
    rules = case_reads(dict(case) if case else None).get("rules") or {}
    row = rules.get(rule)
    return row if isinstance(row, dict) else {}


def numeric_outputs(case: Mapping[str, Any] | None, rule: str) -> dict[int, float]:
    """The rule's numeric per-beat outputs (booleans and nulls are not numbers)."""
    outputs = _outputs_from_frozen(rule_row(case, rule))
    return {beat: float(value) for beat, value in outputs.items() if is_number(value)}


def numeric_recording_output(case: Mapping[str, Any] | None, rule: str) -> float | None:
    value = rule_row(case, rule).get("recording_output")
    return float(value) if is_number(value) else None


def render_value_attrs(attrs: Mapping[str, str], case: Mapping[str, Any] | None) -> ValueRender:
    feature = str(attrs.get("feature") or "").strip()
    lead = str(attrs.get("lead") or "").strip()
    rule = str(attrs.get("rule") or "").strip()
    beats = str(attrs.get("beats") or "").strip() or BEATS_ALL
    cutoff = str(attrs.get("cutoff") or "").strip().lower() == "true"
    plain = dict(case) if case else {}
    if feature:
        ref = f"feature:{feature}@{beats}"
        if lead:
            ref = f"{ref}:{lead}"
        payload, err = resolve_ref(plain, ref)
        if err or payload is None:
            return _UNRESOLVED
        try:
            n = int(payload.get("n") or 0)
        except (TypeError, ValueError):
            n = 0
        if n <= 0:
            return _UNRESOLVED
        value = feature_display_value(payload)
        if value is None:
            return _UNRESOLVED
        return _measured(value, str(payload.get("unit") or ""))
    if not rule:
        return _UNRESOLVED
    if cutoff:
        payload, err = resolve_ref(plain, f"rule:{rule}@all")
        if err or payload is None or not is_number(payload.get("cutoff")):
            return _UNRESOLVED
        return _measured(float(payload["cutoff"]))
    if beats != BEATS_ALL:
        outputs = numeric_outputs(case, rule)
        row = rule_row(case, rule)
        window = [int(item) for item in (row.get("evaluable_ordinals") or [])] or window_ordinals(plain)
        ordinals, err = expand_beat_spec(beats, window)
        if err or ordinals is None:
            return _UNRESOLVED
        picked = [outputs[beat] for beat in ordinals if beat in outputs]
        number = median_of(picked)
        return _UNRESOLVED if number is None else _measured(number)
    recording = numeric_recording_output(case, rule)
    return _UNRESOLVED if recording is None else _measured(recording)


def value_token_unit(token: Any, case: Mapping[str, Any] | None) -> str:
    """The unit this token renders (``""`` when it renders none or is unresolved)."""
    return render_value_attrs(token.attrs, case).unit
