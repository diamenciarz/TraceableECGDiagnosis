"""The ``decide`` tool: one call writes a ledger row (STA-117 / R6)."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import tool

from ecgpipeline.content_hash import NO_QRS_STATUS
from symptom_detection.delineation_cache import DELINEATION_MISSING_STATUS
from graph_building.run_state import thaw
from reasoning.case_reads import (
    candidate_ids,
    diagnosis_criterion_rows,
    patient_field_ids,
    window_ordinals,
)
from reasoning.errors import tool_error
from reasoning.preclose import (
    STATUS_ABSENT,
    STATUS_OPEN,
    STATUS_PRESENT,
    STATUS_UNDETERMINED,
)
from reasoning.refs import (
    BEATS_ALL,
    SCHEME_PATIENT,
    compact_ordinals,
    diagnosis_link,
    expand_beat_spec,
    format_ref,
    parse_beat_spec,
    parse_ref,
)
from reasoning.resolve import (
    GRAMMAR_ALLOWED,
    refs_overview,
    resolve_refs,
    rule_is_not_evaluable,
)
from reasoning.freeze import maybe_auto_freeze
from reasoning.report_tools import record_decision_change
from reasoning.run_state import (
    CASE_STORE,
    EVIDENCE_ITEMS_KEY,
    EVIDENCE_STORE,
    LEDGER_ROWS_KEY,
    LEDGER_STORE,
    REPORT_STORE,
    ReasoningRunState,
)

DECIDED_BY_AGENT = "agent"

STATUSES = (STATUS_PRESENT, STATUS_ABSENT, STATUS_UNDETERMINED, STATUS_OPEN)
DIRECTIONS = ("supports", "against", "caveat")

_BAD_INPUT = (TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError)

_EVIDENCE_ITEM_ALLOWED = (
    'a list of {direction, claim, refs} items. '
    'Example: [{"direction": "supports", '
    '"claim": "QRS is wide in V1-V2 on every beat", '
    '"refs": ["rule:Wide_QRS_Rule@all"]}]'
)


def decide(
    state: ReasoningRunState,
    diagnosis: Any,
    status: Any,
    evidence_items: Any = None,
    beats: Any = None,
    missing: Any = None,
    next_step: Any = None,
) -> str:
    """Write one ledger row: present, absent, undetermined, or open to reopen.

    Each evidence item has a direction (supports / against / caveat), a one-line
    claim, and refs. Code resolves the refs and fills measured values and
    cut-points. Deciding again replaces the row; the old row is kept as history
    and its evidence ids are retired. Returns the new evidence ids with their
    resolved values.

    Example: {"diagnosis": "Right_Bundle_Branch_Block", "status": "present", "beats": "all", "evidence_items": [{"direction": "supports", "claim": "QRS is wide in V1-V2 on every beat", "refs": ["rule:Wide_QRS_Rule@all", "feature:qrs_duration@2-8:V1,V2", "quote:q_17"]}]}
    Example: {"diagnosis": "Long_QT", "status": "undetermined", "evidence_items": [{"direction": "caveat", "claim": "no analysable beats", "refs": ["rule:long_qt_rule@all"]}]}
    """
    try:
        snapshot = state.read()
        case = snapshot.payload(CASE_STORE)
        allowed_dx = candidate_ids(case)
        dx_id, dx_err = _coerce_diagnosis(diagnosis, allowed_dx)
        if dx_err:
            if not allowed_dx:
                from reasoning.errors import EMPTY_CANDIDATES_ERROR
                from reasoning.worker_log import record_start_error

                record_start_error(state.run_dir, EMPTY_CANDIDATES_ERROR)
            return dx_err
        status_text, status_err = _coerce_status(status)
        if status_err:
            return status_err
        beat_text, beat_err = _coerce_beats(beats, case)
        if beat_err:
            return beat_err
        missing_fields, missing_err = _coerce_missing(missing, case)
        if missing_err:
            return missing_err
        items_in, items_err = _coerce_evidence_items(
            evidence_items,
            status=status_text,
        )
        if items_err:
            return items_err

        prepared: list[dict[str, Any]] = []
        for number, item in enumerate(items_in, start=1):
            built, err = _prepare_item(
                case, item, default_beats=beat_text, diagnosis=dx_id, number=number
            )
            if err:
                return err
            prepared.append(built)

        if status_text == STATUS_ABSENT:
            absent_err = _reject_absent_if_not_evaluable(dx_id, case)
            if absent_err:
                return absent_err
        from reasoning.mapped_context import mapped_context_only

        if (
            status_text in {STATUS_PRESENT, STATUS_ABSENT}
            and _rests_only_on_notes(prepared)
            and not mapped_context_only(case)
        ):
            return tool_error(
                "refs",
                "a present or absent verdict cannot rest only on note: references",
                GRAMMAR_ALLOWED,
            )
        if not missing_fields:
            from reasoning.case_builder import missing_patient_for_math

            filled = missing_patient_for_math(case, dx_id)
            if filled:
                missing_fields = filled
        step_text = str(next_step or "").strip()

        return _commit_decision(
            state,
            diagnosis_id=dx_id,
            status=status_text,
            beats=beat_text,
            missing_fields=missing_fields,
            prepared=prepared,
            next_step=step_text,
        )
    except _BAD_INPUT as exc:
        return tool_error("diagnosis", str(exc) or "invalid decide call", candidate_ids(
            state.read().payload(CASE_STORE)
        ) or ["(none)"])


def make_decide_tool(state: ReasoningRunState) -> Any:
    """LangChain ``decide`` bound to ``state``."""

    @tool("decide")
    def decide_call(
        diagnosis: str,
        status: str,
        evidence_items: list[dict] | None = None,
        beats: str = "all",
        missing: list[str] | None = None,
        next_step: str = "",
    ) -> str:
        """Write one ledger row: present, absent, undetermined, or open to reopen.

        Each evidence item has a direction (supports / against / caveat), a one-line
        claim, and refs. Code resolves the refs and fills measured values and
        cut-points. Deciding again replaces the row; the old row is kept as history
        and its evidence ids are retired. Returns the new evidence ids with their
        resolved values.

        Example: {"diagnosis": "Right_Bundle_Branch_Block", "status": "present", "beats": "all", "evidence_items": [{"direction": "supports", "claim": "QRS is wide in V1-V2 on every beat", "refs": ["rule:Wide_QRS_Rule@all", "feature:qrs_duration@2-8:V1,V2", "quote:q_17"]}]}
        Example: {"diagnosis": "Long_QT", "status": "undetermined", "evidence_items": [{"direction": "caveat", "claim": "no analysable beats", "refs": ["rule:long_qt_rule@all"]}]}
        """
        return decide(
            state,
            diagnosis,
            status,
            evidence_items=evidence_items,
            beats=beats,
            missing=missing,
            next_step=next_step,
        )

    return decide_call


def _commit_decision(
    state: ReasoningRunState,
    *,
    diagnosis_id: str,
    status: str,
    beats: str,
    missing_fields: list[str],
    prepared: list[dict[str, Any]],
    next_step: str = "",
) -> str:
    with state.write("decide") as tx:
        ledger = thaw(tx.current(LEDGER_STORE))
        evidence = thaw(tx.current(EVIDENCE_STORE))
        if not isinstance(ledger, dict):
            ledger = {"schema_version": 1, LEDGER_ROWS_KEY: {}}
        if not isinstance(evidence, dict):
            evidence = {"schema_version": 1, EVIDENCE_ITEMS_KEY: {}}
        rows = ledger.get(LEDGER_ROWS_KEY)
        if not isinstance(rows, dict):
            rows = {}
            ledger[LEDGER_ROWS_KEY] = rows
        items = evidence.get(EVIDENCE_ITEMS_KEY)
        if not isinstance(items, dict):
            items = {}
            evidence[EVIDENCE_ITEMS_KEY] = items

        previous = rows.get(diagnosis_id)
        previous_row = thaw(previous) if isinstance(previous, dict) else None
        retired_ids: list[str] = []
        if previous_row is not None:
            for eid in previous_row.get("evidence_ids") or []:
                key = str(eid)
                existing = items.get(key)
                if isinstance(existing, dict):
                    existing = dict(existing)
                    existing["retired"] = True
                    items[key] = existing
                    retired_ids.append(key)

        new_ids = _allocate_evidence_ids(items, len(prepared))
        stored_items: list[dict[str, Any]] = []
        for eid, item in zip(new_ids, prepared):
            stored = {
                "direction": item["direction"],
                "claim": item["claim"],
                "refs": list(item["refs"]),
                "resolved": list(item["resolved"]),
                "source": DECIDED_BY_AGENT,
            }
            items[eid] = stored
            stored_items.append({"id": eid, **stored})

        rows[diagnosis_id] = {
            "status": status,
            "decided_by": DECIDED_BY_AGENT,
            "evidence_ids": list(new_ids),
            "missing_fields": list(missing_fields),
            "note": "",
            "next_step": next_step,
            "beats": beats,
            "previous": previous_row,
        }
        report = thaw(tx.current(REPORT_STORE))
        if not isinstance(report, dict):
            report = {
                "schema_version": 1,
                "sections": {},
                "decision_changes": [],
                "submitted": False,
                "incomplete": False,
            }
        record_decision_change(
            report,
            diagnosis_id=diagnosis_id,
            previous=previous_row,
            new_status=status,
            decided_by=DECIDED_BY_AGENT,
        )
        tx.replace(LEDGER_STORE, ledger)
        tx.replace(EVIDENCE_STORE, evidence)
        tx.replace(REPORT_STORE, report)

    maybe_auto_freeze(state)
    return json.dumps(
        {
            "diagnosis": diagnosis_id,
            "diagnosis_link": diagnosis_link(diagnosis_id),
            "status": status,
            "beats": beats,
            "decided_by": DECIDED_BY_AGENT,
            "evidence_ids": new_ids,
            "items": [_returned_item(item) for item in stored_items],
            "missing_fields": missing_fields,
            "next_step": next_step,
            "retired_ids": retired_ids,
            "replaced": previous_row is not None,
        },
        default=str,
        ensure_ascii=False,
    )


def _returned_item(stored: dict[str, Any]) -> dict[str, Any]:
    """What ``decide`` hands back for one stored item.

    The caller wrote direction, claim and refs, so they are not sent back. A
    rule ref keeps only its ref and status: formula, ordinals and output runs
    were delivered by ``inspect_rule`` / ``inspect_diagnosis``. Values the code
    filled in (feature statistics, patient values, quotes) are new and stay.
    """
    resolved: list[dict[str, Any]] = []
    for row in stored.get("resolved") or []:
        if isinstance(row, dict) and row.get("scheme") == "rule":
            resolved.append(
                {key: row[key] for key in ("ref", "scheme", "id", "status", "analysable_beats") if key in row}
            )
        else:
            resolved.append(row)
    return {"id": stored.get("id"), "resolved": resolved}


def _rests_only_on_notes(prepared: list[dict[str, Any]]) -> bool:
    """True when every cited ref is a ``note:`` ref."""
    from reasoning.refs import SCHEME_NOTE, parse_ref

    refs: list[str] = []
    for item in prepared:
        refs.extend(str(ref) for ref in (item.get("refs") or []) if str(ref).strip())
    if not refs:
        return False
    for ref in refs:
        parsed = parse_ref(ref)
        if parsed is None or parsed.scheme != SCHEME_NOTE:
            return False
    return True


def _prepare_item(
    case: dict[str, Any],
    item: dict[str, Any],
    *,
    default_beats: str,
    diagnosis: str,
    number: int,
) -> tuple[dict[str, Any] | None, str | None]:
    direction = str(item.get("direction") or "").strip().lower()
    if direction not in DIRECTIONS:
        got = item.get("direction") or "(empty)"
        return None, tool_error(
            "direction",
            f"{got} is not a direction",
            DIRECTIONS,
        )
    claim = str(item.get("claim") or "").strip()
    if not claim:
        return None, tool_error(
            "claim",
            "each evidence item needs a one-line claim",
            'a short claim next to refs. Example: "QRS is wide in V1-V2 on every beat"',
        )
    refs_raw, refs_err = _coerce_ref_list(item.get("refs"))
    if refs_err:
        return None, refs_err
    if not refs_raw:
        return None, tool_error(
            "refs",
            f"evidence item {number} for {diagnosis} has no refs",
            refs_overview(case),
        )
    resolved, resolve_err = resolve_refs(case, refs_raw, default_beats=default_beats)
    if resolve_err or resolved is None:
        return None, resolve_err
    canonical = [str(row.get("ref") or "") for row in resolved]
    return (
        {
            "direction": direction,
            "claim": claim,
            "refs": canonical,
            "resolved": resolved,
        },
        None,
    )


def _reject_absent_if_not_evaluable(
    diagnosis_id: str,
    case: dict[str, Any],
) -> str | None:
    """Reject absent when this diagnosis's own criterion was not evaluated.

    Looks up the case-store criterion rows for ``diagnosis_id`` (candidates /
    frozen reads / evaluability), not the Rule refs the agent happened to cite.
    """
    not_evaluable = [
        row
        for row in diagnosis_criterion_rows(case, diagnosis_id)
        if rule_is_not_evaluable(row)
    ]
    if not not_evaluable:
        return None
    evaluability = case.get("evaluability") if isinstance(case.get("evaluability"), dict) else {}
    delineation_status = str(evaluability.get("delineation_status") or "").strip()
    beats = 0
    for row in not_evaluable:
        try:
            beats = int(row.get("analysable_beats") or 0)
        except (TypeError, ValueError):
            beats = 0
        break
    if delineation_status == NO_QRS_STATUS:
        reason = "no_qrs"
        detail = NO_QRS_STATUS
    elif delineation_status == DELINEATION_MISSING_STATUS:
        reason = "delineation missing"
        detail = DELINEATION_MISSING_STATUS
    else:
        reason = "values missing" if beats else "no analysable beats"
        detail = f"{beats} analysable beats"
    return tool_error(
        "status",
        f"{diagnosis_id} cannot be absent, its rules were not evaluated ({detail})",
        f'undetermined with reason "{reason}", or cite evidence that evaluates the criterion',
    )


def _coerce_diagnosis(value: Any, allowed: list[str]) -> tuple[str | None, str | None]:
    name = str(value or "").strip()
    if not name:
        return None, tool_error("diagnosis", "a diagnosis id is required", allowed or ["(none)"])
    parsed = parse_ref(name)
    if parsed is not None:
        return None, tool_error("diagnosis", f"{name} is not a diagnosis", allowed or ["(none)"])
    if name.startswith("[[") and name.endswith("]]"):
        name = name[2:-2].strip()
    if name not in set(allowed):
        return None, tool_error("diagnosis", f"{name} is not a candidate", allowed or ["(none)"])
    return name, None


def _coerce_status(value: Any) -> tuple[str | None, str | None]:
    text = str(value or "").strip().lower()
    if text not in STATUSES:
        got = value if str(value or "").strip() else "(empty)"
        return None, tool_error("status", f"{got} is not a status", STATUSES)
    return text, None


def _coerce_beats(value: Any, case: dict[str, Any]) -> tuple[str | None, str | None]:
    window = window_ordinals(case)
    if value is None or str(value).strip() == "":
        return BEATS_ALL, None
    text = str(value).strip()
    canonical, err = parse_beat_spec(text)
    if err or canonical is None:
        allowed = compact_ordinals(window) if window else "(none)"
        return None, tool_error("beats", err or "invalid beat range", f"all, {allowed}")
    if canonical != BEATS_ALL:
        ordinals, expand_err = expand_beat_spec(canonical, window)
        if expand_err or ordinals is None:
            allowed = compact_ordinals(window) if window else "(none)"
            return None, tool_error("beats", expand_err or "invalid beat range", f"all, {allowed}")
        return compact_ordinals(ordinals), None
    return BEATS_ALL, None


def _coerce_missing(value: Any, case: dict[str, Any]) -> tuple[list[str] | None, str | None]:
    if value is None or value == "" or value == []:
        return [], None
    names, err = _coerce_str_list(value, field="missing")
    if err:
        allowed = [format_ref(SCHEME_PATIENT, item) for item in patient_field_ids(case)] or ["(none)"]
        return None, tool_error("missing", err, allowed)
    known = set(patient_field_ids(case))
    allowed = [format_ref(SCHEME_PATIENT, item) for item in patient_field_ids(case)] or ["(none)"]
    out: list[str] = []
    for name in names:
        parsed = parse_ref(name)
        field = parsed.id if parsed is not None and parsed.scheme == SCHEME_PATIENT else name
        if field not in known:
            return None, tool_error("missing", f"{name} is not a patient field", allowed)
        ref = format_ref(SCHEME_PATIENT, field)
        if ref not in out:
            out.append(ref)
    return out, None


def _coerce_evidence_items(
    value: Any,
    *,
    status: str,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    if value is None or value == "" or value == []:
        if status in {STATUS_PRESENT, STATUS_ABSENT}:
            return None, tool_error(
                "evidence_items",
                f"{status} needs at least one evidence item with refs",
                _EVIDENCE_ITEM_ALLOWED,
            )
        return [], None
    parsed = value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            if status in {STATUS_PRESENT, STATUS_ABSENT}:
                return None, tool_error(
                    "evidence_items",
                    f"{status} needs at least one evidence item with refs",
                    _EVIDENCE_ITEM_ALLOWED,
                )
            return [], None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            return None, tool_error(
                "evidence_items",
                f"evidence_items is not valid JSON: {exc}",
                _EVIDENCE_ITEM_ALLOWED,
            )
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return None, tool_error(
            "evidence_items",
            "evidence_items must be a list of {direction, claim, refs}",
            _EVIDENCE_ITEM_ALLOWED,
        )
    items: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            return None, tool_error(
                "evidence_items",
                "each evidence item is an object with direction, claim, and refs",
                _EVIDENCE_ITEM_ALLOWED,
            )
        items.append(item)
    if status in {STATUS_PRESENT, STATUS_ABSENT} and not items:
        return None, tool_error(
            "evidence_items",
            f"{status} needs at least one evidence item with refs",
            _EVIDENCE_ITEM_ALLOWED,
        )
    return items, None


def _coerce_ref_list(value: Any) -> tuple[list[str] | None, str | None]:
    if value is None or value == "":
        return [], None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return [], None
        if text.startswith("["):
            try:
                value = json.loads(text)
            except json.JSONDecodeError as exc:
                return None, tool_error(
                    "refs",
                    f"refs is not valid JSON: {exc}",
                    GRAMMAR_ALLOWED,
                )
        else:
            return [text], None
    if isinstance(value, tuple):
        value = list(value)
    if not isinstance(value, list):
        return None, tool_error("refs", "refs must be a list of ref strings", GRAMMAR_ALLOWED)
    names: list[str] = []
    for item in value:
        text = str(item or "").strip()
        if text:
            names.append(text)
    return names, None


def _coerce_str_list(value: Any, *, field: str) -> tuple[list[str] | None, str | None]:
    if value is None or value == "":
        return [], None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return [], None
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
        text = str(item or "").strip()
        if text:
            names.append(text)
    return names, None


def _allocate_evidence_ids(items: dict[str, Any], count: int) -> list[str]:
    highest = 0
    for key in items:
        text = str(key)
        if len(text) < 2 or text[0] not in {"E", "e"}:
            continue
        try:
            highest = max(highest, int(text[1:]))
        except ValueError:
            continue
    return [f"E{highest + 1 + offset}" for offset in range(count)]
