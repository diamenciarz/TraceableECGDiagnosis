"""One case-session job: signal, delineation, mapping, math, then wait for reasoning.

A session is keyed by (patient, recording, KB). Mapping runs in a thread beside
chunked delineation (U6a). Math starts on the first evaluated chunk with whatever
patient values exist and updates as chunks and mapping arrive. Reasoning stays
queued until the doctor starts it (U7). SSE reuses the live session event log
pattern: one ``events_log``, ``format_sse``, resume by ``since``.
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from fastapi import HTTPException, status

from app.analysis_job import start_analysis_job
from symptom_detection.analysis_window import merge_ranges
from app.live_session import iter_sse_log
from app.patient_assignment_cache import load_assignment_cache, values_from_assignments
from app.mapping_service import missing_context_from_assignments
from ecgpipeline.llm_settings import ModelUnreachable
from app.signal_service import cached_rule_ranges_payload
from symptom_detection.signal_eval import beats_from_evaluate_payload, load_agent_signal, session_documents
from reasoning.run_scope import (
    analysed_end_sample,
    live_run_ready,
    ranges_from_payload,
    recorded_run_ready,
    snapshot_run_scope,
)

STAGES = ("signal", "delineation", "mapping", "context", "math", "reasoning", "report")
REASONING_WAITING = "waiting for doctor"
REASONING_MAPPING_GATE = "Reasoning cannot start until mapping, Accept and rules have finished"
REPORT_UPDATE_COST_LIMIT_DETAIL = (
    "Report update stopped: the reasoning run has reached its cost limit."
)
REPORT_UPDATE_NO_AGENT_DETAIL = (
    "This run has no recorded reasoning agent; start a new reasoning run to update the report."
)
MAPPING_ACTION_REQUIRED = "action_required"
TERMINAL_STATUS = {"waiting", "stopped", "error"}
MODEL_UNREACHABLE_FIX_HINT = "You can fix this"
MODEL_UNREACHABLE_WAIT_HINT = "Just wait"
logger = logging.getLogger(__name__)


def format_context_error_line(
    error: str = "",
    notice: Mapping[str, Any] | None = None,
) -> str:
    """One plain line for a failed context step. Prefer the classified notice."""
    message = str(error or "").strip()
    if isinstance(notice, Mapping):
        classified = str(notice.get("message") or "").strip()
        if classified:
            message = classified
        if notice.get("user_fixable") and message:
            marker = MODEL_UNREACHABLE_FIX_HINT
            if marker not in message:
                return f"{message} {marker}"
            return message
        if notice.get("wait") and message:
            marker = MODEL_UNREACHABLE_WAIT_HINT
            if marker not in message:
                return f"{message} {marker}"
            return message
    return message

LoadSignalFn = Callable[["CaseSession"], Mapping[str, Any]]
DelineateFn = Callable[["CaseSession"], Iterable[Mapping[str, Any]]]
EvaluateFn = Callable[["CaseSession"], Mapping[str, Any]]
AssignFn = Callable[["CaseSession"], Mapping[str, Any]]
ContextTabsFn = Callable[["CaseSession", Mapping[str, Any]], Mapping[str, Any] | None]

_LOCK = threading.Lock()
_SESSIONS: dict[str, "CaseSession"] = {}
_BY_KEY: dict[tuple[str, str, str], str] = {}


def session_key(
    patient_id: str,
    signal_id: str,
    graph_path: str,
    graph_root: Path | str | None = None,
) -> tuple[str, str, str]:
    """Two spellings of one KB path share one session (same normalisation as the values file)."""
    from app.typed_values import normalize_kb_path

    return (
        str(patient_id or ""),
        str(signal_id or ""),
        normalize_kb_path(str(graph_path or ""), graph_root),
    )


def clear_case_sessions() -> None:
    with _LOCK:
        sessions = list(_SESSIONS.values())
        _SESSIONS.clear()
        _BY_KEY.clear()
    for session in sessions:
        session.stop()


def get_case_session(session_id: str) -> "CaseSession":
    with _LOCK:
        session = _SESSIONS.get(str(session_id))
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown case session '{session_id}'",
        )
    return session


def case_for_signal(signal_id: str, graph_path: str) -> dict[str, Any] | None:
    with _LOCK:
        sessions = list(_SESSIONS.values())
    for session in sessions:
        if str(session.signal_id) == str(signal_id) and str(session.graph_path) == str(graph_path):
            if isinstance(session.case, dict):
                return session.case
    return None


def get_case_session_by_key(
    patient_id: str,
    signal_id: str,
    graph_path: str,
) -> "CaseSession" | None:
    with _LOCK:
        session_id = _BY_KEY.get(session_key(patient_id, signal_id, graph_path))
        if session_id:
            return _SESSIONS.get(session_id)
        return None


def _new_id() -> str:
    return secrets.token_hex(4)


def phase1_agent_refusal(run_dir: Path) -> str | None:
    """Refuse an update when the run recorded no reasoning agent. Writes nothing.

    The update saves its report under the run's own agent, so a run without
    one cannot be updated. The text is the 409 detail.
    """
    from graph_building.continuation import load_continuation

    recorded = load_continuation(Path(run_dir)) or {}
    if str(recorded.get("agent_name") or "").strip():
        return None
    return REPORT_UPDATE_NO_AGENT_DETAIL


def mapping_unsettled(session: Any) -> bool:
    """True only while a mapping job is in flight or a mapping review waits for the clinician.

    The one predicate behind both Update's "mapping is unsettled" refusal and GET's
    ``mapping_settled`` (and so the draft PUT's refusal). Every other state is settled:
    ``done``, ``needs_budget``, ``incomplete``, ``error``, a graph with no patient nodes, no mapping.
    """
    stage = session._stage_state("mapping")
    return bool(getattr(session, "_mapping_in_flight", False)) or stage in {"running", MAPPING_ACTION_REQUIRED}


def mapping_settled(session: Any) -> bool:
    return not mapping_unsettled(session)


def _plain(value: Any) -> Any:
    """Containers as plain dicts and lists, so frozen run payloads serialize. Scalars are untouched."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def update_inputs_digest(
    *,
    previous_findings: str,
    previous_conclusion: str,
    changed_rows: Mapping[str, Any],
    new_values: Mapping[str, Any],
    touched: Sequence[str],
    run_key: str,
    lab_drafts: Sequence[Mapping[str, Any]],
) -> str:
    """SHA-256 of the canonical JSON of everything a paid report patch was drafted from.

    Exactly the keyword arguments of ``draft_report_patch``, the run key and the lab drafts with
    their ids. No ``default=``: an input that is not plain JSON is a bug, not something to stringify.
    """
    import hashlib

    body = {
        "previous_findings": previous_findings,
        "previous_conclusion": previous_conclusion,
        "changed_rows": dict(changed_rows),
        "new_values": dict(new_values),
        "touched": list(touched),
        "run_key": run_key,
        "lab_drafts": [dict(row) for row in lab_drafts],
    }
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _checked_lab_draft(row: Any, index: int) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
    """A lab draft row cleaned for storage, or per-field errors. A client ``draft_id`` is dropped."""
    prefix = f"labs[{index}]"
    if not isinstance(row, Mapping):
        return None, [{"field": prefix, "error": "a lab draft must be an object"}]
    cleaned = {str(key): value for key, value in row.items() if str(key) != "draft_id"}
    errors: list[dict[str, str]] = []
    metric = cleaned.get("metric")
    if not isinstance(metric, str) or not metric.strip():
        errors.append({"field": f"{prefix}.metric", "error": "metric is required"})
    else:
        cleaned["metric"] = metric.strip()
    value = cleaned.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        try:
            cleaned["value"] = float(str(value).strip())
        except (TypeError, ValueError):
            errors.append({"field": f"{prefix}.value", "error": "value must be a number"})
    unit = cleaned.get("unit")
    if not isinstance(unit, str) or not unit.strip():
        errors.append({"field": f"{prefix}.unit", "error": "unit is required"})
    else:
        cleaned["unit"] = unit.strip()
    if errors:
        return None, errors
    return cleaned, []


def _allowed_values(node: Mapping[str, Any]) -> list[Any] | None:
    from kb.patient_datatypes import ALLOWED_VALUES_ATTR, decode_allowed_values

    raw = node.get(ALLOWED_VALUES_ATTR)
    if raw is None or raw == "":
        return None
    if isinstance(raw, str):
        try:
            raw = decode_allowed_values(raw)
        except Exception:
            return None
    return list(raw) if isinstance(raw, (list, tuple)) else None


# STA-495: a doctor answers these two with yes/no. A lab row may still set the
# 99th-percentile field, but it is never the only way to answer either one.
YES_NO_TROPONIN_FIELDS = frozenset({"troponin_above_99th_percentile_url", "troponin_rising_or_falling"})


def _field_input(field_id: str, datatype: Any) -> dict[str, Any]:
    """Which widget a field gets: yes/no for the two troponin answers, a lab row for other troponin fields, else a typed node value."""
    from symptom_detection.lab_derivations import NOT_DERIVED

    if field_id in YES_NO_TROPONIN_FIELDS:
        return {"kind": "node", "datatype": "bool"}
    if "troponin" in field_id.casefold() and field_id not in NOT_DERIVED:
        return {"kind": "lab", "metric": "troponin", "fields": ["value", "unit", "time", "url", "assay"]}
    return {"kind": "node", "datatype": datatype}


class SessionConflict(RuntimeError):
    """The session generation moved before a commit."""


SESSION_CLOSED_DETAIL = "session is closed"
TYPED_STALE_DETAIL = "this case changed in another window, reload"
TYPED_DIRTY_STALE_DETAIL = (
    "Another window changed this case while your last Update was still unsaved. "
    "Your applied values are kept in this window. Reload this page to save them, then try again."
)
RUN_LINK_UNCHECKED_DETAIL = "run link can't be checked, retry"
DRAFT_MAPPING_UNSETTLED_DETAIL = "mapping is not finished: wait for it to run, or accept the mapping review"
MAPPING_UNSETTLED_DETAIL = "mapping is unsettled"
UPDATE_IN_PROGRESS_DETAIL = "update in progress"
MATH_IN_FLIGHT_DETAIL = "math in flight"
RUN_IS_RUNNING_DETAIL = "run is running"
REPORT_NOT_SUBMITTED_DETAIL = "report is not submitted"
EXPORT_INPUTS_STALE_DETAIL = "export inputs are stale"
DRAFTS_CHANGED_DETAIL = "drafts changed, reload"
CHANGED_RETRY_DETAIL = "changed, retry"
INPUTS_CHANGED_DETAIL = "inputs changed since the paid call; press Update report again"
VALUES_NOT_SAVED_WARNING = "values applied but not saved to disk; close the file"


class TypedStale(HTTPException):
    """A typed write met a newer file. The session was reloaded from disk; math needs a refresh.

    The caller refreshes math after it has released the app lock, then re-raises.
    """

    def __init__(self, detail: str = TYPED_STALE_DETAIL) -> None:
        super().__init__(status_code=status.HTTP_409_CONFLICT, detail=detail)


class _MathInputs:
    """Session view whose values and labs are the ones math should see."""

    def __init__(self, session: Any, values: Mapping[str, Any], labs: Sequence[Any]) -> None:
        object.__setattr__(self, "_session", session)
        object.__setattr__(self, "patient_values", dict(values or {}))
        object.__setattr__(self, "labs", list(labs or []))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


def _candidate_stores(
    case: Mapping[str, Any],
    ledger: Mapping[str, Any],
    evidence: Mapping[str, Any],
    report: Mapping[str, Any],
    *,
    touched: Sequence[str],
    patch: Mapping[str, Any],
    new_values: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The stores a submit would see after the close and the patch, before any write."""
    import copy

    from reasoning.live_rerun import VALUES_CHANGED_REASON
    from reasoning.run_state import LEDGER_ROWS_KEY

    planned_case = copy.deepcopy(dict(case or {}))
    planned_ledger = copy.deepcopy(dict(ledger or {}))
    planned_evidence = copy.deepcopy(dict(evidence or {}))
    planned_report = copy.deepcopy(dict(report or {}))
    rows = planned_ledger.get(LEDGER_ROWS_KEY)
    if not isinstance(rows, dict):
        rows = {}
        planned_ledger[LEDGER_ROWS_KEY] = rows
    for dx_id in touched:
        name = str(dx_id).strip()
        if not name:
            continue
        previous = rows.get(name) if isinstance(rows.get(name), dict) else {}
        rows[name] = {
            "status": "undetermined",
            "decided_by": None,
            "evidence_ids": list((previous or {}).get("evidence_ids") or []),
            "missing_fields": list((previous or {}).get("missing_fields") or []),
            "note": VALUES_CHANGED_REASON,
            "reason": VALUES_CHANGED_REASON,
            "previous": dict(previous) if previous else None,
        }
    if patch:
        sections = planned_report.get("sections")
        if not isinstance(sections, dict):
            sections = {}
            planned_report["sections"] = sections
        slots = planned_report.get("slots")
        slots = dict(slots) if isinstance(slots, dict) else {}
        slots.update({str(k): str(v) for k, v in (patch.get("slots") or {}).items()})
        planned_report["slots"] = slots
        for name in ("findings", "conclusion"):
            section = sections.get(name)
            section = dict(section) if isinstance(section, dict) else {}
            if name == "conclusion":
                section["markdown"] = str(patch.get(name) or section.get("markdown") or "")
            section["patched"] = True
            sections[name] = section
        if new_values:
            planned_report["values_updated"] = {
                str(key): value for key, value in dict(new_values).items()
            }
    return planned_case, planned_ledger, planned_evidence, planned_report


def _blocking_submit_detail(**kwargs: Any) -> str | None:
    """First blocking submit issue from the checks the report tool actually calls."""
    from reasoning import checks
    from reasoning import report_tools

    seen: list[Any] = []
    for fn in (checks.submit_check_issues, report_tools.submit_check_issues):
        if fn in seen:
            continue
        seen.append(fn)
        issues, _by_evidence, _by_embed = fn(**kwargs)
        blocking = next((issue.error for issue in issues if not getattr(issue, "hint", False)), None)
        if blocking:
            return str(blocking)
    return None


def _submit_refusal(submitted: str) -> str | None:
    """A submit result that is not a successful report. None means it submitted."""
    import json

    raw = str(submitted or "").strip()
    if raw == "Report already submitted.":
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return raw or "report was not submitted"
    if isinstance(payload, dict) and payload.get("submitted") is True:
        return None
    if isinstance(payload, dict) and payload.get("error"):
        return str(payload.get("error"))
    return raw or "report was not submitted"


class CaseSession:
    """Background job for one (patient, recording, KB) with a live stage log."""

    def __init__(
        self,
        patient_id: str,
        signal_id: str,
        graph_path: str,
        *,
        graph_root: Path,
        signal_root: Path,
        uploaded_root: Path,
        delineation_strategy: str | None = None,
        window_start_sample: int | None = None,
        window_end_sample: int | None = None,
        patient_values: dict[str, Any] | None = None,
        graph: Any = None,
        load_signal_fn: LoadSignalFn | None = None,
        delineate_fn: DelineateFn | None = None,
        evaluate_fn: EvaluateFn | None = None,
        assign_fn: AssignFn | None = None,
        context_tabs_fn: ContextTabsFn | None = None,
        context_cache_root: Path | None = None,
        patient_records: dict[str, Any] | None = None,
        chunk_samples: int | None = None,
        flush_interval: float | None = None,
        default_sampling_rate: int | None = None,
    ) -> None:
        self.id = _new_id()
        self.patient_id = str(patient_id or "")
        self.signal_id = str(signal_id)
        self.graph_path = str(graph_path)
        self.graph_root = Path(graph_root)
        self.signal_root = Path(signal_root)
        self.uploaded_root = Path(uploaded_root)
        self.strategy = delineation_strategy
        self.window_start_sample = window_start_sample
        self.window_end_sample = window_end_sample
        self.patient_values: dict[str, Any] = dict(patient_values or {})
        self.value_provenance: dict[str, str] = {}
        self.labs: list[dict[str, Any]] = []
        from app.typed_values import empty_typed

        # Typed layer (STA-428). ``value_drafts`` and ``lab_drafts`` are plain views of it.
        self.typed: dict[str, Any] = empty_typed()
        self._typed_meta: dict[str, Any] = {
            "rev": 0,
            "dirty": False,
            "link_pending": False,  # the run link is only in memory; a flush saves it (never a D5 409)
            "image": empty_typed(),
            "warnings": [],
        }
        self.value_drafts: dict[str, Any] = {}
        self.lab_drafts: list[dict[str, Any]] = []
        self.deferred_items: list[dict[str, Any]] = []
        self.mapping_artifact: dict[str, Any] | None = None
        self.cost_limit_usd: float | None = None
        self._posted_patient_values = patient_values is not None
        self.model_unreachable = False
        self.model_unreachable_notice: dict[str, Any] | None = None
        self.patient_context_missing = False
        self._context_kinds_done: set[str] = set()
        self.graph = graph
        self.load_signal_fn = load_signal_fn
        self.delineate_fn = delineate_fn
        self.evaluate_fn = evaluate_fn
        self.assign_fn = assign_fn
        self.context_tabs_fn = context_tabs_fn
        self.context_cache_root = Path(context_cache_root) if context_cache_root is not None else None
        self.patient_records: dict[str, Any] = dict(patient_records or {})
        self.chunk_samples = chunk_samples
        self.flush_interval = flush_interval
        self.default_sampling_rate = default_sampling_rate
        self.key = session_key(self.patient_id, self.signal_id, self.graph_path, self.graph_root)
        self.status = "running"
        self.events_log: list[dict[str, Any]] = []
        from app.app_lock import TrackedLock, TrackedRLock

        self._lock = TrackedRLock("session")
        self._math_lock = TrackedLock("math")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._mapping_done = threading.Event()
        self._first_chunk = threading.Event()
        self.covered_ranges: list[dict[str, int]] = []
        self.signal_meta: dict[str, Any] = {}
        self.case: dict[str, Any] | None = None
        self._last_evaluation: dict[str, Any] | None = None
        self.out_of_date = False
        self.out_of_date_changes: list[dict[str, Any]] = []
        self.reasoning_run_id: str | None = None
        self._edit_generation = 0
        self._update_in_progress = False
        # STA-427 D4: the one paid patch kept after "changed, retry". Memory only, single use.
        self._kept_patch: dict[str, Any] | None = None
        self._run_link_lost = False
        # STA-428 r3: set with the write-ahead clear, cleared when the attach's link is saved.
        # While set, a typed write saves the file's run_link as "none", never the old link.
        # The same state is in the values file (``run_start_pending``), so other session objects see it.
        self._run_start_pending = False
        # True when the values file says "run starting" but no run of this object is starting
        # (a restart, or a failed start that could not clear it): its next write clears the field.
        self._file_pending_stale = False
        self.last_run_end_sample: int | None = None
        self._reasoning_started = False
        self._math_started = False
        self._live = False
        self._synchronous = False
        self._context_thread: threading.Thread | None = None
        self._context_done = threading.Event()
        self.context_tabs: list[dict[str, Any]] = []
        self.stages: dict[str, dict[str, Any]] = {
            name: {"state": "queued"} for name in STAGES
        }
        self.stages["reasoning"]["detail"] = REASONING_WAITING

    def public_state(self) -> dict[str, Any]:
        inspector_run_id = getattr(self, "_inspector_run_id", None)
        if not inspector_run_id:
            record_dir = getattr(self, "record_dir", None)
            if record_dir:
                from app.inspector_service import run_id_for_path

                inspector_run_id = run_id_for_path(record_dir)
                if inspector_run_id:
                    self._inspector_run_id = inspector_run_id
        with self._lock:
            stages = {name: dict(row) for name, row in self.stages.items()}
            report = {
                "out_of_date": bool(self.out_of_date),
                "changes": list(self.out_of_date_changes),
            }
            return {
                "id": self.id,
                "patient_id": self.patient_id,
                "signal_id": self.signal_id,
                "graph_path": self.graph_path,
                "status": self.status,
                "stages": stages,
                "report": report,
                "reasoning_run_id": self.reasoning_run_id,
                "covered_ranges": list(self.covered_ranges),
                "signal": dict(self.signal_meta),
                "last_run_end_sample": self.last_run_end_sample,
                "run_ready": self.run_ready(),
                "live": self.is_live(),
                "patient_context": self._patient_context_fields(),
                "linked_metrics": list(self._linked_metrics()),
                "model_unreachable": bool(self.model_unreachable),
                "model_unreachable_notice": dict(self.model_unreachable_notice)
                if self.model_unreachable_notice
                else None,
                "patient_context_missing": bool(self.patient_context_missing),
                "inspector_run_id": inspector_run_id,
            }

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._kept_patch = None
        with self._lock:
            if self.status not in TERMINAL_STATUS:
                self.status = "stopped"
        from app.case_session_records import finalize_session_record

        finalize_session_record(self, self.status)
        return self.public_state()

    def start(self, *, synchronous: bool = False) -> None:
        from app.app_lock import user_app_lock
        from app.case_session_records import start_session_record

        # One app-lock hold: the typed values are read before any stage runs, so a delete
        # cannot land between the read and the commit.
        with user_app_lock():
            start_session_record(self)
            self._restore_typed()
        self._synchronous = bool(synchronous)
        self._run_signal()
        if synchronous:
            self._run_rest()
            return
        thread = threading.Thread(target=self._run_rest, name=f"case-{self.id}", daemon=True)
        self._thread = thread
        thread.start()

    def attach_reasoning_run(self, state: Any = None, run_id: str | None = None) -> None:
        """Record that a reasoning run exists so later edits mark the report stale.

        Only the run id is kept. The run is opened again when an update needs it.
        """
        folder = getattr(state, "run_dir", None)
        from app.app_lock import AppBusy, app_mutation_lock

        changes = {"reasoning_run_id": str(run_id or folder or "")}
        before = self._typed_values_view()
        try:
            # The link is saved with the values file every time it changes (STA-428 r1).
            with app_mutation_lock(timeout=5):
                self._commit_session_change(changes, bump=False)
        except AppBusy:
            # Only a busy lock falls back. Kept in memory and marked pending; a flush saves it.
            self._commit_session_change(changes, bump=False)
        if self._typed_values_view() != before:
            self._refresh_math()  # D4: a reload from disk is always followed by a math refresh
        self._reasoning_started = True
        from app.case_session_records import record_child_run

        record_child_run(self, "reasoning", folder or self.reasoning_run_id)

    def _typed_values_view(self) -> tuple[dict[str, Any], list[Any]]:
        with self._lock:
            return (dict(self.typed.get("values") or {}), list(self.typed.get("labs") or []))

    def _commit_session_change(
        self,
        changes: Mapping[str, Any],
        *,
        expect: int | None = None,
        bump: bool = True,
        before_assign: Callable[[], None] | None = None,
    ) -> int:
        """Replace guarded fields. Callers build the new values, then this assigns them.

        ``expect`` is the generation observed before the compute. A move refuses
        with ``changed, retry``. ``before_assign`` runs after that check and
        before the fields change, still inside this lock hold.

        Typed values (STA-428) are written here and nowhere else. ``changes["typed"]`` is the
        new typed layer, ``changes["typed_flush"]`` saves a dirty store and ``changes["typed_loaded"]``
        adopts a layer read from disk. Order for a write: generation check, rev check, temp file
        written and fsynced, ``before_assign`` (the run write), ``atomic_io.replace_file``, then the
        field assignment. Whenever ``patient_values`` or ``typed`` is committed the typed values
        are laid on top before the fields are assigned.
        """
        from app import typed_values

        typed_write = "typed" in changes or bool(changes.get("typed_flush")) or "file_run_link" in changes
        link_write = (
            not typed_write
            and "reasoning_run_id" in changes
            and "typed_loaded" not in changes
            and str(changes["reasoning_run_id"] or "") != str(self.reasoning_run_id or "")
        )
        link_unsaved = False
        with self._lock:
            if expect is not None and int(self._edit_generation) != int(expect):
                raise SessionConflict("changed, retry")
            self._note_commit_step("check")
            plan: dict[str, Any] | None = None
            if typed_write:
                plan = self._typed_prepare(changes)
            elif link_write:
                # A link change is a typed write of its own: rev bump and rev check as usual, but a
                # refusal never raises past the attach. The new link stays pending
                # (``link_pending``) and a flush saves it.
                from app.app_lock import app_lock_held

                if app_lock_held():
                    try:
                        try:
                            plan = self._typed_prepare(changes, link_only=True)
                        except TypedStale:
                            # The reload from disk already happened; write the link once more in this hold.
                            plan = self._typed_prepare(changes, link_only=True)
                    except (HTTPException, OSError) as exc:
                        logger.warning("run link applied but not saved: %s", exc)
                        link_unsaved = True
                else:
                    link_unsaved = True
            run_written = link_write
            try:
                if before_assign is not None:
                    before_assign()
                    run_written = True
                    self._note_commit_step("run-write")
                if plan is not None:
                    try:
                        typed_values.replace(plan["tmp"], plan["dest"])
                    except OSError as exc:
                        typed_values.discard(plan["tmp"])
                        plan["tmp"] = None
                        if not run_written:
                            raise HTTPException(
                                status_code=status.HTTP_409_CONFLICT,
                                detail=f"close the file and retry: {exc}",
                            ) from exc
                        # The run already changed. Keep the session in step with it and say so.
                        logger.warning("typed values applied but not saved: %s", exc)
                        plan["saved"] = False
                    else:
                        plan["saved"] = True
            except BaseException:
                if plan is not None:
                    typed_values.discard(plan.get("tmp"))
                raise
            typed_after: dict[str, Any] | None = None
            meta_after: dict[str, Any] | None = None
            if plan is not None:
                typed_after = plan["typed"]
                if plan["saved"]:
                    # A blank saved while a run starts leaves a pending new link still pending.
                    keep_pending = bool(plan.get("blank_while_pending") and self._typed_meta.get("link_pending"))
                    if plan.get("real_link"):
                        self._run_start_pending = False
                    self._file_pending_stale = False  # the file field is now what this save wrote
                    meta_after = {
                        "rev": int(typed_after["rev"]),
                        "dirty": False,
                        "link_pending": keep_pending,
                        "image": typed_values.clone(typed_after),
                        "warnings": list(plan["warnings"]),
                    }
                else:
                    typed_after = dict(typed_after)
                    typed_after["rev"] = int(self._typed_meta["rev"])
                    meta_after = {
                        "rev": int(self._typed_meta["rev"]),
                        "dirty": True,
                        # A link write that was not saved (OSError, refusal) stays pending: the next
                        # flush takes the real-link branch, saves the new link and clears the pending run.
                        "link_pending": bool(self._typed_meta.get("link_pending")) or link_write,
                        "image": self._typed_meta["image"],
                        "warnings": [],
                    }
            elif "typed_loaded" in changes:
                typed_after = typed_values.clone(changes["typed_loaded"])
                meta_after = {
                    "rev": int(typed_after["rev"]),
                    "dirty": False,
                    "link_pending": bool(self._typed_meta.get("link_pending")),
                    "image": typed_values.clone(typed_after),
                    "warnings": [],
                }
            if typed_after is not None:
                self.typed = typed_after
                self._typed_meta = meta_after
                self.value_drafts, self.lab_drafts = typed_values.drafts_view(typed_after)
            if typed_after is not None or "patient_values" in changes or "value_provenance" in changes:
                values = dict(changes["patient_values"] or {}) if "patient_values" in changes else dict(self.patient_values)
                marks = dict(changes["value_provenance"] or {}) if "value_provenance" in changes else dict(self.value_provenance)
                self.patient_values, self.value_provenance = typed_values.lay_values(values, marks, self.typed)
            if typed_after is not None:
                base_labs = changes["labs"] if "labs" in changes else self.labs
                self.labs = typed_values.lay_labs(list(base_labs or []), self.typed)
            elif "labs" in changes:
                self.labs = list(changes["labs"] or [])
            if "value_drafts" in changes:
                self.value_drafts = dict(changes["value_drafts"] or {})
            if "lab_drafts" in changes:
                self.lab_drafts = list(changes["lab_drafts"] or [])
            if "file_run_link" in changes:
                # Same hold as the clear (or the failed-start clear): no typed write can slip between.
                self._run_start_pending = bool(changes.get("run_start_pending", True))
            if "reasoning_run_id" in changes:
                if str(changes["reasoning_run_id"] or "") != str(self.reasoning_run_id or ""):
                    self._kept_patch = None  # a kept patch belongs to the run it was drafted for
                self.reasoning_run_id = str(changes["reasoning_run_id"] or "") or None
                self._run_link_lost = False  # the flag only describes the link it was computed for
                if link_unsaved:
                    # A pending link is not an unsaved Update: it never produces the D5 409.
                    self._typed_meta = {**self._typed_meta, "link_pending": True}
            if "case" in changes:
                case = changes["case"]
                self.case = dict(case) if isinstance(case, dict) else None
            if "_last_evaluation" in changes:
                evaluation = changes["_last_evaluation"]
                self._last_evaluation = dict(evaluation) if isinstance(evaluation, dict) else None
            if "graph" in changes:
                self.graph = changes["graph"]
            if "out_of_date" in changes:
                self.out_of_date = bool(changes["out_of_date"])
            if "out_of_date_changes" in changes:
                self.out_of_date_changes = list(changes["out_of_date_changes"] or [])
            if "deferred_items" in changes:
                self.deferred_items = list(changes["deferred_items"] or [])
            self._note_commit_step("session-fields")
            if bump:
                self._edit_generation += 1
            return int(self._edit_generation)

    def _typed_context(self) -> dict[str, str]:
        from app.typed_values import normalize_kb_path

        return {
            "patient_id": self.patient_id,
            "signal_id": self.signal_id,
            "kb_path": normalize_kb_path(self.graph_path, self.graph_root),
        }

    def _typed_prepare(self, changes: Mapping[str, Any], *, link_only: bool = False) -> dict[str, Any]:
        """Steps 2 and 3 of a typed write: the rev check, then the fsynced temp file.

        Runs inside the session lock, under the app lock. Nothing is assigned here. A refusal
        deletes nothing it did not create and leaves the fields as they were, except a clean
        rev mismatch, which reloads ``typed`` from disk (a nested commit) before it refuses.
        """
        from app import case_session_records as records
        from app import typed_values
        from app.app_lock import LockOrderError, app_lock_held, lock_test_mode

        if not app_lock_held():
            if lock_test_mode():
                raise LockOrderError("typed values changed without the app lock")
            logger.error("typed values changed without the app lock")
        meta = self._typed_meta
        flush = bool(changes.get("typed_flush"))
        dest = records.typed_values_write_path(self)
        if dest is None:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=SESSION_CLOSED_DETAIL)
        try:
            found, disk, disk_link, disk_pending = typed_values.read_file_ex(dest)
        except OSError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"close the file and retry: {exc}",
            ) from exc
        warnings: list[str] = []
        if found == typed_values.READ_OK and disk is not None and int(disk["rev"]) != int(meta["rev"]):
            if not meta["dirty"]:
                self._commit_session_change(self._reload_changes(disk, disk_link))
                raise TypedStale()
            if not flush:
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=TYPED_DIRTY_STALE_DETAIL)
            typed_new, warnings, _changed = typed_values.merge_unsaved(disk, self.typed, meta["image"])
        else:
            typed_new = typed_values.clone(
                self.typed if flush or link_only or "file_run_link" in changes else changes["typed"]
            )
            typed_new["rev"] = int(meta["rev"]) + 1
        link = changes["reasoning_run_id"] if "reasoning_run_id" in changes else self.reasoning_run_id
        real_link = False  # True when this write saves the attach's real link (clears the pending state)
        # The file is read under the lock at save time: a run starting in ANY session object leaves
        # ``run_start_pending`` in it. A leftover one nobody is running (restart) is this object's to clear.
        file_pending = bool(found == typed_values.READ_OK and disk_pending)
        pending = self._run_start_pending or (file_pending and not self._file_pending_stale)
        pending_out = False
        if "file_run_link" in changes:  # write-ahead clear: the file only, the session keeps its link
            link = changes["file_run_link"]
            pending_out = bool(changes.get("run_start_pending", True))
        elif pending:
            pending_out = True
            if link_only or (flush and meta.get("link_pending")):
                real_link = True  # the attach's link, or the flush that saves the pending new link
                pending_out = False  # saved with the new id, in the same save
            elif "reasoning_run_id" not in changes:
                link = ""  # a run is starting: never write the old in-memory link back
        payload = typed_values.file_payload(
            typed_new, run_link=str(link or ""), run_start_pending=pending_out, **self._typed_context()
        )
        try:
            tmp = typed_values.write_tmp(dest, payload)
        except OSError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"close the file and retry: {exc}",
            ) from exc
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="a typed value cannot be saved",
            ) from exc
        return {
            "tmp": tmp,
            "dest": dest,
            "typed": typed_new,
            "warnings": warnings,
            "saved": False,
            "real_link": real_link,
            "run_start_pending": pending_out,
            "blank_while_pending": bool(self._run_start_pending and not real_link and not str(link or "")),
        }

    def _typed_check_rev(self) -> None:
        """Update phase 1: the same rev check, a read and no write. Caller holds the app lock."""
        from app import case_session_records as records
        from app import typed_values

        meta = self._typed_meta
        try:
            found, disk, disk_link = typed_values.read_file(records.typed_values_read_path(self))
        except OSError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"close the file and retry: {exc}",
            ) from exc
        if found != typed_values.READ_OK or disk is None or int(disk["rev"]) == int(meta["rev"]):
            return
        if meta["dirty"]:
            # Never reload while dirty: the disk copy still holds drafts phase 2 already applied.
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=TYPED_DIRTY_STALE_DETAIL)
        self._commit_session_change(self._reload_changes(disk, disk_link))
        raise TypedStale()

    def _reload_changes(self, disk: dict[str, Any], disk_link: str) -> dict[str, Any]:
        """A reload of ``typed`` after the file moved. The file's link is adopted when it changed under us.

        Another window's attach may have saved a newer run. Without adopting it this window would
        write its older in-memory link back on the retry. Never adopted while this object has a run
        starting or a new link of its own still pending, or when the file says "none".
        """
        changes: dict[str, Any] = {"typed_loaded": disk}
        if (
            disk_link
            and disk_link != str(self.reasoning_run_id or "")
            and not self._run_start_pending
            and not self._typed_meta.get("link_pending")
        ):
            changes["reasoning_run_id"] = disk_link
        return changes

    def _known_nodes_only(self, typed: dict[str, Any]) -> dict[str, Any]:
        """Values and drafts for nodes the KB no longer has are ignored; the next write drops them."""
        if not (typed.get("values") or typed.get("value_drafts")):
            return typed
        try:
            graph = self.graph
            if graph is None:
                import networkx as nx

                from app.graph_service import validate_graph_path

                graph = nx.read_graphml(validate_graph_path(self.graph_path, self.graph_root))
            names = {str(node) for node in graph.nodes}
        except Exception:
            return typed
        out = dict(typed)
        out["values"] = {key: value for key, value in typed["values"].items() if key in names}
        out["value_drafts"] = {key: value for key, value in typed["value_drafts"].items() if key in names}
        return out

    def _restore_typed(self) -> None:
        """Read the values file inside the start hold. A miss is clean; the next write replaces it."""
        from app import case_session_records as records
        from app import typed_values

        try:
            found, disk, link, file_pending = typed_values.read_file_ex(records.typed_values_read_path(self))
        except OSError as exc:
            logger.warning("typed values could not be read (%s); starting without them", exc)
            return
        if found != typed_values.READ_OK or disk is None:
            return
        if file_pending:
            # A run was starting when the file was last written and nobody is running it now: no link,
            # and this object's next write clears the field.
            link = ""
            self._file_pending_stale = True
        disk = self._known_nodes_only(disk)
        changes: dict[str, Any] = {"typed_loaded": disk}
        if link and not str(self.reasoning_run_id or "").strip():
            state, _folder = self._run_link_state(link)
            # Positive evidence of a delete drops the link; an error keeps it.
            changes["reasoning_run_id"] = None if state == "deleted" else link
        self._commit_session_change(changes)
        if "reasoning_run_id" in changes:
            # The next Update says so (``run_deleted``) even though the link is already gone.
            self._run_link_lost = changes["reasoning_run_id"] is None

    def _note_commit_step(self, step: str) -> None:
        trace = getattr(self, "_commit_trace", None)
        if not isinstance(trace, list):
            return
        trace.append({"step": step, "session_lock": bool(self._lock.locked())})

    def is_live(self) -> bool:
        if self._live:
            return True
        signal_id = str(self.signal_id or "")
        return ":live/" in signal_id or signal_id.startswith("uploaded:live/")

    def run_ready(self) -> bool:
        reasoning_running = self._stage_state("reasoning") == "running"
        if self.is_live():
            fs = 0
            try:
                fs = int(self.signal_meta.get("sampling_rate") or 0)
            except (TypeError, ValueError):
                fs = 0
            return live_run_ready(
                covered_ranges=ranges_from_payload(self.covered_ranges),
                sampling_rate=fs,
                last_run_end_sample=self.last_run_end_sample,
                reasoning_running=reasoning_running,
            )
        return recorded_run_ready(
            delineation_done=self._stage_state("delineation") == "done",
            math_done=self._stage_state("math") == "done",
            reasoning_running=reasoning_running,
        )

    def request_run(
        self,
        *,
        agent: str | None = None,
        cost_limit_usd: float | None = None,
    ) -> dict[str, Any]:
        """Snapshot click-time scope and start a reasoning run."""
        if not self._mapping_rules_ready():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=REASONING_MAPPING_GATE,
            )
        if not self.run_ready():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Reasoning is not ready to run",
            )
        self.cost_limit_usd = cost_limit_usd if isinstance(cost_limit_usd, (int, float)) else None
        from copy import deepcopy

        from symptom_detection.rule_cache import get_rule_cache
        from app.reasoning_service import (
            resolve_case_session_reasoning_agent,
            start_click_time_reasoning_run,
        )
        from app.cache_resolve import scope_delineation_key
        from reasoning.run_scope import delineation_stamp_from_cache, rule_cache_stamp_from_entry

        agent_name = resolve_case_session_reasoning_agent(agent)

        cache = self._delineation_for_scope()
        ranges = ranges_from_payload(self.covered_ranges)
        if not ranges and cache is not None:
            ranges = list(getattr(cache, "covered_ranges", None) or [])
            if ranges:
                logger.info(
                    "case session %s had empty covered_ranges; using cache ranges %s",
                    self.id,
                    ranges,
                )
        entry = None
        try:
            entry = get_rule_cache(
                self.signal_id,
                self.graph_path,
                0.0,
                cache,
                self.strategy or "",
            )
        except Exception:
            entry = None
        fs = 0
        try:
            fs = int(self.signal_meta.get("sampling_rate") or 0)
        except (TypeError, ValueError):
            fs = 0
        previous = str(self.reasoning_run_id or "")
        scope = snapshot_run_scope(
            covered_ranges=ranges,
            delineation_stamp=delineation_stamp_from_cache(
            cache,
            signal_id=self.signal_id,
            strategy=str(self.strategy or ""),
            delineation_key=scope_delineation_key(
                self.signal_id, str(self.strategy or ""), cache
            ),
        ),
            rule_cache_stamp=rule_cache_stamp_from_entry(entry),
            values=self.patient_values,
            sampling_rate=fs,
            previous_run_id=previous,
        )
        case = deepcopy(self.case) if isinstance(self.case, dict) else {}
        if self.context_tabs or self._stage_state("context") in {"done", "error"}:
            case["context_tabs"] = {
                "tabs": [dict(item) for item in self.context_tabs],
                "from_session": True,
            }
        self._clear_saved_run_link()
        self._emit("reasoning", "running", detail={"scope": scope})
        try:
            started = start_click_time_reasoning_run(
                graph_path=self.graph_path,
                signal_id=self.signal_id,
                case=case,
                scope=scope,
                graph=self.graph,
                previous_run_id=previous,
                graph_root=self.graph_root,
                signal_root=self.signal_root,
                uploaded_root=self.uploaded_root,
                delineation_strategy=self.strategy,
                agent=agent_name,
                session_key=self.id,
                cost_limit_usd=cost_limit_usd,
                mapping_bundle=self.mapping_artifact if isinstance(self.mapping_artifact, dict) else None,
            )
        except BaseException:
            self._clear_pending_run_state()  # no attach will come: the pending state goes, memory and file
            raise
        run_id = str(started.get("id") or "")
        self.attach_reasoning_run(None, run_id=run_id)
        self.last_run_end_sample = analysed_end_sample(ranges)
        self._emit(
            "reasoning",
            "running",
            detail={"run_id": run_id, "scope": scope},
        )
        with self._lock:
            if self.status == "waiting":
                self.status = "running"
        return self.public_state()

    def _clear_pending_run_state(self) -> None:
        """A run start failed before any attach: clear the pending state in memory and in the file.

        One save under the lock, like the write-ahead clear. The file's ``run_link`` stays "none" (the
        clear already saved it) and the session keeps its in-memory link; the next typed write saves
        that link again. If the file cannot be saved here, the field stays and this object clears it
        on its next write.
        """
        from app.app_lock import AppBusy, user_app_lock

        try:
            with user_app_lock():
                try:
                    self._commit_session_change({"file_run_link": "", "run_start_pending": False}, bump=False)
                except TypedStale:
                    self._commit_session_change({"file_run_link": "", "run_start_pending": False}, bump=False)
        except (OSError, HTTPException, AppBusy) as exc:  # the start's own error is the one that matters
            logger.warning("pending run state not cleared in the values file: %s", exc)
            with self._lock:
                self._run_start_pending = False
                self._file_pending_stale = True

    def _clear_saved_run_link(self) -> None:
        """Write-ahead clear (STA-428 r2): the values file says "no link" before a run starts.

        A restart can then never bring back a link older than the last attach: if the attach
        cannot save its link, the file still reads "none", which is allowed. A busy app lock
        answers 409 here, before anything is spent. The session keeps its in-memory link.
        """
        from app.app_lock import user_app_lock

        before = self._typed_values_view()
        with user_app_lock():
            try:
                self._commit_session_change({"file_run_link": ""}, bump=False)
            except TypedStale:
                self._commit_session_change({"file_run_link": ""}, bump=False)  # reloaded; once more
        if self._typed_values_view() != before:
            self._refresh_math()

    def apply_patient_edit(
        self,
        values: Mapping[str, Any] | None,
        labs: Sequence[Mapping[str, Any]] | None = None,
        provenance: str = "clinician",
        *,
        rerun: bool = True,
    ) -> dict[str, Any]:
        """Apply confirmed values and clinician labs. Derives troponin fields in code."""
        from symptom_detection.lab_derivations import NOT_DERIVED, apply_derived_labs

        updates = {
            str(key): value
            for key, value in dict(values or {}).items()
            if str(key).strip() and value is not None and str(key) not in NOT_DERIVED
        }
        lab_rows = [dict(row) for row in (labs or []) if isinstance(row, Mapping)]
        for row in lab_rows:
            row["provenance"] = provenance or "clinician"
        stored_labs = [*self.labs, *lab_rows] if lab_rows else list(self.labs)
        derived = apply_derived_labs(updates, stored_labs) if lab_rows or updates else dict(updates)
        stored_values = dict(self.patient_values)
        stored_provenance = dict(self.value_provenance)
        for key, value in derived.items():
            if key in NOT_DERIVED or value is None:
                continue
            stored_values[key] = value
            stored_provenance[str(key)] = provenance or "clinician"
        self._commit_session_change(
            {
                "patient_values": stored_values,
                "value_provenance": stored_provenance,
                "labs": stored_labs,
            }
        )
        if not rerun:
            return self.public_state()
        from reasoning.rerun import diff_math_nodes, math_snapshot

        before = math_snapshot(self.case)
        self._refresh_math()
        after = math_snapshot(self.case)
        changed = diff_math_nodes(before, after)
        if self._reasoning_started or self.reasoning_run_id:
            self._commit_session_change({"out_of_date": True, "out_of_date_changes": changed})
            self._emit(
                "report",
                self._stage_state("report") if self._stage_state("report") != "queued" else "queued",
                detail={"out_of_date": True, "changes": changed},
            )
        self._emit(
            "math",
            "done" if self._stage_state("delineation") == "done" and self._mapping_done.is_set() else "running",
            detail=self._math_detail(changed=changed),
        )
        return self.public_state()

    def _session_closed(self) -> bool:
        return (
            self.status == "stopped"
            or self._stop.is_set()
            or bool(getattr(self, "_records_closed", False))
        )

    def save_patient_draft(
        self,
        values: Mapping[str, Any] | None = None,
        labs: Sequence[Mapping[str, Any]] | None = None,
        remove_labs: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Store widget drafts, and persist them. Nothing is derived and math does not run.

        All or nothing. A ``None`` value removes that field's draft; each new value gets a new
        ``draft_id``, which Update later uses as the ``edit_id`` of the applied edit. While mapping
        is unsettled every change is refused (STA-427 D13). Returns the GET body.
        """
        from app.app_lock import user_app_lock
        from app.typed_values import clone

        self._refuse_draft_write()
        errors: list[dict[str, str]] = []
        checked: dict[str, Any] = {}
        for key, value in dict(values or {}).items():
            name = str(key).strip()
            if not name:
                continue
            if value is None:
                checked[name] = None
                continue
            try:
                checked[name] = self._checked_draft_value(name, value)
            except ValueError as exc:
                errors.append({"field": name, "error": str(exc)})
        new_labs: list[dict[str, Any]] = []
        for index, row in enumerate(labs or []):
            cleaned, row_errors = _checked_lab_draft(row, index)
            errors.extend(row_errors)
            if cleaned is not None:
                new_labs.append(cleaned)
        removing = [str(item) for item in (remove_labs or [])]
        if errors:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=errors)
        try:
            with user_app_lock():
                self._refuse_draft_write()
                typed = clone(self.typed)
                have = {str(row.get("draft_id")) for row in typed["lab_drafts"]}
                for index, draft_id in enumerate(removing):
                    if draft_id not in have:
                        errors.append({"field": f"remove_labs[{index}]", "error": "no such lab draft"})
                if errors:
                    raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=errors)
                before = (dict(typed["value_drafts"]), list(typed["lab_drafts"]))
                for name, value in checked.items():
                    if value is None:
                        typed["value_drafts"].pop(name, None)
                    else:
                        typed["value_drafts"][name] = {"value": value, "draft_id": secrets.token_hex(8)}
                typed["lab_drafts"] = [
                    row for row in typed["lab_drafts"] if str(row.get("draft_id")) not in set(removing)
                ]
                for row in new_labs:
                    typed["lab_drafts"].append({**row, "draft_id": secrets.token_hex(8)})
                if (typed["value_drafts"], typed["lab_drafts"]) != before:
                    changes: dict[str, Any] = {"typed": typed}
                    if isinstance(self.case, dict):
                        from app.typed_values import drafts_view

                        plain, _rows = drafts_view(typed)
                        case = dict(self.case)
                        case["patient_drafts"] = plain
                        case["deferred_items"] = list(self.deferred_items)
                        changes["case"] = case
                    self._commit_session_change(changes, bump=False)
        except TypedStale:
            # The lock is released; show math from the values that were reloaded from disk.
            self._refresh_math()
            raise
        return self.patient_values_state(flush=False)

    def _refuse_draft_write(self) -> None:
        if self._session_closed():
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=SESSION_CLOSED_DETAIL)
        if mapping_unsettled(self):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=DRAFT_MAPPING_UNSETTLED_DETAIL)

    def _recheck_drafts(self) -> None:
        """Update phase 1 (D5): every draft is a listed field and still valid, else 422 before any call."""
        errors: list[dict[str, str]] = []
        for name, entry in dict(self.typed.get("value_drafts") or {}).items():
            try:
                self._checked_draft_value(str(name), (entry or {}).get("value"))
            except ValueError as exc:
                errors.append({"field": str(name), "error": str(exc)})
        for index, row in enumerate(self.typed.get("lab_drafts") or []):
            _cleaned, row_errors = _checked_lab_draft(row, index)
            errors.extend(row_errors)
        if errors:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=errors)

    def patient_values_state(self, *, flush: bool = True) -> dict[str, Any]:
        """GET body of ``/patient-values`` (STA-427 D2): the listed fields with their drafts.

        ``flush`` saves a dirty store first (the GET's job). A draft PUT answers with this body but
        does not flush: it is a write of its own.
        """
        store = self.typed_store_state(flush=flush)
        picks_over = {
            name: entry.get("overrides_pick") for name, entry in store["values"].items() if entry.get("overrides_pick")
        }
        folder_state, folder = self._run_link_state()
        live = folder_state == "live"
        deferred = {
            str(item.get("node_name") or item.get("subject_key") or "")
            for item in self.deferred_items
            if isinstance(item, Mapping)
        }
        with self._lock:
            effective = dict(self.patient_values)
            link = str(self.reasoning_run_id or "") or None
        fields: list[dict[str, Any]] = []
        for node in self.typed_fields():
            fid = str(node.get("node_name") or node.get("subject_key") or "").strip()
            if not fid:
                continue
            typed_entry = store["values"].get(fid)
            draft = store["drafts"].get(fid)
            datatype = node.get("datatype")
            row: dict[str, Any] = {
                "id": fid,
                "label": str(node.get("label") or fid),
                "datatype": datatype,
                "unit": str(node.get("unit") or ""),
                "input": _field_input(fid, datatype),
                "value": typed_entry["value"] if typed_entry else effective.get(fid),
                "typed": typed_entry is not None,
                "overrides_pick": picks_over.get(fid),
                "draft": draft["value"] if draft else None,
                "draft_id": draft["draft_id"] if draft else None,
                "deferred": fid in deferred,
            }
            allowed = _allowed_values(node)
            if allowed is not None:
                row["allowed_values"] = allowed
            fields.append(row)
        lab_rows = [
            {
                "draft_id": row.get("draft_id"),
                "metric": row.get("metric"),
                "value": row.get("value"),
                "unit": row.get("unit"),
                "time": row.get("time"),
                "url": row.get("url"),
                "assay": row.get("assay"),
            }
            for row in store["lab_drafts"]
        ]
        return {
            "rev": store["rev"],
            "mapping_settled": mapping_settled(self),
            "run_id": link if folder_state in {"live", "unchecked"} else None,
            "paid_update": live,
            "fields": fields,
            "cost_limit_usd": self._recorded_cost_limit(folder if live else None),
            "lab_drafts": lab_rows,
            "draft_count": len(store["drafts"]) + len(lab_rows),
            "unsaved": store["unsaved"],
        }

    def typed_fields(self) -> list[dict[str, Any]]:
        """The one field set (D1): the mapping nodes when they exist, else the KB's leaf Patient nodes.

        The GET lists it, and the draft PUT and the Update re-check validate against it, so a listed
        input never answers "unknown".
        """
        rows = self._mapping_nodes()
        if not rows:
            from app.graph_service import validate_graph_path
            from app.patient_assignment import leaf_patient_nodes

            try:
                path = validate_graph_path(self.graph_path, self.graph_root)
            except Exception:
                return []
            rows = leaf_patient_nodes(path)
        seen: set[str] = set()
        found: list[dict[str, Any]] = []
        for node in rows:
            fid = str(node.get("node_name") or node.get("subject_key") or "").strip()
            if fid and fid not in seen:
                seen.add(fid)
                found.append(node)
        return found

    def typed_store_state(self, *, flush: bool = True) -> dict[str, Any]:
        """The typed layer. A dirty store is saved here when the app lock is free.

        This never waits and never answers 409 for a dirty store: the lock is tried with zero
        wait, and a taken lock or a failed write leaves ``unsaved: true``.
        """
        from app.app_lock import AppBusy, app_mutation_lock

        refresh = False
        if flush and (self._typed_meta.get("dirty") or self._typed_meta.get("link_pending")):
            try:
                with app_mutation_lock(timeout=0):
                    refresh = self._save_dirty_typed()
            except AppBusy:
                pass
            if refresh:
                self._refresh_math()
        return self._patient_values_payload()

    def _save_dirty_typed(self) -> bool:
        """Write the dirty snapshot (merging by edit id if another window wrote). True when values changed."""
        with self._lock:
            if not (self._typed_meta.get("dirty") or self._typed_meta.get("link_pending")):
                return False
            before = (dict(self.typed.get("values") or {}), list(self.typed.get("labs") or []))
            try:
                try:
                    self._commit_session_change({"typed_flush": True})
                except TypedStale:
                    # Another window wrote and the reload already happened; save once more.
                    self._commit_session_change({"typed_flush": True})
            except HTTPException as exc:
                logger.warning("unsaved typed values stay unsaved: %s", exc.detail)
                self._typed_note = str(exc.detail)
                return False
            self._typed_note = ""
            return before != (dict(self.typed.get("values") or {}), list(self.typed.get("labs") or []))

    def _patient_values_payload(self) -> dict[str, Any]:
        import copy

        picks = self._accepted_pick_values()
        with self._lock:
            typed = copy.deepcopy(self.typed)
            meta = self._typed_meta
            values: dict[str, Any] = {}
            for name, entry in typed["values"].items():
                row = dict(entry)
                if name in picks and picks[name] != entry.get("value"):
                    row["overrides_pick"] = {"value": picks[name]}
                values[name] = row
            warnings = list(meta.get("warnings") or [])
            if meta.get("dirty"):
                warnings.append(VALUES_NOT_SAVED_WARNING)
                if getattr(self, "_typed_note", ""):
                    warnings.append(self._typed_note)
            return {
                "rev": int(typed.get("rev") or 0),
                "unsaved": bool(meta.get("dirty")),
                "warnings": warnings,
                "values": values,
                "labs": typed["labs"],
                "drafts": typed["value_drafts"],
                "lab_drafts": typed["lab_drafts"],
                "applied": typed["applied"],
            }

    def _accepted_pick_values(self) -> dict[str, Any]:
        """Field -> value of the accepted review picks, read from the review store (nothing is stored)."""
        from mapping.review import KIND_NODE, mapping_stage_from_disk, review_payload

        scope = str(getattr(self, "_mapping_scope_id", "") or "")
        try:
            if mapping_stage_from_disk(self.patient_id, scope_id=scope) is None:
                return {}
            payload = review_payload(self.patient_id, scope_id=scope)
        except Exception:
            return {}
        found: dict[str, Any] = {}
        for row in payload.get("picks") or []:
            if not isinstance(row, dict) or row.get("unknown") is True:
                continue
            if str(row.get("action") or "") in {"defer", "enter_lab"}:
                continue
            if str(row.get("kind") or KIND_NODE) != KIND_NODE and str(row.get("action") or "") not in {"enter", "promote"}:
                continue
            name = str(row.get("node_name") or row.get("subject_key") or "").strip()
            value = row.get("value") if row.get("value") is not None else row.get("proposed_value")
            if name and value is not None:
                found[name] = value
        return found

    def _recorded_cost_limit(self, folder: Path | None = None) -> float | None:
        """The USD cap recorded on the run scope, else on the session. None when neither has one."""
        from reasoning.run_scope import load_run_scope

        if folder is not None:
            scope = load_run_scope(folder)
            raw = scope.get("cost_limit_usd") if isinstance(scope, dict) else None
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                return float(raw)
        if isinstance(self.cost_limit_usd, (int, float)) and not isinstance(self.cost_limit_usd, bool):
            return float(self.cost_limit_usd)
        return None

    def _report_update_limit(self, folder: Path | None = None) -> float | None:
        """USD cap recorded on the reasoning run. ``None`` means the run has no limit (STA-427 D14).

        The update is one model call, so a run started without a limit may still be updated. The
        caller opts out of the closed-limit rule explicitly (``job_budget(..., unlimited=True)``);
        the shared rule that a missing limit is closed is unchanged. A recorded numeric cap fails
        closed: a limit of 0, a reached limit or an unpriced ledger row blocks the update.
        """
        recorded = self._recorded_cost_limit(folder)
        if recorded is not None and recorded <= 0:
            from graph_building.cost import CostLimitReached

            raise CostLimitReached("cost limit 0")
        return recorded

    def require_run_agent(self) -> str:
        """The agent of this session's reasoning run, or a 409 before anything is spent.

        Routes and the CLI call this before they resolve a model. ``update_report``
        refuses the same way in phase 1. No live run means no agent to require.
        """
        state, folder = self._run_link_state()
        if state != "live" or folder is None:
            return ""
        refusal = phase1_agent_refusal(folder)
        if refusal:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=refusal)
        from graph_building.continuation import load_continuation

        return str((load_continuation(folder) or {}).get("agent_name") or "").strip()

    def _run_link_state(self, raw: str | None = None) -> tuple[str, Path | None]:
        """One answer about the run link, on positive evidence only.

        ``("none", None)``    no link.
        ``("live", folder)``  the key resolved and the folder is a directory.
        ``("deleted", folder)`` the key resolved without error, the runs root is a directory, and the
                              folder is absent or a delete marker names it.
        ``("unchecked", None)`` a 400 from resolution, any ``OSError`` or a missing runs root. The caller
                              answers 409 ``run link can't be checked, retry`` and the link stays.

        An absolute path counts only when it lies under the runs root (``_run_dir_for_id`` refuses the
        rest), so a resolver bug or an unmounted folder can never unlink a report.
        """
        link = str((self.reasoning_run_id if raw is None else raw) or "").strip()
        if not link:
            return "none", None
        from app.reasoning_service import _run_dir_for_id
        from app.tree_delete import path_is_marked
        from reasoning.paths import REASONING_RUNS_ROOT

        try:
            if not Path(REASONING_RUNS_ROOT).is_dir():
                return "unchecked", None
            folder = _run_dir_for_id(link)
            if path_is_marked(REASONING_RUNS_ROOT, folder) or path_is_marked(folder.parent, folder):
                return "deleted", folder
            if folder.is_dir():
                return "live", folder
            if folder.exists():
                return "unchecked", None
            return "deleted", folder
        except (HTTPException, OSError, ValueError):
            return "unchecked", None

    def _open_update_run(self, folder: Path | None) -> Any:
        if folder is None:
            return None
        from reasoning.run_state import ReasoningRunState, peek_reasoning_run_state

        existing = peek_reasoning_run_state(folder)
        if existing is not None:
            return existing
        return ReasoningRunState.load(
            folder,
            register=False,
            acquire_lock=False,
            log_resume=False,
        )

    def _phase1_update_refusal(self, expect_rev: int | None = None) -> str | None:
        """Checks that refuse an update before anything is written. None means go on.

        A rev mismatch is refused here too (a read), before any model call. A run that is gone on
        positive evidence is not a refusal: Update then applies the values without a report patch.
        """
        from reasoning.report_fallback import report_is_submitted
        from reasoning.run_state import REPORT_STORE

        if self._session_closed():
            return SESSION_CLOSED_DETAIL
        if self._update_in_progress:
            return UPDATE_IN_PROGRESS_DETAIL
        if mapping_unsettled(self):
            return MAPPING_UNSETTLED_DETAIL
        self._recheck_drafts()
        if self._math_lock.locked():
            return MATH_IN_FLIGHT_DETAIL
        self._typed_check_rev()
        if expect_rev is not None and int(expect_rev) != int(self.typed.get("rev") or 0):
            return DRAFTS_CHANGED_DETAIL
        state, folder = self._run_link_state()
        if state == "unchecked":
            return RUN_LINK_UNCHECKED_DETAIL
        if state != "live" or folder is None:
            return None
        agent_refusal = phase1_agent_refusal(folder)
        if agent_refusal:
            return agent_refusal
        from app.reasoning_service import reasoning_run_is_running

        if reasoning_run_is_running(folder):
            return RUN_IS_RUNNING_DETAIL
        run = self._open_update_run(folder)
        report = run.read().payload(REPORT_STORE) if run is not None else {}
        if not report_is_submitted(report if isinstance(report, dict) else {}):
            return REPORT_NOT_SUBMITTED_DETAIL
        from app.reasoning_cache import CACHE_INPUTS
        from symptom_detection.cache_input_versions import write_allowed

        if not write_allowed(CACHE_INPUTS):
            return EXPORT_INPUTS_STALE_DETAIL
        self._report_update_limit(folder)
        return None

    def compute_math(
        self,
        values: Mapping[str, Any],
        labs: Sequence[Any],
    ) -> tuple[Any, dict[str, Any] | None, Any]:
        """Pure math for these values and labs. Returns ``(case, evaluation, graph)``.

        ``graph`` is set only when this call had to load one. The caller commits.
        """
        supplied = dict(values or {})
        if callable(self.evaluate_fn):
            raw = dict(self.evaluate_fn(_MathInputs(self, supplied, labs)) or {})
            if "candidates" in raw:
                return raw, None, None
            graph = self.graph if self.graph is not None else raw.get("graph")
            if graph is None:
                return raw, None, None
            case = self._apply_math_case(
                graph,
                visualization=list(raw.get("visualization") or []),
                ranking=list(raw.get("ranking") or []),
                beats=list(raw.get("beats") or []),
                delineation_status=raw.get("delineation_status"),
                patient_values=supplied,
            )
            loaded = None if self.graph is not None else graph
            return (case if isinstance(case, dict) else raw), None, loaded
        from app.signal_service import evaluate_signal_against_graph

        result = evaluate_signal_against_graph(
            graph_relative_path=self.graph_path,
            signal_id=self.signal_id,
            graph_root=self.graph_root,
            signal_root=self.signal_root,
            uploaded_root=self.uploaded_root,
            delineation_strategy=self.strategy,
            window_start_sample=self.window_start_sample,
            window_end_sample=self.window_end_sample,
            patient_values=supplied or None,
            app_reasoning_cache=True,
            persist_reasoning=False,
        )
        signal_payload = dict(result.get("signal") or {})
        visualization = list((result.get("rules") or {}).get("visualization") or [])
        ranking = list(result.get("ranking") or result.get("diagnosis_ranking") or [])
        evaluation = {
            "signal": signal_payload,
            "rules": {"visualization": visualization},
            "ranking": ranking,
        }
        graph = self.graph
        loaded = None
        if graph is None:
            import networkx as nx

            from app.graph_service import validate_graph_path

            path = validate_graph_path(self.graph_path, self.graph_root)
            graph = nx.read_graphml(path)
            loaded = graph
        beats = beats_from_evaluate_payload(result)
        case = self._apply_math_case(
            graph,
            visualization=visualization,
            ranking=ranking,
            beats=beats,
            delineation_status=result.get("delineation_status"),
            patient_values=supplied,
        )
        return case, evaluation, loaded

    def _node_label(self, name: str) -> str:
        """The node label for a field, else the key. The change list shows labels."""
        try:
            for node in self._mapping_nodes():
                keys = {str(node.get("node_name") or "").strip(), str(node.get("subject_key") or "").strip()}
                if name in keys:
                    return str(node.get("label") or name)
        except Exception:
            pass
        return name

    def _planned_update(
        self,
        value_drafts: Mapping[str, Mapping[str, Any]],
        lab_drafts: list[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Derived values, the new typed layer and the math case, without writing the session."""
        from reasoning.rerun import diff_math_nodes, math_snapshot
        from reasoning.run_scope import diagnoses_touched_by_math_diff
        from symptom_detection.lab_derivations import NOT_DERIVED, apply_derived_labs
        from app.typed_values import KIND_LAB, KIND_VALUE

        drafts = {
            str(key): dict(entry)
            for key, entry in dict(value_drafts or {}).items()
            if str(key).strip() and isinstance(entry, Mapping)
        }
        updates = {
            key: entry.get("value")
            for key, entry in drafts.items()
            if entry.get("value") is not None and key not in NOT_DERIVED
        }
        rows: list[dict[str, Any]] = []
        for original in lab_drafts:
            if not isinstance(original, Mapping):
                continue
            row = dict(original)
            row["edit_id"] = str(row.pop("draft_id", "") or secrets.token_hex(8))
            row["provenance"] = "clinician"
            rows.append(row)
        stored_labs = [*self.labs, *rows] if rows else list(self.labs)
        derived = apply_derived_labs(updates, stored_labs) if rows or updates else dict(updates)
        stored_values = dict(self.patient_values)
        stored_provenance = dict(self.value_provenance)
        last_lab_id = rows[-1]["edit_id"] if rows else ""
        typed_values_new: dict[str, dict[str, Any]] = {}
        applied_now: list[dict[str, Any]] = []
        for key, value in derived.items():
            if key in NOT_DERIVED or value is None:
                continue
            stored_values[key] = value
            stored_provenance[str(key)] = "clinician"
            edit_id = str(drafts[key].get("draft_id") or "") if key in drafts else last_lab_id
            typed_values_new[str(key)] = {
                "value": value,
                "label": self._node_label(str(key)),
                "edit_id": edit_id or secrets.token_hex(8),
            }
        for key, entry in drafts.items():
            if key in NOT_DERIVED or entry.get("value") is None:
                continue
            applied_now.append(
                {
                    "edit_id": typed_values_new[key]["edit_id"],
                    "name": key,
                    "label": typed_values_new[key]["label"],
                    "value": derived.get(key, entry.get("value")),
                    "kind": KIND_VALUE,
                }
            )
        for row in rows:
            metric = str(row.get("metric") or "lab")
            applied_now.append(
                {
                    "edit_id": row["edit_id"],
                    "name": metric,
                    "label": metric,
                    "value": row.get("value"),
                    "kind": KIND_LAB,
                }
            )
        delta = {
            "values": typed_values_new,
            "labs": rows,
            "applied": applied_now,
            "used_values": {str(entry.get("draft_id")) for entry in drafts.values()},
            "used_labs": {str(row.get("draft_id")) for row in lab_drafts if isinstance(row, Mapping)},
        }
        before = math_snapshot(self.case)
        planned_case, evaluation, graph = self.compute_math(stored_values, [*self.labs, *rows] if rows else list(self.labs))
        if not isinstance(planned_case, dict):
            planned_case = dict(self.case) if isinstance(self.case, dict) else {}
        changed = diff_math_nodes(before, math_snapshot(planned_case))
        touched = diagnoses_touched_by_math_diff(changed, case=planned_case, graph=self.graph)
        return {
            "patient_values": stored_values,
            "value_provenance": stored_provenance,
            "labs": stored_labs,
            "delta": delta,
            "applied_now": applied_now,
            "case": planned_case,
            "evaluation": evaluation,
            "graph": graph,
            "out_of_date": bool(changed),
            "out_of_date_changes": changed,
            "touched": touched,
        }

    def update_report(self, llm: Any = None, expect_rev: int | None = None) -> dict[str, Any]:
        """Two phases. Phase 1 refuses with a 409 and writes nothing. Phase 2 commits.

        A stale values file is refused in phase 1, before any model call. If the call that follows
        meets a newer file, the session is reloaded from disk and math is refreshed here, after the
        app lock is released.
        """
        try:
            return self._update_report(llm, expect_rev)
        except TypedStale:
            self._refresh_math()
            raise

    def _update_report(self, llm: Any = None, expect_rev: int | None = None) -> dict[str, Any]:
        import copy

        from fastapi import HTTPException

        from app.app_lock import user_app_lock
        from app.reasoning_service import clear_stale_run_pid, reasoning_run_is_running
        from app.typed_values import apply_update

        owned = False
        try:
            with user_app_lock():
                detail = self._phase1_update_refusal(expect_rev)
                if detail:
                    raise HTTPException(status_code=409, detail=detail)
                generation = int(self._edit_generation)
                state0, folder = self._run_link_state()
                value_drafts = copy.deepcopy(self.typed["value_drafts"])
                lab_drafts = copy.deepcopy(self.typed["lab_drafts"])
                run_agent = self.require_run_agent() if state0 == "live" else ""
                self._update_in_progress = True
                owned = True
                if folder is not None and state0 == "live":
                    clear_stale_run_pid(folder)
            planned = self._planned_update(value_drafts, lab_drafts)
            touched = list(planned["touched"])
            new_values = {key: planned["patient_values"].get(key) for key in value_drafts}
            run = self._open_update_run(folder) if state0 == "live" else None
            patch: dict[str, Any] = {}
            budget = None
            model_calls = 0
            digest: str | None = None
            if run is not None and (value_drafts or lab_drafts):
                from app.evaluation_cost import bind_paid_llm, cost_context, job_budget, raise_if_spent
                from reasoning.report_patch import draft_report_patch
                from reasoning.run_state import LEDGER_ROWS_KEY, REPORT_STORE

                limit = self._report_update_limit(folder)
                report = run.read().payload(REPORT_STORE)
                sections = report.get("sections") if isinstance(report, dict) else {}
                findings = conclusion = ""
                if isinstance(sections, dict):
                    findings = str((sections.get("findings") or {}).get("markdown") or "")
                    conclusion = str((sections.get("conclusion") or {}).get("markdown") or "")
                ledger = run.read().payload("ledger")
                rows = ledger.get(LEDGER_ROWS_KEY) if isinstance(ledger, dict) else {}
                changed_rows = {
                    name: dict(rows[name])
                    for name in touched
                    if isinstance(rows, dict) and isinstance(rows.get(name), dict)
                }
                digest = update_inputs_digest(
                    previous_findings=findings,
                    previous_conclusion=conclusion,
                    changed_rows=_plain(changed_rows),
                    new_values=_plain(new_values),
                    touched=touched,
                    run_key=str(self.reasoning_run_id or ""),
                    lab_drafts=_plain(lab_drafts),
                )
                kept = self._kept_patch
                if kept is not None:
                    # A kept patch makes this a retry: it never calls the model. Same inputs commit
                    # the paid patch; different inputs refuse, and the next press is a fresh paid call.
                    if kept.get("digest") != digest:
                        self._kept_patch = None
                        raise HTTPException(status_code=409, detail=INPUTS_CHANGED_DETAIL)
                    patch = dict(kept["patch"])
                elif llm is not None:
                    with cost_context(run.run_dir, kind="update_report", role="lead"):
                        with job_budget(limit, run_path=run.run_dir, phase="case", unlimited=True) as budget:
                            raise_if_spent(budget)
                            model_calls = 1
                            patch = draft_report_patch(
                                bind_paid_llm(llm),
                                previous_findings=findings,
                                previous_conclusion=conclusion,
                                changed_rows=changed_rows,
                                new_values=new_values,
                                touched=touched,
                            )

            def _commit() -> None:
                from reasoning.live_rerun import close_touched_undetermined
                from reasoning.report_patch import apply_report_patch
                from reasoning.report_tools import export_report_artifacts, submit_report
                from reasoning.run_state import EVIDENCE_STORE, LEDGER_STORE, REPORT_STORE

                if run is None:
                    return
                case = run.read().payload("case")
                ledger = run.read().payload(LEDGER_STORE)
                evidence = run.read().payload(EVIDENCE_STORE)
                report = run.read().payload(REPORT_STORE)
                candidate = _candidate_stores(
                    case if isinstance(case, dict) else {},
                    ledger if isinstance(ledger, dict) else {},
                    evidence if isinstance(evidence, dict) else {},
                    report if isinstance(report, dict) else {},
                    touched=touched,
                    patch=patch,
                    new_values=new_values,
                )
                blocking = _blocking_submit_detail(
                    case=candidate[0],
                    evidence=candidate[2],
                    ledger=candidate[1],
                    report=candidate[3],
                )
                if blocking:
                    raise HTTPException(status_code=422, detail=blocking)
                close_touched_undetermined(run, touched)
                if patch:
                    apply_report_patch(run, patch, new_values=new_values)
                refusal = _submit_refusal(submit_report(run, agent_name=run_agent, resubmit=True, exclude_ids=touched))
                if refusal:
                    raise HTTPException(status_code=422, detail=refusal)
                if export_report_artifacts(run) is False:
                    raise RuntimeError("export skipped")
                from app.values_snapshots import update_math_run_id

                update_math_run_id(
                    self.signal_id,
                    self.graph_path,
                    planned["case"],
                    agent_version=run_agent or None,
                    strategy=str(self.strategy or "") or None,
                )
                if budget is not None:
                    from app.evaluation_cost import note_open_budget

                    note_open_budget(run.run_dir, budget, source="recorded", phase="case")

            with user_app_lock():
                if self._session_closed():
                    raise HTTPException(status_code=409, detail=SESSION_CLOSED_DETAIL)
                state1, folder1 = self._run_link_state()
                if state1 == "unchecked":
                    raise HTTPException(status_code=409, detail=RUN_LINK_UNCHECKED_DETAIL)
                run_deleted = state1 == "deleted" or bool(getattr(self, "_run_link_lost", False))
                live_run = run is not None and state1 == "live"
                if live_run and folder1 is not None and reasoning_run_is_running(folder1):
                    raise HTTPException(status_code=409, detail=RUN_IS_RUNNING_DETAIL)
                typed_final = apply_update(self.typed, planned["delta"])
                finished: dict[str, Any] = {
                    "typed": typed_final,
                    "patient_values": planned["patient_values"],
                    "value_provenance": planned["value_provenance"],
                    "labs": planned["labs"],
                    "_last_evaluation": planned["evaluation"],
                    "out_of_date": planned["out_of_date"],
                    "out_of_date_changes": planned["out_of_date_changes"],
                }
                if run_deleted:
                    # The link is dropped in the same commit that applies the values.
                    finished["reasoning_run_id"] = None
                if planned["graph"] is not None:
                    finished["graph"] = planned["graph"]
                if isinstance(planned["case"], dict):
                    from app.typed_values import drafts_view

                    case = dict(planned["case"])
                    case["review_edits"] = [
                        {
                            "name": item.get("name"),
                            "label": item.get("label"),
                            "value": item.get("value"),
                            "edit_id": item.get("edit_id"),
                        }
                        for item in typed_final["applied"]
                    ]
                    case["deferred_items"] = list(self.deferred_items)
                    case["patient_drafts"] = drafts_view(typed_final)[0]
                    finished["case"] = case
                try:
                    self._commit_session_change(
                        finished,
                        expect=generation,
                        before_assign=_commit if live_run else None,
                    )
                except SessionConflict as exc:
                    if patch and digest is not None:
                        self._kept_patch = {"digest": digest, "patch": patch}
                    raise HTTPException(status_code=409, detail=CHANGED_RETRY_DETAIL) from exc
                self._kept_patch = None  # single use: a commit drops it
                saved = not bool(self._typed_meta.get("dirty"))
                self._run_link_lost = False
            result: dict[str, Any] = {
                "state": self.public_state(),
                "ran": True,
                "touched": touched,
                "patch": patch if not run_deleted else {},
                "values": new_values,
                "model_calls": model_calls,
                "run_deleted": run_deleted,
                "saved": saved,
                "rev": int(self.typed.get("rev") or 0),
            }
            if not saved:
                result["warning"] = VALUES_NOT_SAVED_WARNING
            return result
        finally:
            if owned:
                self._update_in_progress = False

    def mark_signal_context_stale(self) -> dict[str, Any]:
        """Drop signal-context tabs and say a new run is needed. Do not start reasoning."""
        from reasoning.context_tabs import SIGNAL_TAB_SCOPE

        with self._lock:
            self.context_tabs = [
                tab
                for tab in self.context_tabs
                if str(tab.get("scope") or "") != SIGNAL_TAB_SCOPE
            ]
            if self._reasoning_started or self.reasoning_run_id:
                self._commit_session_change({"out_of_date": True}, bump=False)
        self._emit("context", "queued", detail=self._context_detail())
        if self._reasoning_started or self.reasoning_run_id:
            self._emit(
                "report",
                self._stage_state("report") if self._stage_state("report") != "queued" else "queued",
                detail={"out_of_date": True, "changes": list(self.out_of_date_changes)},
            )
        return self.public_state()

    def _run_signal(self) -> None:
        self._emit("signal", "running")
        try:
            if self.load_signal_fn is not None:
                meta = dict(self.load_signal_fn(self) or {})
            else:
                loaded = load_agent_signal(
                    signal_id=self.signal_id,
                    signal_root=self.signal_root,
                    uploaded_root=self.uploaded_root,
                    default_sampling_rate=self.default_sampling_rate,
                )
                n_samples = 0
                if loaded.signal:
                    first = next(iter(loaded.signal.values()))
                    n_samples = int(getattr(first, "shape", [0])[0] if hasattr(first, "shape") else len(first))
                meta = {
                    "sampling_rate": int(loaded.sampling_rate),
                    "n_samples": n_samples,
                    "lead_order": list(loaded.lead_names),
                    "label": loaded.label,
                    "source_kind": loaded.source_kind,
                }
            with self._lock:
                self.signal_meta = meta
            self._emit("signal", "done", detail={"sampling_rate": meta.get("sampling_rate"), "n_samples": meta.get("n_samples")})
        except Exception as exc:
            self._fail("signal", exc)
            raise

    def _run_rest(self) -> None:
        try:
            self._emit("reasoning", "queued", detail=REASONING_WAITING)
            self._emit("report", "queued")
            self._emit("mapping", "running")
            self._emit("delineation", "running")
            import contextvars

            mapping_ctx = contextvars.copy_context()
            mapping = threading.Thread(
                target=lambda: mapping_ctx.run(self._run_mapping),
                name=f"case-map-{self.id}",
                daemon=True,
            )
            mapping.start()
            self._run_delineation()
            mapping.join()
            if not self._mapping_done.is_set():
                self._mapping_done.set()
            if self._stage_state("mapping") == "running":
                self._emit("mapping", "done")
            if self._stage_state("mapping") != "error":
                self._start_context()
            if self._stage_state("delineation") == "running":
                self._emit(
                    "delineation",
                    "done",
                    covered_ranges=self.covered_ranges,
                    progress=self._progress(),
                )
            if self._stage_state("mapping") == MAPPING_ACTION_REQUIRED:
                self._hold_math_for_review()
            else:
                self._refresh_math()
                self._emit("math", "done", detail=self._math_detail(), covered_ranges=self.covered_ranges)
            with self._lock:
                if self.status == "running":
                    self.status = "waiting"
            from app.case_session_records import finalize_session_record

            finalize_session_record(self, self.status)
            if self._synchronous:
                self._join_context()
        except Exception as exc:
            if self.status != "error":
                self._fail("math" if self._math_started else "delineation", exc)

    def _run_mapping(self) -> None:
        payload: dict[str, Any] = {}
        try:
            if self.assign_fn is not None:
                payload = dict(self.assign_fn(self) or {})
            else:
                payload = self._mapping_payload()
            assignments = payload.get("assignments") if isinstance(payload, dict) else None
            artifact = payload.get("mapping_artifact") if isinstance(payload, dict) else None
            if isinstance(artifact, dict):
                self.mapping_artifact = dict(artifact)
                self._mapping_scope_id = str(artifact.get("scope_id") or getattr(self, "_mapping_scope_id", "") or "")
            if isinstance(artifact, dict) and artifact.get("status") != "complete":
                self._emit(
                    "mapping",
                    "needs_budget" if artifact.get("reason") == "mapping needs a numeric cost limit" else "incomplete",
                    detail={"reason": artifact.get("reason"), "status": artifact.get("status")},
                )
                self._mapping_done.set()
                self._start_context()
                return
            from app.mapping_service import replace_mapping_owned_values

            self._commit_session_change(
                {
                    "patient_values": replace_mapping_owned_values(
                        self.patient_values,
                        assignments if isinstance(assignments, list) else [],
                    )
                }
            )
            rows = assignments if isinstance(assignments, list) else None
            self.patient_context_missing = missing_context_from_assignments(rows)
            review_state = self._apply_mapping_review()
            if review_state == MAPPING_ACTION_REQUIRED:
                self._mapping_done.set()
                self._start_context()
                self._hold_math_for_review()
                return
            self._emit(
                "mapping",
                "done",
                detail={
                    "assigned": bool(assignments),
                    "field_count": len(self.patient_values or {}),
                    "missing_context": self.patient_context_missing,
                },
            )
            self._mapping_done.set()
            self._start_context()
            if self._first_chunk.is_set() and not self._stop.is_set():
                self._refresh_math()
                self._emit("math", "running", detail=self._math_detail())
        except ModelUnreachable as exc:
            logger.exception("mapping: model unreachable")
            self._mapping_done.set()
            self._emit("mapping", "queued", detail=self._note_unreachable(exc))
            self._start_context()
        except Exception as exc:
            self._mapping_done.set()
            self._fail("mapping", exc)
        finally:
            from app.case_session_records import record_mapping_children

            record_mapping_children(self, payload)

    def _note_unreachable(self, exc: ModelUnreachable) -> dict[str, Any]:
        self.model_unreachable = True
        self.model_unreachable_notice = exc.notice()
        return {
            "model_unreachable": True,
            "model_unreachable_notice": dict(self.model_unreachable_notice),
        }

    def _mapping_payload(self) -> dict[str, Any]:
        from app.graph_service import validate_graph_path
        from app.mapping_service import (
            app_mapping_budget,
            assignment_rows_from_artifact,
            run_patient_mapping,
        )
        from app.patient_assignment import leaf_patient_nodes
        from app.patients import documents_for_signal
        from ecgpipeline.llm_settings import connection_for

        cached = load_assignment_cache(self.graph_path, self.patient_id, self.signal_id)
        # A stored hit is whatever load_assignment_cache returns: schema 2, a
        # finished assignment list, and the current patient-values key.
        # mapping_complete is only on the live return below; save never writes it.
        if isinstance(cached, dict) and isinstance(cached.get("assignments"), list):
            return dict(cached)
        try:
            path = validate_graph_path(self.graph_path, self.graph_root) if getattr(self, "graph_root", None) else None
        except Exception:
            path = None
        nodes = leaf_patient_nodes(path) if path is not None else []
        # No patient nodes to ask. Formula nodes on the graph still compute.
        # Mapping is finished, so the session continues.
        if not nodes:
            return {"assignments": [], "mapping_complete": True}
        documents = documents_for_signal(self.signal_id, self.signal_root, self.uploaded_root)
        model = connection_for("patient_assignment").model
        with app_mapping_budget(self.signal_id, limit_usd=getattr(self, "cost_limit_usd", None)):
            artifact = run_patient_mapping(
                documents,
                nodes,
                model=model,
                graph_path=self.graph_path,
                patient_id=self.patient_id,
                signal_id=self.signal_id,
                publish=True,
            )
        rows = assignment_rows_from_artifact(nodes, artifact)
        if artifact.get("status") == "complete":
            from app.patient_assignment_cache import save_assignment_cache

            save_assignment_cache(
                self.graph_path,
                self.patient_id,
                self.signal_id,
                rows,
                records=artifact.get("records"),
            )
        self._mapping_scope_id = str(artifact.get("scope_id") or "")
        self.mapping_artifact = dict(artifact)
        return {"assignments": rows, "mapping_artifact": artifact, "mapping_complete": artifact.get("status") == "complete"}

    def _apply_mapping_review(self) -> str | None:
        from mapping.review import mapping_stage_from_disk, review_payload

        row = mapping_stage_from_disk(self.patient_id, scope_id=str(getattr(self, "_mapping_scope_id", "") or ""))
        if not row:
            return None
        if row.get("state") == MAPPING_ACTION_REQUIRED:
            self._emit("mapping", MAPPING_ACTION_REQUIRED, detail=dict(row.get("detail") or {}))
            return MAPPING_ACTION_REQUIRED
        self._apply_review_picks(review_payload(self.patient_id, scope_id=str(getattr(self, "_mapping_scope_id", "") or "")).get("picks"))
        return "done"

    def _mapping_nodes(self) -> list[dict[str, Any]]:
        artifact = self.mapping_artifact if isinstance(self.mapping_artifact, dict) else {}
        rows: list[dict[str, Any]] = []
        for key in ("assignments", "nodes"):
            for item in artifact.get(key) or []:
                if isinstance(item, dict):
                    rows.append(item)
        if rows:
            return rows
        from mapping.review import review_mapping_nodes

        return review_mapping_nodes(
            self.patient_id,
            scope_id=str(getattr(self, "_mapping_scope_id", "") or ""),
        )

    def _checked_draft_value(self, name: str, value: Any) -> Any:
        from mapping.review import checked_mapping_value

        nodes = self.typed_fields()
        if not nodes:
            return value
        for node in nodes:
            keys = {str(node.get("node_name") or "").strip(), str(node.get("subject_key") or "").strip()}
            if name in keys:
                return checked_mapping_value(node, value)
        raise ValueError(f"unknown mapping node {name}")

    def _apply_review_picks(self, picks: Any) -> None:
        from app.patient_assignment import apply_patient_value_overrides
        from mapping.review import KIND_NODE, deferred_from_picks, labs_from_picks, rules_values_from_picks

        rows = [item for item in (picks or []) if isinstance(item, dict)]
        stored_values = dict(self.patient_values)
        for row in rows:
            if str(row.get("kind") or "") != KIND_NODE:
                continue
            name = str(row.get("node_name") or "").strip()
            if name and row.get("unknown") is True:
                stored_values.pop(name, None)
        values = rules_values_from_picks(rows, nodes=self._mapping_nodes())
        labs = labs_from_picks(rows)
        self._commit_session_change(
            {"patient_values": stored_values, "deferred_items": deferred_from_picks(rows)}
        )
        if values or labs:
            self.apply_patient_edit(values, labs, provenance="clinician", rerun=False)
            if values:
                provenance = dict(self.value_provenance)
                for name in values:
                    provenance[str(name)] = "clinician"
                self._commit_session_change(
                    {
                        "patient_values": apply_patient_value_overrides(self.patient_values, values),
                        "value_provenance": provenance,
                    }
                )

    def _hold_math_for_review(self) -> None:
        self._math_started = False
        if self._stage_state("math") != "queued":
            self._emit("math", "queued")

    def _mapping_rules_ready(self) -> bool:
        if self._stage_state("mapping") != "done":
            return False
        if not self.is_live() and self._stage_state("math") != "done":
            return False
        from mapping.review import mapping_stage_from_disk

        row = mapping_stage_from_disk(self.patient_id, scope_id=str(getattr(self, "_mapping_scope_id", "") or ""))
        if row is None:
            return True
        return str(row.get("state") or "") == "done"

    def mapping_review_payload(self) -> dict[str, Any]:
        from mapping.review import empty_payload, mapping_stage_from_disk, review_payload

        row = mapping_stage_from_disk(self.patient_id, scope_id=str(getattr(self, "_mapping_scope_id", "") or ""))
        if row is None:
            return empty_payload()
        payload = review_payload(self.patient_id, scope_id=str(getattr(self, "_mapping_scope_id", "") or ""))
        return self._with_typed_override(payload)

    def _with_typed_override(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Flag a row whose accepted pick a typed value overrides. Computed on read; nothing is stored."""
        with self._lock:
            typed_values = {name: entry.get("value") for name, entry in (self.typed.get("values") or {}).items()}
        if not typed_values:
            return payload
        picks = self._accepted_pick_values()
        overridden = {name: picks[name] for name, value in typed_values.items() if name in picks and picks[name] != value}
        if not overridden:
            return payload
        for section in ("escalated", "decided", "resolved", "picks", "draft"):
            rows = payload.get(section)
            if not isinstance(rows, list):
                continue
            payload[section] = [
                {**row, "typed_override": {"value": overridden[str(row.get("node_name") or "")]}}
                if isinstance(row, dict) and str(row.get("node_name") or "") in overridden
                else row
                for row in rows
            ]
        return payload

    def save_mapping_draft(self, picks: Any) -> dict[str, Any]:
        from mapping.review import save_draft

        payload = save_draft(
            self.patient_id,
            picks if isinstance(picks, list) else [],
            scope_id=str(getattr(self, "_mapping_scope_id", "") or ""),
        )
        row = {
            "state": payload.get("state") or MAPPING_ACTION_REQUIRED,
            "detail": dict(payload.get("counts") or {}),
        }
        if row["state"] == MAPPING_ACTION_REQUIRED:
            self._emit("mapping", MAPPING_ACTION_REQUIRED, detail=row["detail"])
        return payload

    def accept_mapping_review(self, picks: Any = None) -> dict[str, Any]:
        from mapping.review import NEEDS_RERUN_MESSAGE, accept_review

        payload = accept_review(
            self.patient_id,
            picks if isinstance(picks, list) else None,
            scope_id=str(getattr(self, "_mapping_scope_id", "") or ""),
        )
        if payload.get("needs_rerun"):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=NEEDS_RERUN_MESSAGE,
            )
        if payload.get("error"):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(payload.get("error")),
            )
        self._apply_review_picks(payload.get("picks"))
        self._emit("mapping", "done", detail=dict(payload.get("counts") or {}))
        self._mapping_done.set()
        delineation_done = self._stage_state("delineation") == "done"
        if self._first_chunk.is_set() or delineation_done:
            self._math_started = True
            self._refresh_math()
            self._emit(
                "math",
                "done" if delineation_done else "running",
                detail=self._math_detail(),
                covered_ranges=self.covered_ranges,
            )
        return self.public_state()


    def _start_context(self) -> None:
        with self._lock:
            if self._stop.is_set():
                self._context_done.set()
                return
            if self._context_thread is not None:
                return
            import contextvars

            context = contextvars.copy_context()
            thread = threading.Thread(
                target=lambda: context.run(self._run_context),
                name=f"case-ctx-{self.id}",
                daemon=True,
            )
            self._context_thread = thread
        self._emit("context", "running", detail=self._context_detail())
        thread.start()

    def _join_context(self, timeout: float | None = None) -> None:
        thread = self._context_thread
        if thread is not None:
            thread.join(timeout=timeout)
            if timeout is None:
                self._context_done.wait()
            else:
                self._context_done.wait(timeout=timeout)
            return
        if not self._context_done.is_set():
            self._context_done.set()

    def _run_context(self) -> None:
        errors: list[str] = []
        try:
            self._load_patient_records()
            for kind in ("patient_context", "signal_context"):
                if self._stop.is_set():
                    break
                if kind == "signal_context":
                    # The first delineation chunk refreshes math with a partial
                    # case. Candidates are part of the signal key, so this wait
                    # holds until the final math stage (or a review hold / error).
                    self._wait_until_math_settled()
                try:
                    self._run_context_kind(kind)
                except ModelUnreachable as exc:
                    self._note_unreachable(exc)
                    logger.exception("context kind %s: model unreachable", kind)
                    errors.append(str(exc) or exc.__class__.__name__)
                except Exception as exc:
                    logger.exception("context kind %s failed", kind)
                    errors.append(str(exc) or exc.__class__.__name__)
            detail = self._context_detail()
            if self.model_unreachable:
                detail["model_unreachable"] = True
                if self.model_unreachable_notice:
                    detail["model_unreachable_notice"] = dict(self.model_unreachable_notice)
            if errors:
                detail["error"] = format_context_error_line(
                    errors[-1],
                    self.model_unreachable_notice,
                )
                self._emit("context", "error", detail=detail)
            else:
                self._emit("context", "done", detail=detail)
        except ModelUnreachable as exc:
            logger.exception("context: model unreachable")
            detail = {**self._context_detail(), **self._note_unreachable(exc)}
            detail["error"] = format_context_error_line(str(exc), exc.notice())
            self._emit("context", "error", detail=detail)
        except Exception as exc:
            logger.exception("context stage failed")
            detail = self._context_detail()
            detail["error"] = str(exc) or exc.__class__.__name__
            self._emit("context", "error", detail=detail)
        finally:
            self._context_done.set()

    def _wait_until_math_settled(self) -> None:
        """Block the signal tab until diagnosis math has finished.

        ``math`` state ``done`` is the final ``_refresh_math`` in ``_run_rest``.
        A mapping review that holds math leaves the stage queued; that is
        settled too, with empty candidates. An error or stop releases the wait
        so a synchronous start cannot hang.
        """
        import time

        while not self._stop.is_set():
            math_state = self._stage_state("math")
            mapping_state = self._stage_state("mapping")
            if math_state == "done" or math_state == "error" or mapping_state == "error":
                return
            if self.status == "error":
                return
            if mapping_state == MAPPING_ACTION_REQUIRED:
                return
            time.sleep(0.02)

    def _context_tabs_inputs(self, kind: str, model_id: str) -> dict[str, str]:
        from app.cache_keys import agent_prompt_version, build_context_tabs_inputs
        from app.cache_resolve import signal_content_for
        from app.context_tabs_cache import graph_version_token
        from ecgpipeline.content_hash import cache_key_hash
        from reasoning.context_tabs import CONTEXT_TABS_AGENT, PATIENT_TAB_SCOPE

        version = graph_version_token(
            graph_path=self.graph_path,
            graph_root=self.graph_root,
            graph=self.graph,
        )
        prompt_version = agent_prompt_version("reasoning", CONTEXT_TABS_AGENT)
        if kind == PATIENT_TAB_SCOPE:
            return build_context_tabs_inputs(
                kind=PATIENT_TAB_SCOPE,
                kb_hash=version,
                model_id=model_id,
                prompt_version=prompt_version,
                records_hash=cache_key_hash(self._records_payload()),
                signal_content="-",
                mapped_context_hash="-",
                candidates="-",
            )
        names = [str(item).strip() for item in self._candidate_ids() if str(item).strip()]
        recording = str(self.signal_id or "").strip()
        content = signal_content_for(recording) if recording else "-"
        return build_context_tabs_inputs(
            kind=kind,
            kb_hash=version,
            model_id=model_id,
            prompt_version=prompt_version,
            records_hash="-",
            signal_content=content,
            mapped_context_hash=cache_key_hash(self._mapped_signal_context()),
            candidates=",".join(names) if names else "-",
        )

    def _run_context_kind(self, kind: str) -> None:
        from app.cache_keys import connection_model_id, context_tabs_key
        from app.context_tabs_cache import lookup_tabs, store_tabs
        from reasoning.context_tabs import PATIENT_TAB_SCOPE, context_tab_prompt_text, context_tabs_llm

        prompt = context_tab_prompt_text(kind)
        if kind == PATIENT_TAB_SCOPE:
            request = self._patient_context_request(prompt)
        else:
            request = self._signal_context_request(prompt)
        llm, model_id = context_tabs_llm(request)
        if not str(model_id or "").strip():
            model_id = connection_model_id("diagnosis_reasoning", fallback="diagnosis_reasoning")
        if llm is not None:
            request = dict(request)
            request["llm"] = llm
        inputs = self._context_tabs_inputs(kind, model_id)
        key = context_tabs_key(inputs)
        cached = lookup_tabs(self.patient_id, key, self.context_cache_root)
        if cached is not None:
            for tab in cached:
                self._store_context_tab(tab, kind)
            self._context_kinds_done.add(kind)
            self._emit("context", "running", detail=self._context_detail())
            return
        built_ids: list[str] = []

        def on_tab(tab: Mapping[str, Any]) -> None:
            stored = self._store_context_tab(tab, kind)
            ident = str(stored.get("id") or "")
            if ident:
                built_ids.append(ident)
            self._emit("context", "running", detail=self._context_detail())

        request = dict(request)
        request["on_tab"] = on_tab
        from app.case_session_records import context_run_dir, record_child_run

        run_dir = context_run_dir(self, kind)
        if run_dir is None:
            self._context_kinds_done.add(kind)
            return
        request["run_dir"] = str(run_dir)
        fn = self.context_tabs_fn
        if fn is None:
            self._context_kinds_done.add(kind)
            return
        from app.case_session_records import drop_closed_session_tree, session_record_open

        if not session_record_open(self):
            drop_closed_session_tree(self)
            self._context_kinds_done.add(kind)
            return
        payload = None
        try:
            payload = fn(self, request) or {}
        finally:
            if not session_record_open(self):
                try:
                    drop_closed_session_tree(self)
                except Exception:
                    logger.exception("session cleanup failed; the tab result is kept")
                else:
                    payload = None
        if payload is None:
            self._context_kinds_done.add(kind)
            return
        record_child_run(self, "context", request["run_dir"])
        extra = payload.get("tabs") if isinstance(payload, Mapping) else None
        if isinstance(extra, list):
            for item in extra:
                if isinstance(item, Mapping):
                    ident = str(item.get("id") or "")
                    if ident and ident not in built_ids:
                        self._store_context_tab(item, kind)
                        built_ids.append(ident)
        if str(payload.get("status") or "") == "error":
            reason = str(payload.get("error") or payload.get("reason") or "").strip()
            if not reason:
                reason = f"{kind} worker returned status=error"
            logger.error("context kind %s failed: %s", kind, reason)
            raise RuntimeError(reason)
        kind_tabs = [tab for tab in self.context_tabs if str(tab.get("scope") or "") == kind]
        store_tabs(
            self.patient_id,
            inputs,
            kind,
            kind_tabs,
            self.context_cache_root,
            signal_id=self.signal_id,
            graph_path=self.graph_path,
        )
        self._context_kinds_done.add(kind)
        self._emit("context", "running", detail=self._context_detail())

    def _store_context_tab(self, tab: Mapping[str, Any], kind: str) -> dict[str, Any]:
        stored = dict(tab)
        stored["scope"] = kind
        ident = str(stored.get("id") or "").strip()
        with self._lock:
            existing = [str(item.get("id") or "") for item in self.context_tabs]
            if ident and ident in existing:
                index = existing.index(ident)
                self.context_tabs[index] = stored
            else:
                self.context_tabs.append(stored)
        return stored

    def _patient_context_request(self, prompt: str) -> dict[str, Any]:
        return {
            "kind": "patient_context",
            "records": self._records_payload(),
            "graph": self.graph,
            "prompt": prompt,
        }

    def _signal_context_request(self, prompt: str) -> dict[str, Any]:
        return {
            "kind": "signal_context",
            "mapped_context": self._mapped_signal_context(),
            "candidates": self._candidate_ids(),
            "graph": self.graph,
            "prompt": prompt,
        }

    def _records_payload(self) -> dict[str, Any]:
        from app.patient_records import stored_records

        if self.patient_records:
            return stored_records(self.patient_records)
        return stored_records({})

    def _load_patient_records(self) -> None:
        if self.patient_records:
            return
        try:
            from app.patient_assignment import get_patient_records
            from app.patient_records import stored_records

            payload = get_patient_records(
                self.graph_root,
                self.signal_root,
                self.uploaded_root,
                self.patient_id,
                self.signal_id,
                self.graph_path,
            )
            body = payload.get("records") if isinstance(payload, dict) else None
            if isinstance(body, dict):
                self.patient_records = stored_records(body)
        except Exception as exc:
            logger.exception(
                "patient records load failed (patient_id=%s signal_id=%s graph=%s)",
                self.patient_id,
                self.signal_id,
                self.graph_path,
            )
            raise RuntimeError(
                f"patient records load failed (patient_id={self.patient_id!r}, "
                f"signal_id={self.signal_id!r}, graph={self.graph_path!r})"
            ) from exc

    def _mapped_signal_context(self) -> dict[str, Any]:
        return dict(self.patient_values)

    def _candidate_ids(self) -> list[str]:
        from reasoning.context_tabs import in_scope_candidate_ids

        case = self.case if isinstance(self.case, dict) else {}
        return in_scope_candidate_ids(case)

    def _linked_metrics(self) -> list[str]:
        from reasoning.context_tabs import linked_metric_names

        case = self.case if isinstance(self.case, dict) else {}
        return linked_metric_names(self.graph, case, self._records_payload())

    def _context_detail(self) -> dict[str, Any]:
        with self._lock:
            tabs = list(self.context_tabs)
        return {
            "tabs_done": len(tabs),
            "tab_ids": [str(item.get("id") or "") for item in tabs if item.get("id")],
            "linked_metrics": list(self._linked_metrics()),
        }

    def _delineation_for_scope(self) -> Any:
        """Populated cache for the resolved identity. An empty request is OpenECG."""
        from symptom_detection.delineation_cache import get_cache, identity_digest_for
        from symptom_detection.delineation_runtime import resolve_delineator
        from app.signal_sources import source_for

        text = str(self.strategy or "").strip()
        if not text or text in {"neurokit", "ground_truth"}:
            resolved = resolve_delineator(text or None)
            self.strategy = resolved.strategy
            digest = str((resolved.identity or {}).get("digest") or "")
        else:
            digest = identity_digest_for(text)
        n_samples = 0
        try:
            n_samples = int(self.signal_meta.get("n_samples") or 0)
        except (TypeError, ValueError):
            n_samples = 0
        loaded = get_cache(
            self.signal_id,
            self.strategy,
            0.0,
            n_samples,
            source_for=source_for,
            identity_digest=digest or None,
        )
        if loaded is not None and (loaded.beats or loaded.covered_ranges):
            return loaded
        return None

    def _run_delineation(self) -> None:
        if self.delineate_fn is not None:
            for chunk in self.delineate_fn(self):
                if self._stop.is_set():
                    break
                start = int(chunk.get("start_sample") or chunk.get("start") or 0)
                end = int(chunk.get("end_sample") or chunk.get("end") or start)
                self._on_chunk(start, end)
            return
        job = start_analysis_job(
            signal_id=self.signal_id,
            graph_relative_path=self.graph_path,
            graph_root=self.graph_root,
            signal_root=self.signal_root,
            uploaded_root=self.uploaded_root,
            delineation_strategy=self.strategy,
            patient_values=self.patient_values or None,
            window_start_sample=self.window_start_sample,
            window_end_sample=self.window_end_sample,
            default_sampling_rate=self.default_sampling_rate,
            flush_interval=self.flush_interval,
            chunk_samples=self.chunk_samples,
            on_chunk=self._on_chunk,
            synchronous=True,
        )
        if job.error:
            raise RuntimeError(job.error)

    def _on_chunk(self, start: int, end: int) -> None:
        with self._lock:
            pairs = [
                (int(row.get("start_sample") or 0), int(row.get("end_sample") or 0))
                for row in self.covered_ranges
            ]
            self.covered_ranges = cached_rule_ranges_payload(
                merge_ranges([*pairs, (int(start), int(end))])
            )
        self._emit(
            "delineation",
            "running",
            covered_ranges=self.covered_ranges,
            progress=self._progress(),
        )
        first = not self._first_chunk.is_set()
        self._first_chunk.set()
        if self._stage_state("mapping") == MAPPING_ACTION_REQUIRED:
            return
        if first:
            self._math_started = True
            self._emit("math", "running")
        self._refresh_math()
        self._emit("math", "running", detail=self._math_detail(), covered_ranges=self.covered_ranges)

    def _refresh_math(self) -> None:
        with self._math_lock:
            self._refresh_math_locked()

    def session_evaluation(self) -> dict[str, Any] | None:
        with self._math_lock:
            if not self._last_evaluation:
                return None
            payload = dict(self._last_evaluation)
        with self._lock:
            seq = (self.stages.get("math") or {}).get("seq")
        if seq is not None:
            payload["seq"] = seq
        return payload

    def _session_documents(self) -> list[dict[str, Any]]:
        """Documents the reasoning case may list and read (same source as seed)."""
        return list(session_documents(self.signal_id, self.signal_root, self.uploaded_root) or [])

    def _apply_math_case(
        self,
        graph: Any,
        *,
        visualization: list[dict[str, Any]],
        ranking: list[dict[str, Any]],
        beats: list[dict[str, Any]],
        delineation_status: str | None = None,
        patient_values: Mapping[str, Any] | None = None,
    ) -> None:
        from reasoning.case_builder import build_case_store
        from reasoning.case_reads import attach_case_reads

        labels = self._case_labels(patient_values)
        documents = self._session_documents()
        return attach_case_reads(
            build_case_store(
                graph,
                visualization=visualization,
                ranking=ranking or None,
                beats=beats,
                labels=labels,
                documents=documents,
                signal_id=self.signal_id,
                graph_path=self.graph_path,
                delineation_status=delineation_status,
            ),
            graph,
            visualization=visualization,
            ranking=ranking or None,
            beats=beats,
            labels=labels,
            documents=documents,
        )

    def _refresh_math_locked(self) -> None:
        """Compute outside the session lock, then commit with the generation we read.

        A commit that loses the race recomputes once from the values now stored.
        """
        for attempt in range(2):
            with self._lock:
                generation = int(self._edit_generation)
                values = dict(self.patient_values)
                labs = list(self.labs)
            case, evaluation, graph = self.compute_math(values, labs)
            changes: dict[str, Any] = {"case": case, "_last_evaluation": evaluation}
            if graph is not None:
                changes["graph"] = graph
            try:
                self._commit_session_change(changes, expect=generation)
                return
            except SessionConflict:
                if attempt == 1:
                    raise

    def _case_labels(self, patient_values: Mapping[str, Any] | None = None) -> dict[str, Any]:
        from mapping.review import unresolved_conflicts_from_review
        from symptom_detection.signal_eval import agent_case_labels

        values = self.patient_values if patient_values is None else patient_values
        return agent_case_labels(
            values,
            self.signal_id,
            self.signal_root,
            self.uploaded_root,
            unresolved_conflicts=unresolved_conflicts_from_review(self.patient_id),
        )

    def _math_detail(self, changed: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        case = self.case if isinstance(self.case, dict) else {}
        candidates = []
        for item in case.get("candidates") or []:
            if not isinstance(item, dict):
                continue
            diagnosis_id = item.get("id") or item.get("diagnosis")
            row = {
                "id": diagnosis_id,
                "math_status": item.get("math_status"),
            }
            confidence = self._confidence_value(str(diagnosis_id or ""), item)
            if confidence is not None:
                row["confidence_value"] = confidence
            if str(item.get("math_status") or "") == "pending":
                missing = item.get("missing_patient") or []
                if missing:
                    row["missing_patient"] = missing
            candidates.append(row)
        detail: dict[str, Any] = {"candidates": candidates, "linked_metrics": list(self._linked_metrics())}
        if changed:
            detail["changed"] = changed
        return detail

    def _patient_context_fields(self) -> list[dict[str, Any]]:
        fields: list[dict[str, Any]] = []
        for key, value in self.patient_values.items():
            name = str(key or "").strip()
            if not name:
                continue
            fields.append({"id": name, "value": value})
        return fields

    def _confidence_value(self, diagnosis_id: str, item: Mapping[str, Any] | None = None) -> Any:
        if item and item.get("confidence_value") not in (None, ""):
            return item.get("confidence_value")
        case = self.case if isinstance(self.case, dict) else {}
        diagnoses = case.get("diagnoses")
        if isinstance(diagnoses, dict):
            row = diagnoses.get(diagnosis_id)
            if isinstance(row, dict) and row.get("confidence_value") not in (None, ""):
                return row.get("confidence_value")
        graph = self.graph
        if graph is None or not diagnosis_id:
            return None
        has_node = getattr(graph, "has_node", None)
        if not callable(has_node) or not has_node(diagnosis_id):
            return None
        data = graph.nodes[diagnosis_id]
        if not isinstance(data, dict):
            return None
        for key in ("confidence_value", "confidence"):
            raw = data.get(key)
            if raw not in (None, ""):
                return raw
        return None

    def _progress(self) -> float | None:
        n_samples = self.signal_meta.get("n_samples")
        try:
            total = int(n_samples or 0)
        except (TypeError, ValueError):
            return None
        if total <= 0:
            return None
        covered = 0
        for row in self.covered_ranges:
            covered += max(0, int(row.get("end_sample") or 0) - int(row.get("start_sample") or 0))
        return min(1.0, covered / float(total))

    def _stage_state(self, stage: str) -> str:
        with self._lock:
            return str((self.stages.get(stage) or {}).get("state") or "queued")

    def _fail(self, stage: str, exc: BaseException) -> None:
        logger.exception("%s stage failed", stage)
        self._emit(stage, "error", detail={"error": str(exc)})
        with self._lock:
            self.status = "error"
        from app.case_session_records import finalize_session_record

        finalize_session_record(self, "error")

    def context_needs_rerun(self) -> bool:
        if self.model_unreachable:
            return True
        return self._stage_state("context") == "error"

    def _emit(
        self,
        stage: str,
        state: str,
        *,
        progress: float | None = None,
        covered_ranges: list[dict[str, int]] | None = None,
        detail: Any = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"stage": stage, "state": state}
        if progress is not None:
            payload["progress"] = progress
        if covered_ranges is not None:
            payload["covered_ranges"] = list(covered_ranges)
        elif stage == "delineation" and self.covered_ranges:
            payload["covered_ranges"] = list(self.covered_ranges)
        if detail is not None:
            payload["detail"] = detail
        with self._lock:
            payload["seq"] = len(self.events_log) + 1
            self.events_log.append(payload)
            row = dict(self.stages.get(stage) or {})
            row["state"] = state
            if progress is not None:
                row["progress"] = progress
            if covered_ranges is not None:
                row["covered_ranges"] = list(covered_ranges)
            if detail is not None:
                row["detail"] = detail
            row["seq"] = payload["seq"]
            self.stages[stage] = row
        from app.case_session_records import record_stage

        record_stage(self, payload)
        return payload


def start_case_session(
    *,
    patient_id: str,
    signal_id: str,
    graph_path: str,
    graph_root: Path,
    signal_root: Path,
    uploaded_root: Path,
    delineation_strategy: str | None = None,
    window_start_sample: int | None = None,
    window_end_sample: int | None = None,
    patient_values: dict[str, Any] | None = None,
    graph: Any = None,
    load_signal_fn: LoadSignalFn | None = None,
    delineate_fn: DelineateFn | None = None,
    evaluate_fn: EvaluateFn | None = None,
    assign_fn: AssignFn | None = None,
    context_tabs_fn: ContextTabsFn | None = None,
    context_cache_root: Path | None = None,
    patient_records: dict[str, Any] | None = None,
    chunk_samples: int | None = None,
    flush_interval: float | None = None,
    default_sampling_rate: int | None = None,
    synchronous: bool = False,
    session: CaseSession | None = None,
) -> CaseSession:
    """Start (or reuse) the case session for this patient, recording, and KB."""
    key = session_key(patient_id, signal_id, graph_path, graph_root)
    with _LOCK:
        existing_id = _BY_KEY.get(key)
        existing = _SESSIONS.get(existing_id) if existing_id else None
        if (
            existing is not None
            and existing.status not in {"stopped", "error"}
            # A delete closes the recorder without always changing the status; never reuse that session.
            and not getattr(existing, "_records_closed", False)
            and not existing._stop.is_set()
            and not existing.context_needs_rerun()
        ):
            return existing
        created = session or CaseSession(
            patient_id,
            signal_id,
            graph_path,
            graph_root=graph_root,
            signal_root=signal_root,
            uploaded_root=uploaded_root,
            delineation_strategy=delineation_strategy,
            window_start_sample=window_start_sample,
            window_end_sample=window_end_sample,
            patient_values=patient_values,
            graph=graph,
            load_signal_fn=load_signal_fn,
            delineate_fn=delineate_fn,
            evaluate_fn=evaluate_fn,
            assign_fn=assign_fn,
            context_tabs_fn=context_tabs_fn,
            context_cache_root=context_cache_root,
            patient_records=patient_records,
            chunk_samples=chunk_samples,
            flush_interval=flush_interval,
            default_sampling_rate=default_sampling_rate,
        )
        _SESSIONS[created.id] = created
        _BY_KEY[created.key] = created.id
    created.start(synchronous=synchronous)
    return created


def notify_signal_context_changed(patient_id: str, signal_id: str) -> None:
    """Mark live sessions for this case stale. Do not start reasoning."""
    ident = str(patient_id or "")
    recording = str(signal_id or "")
    with _LOCK:
        sessions = [
            session
            for session in _SESSIONS.values()
            if str(session.patient_id) == ident and str(session.signal_id) == recording
        ]
    for session in sessions:
        session.mark_signal_context_stale()


def notify_patient_edit(
    patient_id: str,
    signal_id: str,
    graph_path: str,
    values: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    session = get_case_session_by_key(patient_id, signal_id, graph_path)
    if session is None:
        return None
    return session.apply_patient_edit(values)


async def iter_case_events(session_id: str, since: int = 0):
    session = get_case_session(session_id)

    def pull(cursor: int) -> tuple[dict[str, Any] | None, bool]:
        with session._lock:
            payload = None
            if cursor < len(session.events_log):
                payload = session.events_log[cursor]
            finished = session.status in TERMINAL_STATUS and cursor >= len(session.events_log)
        return payload, finished

    async for chunk in iter_sse_log(since, pull):
        yield chunk


def events_since(session_id: str, since: int = 0) -> list[dict[str, Any]]:
    session = get_case_session(session_id)
    with session._lock:
        return [dict(item) for item in session.events_log[max(0, int(since)) :]]
