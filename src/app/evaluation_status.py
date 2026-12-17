"""Cell status for es2 records, and the one re-scorer for published runs (STA-392).

``record_status`` is the only reader that decides what a matrix cell shows. It keeps
the technical and document checks of its predecessor and adds two rules:

* A diagnosis edit is re-scored, not marked outdated. The stored rules and
  reasoning outputs are scored again against the current labels on the CPU at $0,
  and the result is saved under the existing score key form.
* An expert-fiducial edit is outdated only when the delineation output really
  changed. A background check delineates with the edited fiducials and compares
  output digests. The request thread never delineates.

``rescored_run`` applies the same re-score rule to a published run, so every view of
a run agrees with the matrix.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Mapping

from app import expert_fiducial_check as checks
from ecgpipeline.content_hash import GROUND_TRUTH_DELINEATORS
from evaluation.ground_truth import ExpertFiducialsError, expert_fiducials
from evaluation.label_map import is_unavailable_reason

RESCORED_NOTE = "re-scored against current labels"
KB_CHANGED = "unavailable: KB changed since the run"
FIDUCIALS_NOTE = "expert fiducials changed since the run"

_RULES_DOWNSTREAM = ("rules", "reasoning", "judge", "scores")
_ALL_STEPS = ("delineation", "mapping", "rules", "reasoning", "judge", "scores")
_FINISHED_DELINEATION = {"complete", "not_evaluable"}

_RUN_MEMO: dict[tuple[str, str, str], dict[str, Any]] = {}
_RUN_MEMO_LOCK = threading.Lock()
_RUN_MEMO_CAP = 64
_GRAPH_HASH: dict[tuple[str, int, int], str] = {}
_STATES: dict[Any, Any] = {}
_STATES_CAP = 64


def reset_state() -> None:
    """Forget every memo of this process. Tests and a KB swap call this."""
    with _RUN_MEMO_LOCK:
        _RUN_MEMO.clear()
    _GRAPH_HASH.clear()
    _STATES.clear()
    checks.POOL.reset()


@dataclass
class StatusResult:
    """What ``record_status`` found beyond the status strings it wrote into the row."""

    notes: dict[str, str] = field(default_factory=dict)
    score: dict[str, Any] | None = None


def _stage_output(stages: Mapping[str, Any], name: str) -> dict[str, Any]:
    stage = stages.get(name) if isinstance(stages.get(name), dict) else {}
    output = stage.get("output") if isinstance(stage.get("output"), dict) else {}
    return output


def _mark(row: dict[str, str], names: tuple[str, ...], from_status: str, to_status: str) -> None:
    for name in names:
        if row.get(name) == from_status:
            row[name] = to_status


# ----------------------------------------------------------------------------
# The run's KB graph
# ----------------------------------------------------------------------------

def graph_for_run(kb_locator: str, kb_hash: str, graph_root: Path | None) -> tuple[Any, str | None]:
    """The run's KB graph, or why it cannot score: missing, or not the KB the run used."""
    from app.evaluation_job import _score_graph
    from app.kb_identity import kb_hash_for_graph

    if not kb_locator or graph_root is None:
        return None, KB_CHANGED
    path = Path(graph_root) / kb_locator
    try:
        info = path.stat()
    except OSError:
        return None, KB_CHANGED
    if not path.is_file():
        return None, KB_CHANGED
    stamp = (str(path), info.st_mtime_ns, info.st_size)
    live = _GRAPH_HASH.get(stamp)
    if live is None:
        try:
            live = str(kb_hash_for_graph(path))
        except Exception:
            return None, KB_CHANGED
        if len(_GRAPH_HASH) > 16:
            _GRAPH_HASH.clear()
        _GRAPH_HASH[stamp] = live
    if not kb_hash or live != str(kb_hash):
        return None, KB_CHANGED
    graph = _score_graph(kb_locator, graph_root)
    if graph is None:
        return None, KB_CHANGED
    return graph, None


# ----------------------------------------------------------------------------
# Re-score one stored attempt
# ----------------------------------------------------------------------------

@dataclass
class Rescore:
    output: dict[str, Any] | None = None
    unavailable: str | None = None


def _rules_complete(stages: Mapping[str, Any]) -> bool:
    return _stage_output(stages, "rules").get("status") == "complete"


def rescore_attempt(
    *,
    root: Path,
    manifest: Mapping[str, Any],
    stages: Mapping[str, Any],
    record_id: str,
    signal_root: Path,
    uploaded_root: Path,
    kb_locator: str,
    kb_hash: str,
    graph_root: Path | None,
) -> Rescore:
    """Score the stored rules and reasoning against the labels on disk now.

    A score already saved under the key of the current labels is reused. Otherwise
    the result is saved under the same score key form a job uses.
    """
    from app.evaluation_job import _label_fingerprint_at, _label_path, score_from_label_file
    from app.experiment_run import _load_shared_stage, _normalize, _save_shared_stage
    from evaluation.scoring import subtype_index_from_graph
    from evaluation.setup import artifact_digest, score_dependencies, stage_key

    if not _rules_complete(stages):
        return Rescore()
    _graph, reason = graph_for_run(kb_locator, kb_hash, graph_root)
    if reason is not None:
        return Rescore(unavailable=reason)
    try:
        label_file = _label_path(record_id, signal_root, uploaded_root)
        if label_file is None:
            return Rescore(unavailable="unavailable: labels absent")
        current = _label_fingerprint_at(record_id, label_file)
    except Exception as exc:
        return Rescore(unavailable=f"unavailable: {getattr(exc, 'detail', exc)}")
    prediction = {
        name: str(stages[name].get("digest") or "")
        for name in ("rules", "reasoning")
        if isinstance(stages.get(name), dict) and stages[name].get("digest")
    }
    split = str(manifest.get("split_fingerprint") or "")
    # The score is keyed on the map found now, not on the one the setup captured:
    # a score saved under the setup's map is never reused for another map, and a map
    # that is not the setup's is refused below.
    setup_map = str(manifest.get("label_map_digest") or "")
    found_map = subtype_index_from_graph(_graph, kb_hash, setup_label_map_digest=setup_map).loaded_label_map_digest

    def key_for(fingerprint: str) -> str:
        return stage_key(score_dependencies(
            prediction_digests=prediction,
            label_fingerprint=fingerprint,
            label_map_digest=found_map,
            cohort_fingerprint=split,
            split_fingerprint=split,
        ))

    stored = _load_shared_stage(root, key_for(current))
    if stored is not None and str(stored["output"].get("label_fingerprint") or "") == current:
        return Rescore(output=dict(stored["output"]))
    reasoning = stages["reasoning"].get("output") if isinstance(stages.get("reasoning"), dict) else None
    scored = score_from_label_file(
        label_file,
        _stage_output(stages, "rules"),
        reasoning_output=reasoning if isinstance(reasoning, dict) else None,
        graph_path=kb_locator,
        graph_root=graph_root,
        label_map_digest=setup_map,
    )
    read = str(scored.get("label_fingerprint") or "")
    if scored.get("status") == "unknown" and is_unavailable_reason(scored.get("reason")):
        # No label map for this setup: the cell says so. The refusal is not saved as a score.
        return Rescore(unavailable=str(scored["reason"]))
    if scored.get("status") not in {"complete", "unknown"} or not read:
        return Rescore(unavailable=f"unavailable: {scored.get('reason') or 'score could not be computed'}")
    normalized = _normalize(scored)
    _save_shared_stage(root, key_for(read), normalized, artifact_digest(normalized))
    return Rescore(output=normalized)


# ----------------------------------------------------------------------------
# Expert-fiducial check
# ----------------------------------------------------------------------------

def _unavailable(reason: str, *, transient: bool = False) -> checks.CheckOutcome:
    return checks.CheckOutcome(checks.UNAVAILABLE, reason, transient=transient)


def _run_check(
    *,
    manifest: Mapping[str, Any],
    strategy: str,
    record_id: str,
    signal_root: Path,
    uploaded_root: Path,
    waveform: str,
    fs: int,
    leads: list[str],
    block: dict[str, Any],
    current_hash: str,
    stored_output: Mapping[str, Any],
) -> checks.CheckOutcome:
    """Delineate with the edited fiducials and compare with the stored output. Writes nothing."""
    from app.evaluation_delineation import LABELS_CHANGED_REASON, delineate_to_cache, wrap_delineation_output
    from app.evaluation_job import _label_path
    from app.experiment_run import _normalize
    from evaluation.setup import artifact_digest

    delineated = delineate_to_cache(
        manifest=manifest,
        strategy=strategy,
        signal_id=record_id,
        signal_root=signal_root,
        uploaded_root=uploaded_root,
        waveform=waveform,
        fs=fs,
        leads=leads,
        expert_block=block,
        expert_hash=current_hash,
        keyed_expert_hash=current_hash,
        fresh_cache=True,
        states=_STATES,
    )
    while len(_STATES) > _STATES_CAP:
        _STATES.pop(next(iter(_STATES)))
    if delineated.early is not None:
        reason = str(delineated.early.get("reason") or "unknown")
        if checks.transient_error(delineated.error):
            return _unavailable(f"labels or signal are locked ({reason})", transient=True)
        if delineated.kind == "expert_fiducials" and reason == LABELS_CHANGED_REASON:
            return _unavailable("labels changed during the check", transient=True)
        return _unavailable(f"check could not delineate ({reason})")
    wrapped = wrap_delineation_output(delineated, manifest, strategy)
    if str(wrapped.get("status") or "") not in _FINISHED_DELINEATION:
        return _unavailable(f"check could not delineate ({wrapped.get('reason') or 'incomplete output'})")
    try:
        label_now = _label_path(record_id, signal_root, uploaded_root)
        if label_now is None:
            raise ExpertFiducialsError("label.json is missing")
        again = expert_fiducials(label_now.parent)[1]
    except Exception as exc:
        if checks.transient_error(exc):
            return _unavailable(f"labels are locked ({exc})", transient=True)
        return _unavailable("labels changed during the check", transient=True)
    if again != current_hash:
        return _unavailable("labels changed during the check", transient=True)
    stored = {key: value for key, value in dict(stored_output).items() if key != "cache_hit"}
    equal = artifact_digest(_normalize(wrapped)) == artifact_digest(stored)
    return checks.CheckOutcome(checks.EQUAL if equal else checks.DIFFERENT)


def _expert_outcome(
    manifest: Mapping[str, Any],
    record_id: str,
    stages: Mapping[str, Any],
    *,
    waveform: str,
    fs: int,
    leads: list[str],
    signal_root: Path,
    uploaded_root: Path,
    wait: bool,
) -> checks.CheckOutcome | None:
    """None when the key check does not apply; otherwise what the check says."""
    from app.evaluation_job import _label_path
    from app.experiment_run import delineation_keys_for

    spec = manifest.get("delineator") if isinstance(manifest.get("delineator"), dict) else {}
    strategy = str(spec.get("strategy") or "")
    if strategy not in GROUND_TRUTH_DELINEATORS:
        return None
    stage = stages.get("delineation") if isinstance(stages.get("delineation"), dict) else {}
    stored_output = _stage_output(stages, "delineation")
    if str(stored_output.get("status") or "") not in _FINISHED_DELINEATION:
        return None
    label_key = ("label", str(manifest.get("setup_digest") or ""), record_id)
    held = checks.POOL.backing_off(label_key)
    if held is not None:
        return held
    try:
        label_file = _label_path(record_id, signal_root, uploaded_root)
        if label_file is None:
            raise ExpertFiducialsError("label.json is missing")
        block, current_hash = expert_fiducials(label_file.parent)
    except ExpertFiducialsError as exc:
        if checks.transient_error(exc):
            return checks.POOL.note_transient(label_key, f"labels could not be read: {exc}")
        return _unavailable(f"check could not delineate ({exc})")
    keys = delineation_keys_for(
        manifest,
        waveform_digest=waveform,
        fs=fs,
        lead_order=leads,
        expert_fiducial_hash=current_hash,
    )
    if str(stage.get("key") or "") in {keys.key, keys.master_key}:
        return checks.CheckOutcome(checks.EQUAL)
    check_key = (
        str(manifest.get("setup_digest") or ""),
        record_id,
        keys.key,
        str(stage.get("key") or ""),
    )
    job = partial(
        _run_check,
        manifest=dict(manifest),
        strategy=strategy,
        record_id=record_id,
        signal_root=signal_root,
        uploaded_root=uploaded_root,
        waveform=waveform,
        fs=fs,
        leads=list(leads),
        block=block,
        current_hash=current_hash,
        stored_output=dict(stored_output),
    )
    return checks.POOL.request(check_key, job, wait=wait)


# ----------------------------------------------------------------------------
# The one status function
# ----------------------------------------------------------------------------

def record_status(
    root: Path,
    manifest: Mapping[str, Any],
    record_id: str,
    row: dict[str, str],
    stages: Mapping[str, Any],
    *,
    signal_root: Path | None = None,
    uploaded_root: Path | None = None,
    graph_root: Path | None = None,
    wait: bool = False,
) -> StatusResult:
    """Compare the selected artifact with the current waveform, leads, documents and labels.

    Precedence of what a gated cell shows: unavailable, technical outdated, expert
    fiducials (checking, outdated, unavailable), stale picks, needs review, pick
    outdated, then the attempt status. A label edit does not outdate anything: the
    scores cell is re-scored. Steps after rules wait on an open review as ``blocked``.
    """
    from app.evaluation_job import _label_fingerprint, _signal_identity
    from app.evaluation_review import STATE_ACCEPTED, STATE_NEEDS_REVIEW, STATE_STALE, read_marker

    result = StatusResult()
    marker = read_marker(root, str(manifest.get("setup_digest") or ""), str(manifest.get("dataset_namespace") or ""), record_id)
    if signal_root is None or uploaded_root is None or graph_root is None:
        from app.evaluation_service import _settings_roots

        settings_graph, settings_signal, settings_uploaded = _settings_roots()
        graph_root = graph_root if graph_root is not None else settings_graph
        signal_root = signal_root if signal_root is not None else settings_signal
        uploaded_root = uploaded_root if uploaded_root is not None else settings_uploaded
    try:
        waveform, fs, leads = _signal_identity(record_id, signal_root, uploaded_root)
        label_fp = _label_fingerprint(record_id, signal_root, uploaded_root)
    except Exception as exc:
        _mark(row, _ALL_STEPS, "done", "unavailable")
        row["input"] = f"unavailable: {exc}"
        return result
    delineation = stages.get("delineation") if isinstance(stages.get("delineation"), dict) else {}
    recorded = delineation.get("output") if isinstance(delineation.get("output"), dict) else {}
    technical_changed = False
    if recorded:
        if str(recorded.get("waveform_digest") or "") not in {"", str(waveform)}:
            technical_changed = True
        if list(recorded.get("lead_order") or []) != list(leads):
            technical_changed = True
        if recorded.get("fs") is not None and int(recorded.get("fs")) != int(fs):
            technical_changed = True
    if technical_changed:
        _mark(row, _ALL_STEPS, "done", "outdated")
    mapping = stages.get("mapping") if isinstance(stages.get("mapping"), dict) else {}
    mapped = mapping.get("output") if isinstance(mapping.get("output"), dict) else {}
    stored_docs = str(mapped.get("document_digest") or "")
    if stored_docs and row.get("rules") == "done":
        try:
            from app.patients import documents_for_signal
            from ecgpipeline.portable_paths import full_digest
            from ecgpipeline.source_ids import assign_document_ids, document_text

            documents = documents_for_signal(record_id, signal_root, uploaded_root)
            fresh = full_digest({
                "documents": [
                    {"document_id": item.get("document_id"), "text": document_text(item)}
                    for item in assign_document_ids(documents)
                ],
            })
            if fresh != stored_docs:
                _mark(row, ("mapping", "rules", "reasoning", "judge"), "done", "outdated")
        except Exception as exc:
            _mark(row, ("mapping", "rules", "reasoning", "judge", "scores"), "done", "unavailable")
            row["input"] = f"unavailable: {exc}"
            return result
    if not technical_changed:
        outcome = _expert_outcome(
            manifest,
            record_id,
            stages,
            waveform=str(waveform),
            fs=int(fs),
            leads=list(leads),
            signal_root=signal_root,
            uploaded_root=uploaded_root,
            wait=wait,
        )
        steps = ("delineation", *_RULES_DOWNSTREAM)
        if outcome is not None:
            if outcome.state == checks.EQUAL:
                # A finished no-QRS delineation is a result, not a failure, when nothing changed.
                if row.get("delineation") == "failed" and str(recorded.get("status") or "") == "not_evaluable":
                    row["delineation"] = "done"
            elif outcome.state == checks.CHECKING:
                _mark(row, steps, "done", "checking")
            elif outcome.state == checks.DIFFERENT:
                _mark(row, steps, "done", "outdated")
                result.notes["delineation"] = FIDUCIALS_NOTE
            else:
                _mark(row, steps, "done", "unavailable")
                result.notes["delineation"] = f"unavailable: {outcome.reason}"
    scored = stages.get("scores") if isinstance(stages.get("scores"), dict) else {}
    scored_output = scored.get("output") if isinstance(scored.get("output"), dict) else {}
    stored_present = "label_fingerprint" in scored_output
    current = None if label_fp is None else str(label_fp)
    if stored_present:
        changed = current is not None and str(scored_output.get("label_fingerprint") or "") != current
    else:
        changed = current is not None and row.get("scores") in {"done", "unknown"}
    review_state = str(marker.get("state") or "")
    if review_state == STATE_ACCEPTED:
        stored_review = str(mapped.get("review_digest") or "")
        if stored_review != str(marker.get("review_digest") or "") and not technical_changed:
            _mark(row, ("rules", "reasoning", "judge", "scores"), "done", "outdated")
    if review_state in {STATE_STALE, STATE_NEEDS_REVIEW} and not technical_changed:
        for step in ("rules", "reasoning", "judge", "scores"):
            row[step] = "blocked" if step != "rules" else review_state
    if changed and row.get("rules") == "done" and row.get("scores") in {"done", "unknown"}:
        graph_hash = str(manifest.get("kb_hash") or "")
        rescored = rescore_attempt(
            root=root,
            manifest=manifest,
            stages=stages,
            record_id=record_id,
            signal_root=signal_root,
            uploaded_root=uploaded_root,
            kb_locator=str(manifest.get("kb_locator") or ""),
            kb_hash=graph_hash,
            graph_root=graph_root,
        )
        if rescored.output is not None:
            from app.evaluation_job import _cell_status_from_stage

            row["scores"] = _cell_status_from_stage({"output": rescored.output})
            result.notes["scores"] = RESCORED_NOTE
            result.score = rescored.output
        elif rescored.unavailable is not None:
            row["scores"] = "unavailable"
            result.notes["scores"] = rescored.unavailable
    return result


# ----------------------------------------------------------------------------
# Published runs
# ----------------------------------------------------------------------------

def _read_attempt(attempt_folder: str) -> dict[str, Any] | None:
    """The stored ``result.json`` of one attempt, only from inside the setups store."""
    from ecgpipeline.paths import GENERATED_ROOT
    from ecgpipeline.store_writer import read_json

    if not str(attempt_folder or "").strip():
        return None
    try:
        folder = Path(attempt_folder).resolve()
        store = (GENERATED_ROOT / "evaluation_setups").resolve()
        folder.relative_to(store)
    except (OSError, ValueError):
        return None
    payload = read_json(folder / "result.json")
    return payload if isinstance(payload, dict) else None


def _unavailable_row(row: dict[str, Any], reason: str) -> None:
    mark = {"verdict": None, "unavailable": reason, "reason": reason}
    row["free"] = dict(mark)
    row["reasoning"] = dict(mark) if isinstance(row.get("reasoning"), dict) else None
    row["rescored"] = "unavailable"
    row["score_note"] = reason


def rescored_run(
    payload: dict[str, Any],
    folder: Path | None = None,
    *,
    signal_root: Path | None = None,
    uploaded_root: Path | None = None,
    graph_root: Path | None = None,
) -> dict[str, Any]:
    """The published run as the current labels score it.

    A row whose stored ``label_fingerprint`` is missing or differs from the label on
    disk now is re-scored from its stored rules and reasoning outputs. The totals are
    rebuilt by the builder the publisher uses. If any row needs a re-score and the
    run's KB graph is missing or is not the KB the run used, those rows and the
    totals show ``unavailable: KB changed since the run``: never the stored totals,
    never half-re-scored ones. A comparison is never passed here.
    """
    from app.evaluation_job import (
        _kb_observations,
        _label_fingerprint,
        _public_attempt_row,
        _run_totals,
        _score_index,
    )
    from app.evaluation_service import _summary_text, _settings_roots
    from ecgpipeline.paths import GENERATED_ROOT

    if (
        not isinstance(payload, dict)
        or str(payload.get("kind") or "") == "comparison"
        or not isinstance(payload.get("tests"), list)
        or str(payload.get("schema_version") or "") != "es2"
    ):
        return payload
    run_dir = Path(folder if folder is not None else str(payload.get("folder") or ""))
    settings_graph, settings_signal, settings_uploaded = _settings_roots()
    graph_root = graph_root if graph_root is not None else settings_graph
    signal_root = signal_root if signal_root is not None else settings_signal
    uploaded_root = uploaded_root if uploaded_root is not None else settings_uploaded
    pending: list[tuple[int, dict[str, Any], str, str, dict[str, Any], dict[str, Any]]] = []
    for index, row in enumerate(payload["tests"]):
        if not isinstance(row, dict) or not row.get("signal_id"):
            continue
        record_id = str(row["signal_id"])
        stored = _read_attempt(str(row.get("folder") or ""))
        inner = (stored or {}).get("result") if isinstance((stored or {}).get("result"), dict) else {}
        stages = inner.get("stages") if isinstance(inner.get("stages"), dict) else {}
        if stored is None or not _rules_complete(stages):
            continue
        if _stage_output(stages, "scores").get("status") not in {"complete", "unknown"}:
            continue
        try:
            current = _label_fingerprint(record_id, signal_root, uploaded_root)
        except Exception:
            continue
        if current is None or str(row.get("label_fingerprint") or "") == current:
            continue
        pending.append((index, row, record_id, current, stored, stages))
    if not pending:
        return payload
    digest = hashlib.sha256(
        json.dumps(sorted((item[2], item[3]) for item in pending)).encode("utf-8")
    ).hexdigest()
    kb_locator = str(payload.get("kb") or "")
    kb_hash = str(payload.get("kb_hash") or "")
    graph, reason = graph_for_run(kb_locator, kb_hash, graph_root)
    memo_key = (str(run_dir), digest, "ok" if reason is None else "unavailable")
    with _RUN_MEMO_LOCK:
        held = _RUN_MEMO.get(memo_key)
    if held is not None:
        return copy.deepcopy(held)
    shown = copy.deepcopy(payload)
    rows = shown["tests"]
    failed = reason
    if reason is None:
        setups_root = GENERATED_ROOT / "evaluation_setups"
        for index, _row, record_id, current, stored, stages in pending:
            row = rows[index]
            manifest = stored.get("setup") if isinstance(stored.get("setup"), dict) else {}
            found = rescore_attempt(
                root=setups_root,
                manifest=manifest,
                stages=stages,
                record_id=record_id,
                signal_root=signal_root,
                uploaded_root=uploaded_root,
                kb_locator=kb_locator,
                kb_hash=kb_hash,
                graph_root=graph_root,
            )
            if found.output is None:
                failed = found.unavailable or KB_CHANGED
                _unavailable_row(row, failed)
                continue
            inner = dict(stored["result"])
            inner["stages"] = {**stages, "scores": {**dict(stages.get("scores") or {}), "output": found.output}}
            rebuilt = _public_attempt_row(
                record_id,
                {"status": stored.get("status"), "result": inner, "usage": stored.get("usage"), "attempt_id": row.get("attempt_id")},
                folder=str(row.get("folder") or ""),
                manifest=manifest,
            )
            row["free"] = rebuilt["free"]
            row["reasoning"] = rebuilt["reasoning"]
            row["label_fingerprint"] = str(found.output.get("label_fingerprint") or "")
            row["rescored"] = "done" if found.output.get("status") == "complete" else "unknown"
            row["score_note"] = RESCORED_NOTE
            row["kb_observations"] = _kb_observations(
                Path(str(row.get("folder") or "")),
                record_id,
                signal_root,
                uploaded_root,
                kb_locator,
                graph_root,
                failed=str(row.get("status") or "") != "complete",
                label_map_digest=str(manifest.get("label_map_digest") or ""),
            )
    if failed is not None:
        for index, row, _record_id, _current, _stored, _stages in pending:
            _unavailable_row(rows[index], failed)
        shown["totals"] = {"unavailable": failed, "tests": len(rows), "total": len(rows)}
        shown["text"] = f"{shown.get('folder')} {failed}"
    else:
        from evaluation.scoring import subtype_index_from_graph

        setup_map = str((payload.get("metadata") or {}).get("label_map_digest") or "")
        totals, _status = _run_totals(
            rows,
            run_dir=run_dir,
            index=(
                subtype_index_from_graph(graph, kb_hash, setup_label_map_digest=setup_map)
                if graph is not None
                else _score_index(kb_locator, graph_root, setup_map)
            ),
        )
        shown["totals"] = totals
        shown["text"] = _summary_text(shown)
    with _RUN_MEMO_LOCK:
        while len(_RUN_MEMO) >= _RUN_MEMO_CAP:
            _RUN_MEMO.pop(next(iter(_RUN_MEMO)))
        _RUN_MEMO[memo_key] = copy.deepcopy(shown)
    return shown
