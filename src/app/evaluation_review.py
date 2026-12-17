"""Blind mapping review for the evaluation host (STA-341).

Stan reviews each dataset record's mapping conflicts here, in the same
``MappingReview`` component the Wiki tab uses. His node picks are an input to
rules and reasoning. The store is separate from the clinician store: this
module never reads ``mapping.paths.REVIEWS_DIR``, ``app.annotations``,
``label.json`` or ``load_signal``. What it shows is an allowlist.

Store: ``GENERATED_ROOT/evaluation_reviews/<record component>/scope/<digest>``
where the digest is the sorted ``(node_name, candidate_set_hash)`` pairs of the
mapping artifact. A changed candidate selects a new folder, so old picks are
not carried over. Every operation holds
``key_lock(("evaluation-review", namespace, record_id))``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ecgpipeline.atomic_io import key_lock, replace_text
from ecgpipeline.portable_paths import full_digest, path_component, portable_label, record_identity
from mapping import review as mapping_review

STATE_NONE = "none"
STATE_NEEDS_REVIEW = "needs_review"
STATE_STALE = "stale"
STATE_ACCEPTED = "accepted"
MARKER_NAME = "review.json"
STORE_NAME = "evaluation_reviews"

# The only keys a blind payload may carry. Nothing from label.json or records.csv.
BLIND_PAYLOAD_KEYS = (
    "needs_rerun",
    "message",
    "state",
    "accepted",
    "stale",
    "counts",
    "escalated",
    "decided",
    "resolved",
    "conflicts",
    "missing_context",
    "documents",
    "draft",
    "picks",
    "can_accept",
    "error",
)


class ReviewPickError(ValueError):
    """One pick the node does not accept. ``str()`` is ``"<node>: <message>"``."""


class ReviewConflict(RuntimeError):
    """The review cannot be accepted in its current state."""


def _lock_key(namespace: str, record_id: str) -> tuple[str, str, str]:
    return ("evaluation-review", str(namespace), str(record_id))


def review_root(namespace: str, record_id: str) -> Path:
    """Per-record folder under the generated root. Read at call time."""
    import ecgpipeline.paths as paths

    identity = record_identity(namespace, record_id)
    component = path_component(portable_label(namespace), identity)
    return Path(paths.GENERATED_ROOT) / STORE_NAME / component


def candidates_digest(merged: Any) -> str:
    """Hash of the sorted node_name / candidate_set_hash pairs."""
    pairs = mapping_review._candidate_pairs(merged)
    return full_digest({"candidates": pairs})


def _merged(artifact: Mapping[str, Any]) -> Any:
    from app.mapping_service import merge_result_from_artifact

    return merge_result_from_artifact(artifact)


def marker_path(root: Path, setup_digest: str, namespace: str, record_id: str) -> Path:
    from evaluation.attempt_store import record_dir

    return record_dir(Path(root), setup_digest, dataset_namespace=namespace, record_id=record_id) / MARKER_NAME


def read_marker(root: Path, setup_digest: str, namespace: str, record_id: str) -> dict[str, Any]:
    path = marker_path(root, setup_digest, namespace, record_id)
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return dict(loaded) if isinstance(loaded, dict) else {}


def write_marker(
    root: Path,
    setup_digest: str,
    namespace: str,
    record_id: str,
    *,
    mapping_request_key: str,
    scope: str,
    state: str,
    review_digest: str = "",
) -> None:
    path = marker_path(root, setup_digest, namespace, record_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "mapping_request_key": str(mapping_request_key),
        "scope": str(scope),
        "state": str(state),
        "review_digest": str(review_digest),
    }
    replace_text(path, json.dumps(body, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def _folder(namespace: str, record_id: str, scope: str) -> Path:
    return mapping_review.review_dir_for(record_id, root=review_root(namespace, record_id), scope_id=scope)


def _escalated_names(snapshot: Mapping[str, Any]) -> list[str]:
    return [
        str(row.get("node_name"))
        for row in snapshot.get("nodes") or []
        if isinstance(row, Mapping)
        and str(row.get("section") or "") == mapping_review.SECTION_ESCALATED
        and str(row.get("node_name") or "")
    ]


def _escalated_rows(snapshot: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in snapshot.get("nodes") or []
        if isinstance(row, Mapping)
        and str(row.get("section") or "") == mapping_review.SECTION_ESCALATED
        and str(row.get("node_name") or "")
    ]


def _load_snapshot(folder: Path) -> dict[str, Any]:
    return mapping_review._load_json_dict(folder / mapping_review.SNAPSHOT_NAME)


def publish_for_record(
    namespace: str,
    record_id: str,
    artifact: Mapping[str, Any],
    nodes: Sequence[Mapping[str, Any]],
    documents: Sequence[Mapping[str, Any]],
    *,
    graph_path: str = "",
) -> dict[str, Any]:
    """Write the review snapshot for this artifact, keeping picks whose hashes still match."""
    merged = _merged(artifact)
    scope = candidates_digest(merged)
    with key_lock(_lock_key(namespace, record_id)):
        mapping_review.publish_review(
            record_id,
            merged,
            nodes,
            documents,
            graph_path=graph_path,
            root=review_root(namespace, record_id),
            scope_id=scope,
        )
        return state_for(namespace, record_id, artifact)


def state_for(namespace: str, record_id: str, artifact: Mapping[str, Any]) -> dict[str, Any]:
    """none / needs_review / stale / accepted, plus what accepted picks add.

    ``reviewed`` is the downstream copy of the artifact, present only when accepted.
    """
    merged = _merged(artifact)
    scope = candidates_digest(merged)
    result: dict[str, Any] = {
        "state": STATE_NONE,
        "scope": scope,
        "review_digest": "",
        "type_changed": False,
        "reviewed": None,
    }
    if not mapping_review.needs_review(merged):
        return result
    with key_lock(_lock_key(namespace, record_id)):
        folder = _folder(namespace, record_id, scope)
        snapshot = _load_snapshot(folder)
        if not snapshot:
            result["state"] = STATE_NEEDS_REVIEW
            return result
        payload = mapping_review.review_payload(
            record_id, root=review_root(namespace, record_id), scope_id=scope
        )
        picks = [dict(row) for row in payload.get("picks") or [] if isinstance(row, dict)]
        projection = artifact.get("rules_projection") if isinstance(artifact.get("rules_projection"), Mapping) else {}
        inputs = mapping_review.reviewed_inputs(snapshot, picks, projection)
        result["type_changed"] = bool(inputs.type_changed)
        result["review_digest"] = inputs.review_digest
        if payload.get("stale") is True or inputs.type_changed:
            result["state"] = STATE_STALE
            return result
        if not payload.get("accepted"):
            result["state"] = STATE_NEEDS_REVIEW
            return result
        result["state"] = STATE_ACCEPTED
        result["reviewed"] = reviewed_copy(artifact, snapshot, picks, inputs)
        return result


def reviewed_copy(
    artifact: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    picks: Sequence[Mapping[str, Any]],
    inputs: Any,
) -> dict[str, Any]:
    """The mapping artifact as rules and reasoning see it after an accepted review.

    A copy: the stored artifact is never changed. The clinician block comes from
    the escalated blind picks, with annotations ``(none)``.
    """
    from reasoning.conflict_resolutions import apply_to_bundle, records_from_answers
    from reasoning.mapped_context import clinician_from_review

    body = dict(artifact)
    projection = dict(artifact.get("rules_projection") or {})
    values = dict(inputs.values)
    projection["values"] = values
    unknown = [str(item) for item in projection.get("unknown") or []]
    for row in picks:
        name = str(row.get("node_name") or "")
        if name and (row.get("unknown") is True or row.get("value") is None) and name not in unknown:
            unknown.append(name)
    projection["unknown"] = sorted(unknown)
    body["rules_projection"] = projection
    body["rules_projection_digest"] = full_digest(
        {"projection": projection, "review_digest": inputs.review_digest}
    )
    body["review_digest"] = inputs.review_digest
    clinician = clinician_from_review(
        list(picks),
        _escalated_names(snapshot),
        str(artifact.get("signal_id") or ""),
        annotations="",
        nodes=_escalated_rows(snapshot),
    )
    body["clinician_block"] = clinician["text"]
    body["conflict_answers"] = clinician["answers"]
    body["annotations_text"] = ""
    # The agent copy marks each resolved conflict: confirmed value, superseded rest.
    # `projection` is a fresh dict above; the stored artifact and snapshot are untouched.
    body["rules_projection"] = projection
    apply_to_bundle(body, records_from_answers(clinician["answers"]))
    projection = body["rules_projection"]
    body["rules_projection_digest"] = full_digest(
        {"projection": projection, "review_digest": inputs.review_digest}
    )
    # The context digest is what a non-V10 reasoning key reads. The review digest covers
    # every pick and comment, so a review change can never reuse an old reasoning result.
    body["context_digest"] = full_digest(
        {
            "context_digest": str(artifact.get("context_digest") or ""),
            "review_digest": inputs.review_digest,
        }
    )
    body["patient_id"] = ""
    body["scope_id"] = ""
    return body


def blind_payload(namespace: str, record_id: str, artifact: Mapping[str, Any]) -> dict[str, Any]:
    """The review as the UI sees it. An allowlist: nothing else leaves this module."""
    info = state_for(namespace, record_id, artifact)
    scope = str(info["scope"])
    with key_lock(_lock_key(namespace, record_id)):
        payload = mapping_review.review_payload(
            record_id, root=review_root(namespace, record_id), scope_id=scope
        )
    if info["state"] == STATE_NONE:
        payload = mapping_review.empty_payload()
    out = {key: payload[key] for key in BLIND_PAYLOAD_KEYS if key in payload}
    out["review_state"] = info["state"]
    out["type_changed"] = bool(info["type_changed"])
    out["review_digest"] = str(info["review_digest"])
    out["blind"] = True
    return out


def _checked_picks(snapshot: Mapping[str, Any], picks: Sequence[Mapping[str, Any]]) -> None:
    by_name = {
        str(node.get("node_name")): node
        for node in snapshot.get("nodes") or []
        if isinstance(node, Mapping) and str(node.get("node_name") or "")
    }
    for row in picks:
        if not isinstance(row, Mapping):
            continue
        name = str(row.get("node_name") or "")
        node = by_name.get(name)
        if node is None:
            raise ReviewPickError(f"{name}: unknown mapping node")
        if row.get("unknown") is True or row.get("value") is None:
            continue
        try:
            mapping_review.checked_mapping_value(node, row.get("value"))
        except ValueError as exc:
            raise ReviewPickError(f"{name}: {exc}") from exc


def save_draft(
    namespace: str,
    record_id: str,
    artifact: Mapping[str, Any],
    picks: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    scope = candidates_digest(_merged(artifact))
    with key_lock(_lock_key(namespace, record_id)):
        snapshot = _load_snapshot(_folder(namespace, record_id, scope))
        if snapshot:
            _checked_picks(snapshot, picks)
        mapping_review.save_draft(
            record_id,
            picks,
            root=review_root(namespace, record_id),
            scope_id=scope,
            blind=True,
        )
        return blind_payload(namespace, record_id, artifact)


def accept(
    namespace: str,
    record_id: str,
    artifact: Mapping[str, Any],
    picks: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Accept the picks (or the saved draft). A type change or a stale pick is a conflict."""
    scope = candidates_digest(_merged(artifact))
    with key_lock(_lock_key(namespace, record_id)):
        before = state_for(namespace, record_id, artifact)
        if before["state"] == STATE_NONE:
            raise ReviewConflict("this record has no mapping conflicts to review")
        if before["type_changed"]:
            raise ReviewConflict("type_changed")
        snapshot = _load_snapshot(_folder(namespace, record_id, scope))
        if not snapshot:
            raise ReviewConflict("mapping needs re-running")
        if picks is not None:
            _checked_picks(snapshot, picks)
        payload = mapping_review.accept_review(
            record_id,
            picks,
            root=review_root(namespace, record_id),
            scope_id=scope,
            blind=True,
        )
        error = str(payload.get("error") or "")
        if error:
            raise ReviewConflict(error)
        return blind_payload(namespace, record_id, artifact)


# ---------------------------------------------------------------- route glue


class ReviewHostError(RuntimeError):
    """A host lookup that cannot continue. ``status`` is the HTTP code."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _setup_context(setup_id: str | None, *, kb: str, graph_root: Path | None = None) -> dict[str, Any]:
    from app import evaluation_job as job
    from app.experiment_run import ExperimentRunError, reload_experiment
    from ecgpipeline.paths import GENERATED_ROOT

    info = job.kb_info_for(kb, graph_root)
    if not info["kb"]:
        raise ReviewHostError(409, "accept a setup first")
    setup = job.require_setup(info["kb_hash"], setup_id)
    root = Path(GENERATED_ROOT) / "evaluation_setups"
    try:
        manifest = reload_experiment(root, str(setup.get("setup_digest") or ""), actual_kb_hash=info["kb_hash"])
    except ExperimentRunError as exc:
        raise ReviewHostError(409, str(exc)) from exc
    return {"root": root, "manifest": manifest, "kb": info["kb"], "kb_hash": info["kb_hash"]}


def _record_context(ctx: Mapping[str, Any], signal_id: str) -> dict[str, Any]:
    manifest = ctx["manifest"]
    if str(signal_id) not in set(manifest.get("cohort_record_ids") or []):
        raise ReviewHostError(404, "record is not in this setup's cohort")
    namespace = str(manifest.get("dataset_namespace") or "")
    digest = str(manifest.get("setup_digest") or "")
    marker = read_marker(ctx["root"], digest, namespace, signal_id)
    return {"namespace": namespace, "digest": digest, "marker": marker}


def _artifact_for(marker: Mapping[str, Any]) -> dict[str, Any] | None:
    from app.mapping_service import load_saved_artifact

    key = str(marker.get("mapping_request_key") or "")
    return load_saved_artifact(key) if key else None


def state_for_record(
    setup_id: str | None,
    signal_id: str,
    *,
    kb: str,
    graph_root: Path | None = None,
) -> dict[str, Any]:
    """GET one record's blind review. A record whose mapping has not run is ``unavailable``."""
    ctx = _setup_context(setup_id, kb=kb, graph_root=graph_root)
    rec = _record_context(ctx, signal_id)
    artifact = _artifact_for(rec["marker"])
    if artifact is None:
        return {
            "review_state": "unavailable",
            "state": "unavailable",
            "message": "mapping has not run for this record",
            "blind": True,
            "record_id": signal_id,
        }
    body = blind_payload(rec["namespace"], signal_id, artifact)
    body["record_id"] = signal_id
    return body


def states_for_setup(
    setup_id: str | None,
    *,
    kb: str,
    graph_root: Path | None = None,
) -> dict[str, Any]:
    """GET every cohort record's review state, from the marker."""
    ctx = _setup_context(setup_id, kb=kb, graph_root=graph_root)
    manifest = ctx["manifest"]
    out: dict[str, Any] = {}
    for record_id in manifest.get("cohort_record_ids") or []:
        rec = _record_context(ctx, str(record_id))
        marker = rec["marker"]
        out[str(record_id)] = {
            "state": str(marker.get("state") or "unavailable"),
            "review_digest": str(marker.get("review_digest") or ""),
        }
    return {"setup_id": manifest.get("setup_id"), "reviews": out}


def _touch_marker(ctx: Mapping[str, Any], rec: Mapping[str, Any], signal_id: str, artifact: Mapping[str, Any]) -> None:
    info = state_for(rec["namespace"], signal_id, artifact)
    write_marker(
        ctx["root"],
        rec["digest"],
        rec["namespace"],
        signal_id,
        mapping_request_key=str(rec["marker"].get("mapping_request_key") or ""),
        scope=str(info["scope"]),
        state=str(info["state"]),
        review_digest=str(info["review_digest"]),
    )


def save_draft_for_record(
    setup_id: str | None,
    signal_id: str,
    picks: Sequence[Mapping[str, Any]],
    *,
    kb: str,
    graph_root: Path | None = None,
) -> dict[str, Any]:
    ctx = _setup_context(setup_id, kb=kb, graph_root=graph_root)
    rec = _record_context(ctx, signal_id)
    artifact = _artifact_for(rec["marker"])
    if artifact is None:
        raise ReviewHostError(409, "mapping has not run for this record")
    body = save_draft(rec["namespace"], signal_id, artifact, picks)
    _touch_marker(ctx, rec, signal_id, artifact)
    body["record_id"] = signal_id
    return body


def accept_for_record(
    setup_id: str | None,
    signal_id: str,
    picks: Sequence[Mapping[str, Any]] | None,
    *,
    kb: str,
    graph_root: Path | None = None,
) -> dict[str, Any]:
    ctx = _setup_context(setup_id, kb=kb, graph_root=graph_root)
    rec = _record_context(ctx, signal_id)
    artifact = _artifact_for(rec["marker"])
    if artifact is None:
        raise ReviewHostError(409, "mapping has not run for this record")
    try:
        body = accept(rec["namespace"], signal_id, artifact, picks)
    except ReviewConflict as exc:
        raise ReviewHostError(409, str(exc)) from exc
    _touch_marker(ctx, rec, signal_id, artifact)
    body["record_id"] = signal_id
    return body
