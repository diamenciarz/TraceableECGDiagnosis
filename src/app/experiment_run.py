"""Confirmed experiment execution for one record.

The store lock is held from attempt creation through publication, including
stage producers. Mapping is resolved from the current inputs before rules are
looked up. Downstream stages receive the selected artifacts, not only digests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ecgpipeline.portable_paths import full_digest
from ecgpipeline.store_writer import read_json, write_json
from evaluation.attempt_store import (
    AttemptStoreError,
    attempt_is_answered,
    begin_attempt,
    finish_attempt,
    historical_spend,
    load_setup,
    publish_setup,
    transaction,
)
from evaluation.label_map import label_map_digest_for
from evaluation.setup import (
    artifact_digest,
    build_experiment_setup,
    delineation_stage_key,
    effective_config_digest,
    judge_dependencies,
    preclose_semantic,
    reasoning_dependencies,
    rules_dependencies,
    score_dependencies,
    stage_key,
)

Provider = Callable[..., dict[str, Any]]
_SUCCESS = {"complete", "completed"}


class ExperimentRunError(RuntimeError):
    pass


def should_auto_select(status: str, result: Mapping[str, Any]) -> bool:
    """STA-495: only a complete, non-answered attempt becomes the selected (model) result."""
    return status == "complete" and not attempt_is_answered({"result": result})


def confirm_experiment(
    root: Path,
    *,
    actual_kb_hash: str,
    kb_locator: str,
    kb_label: str = "",
    dataset_namespace: str,
    import_fingerprint: str,
    split_id: str,
    split_fingerprint: str,
    cohort_record_ids: list[str],
    delineator: Mapping[str, Any],
    agents: Mapping[str, Mapping[str, Any]],
    mode: str,
    preclose: Mapping[str, Any],
    git_commit: str | None = None,
    execution_profile: str = "standard",
    transport: Mapping[str, Any] | None = None,
    captured_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = build_experiment_setup(
        kb_hash=actual_kb_hash,
        kb_locator=kb_locator,
        kb_label=kb_label,
        label_map_digest=label_map_digest_for(actual_kb_hash),
        dataset_namespace=dataset_namespace,
        import_fingerprint=import_fingerprint,
        split_id=split_id,
        split_fingerprint=split_fingerprint,
        cohort_record_ids=cohort_record_ids,
        delineator=delineator,
        agents=agents,
        mode=mode,
        preclose=preclose,
        git_commit=git_commit,
        execution_profile=execution_profile,
        transport=transport,
        captured_config=captured_config,
    )
    try:
        return publish_setup(root, manifest, actual_kb_hash=actual_kb_hash)
    except AttemptStoreError as exc:
        raise ExperimentRunError(str(exc)) from exc


def reload_experiment(root: Path, digest: str, *, actual_kb_hash: str) -> dict[str, Any]:
    try:
        return load_setup(root, digest, actual_kb_hash=actual_kb_hash)
    except AttemptStoreError as exc:
        raise ExperimentRunError(str(exc)) from exc


def _stage_file(root: Path, key: str) -> Path:
    digest = full_digest({"stage_key": key})
    return Path(root) / "stages" / digest[:2] / (digest + ".json")


def _complete(payload: Mapping[str, Any] | None) -> bool:
    if not isinstance(payload, dict) or not payload:
        return False
    if payload.get("incomplete") is True:
        return False
    status = str(payload.get("status") or "")
    if status in {"", "complete", "completed"} and payload.get("stopped_reason") not in {"cost_limit", "budget", "worker_failed"}:
        return status in _SUCCESS or status == ""
    return False


def _score_unknown(payload: Mapping[str, Any] | None) -> bool:
    """A missing label file is an unknown score, not a completed measurement."""
    return (
        isinstance(payload, dict)
        and str(payload.get("status") or "") == "unknown"
        and payload.get("score") is None
        and payload.get("incomplete") is not True
    )


def _not_evaluable_output(payload: Mapping[str, Any] | None) -> bool:
    """A finished delineation that must not be scored."""
    if not isinstance(payload, dict):
        return False
    if str(payload.get("status") or "") == "not_evaluable":
        return True
    return str(payload.get("delineation_status") or "") == "no_qrs"


def _terminal(stage: str, payload: Mapping[str, Any] | None) -> bool:
    if _not_evaluable_output(payload):
        return True
    if stage == "scores" and _score_unknown(payload):
        return True
    return _complete(payload)


def _normalize(payload: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    status = str(out.get("status") or "")
    stopped = str(out.get("stopped_reason") or "")
    if stopped in {"cost_limit", "budget"} or status in {"stopped_cost_cap", "skipped (budget)"}:
        out["status"] = "stopped_cost_cap"
        out["incomplete"] = True
        return out
    if stopped in {"worker_failed"} or status in {"stopped", "failed"}:
        out["status"] = "incomplete"
        out["incomplete"] = True
        return out
    if status == "completed":
        out["status"] = "complete"
    elif not status:
        out["status"] = "complete"
    return out


def _usage_of(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw = payload.get("usage") if isinstance(payload.get("usage"), dict) else None
    if raw is None and "cost_usd" in payload:
        usd = payload.get("cost_usd")
        return {
            "usd": None if usd is None else float(usd),
            "calls": int(payload.get("calls") or 0),
            "usd_known": usd is not None and payload.get("usd_known") is not False,
        }
    if raw is None:
        return {"usd": None, "calls": None, "usd_known": False}
    usd = raw.get("usd")
    known = raw.get("usd_known")
    if known is None:
        known = usd is not None
    calls = raw.get("calls")
    return {
        "usd": None if usd is None else float(usd),
        "calls": None if calls is None else int(calls),
        "usd_known": bool(known) and usd is not None,
    }


# Delineation, rules, and scores do not meter a model call. A missing usage
# block on those stages must not wipe a paid stage's total. Mapping, reasoning,
# and judge are paid: a lost usage block is unknown, the same as master.
_FREE_USAGE_STAGES = frozenset({"delineation", "rules", "scores"})


def _add_usage(spend: dict[str, Any], usage: Mapping[str, Any], *, stage: str | None = None) -> None:
    incoming = usage.get("calls")
    usd = usage.get("usd")
    if stage in _FREE_USAGE_STAGES and incoming is None and usd is None:
        return
    if incoming is None or spend.get("calls") is None:
        spend["calls"] = None
    else:
        spend["calls"] = int(spend.get("calls") or 0) + int(incoming)
    if usage.get("usd_known") is False or usd is None:
        spend["usd_known"] = False
        spend["usd"] = None
        return
    if spend.get("usd_known") is False:
        return
    spend["usd"] = round(float(spend.get("usd") or 0.0) + float(usd or 0.0), 8)


def _read_master_delineation(root: Path, key: str, current: Mapping[str, Any]) -> dict[str, Any] | None:
    """Read a delineation stage master stored, without writing the file.

    The stored digest is master's ``full_digest`` of the output. The identity
    of that output must not refuse against the current identity. Either failure
    is a miss.
    """
    from delineation.delineator_identity import identity_refusal

    path = _stage_file(root, key)
    if not path.is_file():
        return None
    payload = read_json(path)
    if not isinstance(payload, dict) or payload.get("key") != key:
        return None
    output = payload.get("output")
    if not isinstance(output, dict) or not _complete(output):
        return None
    digest = str(payload.get("digest") or "")
    if not digest or digest != full_digest(output):
        return None
    if identity_refusal(output, current) is not None:
        return None
    return payload


def _load_shared_stage(root: Path, key: str) -> dict[str, Any] | None:
    path = _stage_file(root, key)
    if not path.is_file():
        return None
    payload = read_json(path)
    if not isinstance(payload, dict) or payload.get("key") != key:
        return None
    output = payload.get("output")
    stored_status = str(payload.get("status") or "")
    if not isinstance(output, dict):
        return None
    if stored_status == "unknown":
        if not _score_unknown(output):
            return None
    elif not _complete(output):
        return None
    digest = str(payload.get("digest") or "")
    if not digest or digest != artifact_digest(output):
        return None
    return payload


def _save_shared_stage(root: Path, key: str, output: Mapping[str, Any], digest: str) -> None:
    unknown_score = _score_unknown(output)
    if not _complete(output) and not unknown_score:
        return
    actual = artifact_digest(output)
    if actual != digest:
        raise ExperimentRunError("refusing to publish a stage whose digest does not match its output")
    write_json(
        _stage_file(root, key),
        {
            "key": key,
            "output": dict(output),
            "digest": digest,
            "status": "unknown" if unknown_score else "complete",
        },
    )


def delineation_keys_for(
    manifest: Mapping[str, Any],
    *,
    waveform_digest: str,
    fs: Any,
    lead_order: Sequence[str],
    expert_fiducial_hash: str | None,
    units: str = "mV",
    window_policy: str = "native",
) -> Any:
    """The es2 delineation stage keys of one record under ``manifest``.

    ``run_record`` and the expert-fiducial status check both build the key here,
    so the check compares against exactly what a run would store.
    """
    from delineation.delineator_identity import delineator_identity

    spec = dict(manifest.get("delineator") or {})
    pin = spec.get("provenance") if isinstance(spec.get("provenance"), dict) else {}
    checksum = str(spec.get("model_checksum") or "")
    if str(pin.get("model_sha256") or "").strip():
        checksum = str(pin["model_sha256"])
    identity = delineator_identity(manifest)
    return delineation_stage_key(
        waveform_digest=waveform_digest,
        fs=fs,
        lead_order=lead_order,
        units=units,
        window_policy=window_policy,
        strategy=str(spec.get("strategy") or ""),
        package_version=str(spec.get("package_version") or ""),
        adapter_revision=str(spec.get("adapter_revision") or ""),
        model_checksum=checksum,
        identity_digest=str(identity.get("digest") or ""),
        expert_fiducial_hash=expert_fiducial_hash,
    )


def run_record(
    root: Path,
    manifest: Mapping[str, Any],
    *,
    dataset_namespace: str,
    record_id: str,
    actual_kb_hash: str,
    waveform_digest: str,
    fs: Any,
    lead_order: list[str],
    units: str = "mV",
    window_policy: str = "native",
    produce_delineation: Provider | None = None,
    produce_mapping: Provider | None = None,
    produce_rules: Provider | None = None,
    produce_reasoning: Provider | None = None,
    produce_judge: Provider | None = None,
    produce_score: Provider | None = None,
    scripts_hash: str = "",
    label_fingerprint: str = "",
    force_stage: str = "",
    force_stages: list[str] | None = None,
    requested_stages: list[str] | None = None,
    job_run_dir: Path | None = None,
    review_mapping: Provider | None = None,
    labels_digest: str = "",
    expert_fiducial_hash: str | None = None,
    expert_fiducial_error: Exception | None = None,
    fresh_patient_values: bool = False,
    answers_digest: str = "",
) -> dict[str, Any]:
    """Run one record while this process owns the store lock.

    ``review_mapping`` is optional. When given, it runs after mapping and before
    rules, only when rules, reasoning or judge are requested. A review that is
    not accepted stops the attempt as incomplete; mapping spend is kept.
    """
    digest = str(manifest.get("setup_digest") or "")
    forced_stages = {str(item) for item in (force_stages or []) if str(item)}
    if force_stage:
        forced_stages.add(str(force_stage))
    wants_reasoning = "reasoning" in set(requested_stages or []) or (
        not requested_stages and str(manifest.get("mode") or "rules_only") == "reasoning"
    )
    if wants_reasoning and not str(labels_digest or "").strip():
        # The reasoning key hashes the label view the agent sees. A blank digest
        # would give every label edit the same key, so the run does not start.
        raise ExperimentRunError("reasoning requires labels_digest")
    reload_experiment(root, digest, actual_kb_hash=actual_kb_hash)
    if str(record_id) not in set(manifest.get("cohort_record_ids") or []):
        raise ExperimentRunError("record is not in the confirmed cohort")
    mode = str(manifest.get("mode") or "rules_only")
    requested = set(requested_stages or [])
    if not requested:
        requested = {"delineation", "mapping", "rules"}
        if mode == "reasoning":
            requested.add("reasoning")
        if produce_judge is not None:
            requested.add("judge")
        if produce_score is not None:
            requested.add("scores")
    try:
        with transaction(root):
            opened = begin_attempt(
                root,
                manifest,
                dataset_namespace=dataset_namespace,
                record_id=record_id,
                actual_kb_hash=actual_kb_hash,
                already_locked=True,
            )
            return _run_locked(
                root,
                manifest,
                opened=opened,
                dataset_namespace=dataset_namespace,
                record_id=record_id,
                actual_kb_hash=actual_kb_hash,
                waveform_digest=waveform_digest,
                fs=fs,
                lead_order=list(lead_order),
                units=units,
                window_policy=window_policy,
                produce_delineation=produce_delineation,
                produce_mapping=produce_mapping,
                produce_rules=produce_rules,
                produce_reasoning=produce_reasoning,
                produce_judge=produce_judge,
                produce_score=produce_score,
                scripts_hash=scripts_hash,
                label_fingerprint=label_fingerprint,
                force_stage=force_stage,
                force_stages=sorted(forced_stages),
                requested=requested,
                mode=mode,
                digest=digest,
                job_run_dir=job_run_dir,
                review_mapping=review_mapping,
                labels_digest=labels_digest,
                expert_fiducial_hash=expert_fiducial_hash,
                expert_fiducial_error=expert_fiducial_error,
                fresh_patient_values=fresh_patient_values,
                answers_digest=answers_digest,
            )
    except AttemptStoreError as exc:
        raise ExperimentRunError(str(exc)) from exc


def _run_locked(
    root: Path,
    manifest: Mapping[str, Any],
    *,
    opened: Mapping[str, Any],
    dataset_namespace: str,
    record_id: str,
    actual_kb_hash: str,
    waveform_digest: str,
    fs: Any,
    lead_order: list[str],
    units: str,
    window_policy: str,
    produce_delineation: Provider | None,
    produce_mapping: Provider | None,
    produce_rules: Provider | None,
    produce_reasoning: Provider | None,
    produce_judge: Provider | None,
    produce_score: Provider | None,
    scripts_hash: str,
    label_fingerprint: str,
    force_stage: str,
    force_stages: list[str] | None = None,
    requested: set[str],
    mode: str,
    digest: str,
    job_run_dir: Path | None = None,
    review_mapping: Provider | None = None,
    labels_digest: str = "",
    expert_fiducial_hash: str | None = None,
    expert_fiducial_error: Exception | None = None,
    fresh_patient_values: bool = False,
    answers_digest: str = "",
) -> dict[str, Any]:
    stages: dict[str, Any] = {}
    forced_now = {str(item) for item in (force_stages or []) if str(item)}
    if force_stage:
        forced_now.add(str(force_stage))
    calls: dict[str, int] = {}
    spend: dict[str, Any] = {"usd": 0.0, "calls": 0, "usd_known": True}
    failure = ""
    captured_generation = int(opened.get("generation") or 0)
    job_dir = Path(job_run_dir) if job_run_dir is not None else None
    attempt_id = str(opened.get("attempt_id") or "")

    def _folder_kind(folder: Path) -> str | None:
        manifest_path = folder / "run_manifest.json"
        if manifest_path.is_file():
            payload = read_json(manifest_path)
            if isinstance(payload, dict):
                kind = str(payload.get("kind") or "").strip()
                if kind:
                    return kind
        for name in ("continuation.json", "progress.json"):
            if (folder / name).is_file():
                return "reasoning"
        from ecgpipeline import step_records

        if step_records.execution_log_path(folder).is_file():
            return "reasoning"
        # A run folder that paid for a model call (a ``model_call`` in ``work/steps``).
        if step_records.cost_rows(folder):
            return "cost"
        return None

    def _record_children(stage: str, folders: list[Path]) -> None:
        """Point the job log at work folders this stage produced. Ids and kind only."""
        if job_dir is None:
            return
        from app.inspector_service import run_id_for_path
        from run_records.log import append_event

        seen: set[str] = set()

        def _emit(folder: Path) -> bool:
            kind = _folder_kind(folder)
            if kind is None:
                return False
            try:
                if folder.resolve() == job_dir.resolve():
                    return True
            except OSError:
                return False
            ref = run_id_for_path(folder)
            if not ref or ref in seen:
                return True
            seen.add(ref)
            append_event(job_dir, {"event": "child_run", "stage": stage, "run_ref": ref, "kind": kind})
            return True

        def _walk(folder: Path, depth: int) -> None:
            if depth < 0 or not folder.is_dir():
                return
            if _emit(folder):
                return
            try:
                children = sorted(folder.iterdir(), key=lambda item: item.name)
            except OSError:
                return
            for child in children:
                if child.is_dir():
                    _walk(child, depth - 1)

        for folder in folders:
            _walk(Path(folder), 2)

    open_spans: list[Any] = []

    class _StageSpan:
        """One stage start/end pair in the job run log. The attempt folder is not touched."""

        def __init__(self, stage: str, key: str) -> None:
            self.stage = stage
            self.key = str(key or "")
            self.closed = job_dir is None
            self._timing = None
            if job_dir is not None:
                self._write("start")
                from ecgpipeline import step_records

                # STA-500: the same span feeds <job>/timings.jsonl; no second clock.
                self._timing = step_records.open_span(stage, parent=None, record_id=record_id, folder=job_dir)
                open_spans.append(self)

        def abort(self) -> None:
            """Close a span the stage never ended (an exception left it open)."""
            if self._timing is not None:
                self._timing.finish("error")
            self.closed = True

        def _write(self, state: str, **fields: Any) -> None:
            if job_dir is None:
                return
            from run_records.log import append_event

            payload: dict[str, Any] = {
                "event": "stage",
                "record_id": record_id,
                "attempt_id": attempt_id,
                "stage": self.stage,
                "state": state,
                "key_prefix": self.key[:12],
            }
            payload.update(fields)
            append_event(job_dir, payload)

        def end(
            self,
            output: Mapping[str, Any],
            *,
            folders: list[Path] | None = None,
        ) -> None:
            if self.closed:
                return
            self.closed = True
            usage = _usage_of(output)
            hit = bool(output.get("cache_hit"))
            if self._timing is not None:
                if self._timing.cache_hit is None:
                    # A producer may already have reported (delineation: window cache hit/miss).
                    self._timing.cache_hit = hit
                bad = bool(output.get("incomplete")) or str(output.get("status") or "complete") == "incomplete"
                self._timing.finish("error" if bad else "ok")
            usd = 0.0 if hit else (usage.get("usd") if usage.get("usd_known") else None)
            calls = 0 if hit else int(usage.get("calls") or 0)
            self._write(
                "end",
                status=str(output.get("status") or "complete"),
                cache_hit=hit,
                usd=usd,
                calls=calls,
            )
            _record_children(self.stage, list(folders or []))

    def _produce(stage: str, fn: Provider, /, **kwargs: Any) -> dict[str, Any]:
        if job_dir is None:
            return fn(**kwargs)
        from app.evaluation_cost import cost_context

        with cost_context(job_dir, phase=stage, signal_id=record_id):
            return fn(**kwargs)

    def _charge(stage: str, payload: Mapping[str, Any], *, hit: bool) -> None:
        if hit:
            return
        usage = _usage_of(payload)
        _add_usage(spend, usage, stage=stage)
        calls[stage] = calls.get(stage, 0) + int(usage.get("calls") or 0)

    def _reuse(stage: str, key: str, *, expect_label_fingerprint: str | None = None) -> dict[str, Any] | None:
        if stage in forced_now:
            return None
        stored = _load_shared_stage(root, key)
        if stored is None:
            return None
        output = dict(stored["output"])
        stored_fp = str(output.get("label_fingerprint") or "")
        if expect_label_fingerprint is not None and stored_fp and stored_fp != expect_label_fingerprint:
            # A score whose own fingerprint is not the one in its key is a miss.
            return None
        output["cache_hit"] = True
        stages[stage] = {"key": key, "output": output, "digest": stored.get("digest"), "cache_hit": True}
        _charge(stage, output, hit=True)
        return output

    def _store(stage: str, key: str, output: Mapping[str, Any]) -> None:
        normalized = _normalize(output)
        _charge(stage, normalized, hit=False)
        if not _terminal(stage, normalized):
            stages[stage] = {"key": key, "output": normalized, "digest": "", "cache_hit": False}
            return
        stage_digest = artifact_digest(normalized)
        stages[stage] = {"key": key, "output": normalized, "digest": stage_digest, "cache_hit": False}
        _save_shared_stage(root, key, normalized, stage_digest)

    status = "incomplete"
    from ecgpipeline import step_records as _step_records

    timings = _step_records.timings_scope(job_dir, record_id=record_id)
    timings.__enter__()
    try:
        delin_spec = dict(manifest.get("delineator") or {})
        from delineation.delineator_identity import delineator_identity

        frozen_identity = delineator_identity(manifest)
        if expert_fiducial_error is not None:
            raise ExperimentRunError("expert fiducials could not be loaded")
        delin_keys = delineation_keys_for(
            manifest,
            waveform_digest=waveform_digest,
            fs=fs,
            lead_order=lead_order,
            units=units,
            window_policy=window_policy,
            expert_fiducial_hash=expert_fiducial_hash,
        )
        delin_deps = delin_keys.dependencies
        delin_key = delin_keys.key
        master_delin_key = delin_keys.master_key
        if "delineation" in requested:
            delineation_span = _StageSpan("delineation", delin_key)
            delineation = _reuse("delineation", delin_key)
            if delineation is None and "delineation" not in forced_now:
                legacy = _read_master_delineation(root, master_delin_key, frozen_identity)
                if legacy is not None:
                    output = dict(legacy["output"])
                    output["cache_hit"] = True
                    stored_digest = str(legacy.get("digest") or "")
                    stages["delineation"] = {
                        "key": master_delin_key,
                        "output": output,
                        "digest": stored_digest,
                        "cache_hit": True,
                    }
                    _charge("delineation", output, hit=True)
                    delineation = output
                    delineation_span.key = master_delin_key
            if delineation is None:
                if produce_delineation is None:
                    raise ExperimentRunError("delineation miss has no producer")
                delineation = _produce(
                    "delineation",
                    produce_delineation,
                    dependencies=delin_deps,
                    work=opened["mapping_work"],
                    force="delineation" in forced_now,
                )
                _store("delineation", delin_key, delineation)
            delineation_span.end(stages.get("delineation", {}).get("output") or delineation or {})
            from delineation.delineator_identity import delineator_identity, identity_refusal
            from delineation.openecg_pin import is_openecg, refusal_reason

            selected = stages.get("delineation", {}).get("output") if isinstance(stages.get("delineation"), dict) else delineation
            selected_body = selected if isinstance(selected, dict) else {}
            requested_name = str(delin_spec.get("strategy") or "")
            reason = refusal_reason(
                requested_name,
                delin_spec.get("provenance") if isinstance(delin_spec.get("provenance"), dict) else None,
                selected_body or None,
            )
            if reason:
                raise ExperimentRunError(reason)
            used_name = str(selected_body.get("used_strategy") or "")
            if used_name and used_name != requested_name:
                raise ExperimentRunError(
                    f"used strategy {used_name!r} does not match requested {requested_name!r}"
                )
            if is_openecg(requested_name):
                stamped = selected_body.get("delineator_identity")
                if isinstance(stamped, dict) and stamped:
                    mismatch = identity_refusal(delineator_identity(manifest), stamped)
                    if mismatch is not None:
                        kept = list(mismatch.differing_fields)
                        if not str(delin_spec.get("pin_sha") or "").strip():
                            kept = [name for name in kept if name != "pin_sha"]
                        if not str(delin_spec.get("cpu_class") or "").strip():
                            session_fields = {
                                "onnxruntime_version",
                                "graph_optimization_level",
                                "thread_count",
                                "cpu_class",
                                "cpu_class_scheme",
                                "neurokit2_version",
                                "scipy_version",
                                "adapter_revision",
                            }
                            kept = [name for name in kept if name not in session_fields]
                        if kept:
                            names = ", ".join(kept)
                            raise ExperimentRunError(f"delineator identity does not match ({names})")
                if selected_body.get("incomplete") is True:
                    raise ExperimentRunError(str(selected_body.get("reason") or "delineation incomplete"))
        delin_output = (stages.get("delineation") or {}).get("output") or {}
        if _not_evaluable_output(delin_output):
            requested = {name for name in requested if name in {"delineation", "mapping"}}
        if "mapping" in requested or "rules" in requested or "reasoning" in requested:
            if produce_mapping is None:
                raise ExperimentRunError("mapping must be resolved before rules")
            mapping_span = _StageSpan("mapping", "mapping")
            mapping = _produce(
                "mapping",
                produce_mapping,
                work=opened["mapping_work"],
                force="mapping" in forced_now,
            )
            mapping = _normalize(mapping)
            mapping_key = str(mapping.get("request_key") or "")
            if mapping_key:
                mapping_span.key = mapping_key
            _charge("mapping", mapping, hit=bool(mapping.get("cache_hit")))
            if not _complete(mapping):
                stages["mapping"] = {"key": "", "output": mapping, "digest": "", "cache_hit": False}
                mapping_span.end(mapping, folders=[Path(opened["mapping_work"])])
                raise ExperimentRunError(str(mapping.get("reason") or mapping.get("lead_stopped_reason") or "mapping incomplete"))
            map_digest = str(mapping.get("digest") or artifact_digest(mapping))
            stages["mapping"] = {
                "key": mapping_key,
                "output": mapping,
                "digest": map_digest,
                "cache_hit": bool(mapping.get("cache_hit")),
            }
            mapping_span.end(mapping, folders=[Path(opened["mapping_work"])])
        mapped_out: dict[str, Any] = dict((stages.get("mapping") or {}).get("output") or {})
        if review_mapping is not None and "mapping" in stages and requested & {"rules", "reasoning", "judge"}:
            from app.evaluation_review import STATE_ACCEPTED, STATE_NEEDS_REVIEW, STATE_NONE, write_marker

            reviewed = review_mapping(mapping_artifact=mapped_out, record_id=record_id, work=opened["mapping_work"])
            state = str(reviewed.get("state") or STATE_NONE)
            write_marker(
                root,
                digest,
                dataset_namespace,
                record_id,
                mapping_request_key=mapping_key,
                scope=str(reviewed.get("scope") or ""),
                state=state,
                review_digest=str(reviewed.get("review_digest") or ""),
            )
            if state == STATE_ACCEPTED:
                mapped_out = dict(reviewed["reviewed"])
                stage_output = stages["mapping"]["output"]
                stage_output["review_digest"] = str(reviewed.get("review_digest") or "")
            elif state != STATE_NONE:
                raise ExperimentRunError("needs review" if state == STATE_NEEDS_REVIEW else "stale picks")
        if "rules" in requested:
            if "delineation" not in stages or not _complete(stages["delineation"]["output"]):
                raise ExperimentRunError("rules require a selected delineation artifact")
            projection = str((mapped_out.get("rules_projection_digest") or ""))
            rules_key = stage_key(rules_dependencies(
                delineation_output_digest=str(stages["delineation"]["digest"]),
                mapping_projection_digest=projection,
                kb_hash=actual_kb_hash,
                scripts_hash=scripts_hash,
                answers_digest=answers_digest,
            ))
            rules_span = _StageSpan("rules", rules_key)
            rules = None if "rules" in forced_now else _reuse("rules", rules_key)
            if rules is None:
                if produce_rules is None:
                    raise ExperimentRunError("rules miss has no producer")
                selected = dict(stages["delineation"]["output"])
                selected["digest"] = stages["delineation"]["digest"]
                rules = _produce(
                    "rules",
                    produce_rules,
                    setup=manifest,
                    mapping_work=opened["mapping_work"],
                    selected_delineation=selected,
                    mapping_artifact=mapped_out,
                )
                _store("rules", rules_key, rules)
            rules_span.end((stages.get("rules") or {}).get("output") or rules or {})
            # STA-495 / STA-500: the questions-for-the-doctor list is derived from the post-delineation,
            # post-rules case state, so it is ready here and never at mapping end. The list itself may be empty.
            if job_dir is not None and _complete((stages.get("rules") or {}).get("output")):
                _step_records.mark("open_questions_ready", parent=None, record_id=record_id, folder=job_dir)
        if "reasoning" in requested:
            if "rules" not in stages or not _complete(stages["rules"]["output"]):
                raise ExperimentRunError("reasoning requires a selected rules artifact")
            agents = manifest.get("agents") if isinstance(manifest.get("agents"), dict) else {}
            reasoning_agent = agents.get("reasoning") if isinstance(agents.get("reasoning"), dict) else {}
            active_preclose = preclose_semantic(dict(manifest.get("preclose") or {}))
            context_digest = str(mapped_out.get("context_digest") or "")
            # Reasoning never reads the clinician review store: its copy has no patient or scope.
            reasoning_bundle = {**mapped_out, "patient_id": "", "scope_id": ""}
            mapping_digest = context_digest
            document_digest = context_digest
            version = str(reasoning_agent.get("version") or "")
            v10 = False
            try:
                from reasoning.turn_loop import config_flag, load_package_config

                v10 = bool(config_flag(load_package_config(version), "mapped_context_only"))
            except Exception:
                v10 = False
            if v10:
                # A review-read failure stays inside the digest: values blank and
                # the clinician block changes. Notes stay, except unsupported ones.
                # Do not swallow that and fall back to the pre-review context digest.
                from reasoning.mapped_context import evaluation_visible_digest

                mapping_digest = evaluation_visible_digest(reasoning_bundle)
                document_digest = mapping_digest
            reasoning_key = stage_key(reasoning_dependencies(
                rules_output_digest=str(stages["rules"]["digest"]),
                delineation_output_digest=str(stages["delineation"]["digest"]),
                mapping_context_digest=mapping_digest,
                kb_hash=actual_kb_hash,
                version=version,
                model=str(reasoning_agent.get("model") or ""),
                config_digest=effective_config_digest(manifest),
                preclose=active_preclose,
                document_bundle_digest=document_digest,
                rules_key=rules_key,
                labels_digest=labels_digest,
            ))
            reasoning_span = _StageSpan("reasoning", reasoning_key)
            reasoning = None if "reasoning" in forced_now else _reuse("reasoning", reasoning_key)
            if reasoning is None:
                if produce_reasoning is None:
                    raise ExperimentRunError("reasoning miss has no producer")
                bundle = reasoning_bundle
                selected_delineation = dict(stages["delineation"]["output"])
                selected_delineation["digest"] = stages["delineation"]["digest"]
                reasoning = _produce(
                    "reasoning",
                    produce_reasoning,
                    setup=manifest,
                    reasoning_work=opened["reasoning_work"],
                    documents=bundle.get("documents"),
                    mapping_bundle=bundle,
                    patient_values=(bundle.get("rules_projection") or {}).get("values"),
                    rules_output=stages["rules"]["output"],
                    selected_delineation=selected_delineation,
                )
                _store("reasoning", reasoning_key, reasoning)
            reasoning_span.end(
                (stages.get("reasoning") or {}).get("output") or reasoning or {},
                folders=[Path(opened["reasoning_work"])],
            )
        # STA-490: a reasoning stage the cap stopped leaves nothing to judge, and its stand-in
        # report is not scored. The attempt ends as stopped_cost_cap below.
        reasoning_capped = str(((stages.get("reasoning") or {}).get("output") or {}).get("status") or "") == "stopped_cost_cap"
        if "judge" in requested and not reasoning_capped:
            if "reasoning" not in stages or not _complete(stages["reasoning"]["output"]):
                raise ExperimentRunError("judge requires a selected reasoning artifact")
            agents = manifest.get("agents") if isinstance(manifest.get("agents"), dict) else {}
            judge_agent = agents.get("judge") if isinstance(agents.get("judge"), dict) else {}
            judge_key = stage_key(judge_dependencies(
                reasoning_output_digest=str(stages["reasoning"]["digest"]),
                version=str(judge_agent.get("version") or ""),
                model=str(judge_agent.get("model") or ""),
                config_digest=effective_config_digest(manifest),
            ))
            judge_span = _StageSpan("judge", judge_key)
            judge_work = Path(opened["attempt_dir"]) / "work" / "judge"
            judge = None if "judge" in forced_now else _reuse("judge", judge_key)
            if judge is None:
                if produce_judge is None:
                    raise ExperimentRunError("judge was requested and has no producer")
                judge = _produce(
                    "judge",
                    produce_judge,
                    reasoning_output=stages["reasoning"]["output"],
                    work=str(judge_work),
                )
                _store("judge", judge_key, judge)
            judge_span.end((stages.get("judge") or {}).get("output") or judge or {}, folders=[judge_work])
        if "scores" in requested and "rules" in stages and _complete(stages["rules"]["output"]):
            prediction = {
                name: str(row.get("digest") or "")
                for name, row in stages.items()
                if name in {"rules", "reasoning"} and row.get("digest")
            }
            score_key = stage_key(score_dependencies(
                prediction_digests=prediction,
                label_fingerprint=label_fingerprint,
                label_map_digest=str(manifest.get("label_map_digest") or ""),
                cohort_fingerprint=str(manifest.get("split_fingerprint") or ""),
                split_fingerprint=str(manifest.get("split_fingerprint") or ""),
            ))
            scores_span = _StageSpan("scores", score_key)
            scored = None if "scores" in forced_now else _reuse(
                "scores", score_key, expect_label_fingerprint=label_fingerprint
            )
            if scored is None and produce_score is not None:
                reasoning_output = (stages.get("reasoning") or {}).get("output") if "reasoning" in stages else None
                if reasoning_capped:
                    # The rules score stands. A cap-stopped reasoning stand-in is not scored.
                    reasoning_output = None
                scored_out = _produce(
                    "scores",
                    produce_score,
                    rules_output=stages["rules"]["output"],
                    reasoning_output=reasoning_output,
                    label_fingerprint=label_fingerprint,
                    graph_path=str(manifest.get("kb_locator") or ""),
                    work=str(Path(opened["attempt_dir"]) / "work" / "scores"),
                )
                # STA-291 B2: key on the labels and the label map the score really read.
                read_fp = str(scored_out.get("label_fingerprint") or "") if isinstance(scored_out, Mapping) else ""
                read_map = (
                    str(scored_out.get("label_map_digest") or "")
                    if isinstance(scored_out, Mapping) and "label_map_digest" in scored_out
                    else str(manifest.get("label_map_digest") or "")
                )
                if (read_fp and read_fp != label_fingerprint) or read_map != str(manifest.get("label_map_digest") or ""):
                    score_key = stage_key(score_dependencies(
                        prediction_digests=prediction,
                        label_fingerprint=read_fp or label_fingerprint,
                        label_map_digest=read_map,
                        cohort_fingerprint=str(manifest.get("split_fingerprint") or ""),
                        split_fingerprint=str(manifest.get("split_fingerprint") or ""),
                    ))
                    scores_span.key = score_key
                _store("scores", score_key, scored_out)
            if "scores" in stages:
                scores_output = (stages.get("scores") or {}).get("output") or {}
            else:
                scores_output = {"status": "incomplete"}
            scores_span.end(scores_output)
        missing = [
            name
            for name in requested
            if name not in stages or not _terminal(name, stages[name].get("output") or {})
        ]
        if missing:
            reasons = []
            for name in sorted(missing):
                output = (stages.get(name) or {}).get("output") or {}
                reason = str(output.get("reason") or "")
                reasons.append(f"{name}: {reason}" if reason else name)
            failure = "incomplete stages: " + ", ".join(reasons)
            status = "incomplete"
            capped = False
            for name in missing:
                output = (stages.get(name) or {}).get("output") or {}
                if str(output.get("status") or "") == "stopped_cost_cap" or str(output.get("stopped_reason") or "") == "cost_limit":
                    capped = True
            if capped:
                status = "stopped_cost_cap"
                soft = ""
                for name in missing:
                    output = (stages.get(name) or {}).get("output") or {}
                    reason = str(output.get("reason") or "")
                    if reason in {"needs a cost limit", "cost limit 0"}:
                        soft = reason
                failure = soft or "stopped: cost cap reached"
        else:
            status = "complete"
            failure = ""
    except Exception as exc:
        from app.evaluation_cost import PriceUnknown

        message = str(exc)
        soft_refusal = message in {
            "needs a cost limit",
            "cost limit 0",
            "price unknown: cannot reserve",
            "mapping needs a numeric cost limit",
        }
        cap_refusal = not soft_refusal and (
            (
                type(exc).__name__ in {"CostLimitReached", "UnscopedPaidCall"}
                and not isinstance(exc, PriceUnknown)
            )
            or (
                type(exc).__name__ == "ExperimentRunError"
                and (message == "cost limit" or message.startswith("cost limit $") or message.startswith("cost limit reached"))
            )
        )
        status = "stopped_cost_cap" if cap_refusal else "incomplete"
        failure = "stopped: cost cap reached" if cap_refusal else message
        if cap_refusal:
            for name in requested:
                current = stages.get(name) if isinstance(stages.get(name), dict) else None
                output = current.get("output") if isinstance(current, dict) else None
                if isinstance(output, dict) and str(output.get("status") or "") == "complete":
                    continue
                stages[name] = {
                    "key": str((current or {}).get("key") or ""),
                    "output": {
                        "status": "stopped_cost_cap",
                        "stopped_reason": "cost_limit",
                        "reason": "stopped: cost cap reached",
                    },
                    "cache_hit": bool((current or {}).get("cache_hit")),
                }
        usage = getattr(exc, "usage", None)
        if isinstance(usage, dict):
            _add_usage(spend, usage)
        elif spend.get("calls") == 0 and float(spend.get("usd") or 0.0) == 0.0:
            spend["usd"] = None
            spend["calls"] = None
            spend["usd_known"] = False
    finally:
        for leftover in open_spans:
            leftover.abort()
        timings.__exit__(None, None, None)
    result = {
        "stages": stages,
        "provider_calls": calls,
        "failure": failure,
        "model": {
            name: ((manifest.get("agents") or {}).get(name) or {}).get("model")
            for name in ("patient_values", "reasoning", "judge")
        },
        "preclose": preclose_semantic(dict(manifest.get("preclose") or {})),
        "preclose_provenance": dict(manifest.get("preclose") or {}),
        "work": {"mapping": opened["mapping_work"], "reasoning": opened["reasoning_work"]},
        "waveform_digest": waveform_digest,
        "fs": fs,
        "lead_order": list(lead_order),
    }
    if fresh_patient_values:
        result["fresh_patient_values"] = True
    # STA-495: a doctor-answered attempt is stored but never auto-selected as the model's result.
    published = finish_attempt(
        root,
        manifest,
        dataset_namespace=dataset_namespace,
        record_id=record_id,
        attempt_id=str(opened["attempt_id"]),
        status=status,
        result=result,
        usage=spend,
        select=should_auto_select(status, result),
        actual_kb_hash=actual_kb_hash,
        expected_generation=captured_generation,
        already_locked=True,
    )
    return {
        "status": status,
        "selected": published["selected"],
        "stale": published.get("stale"),
        "attempt_id": opened["attempt_id"],
        "generation": captured_generation,
        "result": result,
        "usage": spend,
        "historical_spend": historical_spend(root, digest),
        "stage_keys": {name: row.get("key") for name, row in stages.items()},
    }
