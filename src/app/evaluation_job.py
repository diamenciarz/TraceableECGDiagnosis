"""es2 evaluation jobs: confirmed experiments, one budget, public summaries."""

from __future__ import annotations

from contextlib import nullcontext
import contextvars
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from fastapi import HTTPException, status

from app.cache_resolve import kb_hash_for
from app.evaluation_agents import guard_setup, load_setup, require_setup
from app.evaluation_cost import by_phase, empty_by_phase, load_rows, summarize_rows
from app.evaluation_delineation import delineate_to_cache, wrap_delineation_output
from app.evaluation_service import _settings_roots
from ecgpipeline.signal_ids import parse_signal_id
from ecgpipeline.content_hash import GROUND_TRUTH_DELINEATORS
from symptom_detection.delineation_cache import GROUND_TRUTH_STRATEGY
from evaluation.ground_truth import ExpertFiducialsError, expert_fiducials
from evaluation.label_map import is_unavailable_reason
from evaluation.plan import PHASE_ORDER, is_step_id

logger = logging.getLogger(__name__)
_JOB_LOCK = threading.Lock()
JUDGE_CLIENT: contextvars.ContextVar[Any] = contextvars.ContextVar("es2_judge_client", default=None)
_FROZEN_TRANSPORT: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "es2_frozen_transport",
    default=None,
)


def frozen_route(use_case: str) -> dict[str, str]:
    """Captured non-secret route for this job. Empty when no experiment is running."""
    transport = _FROZEN_TRANSPORT.get()
    row = transport.get(use_case) if isinstance(transport, dict) else None
    if not isinstance(row, dict):
        return {}
    return {
        "provider": str(row.get("provider") or ""),
        "base_url": str(row.get("base_url") or ""),
        "model": str(row.get("model") or ""),
    }
_ACTIVE_JOB: dict[str, Any] | None = None
_SYNC_JOBS = True


def evaluation_delineator_strategy(delineator: str | None) -> str:
    """Concrete strategy name. An empty request uses the single OpenECG default."""
    from symptom_detection.delineation_runtime import resolve_delineator

    text = str(delineator or "").strip()
    if text == GROUND_TRUTH_STRATEGY:
        return GROUND_TRUTH_STRATEGY
    return resolve_delineator(text or None).strategy


def runtime_delineation_strategy(evaluation_strategy: str | None) -> str | None:
    """Map evaluation panel strategy names to selectable delineator modules."""
    resolved = evaluation_delineator_strategy(evaluation_strategy)
    if resolved == GROUND_TRUTH_STRATEGY:
        return "GroundTruthLudb"
    return resolved


def set_sync_jobs(enabled: bool) -> None:
    global _SYNC_JOBS
    _SYNC_JOBS = bool(enabled)


def jobs_are_sync() -> bool:
    return _SYNC_JOBS


def _now(clock: Callable[[], datetime] | None) -> datetime:
    moment = clock() if clock is not None else datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def kb_info_for(graph_path: str, graph_root: Path | None = None) -> dict[str, str]:
    from app.config import settings

    root = graph_root if graph_root is not None else settings.graph_root_resolved
    path = str(graph_path or "").strip()
    return {"kb": path, "kb_hash": kb_hash_for(path, root) if path else ""}


def _setup_for_kb(kb_hash: str, fallback_hash: str, setup_id: str | None) -> dict[str, Any]:
    """Agents for this KB, or a caller-supplied fallback setup if this one has none."""
    source = kb_hash
    if load_setup(kb_hash) is None and fallback_hash and fallback_hash != kb_hash:
        if load_setup(fallback_hash) is not None:
            source = fallback_hash
    return require_setup(source, setup_id)


def require_dataset_id(signal_id: str) -> None:
    try:
        sid = parse_signal_id(signal_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if sid.kind != "dataset":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{signal_id} is not a dataset record",
        )


def parse_cells(raw: list[Any] | None) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in raw or []:
        if not isinstance(item, dict):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="cells must be objects")
        signal_id = str(item.get("signal_id") or "").strip()
        step = str(item.get("step") or "").strip()
        if not signal_id or not step:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="each cell needs signal_id and step")
        require_dataset_id(signal_id)
        if not is_step_id(step):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"unknown step {step}",
            )
        key = (signal_id, step)
        if key in seen:
            continue
        seen.add(key)
        cell: dict[str, Any] = {"signal_id": signal_id, "step": step}
        if item.get("force"):
            cell["force"] = True
        if item.get("fresh_patient_values"):
            cell["fresh_patient_values"] = True
        if item.get("fresh_reasoning"):
            cell["fresh_reasoning"] = True
        cells.append(cell)
    return cells


def map_legacy_request(
    tests: list[str] | None,
    *,
    reasoning: bool = False,
    fresh_patient_values: bool = False,
    fresh_reasoning: bool = False,
) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for signal_id in tests or []:
        require_dataset_id(signal_id)
        for step, _paid in PHASE_ORDER:
            if step == "judge":
                continue
            if step == "reasoning" and not reasoning:
                continue
            cell: dict[str, Any] = {"signal_id": signal_id, "step": step}
            if fresh_patient_values:
                cell["fresh_patient_values"] = True
            if fresh_reasoning and step == "reasoning":
                cell["fresh_reasoning"] = True
            cells.append(cell)
    return cells


def _scripts_hash(graph_path: Path) -> str:
    from app.kb_identity import scripts_hash_for_graph

    return scripts_hash_for_graph(graph_path)


def _agent_row(setup: Mapping[str, Any], name: str) -> dict[str, str]:
    agents = setup.get("agents") if isinstance(setup.get("agents"), dict) else {}
    row = agents.get(name) if isinstance(agents.get(name), dict) else {}
    return {
        "version": str(row.get("version") or ""),
        "model": str(row.get("model") or ""),
    }






def compute_rules(
    *,
    kb: str,
    signal_id: str,
    graph_root: Path,
    signal_root: Path,
    uploaded_root: Path,
    strategy: str | None,
    setup: Mapping[str, Any] | None = None,
    **_kwargs: Any,
) -> dict[str, Any]:
    from app.graph_service import validate_graph_path
    from app.mapping_service import app_mapping_budget, require_mapping_version, run_patient_mapping
    from app.patient_assignment import leaf_patient_nodes
    from app.patients import documents_for_signal
    from app.signal_service import evaluate_signal_against_graph
    from ecgpipeline.llm_settings import connection_for

    path = validate_graph_path(kb, graph_root)
    nodes = leaf_patient_nodes(path)
    documents = documents_for_signal(signal_id, signal_root, uploaded_root)
    pv = _agent_row(setup or {}, "patient_values") if setup is not None else {}
    model = str(pv.get("model") or "") or connection_for("patient_assignment").model
    profile = str((setup or {}).get("execution_profile") or "standard")
    work = _kwargs.get("mapping_work")
    supplied = _kwargs.get("mapping_artifact")
    if isinstance(supplied, dict) and str(supplied.get("status") or "") == "complete":
        artifact = supplied
    else:
        # The pin is the agent name and the prompt version. A missing package
        # refuses here, before run_patient_mapping can call a model.
        pinned_mapping = require_mapping_version(str(pv.get("version") or ""))
        with app_mapping_budget(signal_id):
            artifact = run_patient_mapping(
                documents,
                nodes,
                model=model,
                graph_path=kb,
                patient_id="",
                signal_id=signal_id,
                publish=False,
                execution_profile=profile,
                run_root=Path(work) if work else None,
                llm_factory=_kwargs.get("llm_factory"),
                graph=_kwargs.get("graph"),
                prompt_version=pinned_mapping,
            )
    if artifact.get("status") != "complete":
        return {
            "status": str(artifact.get("status") or "incomplete"),
            "reason": artifact.get("reason") or _mapping_failure_reason(artifact) or artifact.get("lead_stopped_reason") or "mapping incomplete",
            "mapping_artifact": artifact,
            "incomplete": True,
        }
    values = (artifact.get("rules_projection") or {}).get("values") or {}
    answer_stamp: dict[str, Any] | None = None
    plan = _kwargs.get("answers")
    if isinstance(plan, Mapping) and plan.get("values"):
        from app.rerun_answers import apply_answers

        values, answer_stamp = apply_answers(
            values, plan["values"], override_mapped=bool(plan.get("override_mapped"))
        )
    evaluated = evaluate_signal_against_graph(
        graph_relative_path=kb,
        signal_id=signal_id,
        graph_root=graph_root,
        signal_root=signal_root,
        uploaded_root=uploaded_root,
        delineation_strategy=runtime_delineation_strategy(strategy),
        reasoning_agent=False,
        accept_session=False,
        patient_values=dict(values),
        patient_values_mode="exact",
        selected_delineation=_kwargs.get("selected_delineation") if isinstance(_kwargs.get("selected_delineation"), dict) else None,
        app_reasoning_cache=False,
    )
    payload = evaluated if isinstance(evaluated, dict) else {"result": evaluated}
    payload["mapping_artifact"] = {
        "digest": artifact.get("digest"),
        "status": artifact.get("status"),
        "rules_projection": artifact.get("rules_projection"),
        "rules_projection_digest": artifact.get("rules_projection_digest"),
        "context_digest": artifact.get("context_digest"),
        "documents": artifact.get("documents"),
        "notes": artifact.get("notes"),
        "note_verdicts": artifact.get("note_verdicts"),
        "resolutions": artifact.get("resolutions"),
        "lead_invoked": artifact.get("lead_invoked"),
        "model": artifact.get("model"),
        "cache_hit": artifact.get("cache_hit"),
    }
    payload["patient_values_mode"] = "exact"
    if answer_stamp is not None:
        payload.update(answer_stamp)
    return payload


def compute_reasoning(
    *,
    kb: str,
    signal_id: str,
    graph_root: Path,
    signal_root: Path,
    uploaded_root: Path,
    strategy: str | None,
    agent_name: str,
    setup: Mapping[str, Any] | None = None,
    **_kwargs: Any,
) -> dict[str, Any]:
    from app.evaluation_service import _run_v5_reasoning
    from reasoning.preclose import resolve_preclose_config
    from reasoning.turn_loop import is_turn_loop_package, load_package_config

    if not is_turn_loop_package(agent_name):
        raise ValueError(f"evaluation reasoning needs a turn-loop agent, got {agent_name!r}")

    config = None
    if isinstance(setup, Mapping) and isinstance(setup.get("captured_config"), Mapping) and setup.get("captured_config"):
        config = dict(setup["captured_config"])
        if isinstance(setup.get("preclose"), Mapping):
            config["preclose"] = resolve_preclose_config(setup.get("preclose"))
    elif isinstance(setup, Mapping) and isinstance(setup.get("preclose"), Mapping):
        config = dict(load_package_config(agent_name))
        config["preclose"] = resolve_preclose_config(setup.get("preclose"))
    work = _kwargs.get("reasoning_work")
    documents = _kwargs.get("documents")
    mapping_bundle = _kwargs.get("mapping_bundle")
    values = _kwargs.get("patient_values")
    selected_delineation = _kwargs.get("selected_delineation")
    kwargs = dict(
        graph_relative_path=kb,
        signal_id=signal_id,
        graph_root=graph_root,
        signal_root=signal_root,
        uploaded_root=uploaded_root,
        agent_name=agent_name,
        origin="evaluation",
        delineation_strategy=strategy,
        window_start_sample=None,
        window_end_sample=None,
        synchronous=True,
        config=config,
        run_dir=Path(work) if work else None,
        documents=documents if isinstance(documents, list) else None,
        patient_values=values if isinstance(values, dict) else None,
        patient_values_mode="exact" if isinstance(values, dict) else "overlay",
        mapping_bundle=mapping_bundle if isinstance(mapping_bundle, dict) else None,
        selected_delineation=selected_delineation if isinstance(selected_delineation, dict) else None,
    )
    return _run_v5_reasoning(**kwargs)



def _use_case_models(setup: Mapping[str, Any]) -> dict[str, str]:
    agents = setup.get("agents") if isinstance(setup.get("agents"), dict) else {}
    mapping: dict[str, str] = {}
    for agent, use_case in (
        ("patient_values", "patient_assignment"),
        ("reasoning", "diagnosis_reasoning"),
        ("judge", "reasoning_judge"),
    ):
        row = agents.get(agent) if isinstance(agents.get(agent), dict) else {}
        model = str(row.get("model") or "").strip()
        if model:
            mapping[use_case] = model
    return mapping



def _signal_identity(signal_id: str, signal_root: Path, uploaded_root: Path) -> tuple[str, int, list[str]]:
    """Waveform digest, sampling rate, and lead order from the signal file.

    A missing or unreadable recording is an error. The signal id is not a waveform digest.
    """
    from delineation.signal_utils import signal_loading_fields
    from ecgpipeline.content_hash import signal_content_hash
    from symptom_detection.signal_eval import load_signal, resolve_signal_path

    try:
        loaded = load_signal(signal_id, signal_root, uploaded_root)
        _kind, path = resolve_signal_path(signal_id, signal_root, uploaded_root)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"signal {signal_id} could not be loaded: {exc}",
        ) from exc
    if not path.is_file():
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"signal file for {signal_id} is missing")
    # fs comes from the shared label reader. The lead order stays the loader's
    # normalized order: es2 stage keys must stay byte-identical to master, and
    # the label's channels as written can differ from it.
    fields = signal_loading_fields(path.parent / "label.json")
    fs = fields["fs"] if fields is not None else int(loaded.sampling_rate)
    leads = list(getattr(loaded, "lead_names", None) or list(getattr(loaded, "signal", {}) or []))
    return signal_content_hash(path), int(fs), [str(item) for item in leads]


def _label_path(signal_id: str, signal_root: Path, uploaded_root: Path) -> Path | None:
    from symptom_detection.signal_eval import resolve_signal_path

    try:
        _kind, npy = resolve_signal_path(signal_id, signal_root, uploaded_root)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"signal {signal_id} could not be resolved: {exc}",
        ) from exc
    path = npy.parent / "label.json"
    return path if path.is_file() else None


def _label_fingerprint(signal_id: str, signal_root: Path, uploaded_root: Path) -> str | None:
    """Digest of the diagnosis list, or None when label.json is absent.

    A loader failure is not a fingerprint and is not a successful score.
    """
    path = _label_path(signal_id, signal_root, uploaded_root)
    if path is None:
        return None
    return _label_fingerprint_at(signal_id, path)


def _label_fingerprint_at(signal_id: str, path: Path) -> str:
    """The diagnosis digest of one label.json, read once. A loader failure is a 409."""
    from ecgpipeline.portable_paths import full_digest
    from evaluation.ground_truth import ground_truth_from_label, load_label

    try:
        raw = load_label(path.parent)
        truth = ground_truth_from_label(raw)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"labels for {signal_id} could not be loaded: {exc}",
        ) from exc
    if "diagnoses" not in raw:
        return full_digest({"diagnostic": False})
    return full_digest({"diagnoses": [dict(item) for item in (truth.diagnoses or [])]})


def _unknown_score(reason: str) -> dict[str, Any]:
    return {
        "status": "unknown",
        "score": None,
        "free": {"verdict": None, "reason": reason},
        "reasoning": None,
        "reason": reason,
        "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
    }


def score_from_label_file(
    label_file: Path | None,
    rules_output: Mapping[str, Any],
    *,
    reasoning_output: Mapping[str, Any] | None = None,
    graph_path: str = "",
    graph_root: Path | None = None,
    label_map_digest: str | None = None,
) -> dict[str, Any]:
    """Score selected rules and reasoning with the existing graph-aware checker.

    A missing file or a metadata-only label is unknown, not a vacuous pass.
    A file that cannot be parsed is a failed score. ``label_map_digest`` is the
    digest of the label map the setup captured at confirm: a dataset label is not
    scored with any other map. The result names the map that was found
    (``label_map_digest``), so the score key follows it.
    """
    from app.evaluation_service import check_result
    from ecgpipeline.portable_paths import full_digest
    from evaluation.ground_truth import ground_truth_from_label, load_label

    if label_file is None:
        return _unknown_score("labels absent")
    try:
        # One read: the fingerprint below and the score come from the same bytes.
        raw = load_label(label_file.parent)
    except Exception as exc:
        return {
            "status": "incomplete",
            "incomplete": True,
            "score": None,
            "reason": f"labels could not be loaded: {exc}",
            "usage": {"usd": None, "calls": 0, "usd_known": False},
        }
    if "diagnoses" not in raw:
        scored = _unknown_score("diagnostic labels absent")
        scored["label_fingerprint"] = full_digest({"diagnostic": False})
        return scored
    try:
        truth = ground_truth_from_label(raw)
    except Exception as exc:
        return {
            "status": "incomplete",
            "incomplete": True,
            "score": None,
            "reason": f"labels could not be loaded: {exc}",
            "usage": {"usd": None, "calls": 0, "usd_known": False},
        }
    fingerprint = full_digest({"diagnoses": [dict(item) for item in (truth.diagnoses or [])]})
    index = _score_index(graph_path, graph_root, label_map_digest)
    if index.needs_label_map(str(truth.dataset or "")) and index.label_map is None:
        scored = _unknown_score(index.label_map_status)
        scored["label_fingerprint"] = fingerprint
        scored["label_map_digest"] = index.loaded_label_map_digest
        return scored
    free = check_result(truth, rules_output, mode="free", graph=index)
    reasoning = None
    if isinstance(reasoning_output, Mapping):
        from app.evaluation_service import _report_errors

        report_errors = _report_errors(dict(reasoning_output))
        if report_errors and report_errors != ["Report is empty."]:
            # STA-490: a report whose references do not hold is not a finished fail.
            # It is unscored, with its reason. An empty report stays a fail.
            reasoning = {
                "verdict": "not_evaluable",
                "called": [],
                "checks": {},
                "reason": f"invalid report: {len(report_errors)} errors",
                "report_errors": [str(item) for item in report_errors],
            }
        else:
            reasoning = check_result(truth, dict(reasoning_output), mode="reasoning", graph=index)
    return {
        "status": "complete",
        "score": free,
        "free": free,
        "reasoning": reasoning,
        "label_fingerprint": fingerprint,
        "label_map_digest": index.loaded_label_map_digest,
        "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
    }


def _record_set(manifest: Mapping[str, Any], signal_id: str) -> str:
    """Membership in the saved split. Held-out stays the name the scorer already uses."""
    from ecgpipeline.signal_ids import parse_signal_id
    from evaluation.splits import load_split

    version = str(manifest.get("split_id") or "")
    dataset = str(manifest.get("dataset_namespace") or "")
    if not version or not dataset:
        return "tune"
    try:
        saved = load_split(dataset, version)
    except Exception:
        return "tune"
    name = parse_signal_id(signal_id).name
    held = {str(item) for item in (saved.get("held_out") or [])}
    if signal_id in held or name in held:
        return "held-out"
    return "tune"


def _public_attempt_row(
    signal_id: str,
    outcome: Mapping[str, Any],
    *,
    order: int = 0,
    folder: str = "",
    manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from evaluation.plan import STEP_IDS

    stages = (outcome.get("result") or {}).get("stages") or {}
    score_output = (stages.get("scores") or {}).get("output") if isinstance(stages.get("scores"), dict) else {}
    score_output = score_output if isinstance(score_output, dict) else {}
    delin_output = (stages.get("delineation") or {}).get("output") if isinstance(stages.get("delineation"), dict) else {}
    delin_output = delin_output if isinstance(delin_output, dict) else {}
    free = score_output.get("free") if isinstance(score_output.get("free"), dict) else score_output.get("score")
    reasoning = score_output.get("reasoning") if isinstance(score_output.get("reasoning"), dict) else None
    if str(outcome.get("status") or "") == "stopped_cost_cap":
        if isinstance(reasoning, dict):
            reasoning = dict(reasoning)
        else:
            reasoning = {"called": [], "checks": {}}
        reasoning["verdict"] = "stopped"
    if str(delin_output.get("status") or "") == "not_evaluable" or str(delin_output.get("delineation_status") or "") == "no_qrs":
        free = {
            "verdict": "not_evaluable",
            "called": [],
            "checks": {},
            "delineation_status": "no_qrs",
        }
        if str((manifest or {}).get("mode") or "") == "reasoning":
            reasoning = {
                "verdict": "not_evaluable",
                "called": [],
                "checks": {},
                "delineation_status": "no_qrs",
            }
    cells: dict[str, Any] = {}
    names = list(STEP_IDS)
    # Mapping and scores stay off a successful row. A failed or stopped one is the cell AC14 reads.
    for name in stages:
        if name in names or not isinstance(stages.get(name), dict):
            continue
        output = stages[name].get("output") if isinstance(stages[name].get("output"), dict) else {}
        stage_status = str(output.get("status") or "")
        if stage_status in {"", "complete"} or (bool(stages[name].get("cache_hit")) and stage_status != "unknown"):
            continue
        names.append(str(name))
    for name in names:
        row = stages.get(name) if isinstance(stages.get(name), dict) else None
        if row is None:
            continue
        output = row.get("output") if isinstance(row.get("output"), dict) else {}
        stage_status = str(output.get("status") or "")
        if stage_status == "complete" or (bool(row.get("cache_hit")) and stage_status != "unknown"):
            shown = "done"
        elif stage_status == "unknown":
            shown = "unknown"
        elif stage_status == "stopped_cost_cap" or str(output.get("stopped_reason") or "") == "cost_limit":
            shown = "stopped"
        else:
            shown = "failed"
        cells[name] = {"status": shown, "cache_key": row.get("key")}
    mapped = (stages.get("mapping") or {}).get("output") if isinstance(stages.get("mapping"), dict) else {}
    mapped = mapped if isinstance(mapped, dict) else {}
    rules_out = (stages.get("rules") or {}).get("output") if isinstance(stages.get("rules"), dict) else {}
    rules_out = rules_out if isinstance(rules_out, dict) else {}
    answered = {
        key: rules_out[key]
        for key in ("answered", "answers_digest", "answers_applied", "answers_skipped", "answers_overridden")
        if rules_out.get("answered") is True and key in rules_out
    }
    return {
        **answered,
        "signal_id": signal_id,
        "id": signal_id,
        "set": _record_set(manifest or {}, signal_id),
        "order": order,
        "status": outcome.get("status"),
        "free": free if isinstance(free, dict) else {"verdict": None},
        "reasoning": reasoning,
        "folder": folder,
        "cells": cells,
        "document_digest": str(mapped.get("document_digest") or ""),
        "review_digest": str(mapped.get("review_digest") or ""),
        "label_fingerprint": str(score_output.get("label_fingerprint") or ""),
        "attempt_id": outcome.get("attempt_id"),
        "usage": outcome.get("usage"),
        "selected": outcome.get("selected"),
        "failure": (outcome.get("result") or {}).get("failure"),
        "inspector_run_id": _attempt_inspector_run_id(outcome, folder),
    }


def _inspector_id(path: object) -> str | None:
    from app.inspector_service import run_id_for_path

    text = str(path or "").strip()
    if not text:
        return None
    return run_id_for_path(text)


def _attempt_inspector_run_id(outcome: Mapping[str, Any], folder: str) -> str | None:
    """Selected attempt's reasoning child, else its mapping run, else nothing."""
    result = outcome.get("result") if isinstance(outcome.get("result"), Mapping) else {}
    work = result.get("work") if isinstance(result, Mapping) and isinstance(result.get("work"), Mapping) else {}
    for key in ("reasoning", "mapping"):
        found = _inspector_id(work.get(key) if isinstance(work, Mapping) else None)
        if found:
            return found
    base = Path(folder) if str(folder or "").strip() else None
    if base is None:
        return None
    for name in ("reasoning", "mapping"):
        found = _inspector_id(base / "work" / name)
        if found:
            return found
    return None


def _ensure_inspector_ids(summary: dict[str, Any]) -> dict[str, Any]:
    """Fill ids the publisher did not store. Never replace an id already chosen."""
    if "inspector_run_id" not in summary:
        summary["inspector_run_id"] = _inspector_id(summary.get("folder"))
    tests = summary.get("tests")
    if isinstance(tests, list):
        for row in tests:
            if isinstance(row, dict) and "inspector_run_id" not in row:
                row["inspector_run_id"] = _attempt_inspector_run_id(row, str(row.get("folder") or ""))
    return summary


def _expand_es2_steps(steps: set[str]) -> set[str]:
    """Public phases pull their prerequisites. Mapping and scores stay internal."""
    requested = set(steps)
    if "patient_values" in requested:
        requested.discard("patient_values")
        requested.add("mapping")
    expanded = set(requested)
    if "judge" in expanded:
        expanded.update({"reasoning", "rules", "delineation", "mapping", "scores"})
    if "reasoning" in expanded:
        expanded.update({"rules", "delineation", "mapping", "scores"})
    if "rules" in expanded:
        expanded.update({"delineation", "mapping", "scores"})
    return expanded


def _transport_route(manifest: Mapping[str, Any], use_case: str) -> dict[str, str]:
    transport = manifest.get("transport") if isinstance(manifest.get("transport"), dict) else {}
    row = transport.get(use_case) if isinstance(transport.get(use_case), dict) else {}
    return {
        "provider": str(row.get("provider") or ""),
        "base_url": str(row.get("base_url") or ""),
        "model": str(row.get("model") or ""),
    }


_GRAPHS: dict[tuple[str, int, int], Any] = {}
_KB_HASHES: dict[tuple[str, int, int], str] = {}


def _score_graph(graph_path: str, graph_root: Path | None):
    """The KB graph for scoring, read once per file state. Scoring never mutates it."""
    if not graph_path or graph_root is None:
        return None
    path = Path(graph_root) / graph_path
    try:
        info = path.stat()
    except OSError:
        return None
    if not path.is_file():
        return None
    stamp = (str(path), info.st_mtime_ns, info.st_size)
    if stamp in _GRAPHS:
        return _GRAPHS[stamp]
    try:
        import networkx as nx

        graph = nx.read_graphml(path)
    except Exception:
        return None
    if len(_GRAPHS) >= 4:
        _GRAPHS.clear()
    _GRAPHS[stamp] = graph
    return graph


def _score_index(graph_path: str, graph_root: Path | None, label_map_digest: str | None = None):
    """The scoring index of one KB: its graph and the label map written for its ``kb_hash``.

    No graph file means no ``kb_hash`` and so no label map. ``label_map_digest`` is
    the setup's: a map with any other digest is refused.
    """
    from evaluation.scoring import subtype_index_from_graph

    graph = _score_graph(graph_path, graph_root)
    kb_hash = ""
    if graph is not None and graph_root is not None:
        from app.kb_identity import kb_hash_for_graph

        path = Path(graph_root) / graph_path
        info = path.stat()
        stamp = (str(path), info.st_mtime_ns, info.st_size)
        if stamp not in _KB_HASHES:
            if len(_KB_HASHES) >= 16:
                _KB_HASHES.clear()
            _KB_HASHES[stamp] = str(kb_hash_for_graph(path))
        kb_hash = _KB_HASHES[stamp]
    return subtype_index_from_graph(graph, kb_hash, setup_label_map_digest=label_map_digest)


def _cell_status_from_stage(stage: object) -> str:
    output = stage.get("output") if isinstance(stage, dict) else {}
    output = output if isinstance(output, dict) else {}
    stage_status = str(output.get("status") or "")
    if stage_status == "complete":
        return "done"
    if stage_status == "unknown":
        return "unknown"
    if stage_status == "stopped_cost_cap" or str(output.get("stopped_reason") or "") == "cost_limit":
        return "stopped"
    return "failed"


def _newest_attempt_result(record_folder: Path) -> dict[str, Any]:
    """The latest stored attempt, including one that was not selected."""
    from ecgpipeline.store_writer import read_json

    attempts = record_folder / "attempts"
    newest: dict[str, Any] | None = None
    stamp: float | None = None
    if not attempts.is_dir():
        return {}
    for child in attempts.iterdir():
        if not child.is_dir():
            continue
        payload = read_json(child / "result.json")
        if not isinstance(payload, dict):
            continue
        modified = child.stat().st_mtime
        if stamp is None or modified >= stamp:
            stamp = modified
            newest = payload
    return newest or {}


def _list_es2_cells(
    setup: Mapping[str, Any],
    kb: str,
    kb_hash: str,
    *,
    signal_root: Path | None = None,
    uploaded_root: Path | None = None,
    graph_root: Path | None = None,
    wait_for_checks: bool = False,
) -> dict[str, Any]:
    """Cell status from selected es2 attempts. Does not read su1 or ah1 keys."""
    from app.evaluation_status import record_status

    from ecgpipeline.paths import GENERATED_ROOT
    from app.experiment_run import reload_experiment

    try:
        manifest = reload_experiment(
            GENERATED_ROOT / "evaluation_setups",
            str(setup.get("setup_digest") or ""),
            actual_kb_hash=kb_hash,
        )
    except Exception as exc:
        return {"kb": kb, "kb_hash": kb_hash, "setup_id": setup.get("setup_id"), "error": str(exc), "status": {}, "steps": []}
    status: dict[str, dict[str, str]] = {}
    notes: dict[str, dict[str, str]] = {}
    root = GENERATED_ROOT / "evaluation_setups"
    for record_id in manifest.get("cohort_record_ids") or []:
        status[str(record_id)] = {step: "none" for step in ("delineation", "mapping", "rules", "reasoning", "judge", "scores")}
    # Selected attempts are discovered by walking record indexes written for this setup.
    setup_dir = root / "by-digest" / str(manifest.get("setup_digest") or "")[:2] / str(manifest.get("setup_digest") or "")
    records = setup_dir / "records"
    if records.is_dir():
        from ecgpipeline.store_writer import read_json

        for index_path in records.glob("*/index.json"):
            index = read_json(index_path) or {}
            record_id = str(index.get("record_id") or "")
            attempt_id = str(index.get("selected_attempt") or "")
            if not record_id:
                continue
            row = status.setdefault(record_id, {})
            stages: dict[str, Any] = {}
            if attempt_id:
                payload = read_json(index_path.parent / "attempts" / attempt_id / "result.json") or {}
                stages = ((payload.get("result") or {}).get("stages") or {})
                for step, stage in stages.items():
                    row[step] = _cell_status_from_stage(stage)
            newest = _newest_attempt_result(index_path.parent)
            newest_stages = ((newest.get("result") or {}).get("stages") or {}) if isinstance(newest.get("result"), dict) else {}
            for step, stage in newest_stages.items():
                if row.get(step) not in (None, "none"):
                    continue
                row[step] = _cell_status_from_stage(stage)
            found = record_status(
                root,
                manifest,
                record_id,
                row,
                stages or newest_stages,
                signal_root=signal_root,
                uploaded_root=uploaded_root,
                graph_root=graph_root,
                wait=wait_for_checks,
            )
            if found.notes:
                notes[record_id] = found.notes
    from evaluation.plan import PAID_STEPS, STEP_IDS, STEP_LABELS

    return {
        "kb": kb,
        "kb_hash": kb_hash,
        "setup_id": manifest.get("setup_id"),
        "schema_version": "es2",
        "status": status,
        "notes": notes,
        "steps": [
            {"id": step, "label": STEP_LABELS[step], "paid": step in PAID_STEPS}
            for step in STEP_IDS
        ],
    }


def _mapping_cost_callback(run_path: Path, model: str, _progress: Any = None, context_length: int | None = None) -> Any:
    """One ``RunCostCallback`` for a mapping worker or the mapping lead."""
    from graph_building.cost import RunCostCallback

    return RunCostCallback(Path(run_path), str(model or ""), context_length=context_length, step_ledger=True)


def _ledger_cost_usd(run_dir: Path) -> float | None:
    """Ledger total from ``known_cost_usd``.

    No rows is null (the job never recorded money). A known ``$0`` is ``0.0``.
    One unknown charge makes the total null.
    """
    from app.evaluation_cost import load_rows
    from run_records.money import known_cost_usd

    return known_cost_usd(load_rows(run_dir))


def _mapping_failure_reason(artifact: Mapping[str, Any]) -> str:
    """Name the document a worker never read, or the stated value nothing extracted."""
    reasons = [str(item) for item in artifact.get("incomplete_reasons") or []]
    unread = [item.split(":", 1)[1].strip() for item in reasons if item.startswith("document_not_read:")]
    if unread:
        return "mapping failed: document not read (" + ", ".join(unread) + ")"
    return "; ".join(reasons) or str(artifact.get("lead_stopped_reason") or "")


def _fresh_mapping_kwargs(work: Any) -> dict[str, Any]:
    """Keyword arguments that give one mapping stage private caches inside its attempt folder.

    Nothing is read from the shared extraction, resolution or artifact stores and
    nothing the run writes lands in them.
    """
    from mapping.cache import MappingExtractionCache
    from mapping.resolution_cache import MappingResolutionCache

    if not work:
        raise RuntimeError("fresh patient values need the attempt work folder")
    base = Path(work)
    return {
        "cache": MappingExtractionCache(base / "extraction_cache"),
        "resolution_cache": MappingResolutionCache(base / "resolution_cache"),
        "save_artifact": False,
    }


def _cells_for_rerun(folder: str, *, kb_hash: str, setup_digest: str) -> list[dict[str, Any]]:
    """Resume a stored job. Finished cells are not forced. A changed setup is 409."""
    from app.evaluation_service import confine_evaluation_folder
    from ecgpipeline.store_writer import read_json

    path, _label = confine_evaluation_folder(folder, "runs")
    request_path = path / "request.json"
    if not request_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="this job has no stored request; start a new run",
        )
    stored = read_json(request_path) or {}
    if not isinstance(stored, dict):
        stored = {}
    if str(stored.get("kb_hash") or "") != str(kb_hash) or str(stored.get("setup_digest") or "") != str(setup_digest):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="setup or knowledge base changed since this job",
        )
    raw = stored.get("cells") if isinstance(stored.get("cells"), list) else []
    cells: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        cell = dict(item)
        cell["force"] = False
        cells.append(cell)
    return cells


_REVIEW_GATED_STEPS = {"rules", "reasoning", "judge"}


def _mapping_key_now(
    manifest: Mapping[str, Any],
    *,
    kb: str = "",
    graph_file: Path,
    signal_id: str,
    signal_root: Path,
    uploaded_root: Path,
) -> str:
    """The mapping request key the next run would use. Pure: no store read, no model call."""
    from app.mapping_service import mapping_request_key, require_mapping_version
    from app.patient_assignment import leaf_patient_nodes
    from app.patients import documents_for_signal
    from ecgpipeline.llm_settings import connection_for

    route = _transport_route(manifest, "patient_assignment")
    patient_values = _agent_row(manifest, "patient_values")
    model = str(route.get("model") or patient_values.get("model") or connection_for("patient_assignment").model)
    return mapping_request_key(
        documents_for_signal(signal_id, signal_root, uploaded_root),
        leaf_patient_nodes(graph_file),
        model=model,
        prompt_version=require_mapping_version(str(patient_values.get("version") or "")),
        graph_path=kb,
    )


def _review_skip(
    manifest: Mapping[str, Any],
    *,
    kb: str,
    graph_file: Path,
    signal_id: str,
    steps: Any,
    signal_root: Path,
    uploaded_root: Path,
) -> bool:
    """True while this record's review is open for the mapping the next run would use.

    The marker is trusted only while its mapping request key equals the current
    one. A changed document or node set is a different mapping and runs again.
    """
    from app.evaluation_review import STATE_NEEDS_REVIEW, STATE_STALE, read_marker
    from ecgpipeline.paths import GENERATED_ROOT

    if steps and not (set(steps) & _REVIEW_GATED_STEPS):
        return False
    namespace = str(manifest.get("dataset_namespace") or "")
    marker = read_marker(
        GENERATED_ROOT / "evaluation_setups",
        str(manifest.get("setup_digest") or ""),
        namespace,
        signal_id,
    )
    if str(marker.get("state") or "") not in {STATE_NEEDS_REVIEW, STATE_STALE}:
        return False
    try:
        current = _mapping_key_now(
            manifest,
            kb=kb,
            graph_file=graph_file,
            signal_id=signal_id,
            signal_root=signal_root,
            uploaded_root=uploaded_root,
        )
    except Exception:
        return False
    return bool(current) and current == str(marker.get("mapping_request_key") or "")


def _skipped_review_row(
    root: Path,
    manifest: Mapping[str, Any],
    namespace: str,
    signal_id: str,
    *,
    order: int,
) -> dict[str, Any]:
    """A result row for a record left alone because its review is open."""
    from app.evaluation_review import read_marker

    marker = read_marker(root, str(manifest.get("setup_digest") or ""), namespace, signal_id)
    state = str(marker.get("state") or "needs_review")
    reason = "stale picks" if state == "stale" else "needs review"
    outcome = {
        "status": "incomplete",
        "attempt_id": None,
        "selected": None,
        "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
        "result": {"stages": {}, "failure": reason},
    }
    row = _public_attempt_row(signal_id, outcome, order=order, folder="", manifest=manifest)
    row["review_state"] = state
    row["kb_observations"] = []
    return row


def _start_experiment_job(
    cells: list[dict[str, Any]],
    *,
    setup: Mapping[str, Any],
    kb: str,
    kb_hash: str,
    requested_delineator: str | None,
    cost_limit_usd: float | None,
    graph_root: Path,
    signal_root: Path,
    uploaded_root: Path,
    rerun_of: str | None = None,
    answers: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a confirmed es2 setup under the manifest models and one numeric budget."""
    from ecgpipeline.llm_settings import override_use_case_models
    from ecgpipeline.paths import GENERATED_ROOT
    from ecgpipeline.signal_ids import parse_signal_id
    from app.evaluation_cost import job_budget
    from app.experiment_run import ExperimentRunError, reload_experiment, run_record
    if rerun_of:
        cells = _cells_for_rerun(
            rerun_of,
            kb_hash=kb_hash,
            setup_digest=str(setup.get("setup_digest") or ""),
        )
    confirmed_strategy = str((setup.get("delineator") or {}).get("strategy") or "")
    answers_key = ""
    if answers and answers.get("values"):
        from app.rerun_answers import requested_digest

        answers_key = requested_digest(answers["values"], bool(answers.get("override_mapped")))
    if requested_delineator:
        requested = evaluation_delineator_strategy(requested_delineator)
        if requested != confirmed_strategy:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="delineator is fixed by the confirmed setup",
            )
    try:
        manifest = reload_experiment(
            GENERATED_ROOT / "evaluation_setups",
            str(setup.get("setup_digest") or ""),
            actual_kb_hash=kb_hash,
        )
    except ExperimentRunError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    by_signal: dict[str, set[str]] = {}
    forced_steps: dict[str, set[str]] = {}
    fresh_signals: set[str] = set()
    for cell in cells:
        signal_id = str(cell.get("signal_id") or "")
        step = str(cell.get("step") or "")
        if not signal_id:
            continue
        by_signal.setdefault(signal_id, set())
        if step:
            normalized = "mapping" if step == "patient_values" else step
            by_signal[signal_id].add(normalized)
            if cell.get("force"):
                forced_steps.setdefault(signal_id, set()).add(normalized)
        if cell.get("fresh_patient_values"):
            # Rules-only determinism re-run: the mapping stage is recomputed against
            # private caches and the rules cell is not reused from an earlier attempt.
            fresh_signals.add(signal_id)
            forced_steps.setdefault(signal_id, set()).update({"mapping", "rules"})
        if cell.get("fresh_reasoning"):
            # Bypass the reasoning-result cache so a repeat really re-runs the lead.
            forced_steps.setdefault(signal_id, set()).add("reasoning")
    for signal_id, chosen in list(by_signal.items()):
        by_signal[signal_id] = _expand_es2_steps(chosen)
    results = []
    root = GENERATED_ROOT / "evaluation_setups"
    from app.graph_service import validate_graph_path

    global _ACTIVE_JOB
    with _JOB_LOCK:
        if _ACTIVE_JOB is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="an evaluation job is already running",
            )
        _ACTIVE_JOB = {"status": "running", "kb_hash": kb_hash, "schema_version": "es2"}
    try:
        graph_file = validate_graph_path(kb, graph_root)
        scripts = _scripts_hash(graph_file)
        import uuid

        job_id = uuid.uuid4().hex
        run_dir = root / "runs" / job_id
        run_dir.mkdir(parents=True, exist_ok=True)
        from ecgpipeline.atomic_io import replace_text

        replace_text(
            run_dir / "request.json",
            json.dumps(
                {
                    "cells": cells,
                    "expanded": {signal: sorted(steps) for signal, steps in by_signal.items()},
                    "cost_limit_usd": cost_limit_usd,
                    "kb_hash": kb_hash,
                    "setup_digest": str(manifest.get("setup_digest") or ""),
                    "rerun_of": rerun_of,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )
        from run_records.manifest import finalize_manifest, start_manifest

        start_manifest(
            run_dir,
            kind="evaluation_job",
            run_id=job_id,
            metadata={
                "setup_id": str(manifest.get("setup_id") or ""),
                "setup_digest": str(manifest.get("setup_digest") or ""),
                "kb_hash": kb_hash,
                "mode": str(manifest.get("mode") or ""),
                "record_count": len(by_signal),
            },
        )
        job_status = "interrupted"
        record_statuses: list[str] = []
        route_token = _FROZEN_TRANSPORT.set(dict(manifest.get("transport") or {}))
        try:
            with override_use_case_models(_use_case_models(manifest)):
                with job_budget(cost_limit_usd, run_path=run_dir, configured_max_concurrency=16) as budget:
                    from app.evaluation_cost import note_open_budget, resolve_cost_limit

                    note_open_budget(
                        run_dir,
                        budget,
                        source=resolve_cost_limit(requested=cost_limit_usd).source,
                        phase="job",
                    )
                    for signal_id, steps in by_signal.items():
                        sid = parse_signal_id(signal_id)
                        waveform, fs, leads = _signal_identity(signal_id, signal_root, uploaded_root)
                        namespace = str(manifest.get("dataset_namespace") or sid.group)
                        if namespace != sid.group:
                            raise HTTPException(
                                status_code=status.HTTP_409_CONFLICT,
                                detail=f"record {signal_id} is not in dataset {namespace}",
                            )
                        label_fp = _label_fingerprint(signal_id, signal_root, uploaded_root)
                        from symptom_detection.signal_eval import agent_labels_digest_for

                        labels_digest = agent_labels_digest_for(signal_id, signal_root, uploaded_root)
                        # STA-291: the expert arm keys on the fiducials of this job's own
                        # label.json. A record whose fiducials cannot be loaded fails alone.
                        expert_block: dict[str, Any] | None = None
                        expert_hash: str | None = None
                        expert_error: ExpertFiducialsError | None = None
                        if confirmed_strategy in GROUND_TRUTH_DELINEATORS:
                            expert_label = _label_path(signal_id, signal_root, uploaded_root)
                            try:
                                if expert_label is None:
                                    raise ExpertFiducialsError("label.json is missing")
                                expert_block, expert_hash = expert_fiducials(expert_label.parent)
                            except ExpertFiducialsError as exc:
                                expert_error = exc

                        def produce_mapping(signal_id: str = signal_id, **kwargs: Any) -> dict[str, Any]:
                            from app.mapping_service import (
                                app_mapping_budget,
                                require_mapping_version,
                                run_patient_mapping,
                            )
                            from app.patient_assignment import leaf_patient_nodes
                            from app.patients import documents_for_signal
                            from ecgpipeline.llm_settings import connection_for

                            nodes = leaf_patient_nodes(graph_file)
                            documents = documents_for_signal(signal_id, signal_root, uploaded_root)
                            route = _transport_route(manifest, "patient_assignment")
                            patient_values = _agent_row(manifest, "patient_values")
                            model = str(route.get("model") or patient_values.get("model") or connection_for("patient_assignment").model)
                            # The pin is the agent name and the prompt version. A missing
                            # package refuses here, before run_patient_mapping can call a model.
                            pinned_mapping = require_mapping_version(str(patient_values.get("version") or ""))
                            fresh_mapping_kwargs: dict[str, Any] = {}
                            if signal_id in fresh_signals:
                                fresh_mapping_kwargs = _fresh_mapping_kwargs(kwargs.get("work"))
                            with app_mapping_budget(signal_id):
                                artifact = run_patient_mapping(
                                    documents,
                                    nodes,
                                    model=model,
                                    graph_path=kb,
                                    signal_id=signal_id,
                                    publish=False,
                                    execution_profile=str(manifest.get("execution_profile") or "standard"),
                                    run_root=Path(kwargs["work"]) if kwargs.get("work") else None,
                                    force=bool(kwargs.get("force")),
                                    provider=str(route.get("provider") or ""),
                                    base_url=str(route.get("base_url") or ""),
                                    cost_callback_factory=_mapping_cost_callback,
                                    prompt_version=pinned_mapping,
                                    **fresh_mapping_kwargs,
                                )
                            if artifact.get("status") != "complete" and not artifact.get("reason"):
                                artifact["reason"] = _mapping_failure_reason(artifact) or "mapping incomplete"
                            spend = artifact.get("new_spend") if isinstance(artifact.get("new_spend"), dict) else {}
                            artifact["usage"] = {
                                "usd": spend.get("usd"),
                                "calls": spend.get("calls"),
                                "usd_known": bool(spend.get("usd_known")),
                            }
                            return artifact

                        def review_mapping(signal_id: str = signal_id, **kwargs: Any) -> dict[str, Any]:
                            """Publish this record's blind review and report its state. No model call."""
                            from app.evaluation_review import publish_for_record
                            from app.patient_assignment import leaf_patient_nodes
                            from mapping.kb import prepare_mapping_nodes

                            artifact = kwargs["mapping_artifact"]
                            prepared = prepare_mapping_nodes(list(leaf_patient_nodes(graph_file)), None)
                            return publish_for_record(
                                namespace,
                                signal_id,
                                artifact,
                                prepared,
                                [dict(item) for item in artifact.get("documents") or [] if isinstance(item, dict)],
                                graph_path=kb,
                            )

                        def produce_rules(signal_id: str = signal_id, **kwargs: Any) -> dict[str, Any]:
                            payload = compute_rules(
                                kb=kb,
                                signal_id=signal_id,
                                graph_root=graph_root,
                                signal_root=signal_root,
                                uploaded_root=uploaded_root,
                                strategy=confirmed_strategy,
                                setup=manifest,
                                mapping_work=kwargs.get("mapping_work"),
                                selected_delineation=kwargs.get("selected_delineation"),
                                mapping_artifact=kwargs.get("mapping_artifact"),
                                answers=answers,
                            )
                            spend = (payload.get("mapping_artifact") or {}).get("new_spend")
                            if isinstance(spend, dict):
                                payload["usage"] = spend
                            elif "usage" not in payload:
                                payload["usage"] = {"usd": 0.0, "calls": 0, "usd_known": True}
                            return payload

                        def produce_reasoning(signal_id: str = signal_id, **kwargs: Any) -> dict[str, Any]:
                            from app.evaluation_cost import current_budget, current_sink, load_rows, usage_since

                            budget = current_budget()
                            if budget is None or budget.limit_usd is None:
                                return {"status": "incomplete", "incomplete": True, "reason": "needs a cost limit", "usage": {"usd": None, "calls": None, "usd_known": False}}
                            if float(budget.limit_usd) <= 0:
                                return {"status": "incomplete", "incomplete": True, "reason": "cost limit 0", "usage": {"usd": 0.0, "calls": 0, "usd_known": True}}
                            sink = current_sink()
                            before = len(load_rows(sink)) if sink is not None else 0
                            try:
                                payload = compute_reasoning(
                                    kb=kb,
                                    signal_id=signal_id,
                                    graph_root=graph_root,
                                    signal_root=signal_root,
                                    uploaded_root=uploaded_root,
                                    strategy=confirmed_strategy,
                                    agent_name=_agent_row(manifest, "reasoning")["version"],
                                    setup=manifest,
                                    reasoning_work=kwargs.get("reasoning_work"),
                                    documents=kwargs.get("documents"),
                                    mapping_bundle=kwargs.get("mapping_bundle"),
                                    patient_values=kwargs.get("patient_values"),
                                    selected_delineation=kwargs.get("selected_delineation"),
                                )
                            except Exception as exc:
                                from app.evaluation_cost import CostLimitReached, PriceUnknown

                                usage = usage_since(sink, before) if sink is not None else {"usd": None, "calls": None, "usd_known": False}
                                if isinstance(exc, CostLimitReached):
                                    message = str(exc)
                                    if isinstance(exc, PriceUnknown):
                                        return {"status": "incomplete", "incomplete": True, "reason": "price unknown: cannot reserve", "usage": usage}
                                    if message in {"needs a cost limit", "cost limit 0"}:
                                        return {"status": "incomplete", "incomplete": True, "reason": message, "usage": usage}
                                    return {
                                        "status": "stopped_cost_cap",
                                        "incomplete": True,
                                        "reason": "stopped: cost cap reached",
                                        "stopped_reason": "cost_limit",
                                        "usage": usage,
                                    }
                                try:
                                    exc.usage = usage  # type: ignore[attr-defined]
                                except Exception:
                                    pass
                                raise
                            if not isinstance(payload, dict):
                                return {"status": "incomplete", "incomplete": True, "usage": {"usd": None, "calls": None, "usd_known": False}}
                            payload["usage"] = usage_since(sink, before) if sink is not None else {"usd": None, "calls": None, "usd_known": False}
                            return payload

                        def produce_score(signal_id: str = signal_id, **kwargs: Any) -> dict[str, Any]:
                            rules_output = kwargs.get("rules_output") if isinstance(kwargs.get("rules_output"), dict) else {}
                            from ecgpipeline import step_records

                            score_work = kwargs.get("work")
                            steps_for = step_records.code_step(score_work, "finalize_scores", signal_id=signal_id) if score_work else nullcontext({})
                            with steps_for as finalized:
                                scored = score_from_label_file(
                                    _label_path(signal_id, signal_root, uploaded_root),
                                    rules_output,
                                    reasoning_output=kwargs.get("reasoning_output") if isinstance(kwargs.get("reasoning_output"), dict) else None,
                                    graph_path=str(kwargs.get("graph_path") or kb),
                                    graph_root=graph_root,
                                    label_map_digest=str(manifest.get("label_map_digest") or ""),
                                )
                                finalized["score_status"] = scored.get("status") if isinstance(scored, dict) else None
                                return scored

                        def produce_delineation(signal_id: str = signal_id, **kwargs: Any) -> dict[str, Any]:
                            delineated = delineate_to_cache(
                                manifest=manifest,
                                strategy=confirmed_strategy,
                                signal_id=signal_id,
                                signal_root=signal_root,
                                uploaded_root=uploaded_root,
                                waveform=str(waveform),
                                fs=fs,
                                leads=leads,
                                expert_block=expert_block,
                                expert_hash=expert_hash,
                                keyed_expert_hash=(kwargs.get("dependencies") or {}).get("expert_fiducial_hash"),
                                fresh_cache=bool(kwargs.get("force")),
                            )
                            from ecgpipeline import step_records

                            step_records.set_cache_hit(bool(delineated.window_cache_hit) and not kwargs.get("force"))
                            if delineated.early is not None:
                                return delineated.early
                            return wrap_delineation_output(delineated, manifest, confirmed_strategy)

                        def produce_judge(**kwargs: Any) -> dict[str, Any]:
                            work = kwargs.get("work")
                            if not work:
                                return {
                                    "status": "incomplete",
                                    "incomplete": True,
                                    "reason": "judge requires the attempt work root",
                                    "usage": {"usd": None, "calls": None, "usd_known": False},
                                }
                            from ecgpipeline import step_records

                            with step_records.code_step(Path(work), "judge", signal_id=signal_id) as judged:
                                verdicts = judge_selected_reasoning(
                                    signal_id=signal_id,
                                    reasoning_output=kwargs.get("reasoning_output"),
                                    manifest=manifest,
                                    work=Path(work),
                                    graph_root=graph_root,
                                )
                                judged["judge_status"] = verdicts.get("status") if isinstance(verdicts, dict) else None
                                return verdicts

                        if _review_skip(
                            manifest,
                            kb=kb,
                            graph_file=graph_file,
                            signal_id=signal_id,
                            steps=steps,
                            signal_root=signal_root,
                            uploaded_root=uploaded_root,
                        ):
                            skipped = _skipped_review_row(
                                root, manifest, namespace, signal_id, order=len(results)
                            )
                            record_statuses.append("incomplete")
                            results.append(skipped)
                            continue
                        try:
                            outcome = run_record(
                                root,
                                manifest,
                                dataset_namespace=namespace,
                                record_id=signal_id,
                                actual_kb_hash=kb_hash,
                                waveform_digest=str(waveform),
                                fs=fs,
                                lead_order=leads,
                                produce_delineation=produce_delineation,
                                produce_mapping=produce_mapping,
                                produce_rules=produce_rules,
                                produce_reasoning=produce_reasoning if (manifest.get("mode") == "reasoning" or "reasoning" in steps) else None,
                                produce_judge=produce_judge if "judge" in steps else None,
                                produce_score=produce_score if "scores" in steps else None,
                                review_mapping=review_mapping,
                                scripts_hash=scripts,
                                label_fingerprint=label_fp or "",
                                labels_digest=labels_digest,
                                expert_fiducial_hash=expert_hash,
                                expert_fiducial_error=expert_error,
                            force_stages=sorted(forced_steps.get(signal_id) or []),
                            fresh_patient_values=signal_id in fresh_signals,
                            answers_digest=answers_key,
                            requested_stages=sorted(steps) if steps else None,
                            job_run_dir=run_dir,
                            )
                            record_statuses.append(str(outcome.get("status") or ""))
                        except ExperimentRunError as exc:
                            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
                        from evaluation.attempt_store import record_dir

                        attempt_folder = record_dir(
                            root,
                            str(manifest.get("setup_digest") or ""),
                            dataset_namespace=namespace,
                            record_id=signal_id,
                        ) / "attempts" / str(outcome.get("attempt_id") or "")
                        row = _public_attempt_row(
                            signal_id,
                            outcome,
                            order=len(results),
                            folder=str(attempt_folder),
                            manifest=manifest,
                        )
                        row["kb_observations"] = _kb_observations(
                            attempt_folder,
                            signal_id,
                            signal_root,
                            uploaded_root,
                            str(manifest.get("kb_locator") or kb),
                            graph_root,
                            failed=str(outcome.get("status") or "") != "complete",
                            label_map_digest=str(manifest.get("label_map_digest") or ""),
                        )
                        results.append(row)
                    published = _publish_public_run(
                        results,
                        manifest,
                        kb=kb,
                        kb_hash=kb_hash,
                        run_dir=run_dir,
                        graph_root=graph_root,
                    )
                    if record_statuses and all(item == "complete" for item in record_statuses):
                        job_status = "completed"
                    elif any(item == "stopped_cost_cap" for item in record_statuses):
                        job_status = "stopped_cost_cap"
                    else:
                        job_status = "incomplete"
                    return published
        finally:
            try:
                finalize_manifest(
                    run_dir,
                    status=job_status,
                    cost_usd=_ledger_cost_usd(run_dir),
                )
            except Exception:
                pass
            _FROZEN_TRANSPORT.reset(route_token)
    finally:
        with _JOB_LOCK:
            _ACTIVE_JOB = None


def _summed_usage(rows: list[Mapping[str, Any]]) -> tuple[float, bool]:
    """Attempt usage for the public cost. Unknown stays unknown."""
    total = 0.0
    for row in rows:
        usage = row.get("usage") if isinstance(row.get("usage"), Mapping) else None
        if not isinstance(usage, Mapping) or usage.get("usd_known") is False or usage.get("usd") is None:
            return 0.0, False
        total += float(usage.get("usd") or 0.0)
    return round(total, 8), True


def _rendered_report(reasoning_output: Mapping[str, Any]) -> str:
    """The report the viewer already has, not a stringified structured fallback."""
    log = reasoning_output.get("log")
    if isinstance(log, Mapping):
        blocks = log.get("report")
        if isinstance(blocks, list):
            parts = [
                str(block.get("markdown") or "")
                for block in blocks
                if isinstance(block, Mapping) and str(block.get("type") or "") == "text"
            ]
            text = "\n".join(part for part in parts if part)
            if text:
                return text
    report = reasoning_output.get("report")
    if isinstance(report, str) and report.strip():
        return report
    if isinstance(report, Mapping):
        text = str(report.get("markdown") or report.get("text") or "").strip()
        if text:
            return text
    return ""


def _judgment_failed(judged: Mapping[str, Any]) -> bool:
    """A required judgment failed. A null dimension on its own is not a failure."""
    for row in judged.get("tests") or []:
        if not isinstance(row, Mapping):
            continue
        if str(row.get("completeness_status") or "") == "unscored":
            return True
        try:
            if int(row.get("unscored_steps") or 0) > 0:
                return True
        except (TypeError, ValueError):
            return True
    return False


def judge_selected_reasoning(
    *,
    signal_id: str,
    reasoning_output: Any,
    manifest: Mapping[str, Any],
    work: Path,
    graph_root: Path | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Judge the selected trace and the rendered report. Nothing is invented."""
    from app.evaluation_cost import current_budget, current_sink, usage_since
    from app.evaluation_service import test_dir_name
    from app.reasoning_judge import run_reasoning_judge
    from app.reasoning_trace import RUN_LOG_NAME
    from ecgpipeline.atomic_io import replace_text
    from graph_building.cost import CostLimitReached

    def _usage(before: int) -> dict[str, Any]:
        sink = current_sink()
        if sink is None:
            return {"usd": None, "calls": None, "usd_known": False}
        return usage_since(sink, before)

    if not isinstance(reasoning_output, Mapping) or str(reasoning_output.get("status") or "complete") == "incomplete":
        return {
            "status": "incomplete",
            "incomplete": True,
            "reason": "judge requires a selected reasoning artifact",
            "usage": {"usd": None, "calls": None, "usd_known": False},
        }
    trace = reasoning_output.get("trace")
    report_text = _rendered_report(reasoning_output)
    if not isinstance(trace, list) or not trace or not report_text:
        return {
            "status": "incomplete",
            "incomplete": True,
            "reason": "selected reasoning has no original trace and rendered report",
            "usage": {"usd": None, "calls": None, "usd_known": False},
        }
    agents = manifest.get("agents") if isinstance(manifest.get("agents"), dict) else {}
    judge_row = agents.get("judge") if isinstance(agents.get("judge"), dict) else {}
    reason_row = agents.get("reasoning") if isinstance(agents.get("reasoning"), dict) else {}
    judge_model = str(_transport_route(manifest, "reasoning_judge").get("model") or judge_row.get("model") or "")
    reasoning_model = str(_transport_route(manifest, "diagnosis_reasoning").get("model") or reason_row.get("model") or "")
    test_id = test_dir_name(signal_id)
    folder = Path(work)
    test_dir = folder / "tests" / test_id
    test_dir.mkdir(parents=True, exist_ok=True)
    replace_text(folder / "evaluation.json", json.dumps({
        "kb": str(manifest.get("kb_locator") or ""),
        "tests": [{"id": test_id, "signal_id": signal_id, "set": _record_set(manifest, signal_id)}],
        "metadata": {"model": reasoning_model},
    }, indent=2) + "\n")
    replace_text(test_dir / "reasoning.json", json.dumps({
        "model": reasoning_model,
        "result": dict(reasoning_output),
    }, indent=2) + "\n")
    replace_text(test_dir / "report.json", json.dumps({"report": report_text}, indent=2) + "\n")
    lines = [json.dumps(item, ensure_ascii=False) for item in trace if isinstance(item, dict)]
    replace_text(test_dir / RUN_LOG_NAME, ("\n".join(lines) + "\n") if lines else "")
    budget = current_budget()
    limit = None if budget is None else budget.limit_usd
    sink = current_sink()
    before = 0
    if sink is not None:
        from app.evaluation_cost import load_rows

        before = len(load_rows(sink))
    if client is None:
        client = JUDGE_CLIENT.get()
    try:
        from app.reasoning_judge import judge_run_scope

        with judge_run_scope(folder):
            judged = run_reasoning_judge(
                folder.name,
                tests=[test_id],
                evaluation_root_path=folder.parent,
                cost_limit_usd=limit,
                client=client,
                judge_model=judge_model,
                reasoning_model=reasoning_model,
                graph_root=graph_root,
            )
    except CostLimitReached as exc:
        from app.evaluation_cost import PriceUnknown

        message = str(exc)
        if isinstance(exc, PriceUnknown):
            return {
                "status": "incomplete",
                "incomplete": True,
                "reason": "price unknown: cannot reserve",
                "model": judge_model,
            }
        if message in {"needs a cost limit", "cost limit 0"}:
            return {
                "status": "stopped_cost_cap",
                "incomplete": True,
                "reason": message,
                "stopped_reason": "cost_limit",
                "model": judge_model,
            }
        return {
            "status": "stopped_cost_cap",
            "incomplete": True,
            "reason": "stopped: cost cap reached",
            "stopped_reason": "cost_limit",
            "model": judge_model,
            "usage": _usage(before),
        }
    except Exception as exc:
        return {
            "status": "incomplete",
            "incomplete": True,
            "reason": str(exc),
            "model": judge_model,
            "usage": _usage(before),
        }
    stopped = bool(((judged.get("budget") or {}) if isinstance(judged, dict) else {}).get("stopped"))
    usage = _usage(before)
    if usage.get("usd") is None and isinstance(judged, dict):
        cost = judged.get("cost") if isinstance(judged.get("cost"), dict) else {}
        if cost.get("usd") is not None:
            usage = {"usd": cost.get("usd"), "calls": cost.get("calls"), "usd_known": True}
    if stopped:
        from app.evaluation_cost import current_budget

        budget = current_budget()
        limit = None if budget is None else budget.limit_usd
        if limit is None:
            reason = "needs a cost limit"
        elif float(limit) <= 0:
            reason = "cost limit 0"
        else:
            reason = "stopped: cost cap reached"
        return {
            "status": "stopped_cost_cap",
            "incomplete": True,
            "reason": reason,
            "stopped_reason": "cost_limit",
            "model": judge_model,
            "judge": judged,
            "usage": usage,
        }
    if str(judged.get("status") or "") == "incomplete" or _judgment_failed(judged):
        return {
            "status": "incomplete",
            "incomplete": True,
            "reason": "required judgment was not scored",
            "model": judge_model,
            "judge": judged,
            "usage": usage,
        }
    return {
        "status": "complete",
        "model": judge_model,
        "judge": judged,
        "usage": usage,
    }


def _kb_observations(
    attempt_folder: Path,
    signal_id: str,
    signal_root: Path,
    uploaded_root: Path,
    kb: str,
    graph_root: Path | None,
    *,
    failed: bool = False,
    label_map_digest: str | None = None,
) -> list[dict[str, Any]]:
    """Rules-only observations for the KB-quality table. No model call."""
    from ecgpipeline.store_writer import read_json
    from evaluation.diagnosis_metrics import observations_from_rules

    stored = read_json(attempt_folder / "result.json") or {}
    rules = ((stored.get("result") or {}).get("stages") or {}).get("rules") if isinstance(stored, dict) else None
    output = rules.get("output") if isinstance(rules, dict) else None
    path = _label_path(signal_id, signal_root, uploaded_root)
    labels: list[dict[str, Any]] = []
    dataset = ""
    if path is not None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = None
        if isinstance(raw, dict) and isinstance(raw.get("diagnoses"), list):
            labels = [item for item in raw["diagnoses"] if isinstance(item, dict)]
            dataset = str(raw.get("dataset") or "")
    if not labels:
        return []
    index = _score_index(kb, graph_root, label_map_digest)
    if index.needs_label_map(dataset) and index.label_map is None:
        # The row's score says why; the KB-quality section reports the same status.
        return []
    return observations_from_rules(
        output if isinstance(output, dict) else None,
        labels,
        index,
        record_id=signal_id,
        dataset=dataset,
        failed=failed or not isinstance(output, dict),
    )


def publish_arm_comparison(root: Path, setups: list[Mapping[str, Any]], *, run_dir: Path) -> dict[str, Any]:
    """Public summary of per-diagnosis agreement from selected attempts."""
    from ecgpipeline.store_writer import write_json
    from evaluation.arm_agreement import compare_selected_arms

    compared = compare_selected_arms(root, setups)
    refusal = compared.get("refusal") if isinstance(compared.get("refusal"), dict) else None
    records: list[str] = []
    for spec in setups:
        for record in spec.get("cohort_record_ids") or []:
            if str(record) not in records:
                records.append(str(record))
    tests = [
        {
            "id": record,
            "signal_id": record,
            "set": "tune",
            "order": index,
            "status": "complete",
            "free": {"verdict": None},
        }
        for index, record in enumerate(records)
    ]
    summary = {
        "schema_version": "es2",
        "kind": "comparison",
        "folder": str(run_dir),
        "kb": str((setups[0].get("kb_locator") if setups else "") or ""),
        "kb_hash": _comparison_kb_hash(*setups),
        "status": (
            "refused" if compared.get("status") == "refused"
            else "done" if compared.get("status") == "compared"
            else "incomplete"
        ),
        "tests": tests,
        "totals": {
            "tests": len(tests),
            "agreement_by_diagnosis": compared.get("rows") or [],
            "attempt_ids": compared.get("attempt_ids") or {},
            "incomplete": compared.get("incomplete") or 0,
            "stopped": compared.get("stopped") or 0,
            "stopped_note": compared.get("stopped_note") or "",
            "delineator_identity_refusal": refusal,
            "reason": compared.get("reason") or "",
            "flags": list(compared.get("flags") or []),
        },
        "setups": [
            {
                "setup_id": spec.get("setup_id"),
                "arm": spec.get("arm") or ((spec.get("delineator") or {}).get("strategy") if isinstance(spec.get("delineator"), dict) else ""),
                "mode": spec.get("mode"),
                "attempt_ids": (compared.get("attempt_ids") or {}).get(str(spec.get("setup_id") or ""), {}),
            }
            for spec in setups
        ],
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "evaluation.json", summary)
    return summary


def publish_kb_comparison(left: Mapping[str, Any], right: Mapping[str, Any], *, run_dir: Path) -> dict[str, Any]:
    """Public summary of a two-KB delta, or a refusal."""
    from ecgpipeline.store_writer import write_json
    from evaluation.diagnosis_metrics import compare_kb

    compared = compare_kb(left, right)
    summary = {
        "schema_version": "es2",
        "kind": "comparison",
        "folder": str(run_dir),
        "kb": str(left.get("kb") or ""),
        "kb_hash": _comparison_kb_hash(left, right),
        "status": "done" if compared.get("status") == "compared" else "refused",
        "tests": list(left.get("tests") or []),
        "totals": {"tests": len(left.get("tests") or []), "kb_delta": compared},
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "evaluation.json", summary)
    return summary


def _setup_from_id(setup_id: str) -> dict[str, Any]:
    from ecgpipeline.paths import GENERATED_ROOT
    from ecgpipeline.store_writer import read_json
    from evaluation.attempt_store import locate_setup

    text = str(setup_id or "").strip()
    digest = text[4:] if text.startswith("es2-") else text
    root = GENERATED_ROOT / "evaluation_setups"
    folder = locate_setup(root, digest)
    if folder is None:
        raise ValueError(f"setup {text} is not confirmed")
    payload = read_json(folder / "setup.json")
    if not isinstance(payload, dict):
        raise ValueError(f"setup {text} is not confirmed")
    return payload


def _summary_from_folder(folder: str) -> dict[str, Any]:
    from app.evaluation_status import rescored_run
    from app.evaluation_service import confine_evaluation_folder
    from ecgpipeline.store_writer import read_json

    path, _label = confine_evaluation_folder(folder, "read")
    payload = read_json(path / "evaluation.json")
    if not isinstance(payload, dict):
        raise ValueError(f"evaluation {folder} is missing")
    # A new comparison compares what the current labels score, not the stored totals.
    shown = rescored_run(payload, path)
    unavailable = (shown.get("totals") or {}).get("unavailable") if isinstance(shown.get("totals"), dict) else None
    if unavailable:
        raise ValueError(f"evaluation {folder} cannot be compared: {unavailable}")
    return shown


def _refuse_foreign_summary(path: Path) -> None:
    """A comparison may replace another comparison. It may not replace a run."""
    if not path.is_file():
        return
    from ecgpipeline.store_writer import read_json

    try:
        payload = read_json(path) or {}
    except Exception as exc:
        raise ValueError("refusing to overwrite a non-comparison evaluation") from exc
    if str(payload.get("kind") or "") != "comparison":
        raise ValueError("refusing to overwrite a non-comparison evaluation")


def comparison_output_dir(folder: str) -> Path:
    """Resolve a comparison under ``evaluation_root/comparisons``.

    The name is confined once with WRITE. The overwrite check then opens
    ``EVAL_DATA/<name>`` through JUDGE, and the destination through WRITE.
    """
    from app.evaluation_service import confine_evaluation_folder

    dest, _label = confine_evaluation_folder(folder, "write")
    named, _named = confine_evaluation_folder(folder, "judge")
    _refuse_foreign_summary(named / "evaluation.json")
    _refuse_foreign_summary(dest / "evaluation.json")
    return dest


def compare_arms_public(setup_ids: list[str], out_dir: str) -> dict[str, Any]:
    """CLI and HTTP entry for arm agreement. The folder is what show reads."""
    from ecgpipeline.paths import GENERATED_ROOT

    dest = comparison_output_dir(out_dir)
    setups = [_setup_from_id(item) for item in setup_ids if str(item).strip()]
    if len(setups) < 2:
        raise ValueError("compare-arms needs two confirmed setups")
    return publish_arm_comparison(GENERATED_ROOT / "evaluation_setups", setups, run_dir=dest)


def compare_kb_public(left_folder: str, right_folder: str, out_dir: str) -> dict[str, Any]:
    """CLI and HTTP entry for a two-evaluation KB comparison."""
    dest = comparison_output_dir(out_dir)
    return publish_kb_comparison(_summary_from_folder(left_folder), _summary_from_folder(right_folder), run_dir=dest)


def _evaluation_reasoning_run_id(reasoning_output: Mapping[str, Any]) -> str | None:
    """Inspector id of the reasoning run behind a stage output, if it is still on disk."""
    from app.inspector_service import run_id_for_path

    run_id = run_id_for_path(str(reasoning_output.get("id") or ""))
    return run_id if run_id and run_id.startswith("evaluation:") else None


def _run_totals(
    tests: list[dict[str, Any]],
    *,
    run_dir: Path,
    index: Any,
) -> tuple[dict[str, Any], str]:
    """Totals and shown status of one run from its rows. The one builder: publishing
    and the read-time re-score both call it, so they cannot drift apart."""
    from app.evaluation_service import _totals

    def _rules_finished(row: Mapping[str, Any]) -> bool:
        cells = row.get("cells") if isinstance(row.get("cells"), dict) else {}
        rules = cells.get("rules") if isinstance(cells, dict) else None
        return isinstance(rules, dict) and rules.get("status") == "done"

    eligible = []
    for row in tests:
        if row.get("answered") is True:
            # A doctor-answered rerun is never model recall: counted below, not scored.
            continue
        free = row.get("free") if isinstance(row.get("free"), dict) else {}
        scored = free.get("verdict") in {"pass", "fail", "not_evaluable"}
        stopped = str(row.get("status") or "") == "stopped_cost_cap"
        if not scored:
            continue
        if stopped and not _rules_finished(row):
            continue
        eligible.append({
            "public": {
                "set": row.get("set") or "tune",
                "free": free,
                "reasoning": row.get("reasoning"),
            }
        })
    unknown = sum(
        1 for row in tests
        if row.get("answered") is not True
        and str(row.get("status") or "") != "stopped_cost_cap"
        and (row.get("free") or {}).get("verdict") not in {"pass", "fail", "not_evaluable"}
    )
    spent, known = _summed_usage(tests)
    totals = _totals(eligible, None if not known else spent, index)
    totals["label_map"] = {
        "status": index.label_map_status,
        "digest": index.label_map.digest if index.label_map is not None else "",
    }
    totals["unknown"] = unknown
    totals["answered_excluded"] = [str(row.get("signal_id") or "") for row in tests if row.get("answered") is True]
    totals["stopped"] = sum(1 for row in tests if str(row.get("status") or "") == "stopped_cost_cap")
    complete_rows = [row for row in tests if str(row.get("status") or "") == "complete"]
    fresh_spend = 0.0
    fresh_count = 0
    reused_count = 0
    for row in complete_rows:
        usage = row.get("usage") if isinstance(row.get("usage"), dict) else {}
        # Unknown calls are not a reuse. A paid stage that lost its usage
        # must not be reported as a $0 cache hit.
        if usage.get("usd_known") is False or usage.get("calls") is None:
            continue
        calls = int(usage.get("calls") or 0)
        if calls == 0:
            reused_count += 1
            continue
        fresh_count += 1
        usd = usage.get("usd")
        if isinstance(usd, (int, float)):
            fresh_spend += float(usd)
    totals["completed"] = len(complete_rows)
    totals["total"] = len(tests)
    from app.evaluation_cost import load_rows
    from run_records.money import sum_row_cost_usd

    totals["spent_usd"] = sum_row_cost_usd(load_rows(run_dir))
    totals["avg_usd_per_fresh_test"] = round(fresh_spend / fresh_count, 8) if fresh_count else "n/a"
    totals["reused_note"] = f"{reused_count} reused at $0"
    row_statuses = [str(row.get("status") or "") for row in tests]
    if tests and all(item == "complete" for item in row_statuses):
        shown_status = "done"
    elif any(item == "stopped_cost_cap" for item in row_statuses):
        shown_status = "stopped_cost_cap"
    else:
        shown_status = "incomplete"
    observations = [
        item for row in tests if row.get("answered") is not True for item in (row.get("kb_observations") or [])
    ]
    if observations:
        from evaluation.diagnosis_metrics import table

        totals["kb_quality"] = table(
            observations,
            include_rows=False,
            label_map_digest=index.label_map.digest if index.label_map is not None else "",
        )
    else:
        refused = next(
            (
                str((row.get("free") or {}).get("reason"))
                for row in tests
                if is_unavailable_reason((row.get("free") or {}).get("reason"))
            ),
            None,
        )
        if refused is not None:
            from evaluation.diagnosis_metrics import unavailable_table

            totals["kb_quality"] = unavailable_table(refused)
    return totals, shown_status


def _publish_public_run(
    results: list[dict[str, Any]],
    manifest: Mapping[str, Any],
    *,
    kb: str,
    kb_hash: str,
    run_dir: Path,
    graph_root: Path | None = None,
) -> dict[str, Any]:
    """The one public summary the HTTP routes and the CLI already display."""
    from app.evaluation_service import _summary_text, test_dir_name
    from app.reasoning_trace import RUN_LOG_NAME
    from ecgpipeline.atomic_io import replace_text
    from ecgpipeline.store_writer import read_json, write_json

    run_dir.mkdir(parents=True, exist_ok=True)
    tests = []
    for index, row in enumerate(results):
        item = dict(row)
        item["order"] = index
        tests.append(item)
        test_dir = run_dir / "tests" / test_dir_name(str(row.get("signal_id") or ""))
        write_json(test_dir / "free.json", item.get("free") if isinstance(item.get("free"), dict) else {"verdict": None})
        if isinstance(item.get("reasoning"), dict):
            write_json(test_dir / "reasoning.json", item["reasoning"])
        stored = read_json(Path(str(item.get("folder") or "")) / "result.json") if item.get("folder") else None
        reasoning_output: dict[str, Any] = {}
        if isinstance(stored, dict):
            stage = ((stored.get("result") or {}).get("stages") or {}).get("reasoning")
            if isinstance(stage, dict) and isinstance(stage.get("output"), dict):
                reasoning_output = stage["output"]
        report = _rendered_report(reasoning_output) if reasoning_output else ""
        write_json(
            test_dir / "report.json",
            {"report": report, "run_id": _evaluation_reasoning_run_id(reasoning_output)},
        )
        trace = reasoning_output.get("trace") if isinstance(reasoning_output.get("trace"), list) else None
        if trace:
            lines = [json.dumps(event, ensure_ascii=False) for event in trace if isinstance(event, dict)]
            replace_text(test_dir / RUN_LOG_NAME, ("\n".join(lines) + "\n") if lines else "")
    from evaluation.scoring import subtype_index_from_graph

    graph = _score_graph(str(manifest.get("kb_locator") or kb), graph_root)
    index = subtype_index_from_graph(
        graph, kb_hash, setup_label_map_digest=str(manifest.get("label_map_digest") or "")
    )
    totals, shown_status = _run_totals(tests, run_dir=run_dir, index=index)
    from delineation.delineator_identity import delineator_identity
    from evaluation.diagnosis_metrics import label_policy_digest, rule_formulas

    recorded_delineator = manifest.get("delineator") if isinstance(manifest.get("delineator"), dict) else {}
    identity = delineator_identity(manifest)
    policy = label_policy_digest(graph)
    formulas = rule_formulas(graph)
    modes = ["rules"]
    if str(manifest.get("mode") or "") == "reasoning":
        modes.append("reasoning")
    summary = {
        "schema_version": "es2",
        "folder": str(run_dir),
        "kb": str(manifest.get("kb_locator") or kb),
        "kb_hash": kb_hash,
        "setup_id": manifest.get("setup_id"),
        "setup_digest": manifest.get("setup_digest"),
        "status": shown_status,
        "modes": modes,
        "splits": {str(manifest.get("dataset_namespace") or ""): manifest.get("split_id")},
        "tests": tests,
        "totals": totals,
        "metadata": {
            "setup_id": manifest.get("setup_id"),
            "delineation_strategy": (manifest.get("delineator") or {}).get("strategy") if isinstance(manifest.get("delineator"), dict) else None,
            "dataset_namespace": manifest.get("dataset_namespace"),
            "import_fingerprint": manifest.get("import_fingerprint"),
            "split_fingerprint": manifest.get("split_fingerprint"),
            "mode": manifest.get("mode"),
            "label_policy": policy,
            "label_map_digest": index.label_map.digest if index.label_map is not None else "",
            "rule_formulas": formulas,
            "delineator": {
                "strategy": identity.get("strategy", ""),
                "package_version": identity.get("package_version", ""),
                "model_sha256": identity.get("model_sha256", ""),
                "pin_sha": identity.get("pin_sha", ""),
                "model_checksum": identity.get("model_sha256", ""),
                "provenance": dict(recorded_delineator.get("provenance") or {}) if isinstance(recorded_delineator.get("provenance"), dict) else {},
            },
            "delineator_identity": identity,
        },
        "adr0004_limitation": manifest.get("adr0004_limitation"),
        "inspector_run_id": _inspector_id(run_dir),
    }
    from app.evaluation_cost import current_budget

    budget = current_budget()
    if budget is not None and isinstance(budget.over_cap_usd, (int, float)) and float(budget.over_cap_usd) > 0:
        summary["over_cap_usd"] = float(budget.over_cap_usd)
    summary["text"] = _summary_text(summary)
    write_json(run_dir / "evaluation.json", summary)
    return summary

def _public_es2_row(summary: Any, folder: str, *, run_dir: Path | None = None) -> dict[str, Any] | None:
    """One listed es2 summary. A run (``run_dir`` given) is shown as the current labels score it."""
    if not isinstance(summary, dict) or not isinstance(summary.get("tests"), list):
        return None
    if str(summary.get("schema_version") or "") != "es2":
        return None
    if run_dir is not None:
        from app.evaluation_status import rescored_run

        summary = rescored_run(summary, run_dir)
    row = dict(summary)
    row["folder"] = folder
    _ensure_inspector_ids(row)
    if len(row["tests"]) == 1:
        row["signal_id"] = row["tests"][0].get("signal_id")
    return row


def _matches_kb_filter(summary: Mapping[str, Any], kb: str | None, kb_hash: str | None) -> bool:
    if not kb and not kb_hash:
        return True
    locator = str(summary.get("kb") or "")
    digest = str(summary.get("kb_hash") or "")
    return (bool(kb) and locator == str(kb)) or (bool(kb_hash) and digest == str(kb_hash))


def list_public_evaluations(kb: str | None = None, kb_hash: str | None = None) -> dict[str, Any]:
    """es2 setups, published runs, and comparisons under data/evaluation/comparisons.

    Comparisons store the left evaluation's ``kb_hash`` (and ``kb`` locator). A
    cross-KB comparison appears in this list only when the filter matches that
    left side, not when it matches only the right KB.
    """
    from app.evaluation_service import evaluation_root
    from ecgpipeline.paths import GENERATED_ROOT
    from ecgpipeline.store_writer import read_json

    catalog_path = GENERATED_ROOT / "evaluation_setups" / "index.json"
    catalog = read_json(catalog_path) if catalog_path.is_file() else {}
    setups = catalog.get("setups") if isinstance(catalog, dict) else {}
    experiment_setups = [
        {"setup_digest": digest, **row} for digest, row in sorted((setups or {}).items())
    ]
    evaluations: list[dict[str, Any]] = []
    runs = GENERATED_ROOT / "evaluation_setups" / "runs"
    if runs.is_dir():
        for summary_path in sorted(runs.glob("*/evaluation.json")):
            summary = read_json(summary_path) or {}
            if not _matches_kb_filter(summary if isinstance(summary, dict) else {}, kb, kb_hash):
                continue
            row = _public_es2_row(summary, str(summary_path.parent), run_dir=summary_path.parent)
            if row is not None:
                evaluations.append(row)
    root = evaluation_root()
    comparisons = root / "comparisons"
    if comparisons.is_dir():
        for summary_path in sorted(comparisons.glob("*/evaluation.json")):
            summary = read_json(summary_path) or {}
            if not isinstance(summary, dict) or not _matches_kb_filter(summary, kb, kb_hash):
                continue
            try:
                label = summary_path.parent.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                continue
            row = _public_es2_row(summary, label)
            if row is not None:
                evaluations.append(row)
    return {"evaluations": evaluations, "experiment_setups": experiment_setups}


def _comparison_kb_hash(*sources: Mapping[str, Any]) -> str:
    """Hash stored on a comparison so the Results list can match the active KB.

    The left evaluation wins when the two sides name different hashes. An arm
    comparison stores the first setup hash. Arms that disagree are refused
    before this, and they still share one hash.
    """
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        text = str(source.get("kb_hash") or "").strip()
        if text:
            return text
    return ""


def _opened_comparison(name: str) -> dict[str, Any] | None:
    """es2 comparison at ``comparisons/<name>`` or the bare name under that directory.

    An absolute or drive id is not this branch. UNC and other unsafe text still
    raise before any filesystem access.
    """
    from app.evaluation_service import NotComparisonBranch, confine_evaluation_folder
    from ecgpipeline.store_writer import read_json

    try:
        resolved, label = confine_evaluation_folder(name, "comparisons")
    except NotComparisonBranch:
        return None
    summary_path = resolved / "evaluation.json"
    if not summary_path.is_file():
        return None
    payload = read_json(summary_path) or {}
    return _public_es2_row(payload, label)


def _opened_run_folder(folder: str, *, wait_for_checks: bool = False) -> dict[str, Any] | None:
    """An es2 summary or attempt inside the read roots.

    A run shows the rows and totals the current labels score. An attempt takes its
    cell statuses from ``record_status``, the reader the matrix uses.
    """
    from app.evaluation_service import confine_evaluation_folder
    from ecgpipeline.store_writer import read_json

    resolved, label = confine_evaluation_folder(folder, "read")
    summary_path = resolved / "evaluation.json"
    path = resolved
    if summary_path.is_file():
        payload = read_json(summary_path) or {}
        if (
            isinstance(payload, dict)
            and isinstance(payload.get("tests"), list)
            and str(payload.get("schema_version") or "") == "es2"
        ):
            from app.evaluation_status import rescored_run

            payload = dict(rescored_run(payload, resolved))
            payload["folder"] = label
            return _ensure_inspector_ids(payload)
    judge_file = path / "judge.json"
    if judge_file.is_file():
        stored = read_json(judge_file) or {}
        tests = stored.get("tests") if isinstance(stored.get("tests"), list) else []
        return {
            "schema_version": "es2",
            "kind": "judge",
            "folder": label,
            "tests": tests,
        }
    if path.name == "result.json" or (path / "result.json").is_file():
        result_path = path if path.name == "result.json" else path / "result.json"
        payload = read_json(result_path) or {}
        record_id = str(payload.get("record_id") or "")
        manifest = payload.get("setup") if isinstance(payload.get("setup"), dict) else None
        inner = payload.get("result") if isinstance(payload.get("result"), dict) else payload
        outcome = {
            "status": payload.get("status"),
            "result": inner,
            "usage": payload.get("usage"),
            "attempt_id": result_path.parent.name,
        }
        row = _public_attempt_row(record_id, outcome, folder=label, manifest=manifest)
        cell_status, notes = _attempt_cell_status(
            record_id, manifest, inner, outcome, row, wait_for_checks=wait_for_checks
        )
        opened = {
            "schema_version": "es2",
            "folder": label,
            "status": payload.get("status"),
            "tests": [row],
            "totals": {"tests": 1 if row.get("free", {}).get("verdict") in {"pass", "fail"} else 0},
        }
        if cell_status:
            opened["cell_status"] = cell_status
            opened["notes"] = notes
        return opened
    return None


def _attempt_cell_status(
    record_id: str,
    manifest: Mapping[str, Any] | None,
    inner: Mapping[str, Any],
    outcome: dict[str, Any],
    row: dict[str, Any],
    *,
    wait_for_checks: bool,
) -> tuple[dict[str, str], dict[str, str]]:
    """Cell statuses of one opened attempt from ``record_status``. Re-scored values replace the row's."""
    from app.evaluation_status import _unavailable_row, record_status
    from ecgpipeline.paths import GENERATED_ROOT

    if not isinstance(manifest, dict) or not record_id:
        return {}, {}
    stages = inner.get("stages") if isinstance(inner.get("stages"), dict) else {}
    cells = {str(step): _cell_status_from_stage(stage) for step, stage in stages.items()}
    found = record_status(
        GENERATED_ROOT / "evaluation_setups",
        manifest,
        record_id,
        cells,
        stages,
        wait=wait_for_checks,
    )
    if found.score is not None:
        rebuilt_inner = dict(inner)
        rebuilt_inner["stages"] = {
            **stages,
            "scores": {**dict(stages.get("scores") or {}), "output": found.score},
        }
        rebuilt = _public_attempt_row(record_id, {**outcome, "result": rebuilt_inner}, manifest=manifest)
        row["free"] = rebuilt["free"]
        row["reasoning"] = rebuilt["reasoning"]
        row["label_fingerprint"] = rebuilt["label_fingerprint"]
        row["score_note"] = found.notes.get("scores", "")
    elif cells.get("scores") == "unavailable":
        _unavailable_row(row, found.notes.get("scores", ""))
    return cells, found.notes


def _opened_setup(folder: str) -> dict[str, Any] | None:
    """A confirmed es2 setup whose id is the full 64-hex digest."""
    from ecgpipeline.paths import GENERATED_ROOT
    from ecgpipeline.portable_paths import digests_match
    from ecgpipeline.store_writer import read_json
    from evaluation.attempt_store import load_setup

    text = str(folder or "").strip()
    if not digests_match(text, text):
        return None
    root = GENERATED_ROOT / "evaluation_setups"
    try:
        stored = read_json(root / "by-digest" / text[:2] / text / "setup.json") or {}
        manifest = load_setup(root, text, actual_kb_hash=str(stored.get("kb_hash") or ""))
    except Exception:
        return None
    return {"schema_version": "es2", "setup": manifest, "folder": str(root)}


def _evaluation_show_target(kind: str, payload: Mapping[str, Any]) -> Path | None:
    """Resolved on-disk directory for one show match. Labels are confined again."""
    from app.evaluation_service import NotComparisonBranch, confine_evaluation_folder

    folder = str(payload.get("folder") or "").strip()
    if not folder:
        return None
    # The setup branch's folder is the setups root we computed, not a request id.
    # That root has nothing below it, so the folder rules refuse it on purpose.
    if kind == "setup":
        try:
            return Path(folder).resolve()
        except OSError:
            return None
    try:
        if kind == "comparison":
            resolved, _label = confine_evaluation_folder(folder, "comparisons")
        else:
            resolved, _label = confine_evaluation_folder(folder, "read")
    except NotComparisonBranch:
        return None
    except OSError:
        return None
    return resolved


def _distinct_show_matches(matches: list[tuple[str, dict[str, Any]]]) -> list[tuple[str, dict[str, Any]]]:
    """Drop kinds that opened the same directory."""
    distinct: list[tuple[str, dict[str, Any]]] = []
    seen: set[Path] = set()
    for kind, payload in matches:
        target = _evaluation_show_target(kind, payload)
        if target is not None:
            if target in seen:
                continue
            seen.add(target)
        distinct.append((kind, payload))
    return distinct


def show_public_evaluation(folder: str, *, wait_for_checks: bool = False) -> dict[str, Any]:
    """Open an es2 run, comparison, attempt, or setup. A non-es2 folder is not found.

    A relative id is tried as a comparison, then as a folder under the
    evaluation root. An id that matches more than one distinct target is
    refused, and the error names every kind that matched. Two kinds that
    resolve to the same directory are not ambiguous.
    """
    text = str(folder or "").strip()
    found: list[tuple[str, dict[str, Any]]] = []
    compared = _opened_comparison(text)
    if compared is not None:
        found.append(("comparison", compared))
    opened = _opened_run_folder(text, wait_for_checks=wait_for_checks)
    if opened is not None:
        found.append(("folder", opened))
    setup = _opened_setup(text)
    if setup is not None:
        found.append(("setup", setup))
    distinct = _distinct_show_matches(found)
    if len(distinct) > 1:
        named = " and ".join(kind for kind, _payload in distinct)
        raise ValueError(f"ambiguous evaluation id {text!r}: matches {named}")
    if len(distinct) == 1:
        return distinct[0][1]
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="evaluation not found")


def start_job(
    cells: list[dict[str, Any]],
    *,
    setup_id: str | None,
    delineator: str | None,
    cost_limit_usd: float | None,
    splits: Mapping[str, str | None] | None,
    kb_warning: str | None = None,
    kb: str | None = None,
    fallback_kb_hash: str | None = None,
    graph_root: Path | None = None,
    signal_root: Path | None = None,
    uploaded_root: Path | None = None,
    evaluation_root_path: Path | None = None,
    clock: Callable[[], datetime] | None = None,
    background: bool | None = None,
    original: str | Mapping[str, Any] | None = None,
    pinned_setup: Mapping[str, Any] | None = None,
    rerun_of: str | None = None,
    answers: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    del splits, evaluation_root_path, clock, background, original, kb_warning
    if rerun_of:
        from app.evaluation_service import confine_evaluation_folder

        confine_evaluation_folder(rerun_of, "runs")
    if graph_root is None or signal_root is None or uploaded_root is None:
        graph_root, signal_root, uploaded_root = _settings_roots()
    chosen = kb_info_for(str(kb or ""), graph_root)
    kb = chosen["kb"]
    kb_hash = chosen["kb_hash"]
    if not kb:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="accept a setup first")
    if pinned_setup is not None:
        setup = dict(pinned_setup)
        error = guard_setup(setup)
        if error:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=error)
    else:
        setup = _setup_for_kb(kb_hash, str(fallback_kb_hash or ""), setup_id)
    if str(setup.get("schema_version") or "") == "es2":
        if str(setup.get("kb_hash") or "") != str(kb_hash):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="setup KB does not match the selected KB")
        if fallback_kb_hash and str(fallback_kb_hash) != str(kb_hash) and str(setup.get("kb_hash")) == str(fallback_kb_hash):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="refusing a setup borrowed from another KB")
        return _start_experiment_job(
            cells,
            setup=setup,
            kb=kb,
            kb_hash=kb_hash,
            requested_delineator=delineator,
            cost_limit_usd=cost_limit_usd,
            graph_root=graph_root,
            signal_root=signal_root,
            uploaded_root=uploaded_root,
            rerun_of=rerun_of,
            answers=answers,
        )
    raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="confirm an experiment first")




def reset_job_state() -> None:
    global _ACTIVE_JOB
    with _JOB_LOCK:
        _ACTIVE_JOB = None


def list_cells(
    *,
    kb: str,
    delineator: str | None = None,
    graph_root: Path | None = None,
) -> dict[str, Any]:
    settings_graph, signal_root, uploaded_root = _settings_roots()
    if graph_root is None:
        graph_root = settings_graph
    info = kb_info_for(kb, graph_root)
    kb = info["kb"]
    kb_hash = info["kb_hash"]
    setup = require_setup(kb_hash)
    del delineator
    if str(setup.get("schema_version") or "") != "es2":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="confirm an experiment first")
    return _list_es2_cells(
        setup,
        kb,
        kb_hash,
        signal_root=signal_root,
        uploaded_root=uploaded_root,
        graph_root=graph_root,
    )


def plan_request(
    cells: list[dict[str, Any]],
    *,
    kb: str,
    setup_id: str | None = None,
    delineator: str | None = None,
    graph_root: Path | None = None,
) -> dict[str, Any]:
    from app.graph_service import validate_graph_path

    settings_graph, signal_root, uploaded_root = _settings_roots()
    if graph_root is None:
        graph_root = settings_graph
    info = kb_info_for(kb, graph_root)
    kb = info["kb"]
    kb_hash = info["kb_hash"]
    if not kb:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="accept a setup first")
    setup = require_setup(kb_hash, setup_id)
    if str(setup.get("schema_version") or "") == "es2":
        listed = _list_es2_cells(
            setup,
            kb,
            kb_hash,
            signal_root=signal_root,
            uploaded_root=uploaded_root,
            graph_root=graph_root,
        )
        rows = []
        for cell in cells:
            signal_id = str(cell.get("signal_id") or "")
            step = str(cell.get("step") or "")
            current = ((listed.get("status") or {}).get(signal_id) or {}).get(step if step != "patient_values" else "mapping", "none")
            action = "compute" if cell.get("force") or current != "done" else "done"
            if current == "checking":
                # A check is still deciding whether this cell is outdated. Nothing is planned on it.
                rows.append({
                    "signal_id": signal_id,
                    "step": step,
                    "action": "rejected",
                    "reason": "checking: wait for the expert-fiducial check",
                    "cache_key": "",
                })
                continue
            if action == "compute" and step in {"rules", "reasoning", "judge", "scores"}:
                if _review_skip(
                    setup,
                    kb=kb,
                    graph_file=validate_graph_path(kb, graph_root),
                    signal_id=signal_id,
                    steps={step},
                    signal_root=signal_root,
                    uploaded_root=uploaded_root,
                ):
                    action = "skip_needs_review"
            rows.append({"signal_id": signal_id, "step": step, "action": action, "cache_key": ""})
        from evaluation.plan import PAID_STEPS

        counts: dict[str, Any] = {"done": 0, "compute": 0, "rejected": 0, "paid": {}}
        for planned in rows:
            action = str(planned["action"])
            if action == "done":
                counts["done"] += 1
            elif action == "compute":
                counts["compute"] += 1
                if planned["step"] in PAID_STEPS:
                    counts["paid"][planned["step"]] = counts["paid"].get(planned["step"], 0) + 1
            else:
                counts["rejected"] += 1
        return {
            "kb": kb,
            "kb_hash": kb_hash,
            "setup_id": setup.get("setup_id"),
            "schema_version": "es2",
            "cells": rows,
            "counts": counts,
        }
    del delineator
    raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="confirm an experiment first")


def record_context(signal_id: str) -> dict[str, Any]:
    require_dataset_id(signal_id)
    from app.signal_sources import source_for
    from ecgpipeline.signal_ids import parse_signal_id
    from ecgpipeline.signal_source import UNKNOWN

    sid = parse_signal_id(signal_id)
    source = source_for(sid)
    ctx = source.context(sid)
    # Dataset index (not sent to agents): records.csv patient columns.
    index_metadata = source.dataset_index_metadata(sid) if hasattr(source, "dataset_index_metadata") else {}
    metadata: dict[str, Any] = {}
    for key, value in dict(index_metadata).items():
        if value is UNKNOWN:
            metadata[str(key)] = {"known": False}
        else:
            metadata[str(key)] = {"known": True, "value": value}
    text = ctx.text
    return {
        "metadata": metadata,
        "context_text": None if text is UNKNOWN else text,
    }


def evaluation_test_payload(folder: str, signal_id: str, root: Path | None = None) -> dict[str, Any]:
    from app.evaluation_service import _read_json, confine_evaluation_folder, test_dir_name

    if root is not None:
        path, _label = confine_evaluation_folder(folder, "internal", root=root)
    else:
        path, _label = confine_evaluation_folder(folder, "read")
    require_dataset_id(signal_id)
    if not (path / "evaluation.json").is_file() and not (path / "judge.json").is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="evaluation not found")
    test_dir = path / "tests" / test_dir_name(signal_id)
    ctx = record_context(signal_id)
    report = _read_json(test_dir / "report.json")
    free = _read_json(test_dir / "free.json")
    reasoning = _read_json(test_dir / "reasoning.json")
    summary = _read_json(path / "evaluation.json")
    if isinstance(summary, dict) and isinstance(summary.get("tests"), list):
        from app.evaluation_status import rescored_run

        # The test's verdict is the one the run view shows: the current labels', or unavailable.
        for row in rescored_run(summary, path).get("tests") or []:
            if isinstance(row, dict) and row.get("signal_id") == signal_id and row.get("score_note"):
                free = row.get("free")
                reasoning = row.get("reasoning")
    return {
        "expected": _read_json(test_dir / "expected.json") or {},
        "free": free,
        "reasoning": reasoning,
        "report": report,
        "log": (test_dir / "run.jsonl").read_text(encoding="utf-8") if (test_dir / "run.jsonl").is_file() else None,
        "reasoning_run_id": (report or {}).get("run_id"),
        "metadata": ctx["metadata"],
        "context_text": ctx["context_text"],
    }


def _run_kb_hash(run_dir: Path) -> str:
    """KB hash stamped on an es2 job manifest, else the public summary."""
    from ecgpipeline.store_writer import read_json

    manifest = read_json(run_dir / "run_manifest.json") or {}
    meta = manifest.get("metadata") if isinstance(manifest, dict) else None
    if isinstance(meta, dict) and str(meta.get("kb_hash") or "").strip():
        return str(meta.get("kb_hash") or "")
    summary = read_json(run_dir / "evaluation.json") or {}
    if isinstance(summary, dict):
        return str(summary.get("kb_hash") or "")
    return ""


def _ledger_fully_known(run_dir: Path) -> bool:
    """False when cost.jsonl has a torn line or is not UTF-8.

    ``read_jsonl_dicts`` skips a broken line and raises on a bad encoding.
    Either case means the total is not a known dollar amount.
    """
    from app.evaluation_cost import cost_path

    path = cost_path(run_dir)
    if not path.is_file():
        return True
    try:
        raw = path.read_bytes()
    except OSError:
        return False
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            return False
        if not isinstance(row, dict):
            return False
    return True


def kb_spend_summary(kb_hash: str, *, runs_root: Path | None = None) -> dict[str, Any]:
    """Sum es2 job ledgers for one KB.

    Each job writes ``evaluation_setups/runs/<id>/cost.jsonl``. The experiment
    runner tags rows with a phase. Legacy cell files are not read. A torn
    line or a non-UTF-8 ledger makes the total unknown instead of a 400.
    """
    from ecgpipeline.paths import GENERATED_ROOT

    ident = str(kb_hash or "")
    root = Path(runs_root) if runs_root is not None else GENERATED_ROOT / "evaluation_setups" / "runs"
    rows: list[dict[str, Any]] = []
    incomplete = False
    if ident and root.is_dir():
        for run_dir in sorted(path for path in root.iterdir() if path.is_dir()):
            if _run_kb_hash(run_dir) != ident:
                continue
            if not _ledger_fully_known(run_dir):
                incomplete = True
            try:
                rows.extend(load_rows(run_dir))
            except UnicodeDecodeError:
                incomplete = True
    phases = empty_by_phase()
    phases.update(by_phase(rows))
    summary = summarize_rows(rows)
    known = bool(summary.get("usd_known")) and not incomplete
    return {
        "kb_hash": ident,
        "by_phase": phases,
        "total": summary.get("usd") if known else None,
        "usd_known": known,
    }


def active_kb_cost(*, kb: str, graph_root: Path | None = None) -> dict[str, Any]:
    info = kb_info_for(kb, graph_root)
    return kb_spend_summary(info["kb_hash"])


def get_setup(*, kb: str, graph_root: Path | None = None) -> dict[str, Any]:
    from app.evaluation_agents import load_setup

    info = kb_info_for(kb, graph_root)
    accepted = load_setup(info["kb_hash"])
    if accepted is None:
        return {"setup": None, "kb": info["kb"], "kb_hash": info["kb_hash"]}
    return accepted


def _captured_behavior(preclose: Mapping[str, Any], agent_name: str) -> dict[str, Any]:
    """Package behavior of the setup's reasoning agent, frozen at confirm (STA-486)."""
    from reasoning.turn_loop import load_package_config

    config = dict(load_package_config(agent_name))
    config["preclose"] = dict(preclose)
    return config


def _capture_transport(agents: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Non-secret provider, base, and model captured at confirmation."""
    from ecgpipeline.llm_settings import connection_for

    captured: dict[str, dict[str, str]] = {}
    roles = {
        "patient_values": "patient_assignment",
        "reasoning": "diagnosis_reasoning",
        "judge": "reasoning_judge",
    }
    for role, use_case in roles.items():
        row = agents.get(role) if isinstance(agents.get(role), dict) else {}
        try:
            conn = connection_for(use_case)
            provider = conn.provider
            base_url = conn.base_url
            model = str(row.get("model") or conn.model or "")
        except Exception:
            provider = ""
            base_url = ""
            model = str(row.get("model") or "")
        captured[use_case] = {"provider": provider, "base_url": base_url, "model": model}
    return captured


def _resolve_saved_split(
    namespace: str,
    split_id: str | None,
    split_fingerprint: str | None,
) -> tuple[str, str]:
    """Fingerprint the stored split. A missing selection is refused, not invented."""
    from ecgpipeline.portable_paths import full_digest
    from evaluation.splits import SplitError, load_split

    ident = str(split_id or "").strip()
    if not ident:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="split snapshot is required")
    try:
        payload = load_split(namespace, ident)
    except SplitError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"unknown split {ident}")
    digest = full_digest({
        "dataset": payload.get("dataset"),
        "version": payload.get("version"),
        "tune": list(payload.get("tune") or []),
        "held_out": list(payload.get("held_out") or []),
    })
    supplied = str(split_fingerprint or "").strip()
    if supplied and supplied != digest:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="split fingerprint does not match the stored split")
    return ident, digest


def _cohort_namespace(records: list[str], requested: str) -> str:
    from ecgpipeline.signal_ids import parse_signal_id

    groups = {parse_signal_id(record).group for record in records}
    asked = str(requested or "").strip()
    if asked in {"", "cohort"}:
        if len(groups) != 1:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="cohort records span more than one dataset")
        return next(iter(groups))
    if groups != {asked}:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"records are not in dataset {asked}")
    return asked


def _cohort_import_fingerprint(records: list[str], signal_root: Path, uploaded_root: Path) -> str:
    from ecgpipeline.content_hash import signal_content_hash
    from ecgpipeline.portable_paths import full_digest
    from symptom_detection.signal_eval import resolve_signal_path

    parts = []
    for record in records:
        try:
            _kind, path = resolve_signal_path(record, signal_root, uploaded_root)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"record {record} could not be resolved: {exc}",
            ) from exc
        if not path.is_file():
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"record {record} has no signal file")
        parts.append({"record": record, "waveform": signal_content_hash(path)})
    return full_digest({"imports": parts})


def put_setup(
    agents: dict[str, dict[str, str]],
    *,
    kb: str,
    graph_root: Path | None = None,
    delineator: str | None = None,
    reasoning: bool | None = None,
    preclose_enabled: bool | None = None,
    dataset_namespace: str = "",
    cohort_record_ids: list[str] | None = None,
    execution_profile: str = "standard",
    split_id: str | None = None,
    split_fingerprint: str | None = None,
    signal_root: Path | None = None,
    uploaded_root: Path | None = None,
) -> dict[str, Any]:
    from reasoning.preclose import PrecloseConfigError, resolve_preclose_config
    from reasoning.turn_loop import load_package_config
    from run_records.gitinfo import git_snapshot

    info = kb_info_for(kb, graph_root)
    if not info["kb"] or not info["kb_hash"]:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="publish an active KB first")
    records_present = [str(item).strip() for item in (cohort_record_ids or []) if str(item).strip()]
    if not str(delineator or "").strip() and not records_present:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="delineator and cohort are required",
        )
    from app.experiment_run import ExperimentRunError, confirm_experiment
    from ecgpipeline.paths import GENERATED_ROOT

    mode = "reasoning" if reasoning is True else "rules_only"
    records = [str(item).strip() for item in (cohort_record_ids or []) if str(item).strip()]
    if not records:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="cohort record ids are required")
    namespace = _cohort_namespace(records, dataset_namespace)
    resolved_split, resolved_fingerprint = _resolve_saved_split(namespace, split_id, split_fingerprint)
    reasoning_row = agents.get("reasoning") if isinstance(agents.get("reasoning"), dict) else {}
    reasoning_version = str(reasoning_row.get("version") or "").strip()
    if not reasoning_version:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="reasoning agent version is required")
    try:
        block = resolve_preclose_config(load_package_config(reasoning_version))
        if preclose_enabled is not None:
            edited = dict(block)
            edited["enabled"] = bool(preclose_enabled)
            block = resolve_preclose_config(edited)
    except PrecloseConfigError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    roots = signal_root, uploaded_root
    if signal_root is None or uploaded_root is None:
        from app.config import settings

        roots = settings.signal_root_resolved, settings.uploaded_signal_root_resolved
    strategy = evaluation_delineator_strategy(delineator)
    from delineation.openecg_pin import manifest_delineator, require_verified

    require_verified(strategy)
    try:
        manifest = confirm_experiment(
            GENERATED_ROOT / "evaluation_setups",
            actual_kb_hash=info["kb_hash"],
            kb_locator=info["kb"],
            kb_label=info["kb"],
            dataset_namespace=namespace,
            import_fingerprint=_cohort_import_fingerprint(records, roots[0], roots[1]),
            split_id=resolved_split,
            split_fingerprint=resolved_fingerprint,
            transport=_capture_transport(agents),
            captured_config=_captured_behavior(block, reasoning_version),
            cohort_record_ids=records,
            delineator=manifest_delineator(strategy),
            agents=agents,
            mode=mode,
            preclose=block,
            git_commit=(git_snapshot().get("commit") or None),
            execution_profile=execution_profile or "standard",
        )
    except (ExperimentRunError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    from app.evaluation_agents import SETUP_PREF_KEY
    from app.ui_preferences import load_ui_preferences, save_ui_preferences

    prefs = load_ui_preferences()
    stored = dict(prefs.get(SETUP_PREF_KEY) or {}) if isinstance(prefs.get(SETUP_PREF_KEY), dict) else {}
    stored[str(info["kb_hash"])] = manifest
    save_ui_preferences({SETUP_PREF_KEY: stored})
    return manifest
