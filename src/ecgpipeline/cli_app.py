"""Headless commands for the viewer functions. No API server."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

from ecgpipeline.signal_labels import MUST_NOT_CALL_GROUP

_KB_DONE = {"completed", "failed", "stopped"}
_EXTRACT_DONE = {"completed", "failed", "cancelled"}
_SECRET_KEYS = {
    "api_key",
    "apikey",
    "api_token",
    "access_token",
    "authorization",
    "local_api_key",
    "openrouter_key",
    "openai_api_key",
    "api_key".upper(),
}


def _pause(seconds: float) -> None:
    time.sleep(seconds)


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned: dict[Any, Any] = {}
        for key, item in value.items():
            if str(key).lower() in _SECRET_KEYS or str(key) in _SECRET_KEYS:
                cleaned[key] = "***"
            else:
                cleaned[key] = _redact(item)
        return cleaned
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _http_message(exc: Any) -> str:
    detail = getattr(exc, "detail", None)
    if isinstance(detail, dict):
        text = detail.get("message") or detail.get("detail") or detail.get("title")
        if text is None:
            text = json.dumps(detail, ensure_ascii=False)
    elif isinstance(detail, list):
        text = "; ".join(str(item) for item in detail)
    else:
        text = str(detail or exc)
    return " ".join(str(text).split()) or "Request failed."


def _guard(func: Callable[[argparse.Namespace], int]) -> Callable[[argparse.Namespace], int]:
    def wrapper(args: argparse.Namespace) -> int:
        try:
            return int(func(args))
        except Exception as exc:
            from delineation.errors import DelineatorRefusal
            from fastapi import HTTPException

            if isinstance(exc, DelineatorRefusal):
                print(exc.reason, file=sys.stderr)
                return 1
            if isinstance(exc, HTTPException):
                print(_http_message(exc), file=sys.stderr)
                return 1
            from app.evaluation_cost import CostLimitInvalid

            if isinstance(exc, CostLimitInvalid):
                print(str(exc), file=sys.stderr)
                return 2
            from app.mapping_service import MappingVersionUnavailable

            if isinstance(exc, MappingVersionUnavailable):
                print(str(exc), file=sys.stderr)
                return 1
            if isinstance(exc, (ValueError, FileNotFoundError)):
                print(" ".join(str(exc).split()) or "Request failed.", file=sys.stderr)
                return 1
            raise

    wrapper.__name__ = getattr(func, "__name__", "command")
    return wrapper


def _print(payload: Any, as_json: bool, text: str) -> None:
    if as_json:
        print(json.dumps(_redact(payload), indent=2, ensure_ascii=False, default=str))
        return
    print(text)


def _failure(payload: Any, failed: set[str], fallback: str) -> str | None:
    if not isinstance(payload, dict):
        return None
    log = payload.get("log") if isinstance(payload.get("log"), dict) else {}
    status_text = str(payload.get("status") or "")
    log_status = str(log.get("status") or "")
    if status_text not in failed and log_status not in failed:
        return None
    detail = payload.get("error") or log.get("error") or fallback
    return " ".join(str(detail).split()) or fallback


def _roots() -> tuple[Path, Path, Path]:
    from app.config import settings

    return (
        settings.graph_root_resolved,
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
    )


def _prompt_text(args: argparse.Namespace) -> str:
    text = str(args.prompt or "")
    path = str(getattr(args, "prompt_file", "") or "").strip()
    if text.strip() and path:
        raise ValueError("Pass --prompt or --prompt-file, not both.")
    if not path:
        return text
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return file_path.read_text(encoding="utf-8")


def _sources(args: argparse.Namespace) -> list[dict[str, str]] | None:
    raw = list(getattr(args, "source", None) or [])
    if not raw:
        return None
    rows: list[dict[str, str]] = []
    for item in raw:
        if ":" not in item:
            raise ValueError(f"--source must be NAME:VERSION, got {item!r}.")
        name, version = item.split(":", 1)
        name, version = name.strip(), version.strip()
        if not name or not version:
            raise ValueError(f"--source must be NAME:VERSION, got {item!r}.")
        rows.append({"name": name, "version": version})
    return rows


def _source_notes(args: argparse.Namespace) -> dict[str, dict[str, str]] | None:
    raw = list(getattr(args, "source_note", None) or [])
    if not raw:
        return None
    notes: dict[str, dict[str, str]] = {}
    for item in raw:
        if "=" not in item:
            raise ValueError(f"--source-note must be NAME:VERSION=TEXT, got {item!r}.")
        left, text = item.split("=", 1)
        if ":" not in left:
            raise ValueError(f"--source-note must be NAME:VERSION=TEXT, got {item!r}.")
        name, version = left.split(":", 1)
        name, version = name.strip(), version.strip()
        if not name or not version or not str(text).strip():
            raise ValueError(f"--source-note must be NAME:VERSION=TEXT, got {item!r}.")
        notes.setdefault(name, {})[version] = text
    return notes


def _window(raw: str | None) -> tuple[int | None, int | None]:
    if raw is None or str(raw).strip() == "":
        return None, None
    text = str(raw).strip()
    if ":" not in text:
        raise ValueError("Window must be START:END sample indexes, for example 0:2500.")
    left, right = text.split(":", 1)
    try:
        start = int(left.strip())
        end = int(right.strip())
    except ValueError as exc:
        raise ValueError("Window must be START:END sample indexes, for example 0:2500.") from exc
    if start < 0 or end < 0 or end <= start:
        raise ValueError("Window START:END must be sample indexes with END greater than START.")
    return start, end


def _patient_values(raw: str | None) -> dict[str, Any] | None:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--patient-values must be a JSON object ({exc.msg}).") from exc
    if not isinstance(parsed, dict):
        raise ValueError("--patient-values must be a JSON object.")
    return parsed


def _delineator(raw: str | None) -> str | None:
    text = str(raw or "").strip()
    return text or None


def _with_delineator(payload: Any, requested: str | None) -> dict[str, Any]:
    result = dict(payload) if isinstance(payload, dict) else {"result": payload}
    strategy = result.get("delineation_strategy") or requested
    if not strategy:
        return result
    result["delineation_strategy"] = strategy
    metadata = result.get("metadata")
    metadata = dict(metadata) if isinstance(metadata, dict) else {}
    metadata["delineation_strategy"] = strategy
    result["metadata"] = metadata
    return result


def _builder_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "sources": _sources(args),
        "user_prompt": _prompt_text(args),
        "source_notes": _source_notes(args),
    }


def cmd_kb_start(args: argparse.Namespace) -> int:
    from app.builder_service import builder_run_status, start_builder_run

    payload = start_builder_run(
        str(args.agent or "").strip(),
        fork_from=str(args.fork_from or ""),
        continue_from=str(args.continue_from or ""),
        graph_path=str(args.graph or ""),
        **_builder_kwargs(args),
    )
    if args.wait:
        run_id = str(payload.get("id") or "")
        if not run_id:
            raise ValueError("Builder start did not return a run id.")
        while str(payload.get("status") or "") not in _KB_DONE:
            _pause(0.5)
            payload = builder_run_status(run_id)
    if args.wait:
        text = f"{payload.get('id')} {payload.get('status')}"
    else:
        text = str(payload.get("id") or "")
    _print(payload, args.json, text)
    failed = _failure(payload, {"failed"}, "Builder run failed.")
    if failed:
        print(failed, file=sys.stderr)
        return 1
    return 0


def cmd_kb_fork(args: argparse.Namespace) -> int:
    from app.builder_service import fork_builder_run

    payload = fork_builder_run(
        graph_path=str(args.graph or ""),
        agent=str(args.agent or ""),
        **_builder_kwargs(args),
    )
    _print(payload, args.json, str(payload.get("id") or ""))
    return 0


def cmd_kb_continue(args: argparse.Namespace) -> int:
    from app.builder_service import continue_builder_run

    payload = continue_builder_run(
        str(args.run_id),
        agent=str(args.agent or ""),
        **_builder_kwargs(args),
    )
    _print(payload, args.json, str(payload.get("id") or args.run_id))
    return 0


def cmd_kb_stop(args: argparse.Namespace) -> int:
    from app.builder_service import stop_builder_run

    payload = stop_builder_run(str(args.run_id), str(args.mode or "checkpoint"))
    _print(payload, args.json, f"{payload.get('id')} {payload.get('status')}")
    return 0


def cmd_kb_abandon(args: argparse.Namespace) -> int:
    from app.builder_service import abandon_builder_run

    payload = abandon_builder_run(str(args.run_id))
    _print(payload, args.json, f"{payload.get('id')} {payload.get('status')}")
    return 0


def cmd_kb_status(args: argparse.Namespace) -> int:
    from app.builder_service import builder_run_status

    payload = builder_run_status(str(args.run_id))
    _print(payload, args.json, f"{payload.get('id')} {payload.get('status')}")
    return 0


def cmd_kb_list(args: argparse.Namespace) -> int:
    from app.builder_service import list_builder_runs

    payload = list_builder_runs()
    runs = payload.get("runs") if isinstance(payload, dict) else None
    if args.json:
        _print(payload, True, "")
        return 0
    if not runs:
        print("no runs")
        return 0
    for run in runs:
        if not isinstance(run, dict):
            continue
        agent = str(run.get("builder") or run.get("agent_name") or "").strip()
        parent = str(run.get("parent") or "").strip()
        line = f"{run.get('id')} {run.get('status')}"
        if parent:
            agent = f"{agent} parent={parent}".strip()
        print(f"{line} {agent}".rstrip())
    return 0



def cmd_demo_load_e(args: argparse.Namespace) -> int:
    """Load data/demo/E into uploaded + generated stores (STA-342). Zero LLM calls."""
    from pathlib import Path

    from app.cache_resolve import kb_hash_for
    from ecgpipeline.demo_fixture import DemoFixtureError, load_demo_fixture

    graph = str(getattr(args, "kb", "") or "").strip()
    if not graph:
        raise ValueError("--kb is required (path of the active sex_enum Graph.graphml)")
    active = kb_hash_for(graph)
    try:
        result = load_demo_fixture(
            active_kb_hash=active,
            case_dir=Path(args.fixture) if args.fixture else None,
            uploaded_root=Path(args.uploaded_root) if args.uploaded_root else None,
            generated_root=Path(args.generated_root) if args.generated_root else None,
        )
    except DemoFixtureError as exc:
        raise ValueError(str(exc)) from exc
    print(result["patient_id"])
    print(result["reasoning_run_id"])
    print(result["kb_hash"])
    return 0

def cmd_kb_make_sex_enum(args: argparse.Namespace) -> int:
    from pathlib import Path

    from ecgpipeline.make_sex_enum_kb import (
        PATCH_PATH,
        STAMP_PATH,
        MakeSexEnumKbError,
        make_sex_enum_kb,
    )

    try:
        output, kb_hash = make_sex_enum_kb(
            source_dir=Path(args.source) if args.source else None,
            output_dir=Path(args.output) if args.output else None,
            patch_path=Path(args.patch) if args.patch else None,
            stamp_path=Path(args.stamp) if args.stamp else None,
            force=bool(args.force),
            check_git=not args.no_git_check,
        )
    except MakeSexEnumKbError as exc:
        raise ValueError(str(exc)) from exc
    print(output)
    print(kb_hash)
    return 0


def cmd_demo_build_showcase(args: argparse.Namespace) -> int:
    from pathlib import Path

    from ecgpipeline.demo_showcase import ShowcaseError, build_showcase

    try:
        written = build_showcase(
            Path(args.out) if args.out else None,
            datasets_root=Path(args.datasets) if args.datasets else None,
            force=bool(args.force),
        )
    except ShowcaseError as exc:
        raise ValueError(str(exc)) from exc
    print("\n".join(written))
    return 0


def cmd_kb_compare(args: argparse.Namespace) -> int:
    from app.builder_service import compare_builder_graphs, match_builder_diagnoses

    if getattr(args, "match_diagnoses", False):
        from app.evaluation_cost import CostLimitInvalid, validate_cost_limit

        raw_limit = str(getattr(args, "cost_limit", "") or "").strip()
        limit = None
        if raw_limit:
            try:
                limit = validate_cost_limit(raw_limit)
            except CostLimitInvalid as exc:
                raise CostLimitInvalid() from exc
        payload = match_builder_diagnoses(
            str(args.graph_a),
            str(args.graph_b),
            matcher=str(getattr(args, "matcher", "") or "earlier"),
            cost_limit_usd=limit,
        )
    else:
        payload = compare_builder_graphs(str(args.graph_a), str(args.graph_b))
    rows = 0
    diagnoses = payload.get("diagnoses") if isinstance(payload, dict) else None
    if isinstance(diagnoses, dict) and isinstance(diagnoses.get("rows"), list):
        rows = len(diagnoses["rows"])
        text = f"compared {args.graph_a} {args.graph_b}: {rows} diagnosis rows"
    else:
        text = f"compared {args.graph_a} {args.graph_b}"
    summary = payload.get("summary") if isinstance(payload, dict) else None
    if isinstance(summary, dict):
        parts: list[str] = []
        for key in (
            "diagnosis_overlap",
            "rule_agreement",
            "threshold_agreement",
            "citation_overlap",
            "patient_agreement",
        ):
            block = summary.get(key)
            value = block.get("value") if isinstance(block, dict) else None
            shown = "empty" if value is None else str(value)
            parts.append(f"{key}={shown}")
        text = f"{text}; " + ", ".join(parts)
    _print(payload, args.json, text)
    return 0


def cmd_signals_evaluate(args: argparse.Namespace) -> int:
    from app.signal_service import evaluate_signal_against_graph

    graph_root, signal_root, uploaded_root = _roots()
    start, end = _window(args.window)
    requested = _delineator(args.delineator)
    payload = evaluate_signal_against_graph(
        graph_relative_path=str(args.kb),
        signal_id=str(args.signal),
        graph_root=graph_root,
        signal_root=signal_root,
        uploaded_root=uploaded_root,
        delineation_strategy=requested,
        window_start_sample=start,
        window_end_sample=end,
        reasoning_agent=False,
        patient_values=_patient_values(args.patient_values),
        accept_session=False,
        app_reasoning_cache=True,
    )
    payload = _with_delineator(payload, requested)
    ranking = payload.get("diagnosis_ranking") if isinstance(payload, dict) else None
    names = []
    if isinstance(ranking, list):
        for item in ranking:
            if isinstance(item, dict) and item.get("name"):
                names.append(str(item["name"]))
    strategy = payload.get("delineation_strategy") or "(default)"
    called = ", ".join(names) if names else "(none)"
    _print(payload, args.json, f"delineator {strategy}: {called}")
    return 0


def cmd_signals_migrate_labels(args: argparse.Namespace) -> int:
    from evaluation.common import migrate_dataset_label_layout

    folder = Path(str(args.folder))
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")
    payload = migrate_dataset_label_layout(folder)
    count = int(payload.get("migrated") or 0)
    _print(payload, args.json, f"migrated {count} recording(s) in {folder}")
    return 0


def cmd_signals_reason(args: argparse.Namespace) -> int:
    from app.evaluation_service import DEFAULT_AGENT, run_reasoning
    from app.reasoning_service import list_reasoning_agents

    agent_name = str(args.agent or DEFAULT_AGENT).strip() or DEFAULT_AGENT
    listed = [
        str(row.get("name") or "")
        for row in list_reasoning_agents(preview=False).get("agents") or []
        if str(row.get("name") or "")
    ]
    if agent_name not in listed:
        print(
            f"Unknown reasoning agent {agent_name!r}. Registered: {', '.join(listed) or '(none)'}",
            file=sys.stderr,
        )
        return 1
    graph_root, signal_root, uploaded_root = _roots()
    start, end = _window(args.window)
    requested = _delineator(args.delineator)
    slot_range = "all" if start is None else f"{start}-{end}"
    payload = run_reasoning(
        graph_relative_path=str(args.kb),
        signal_id=str(args.signal),
        graph_root=graph_root,
        signal_root=signal_root,
        uploaded_root=uploaded_root,
        agent_name=agent_name,
        origin="app",
        delineation_strategy=requested,
        slot_range=slot_range,
        synchronous=True,
    )
    payload = _with_delineator(payload, requested)
    _print(payload, args.json, f"{payload.get('id') or payload.get('job_id')} {payload.get('status')}")
    log = payload.get("log") if isinstance(payload.get("log"), dict) else {}
    status_text = str(payload.get("status") or "")
    log_status = str(log.get("status") or "")
    failed = _failure(payload, {"error", "failed"}, "Diagnosis reasoning failed.")
    if failed:
        print(failed, file=sys.stderr)
        return 1
    if status_text not in {"committed", "completed"} and log_status not in {"committed", "completed"}:
        print("Diagnosis reasoning did not finish.", file=sys.stderr)
        return 1
    return 0


def _patient_id_for_signal(signal_id: str, explicit: str) -> str:
    chosen = str(explicit or "").strip()
    if chosen:
        return chosen
    from app.patients import identities_for_signals

    _graph_root, signal_root, uploaded_root = _roots()
    found = identities_for_signals(signal_root, uploaded_root).get(signal_id)
    if not found:
        from fastapi import HTTPException

        raise HTTPException(
            status_code=400,
            detail=f"No patient owns {signal_id}. Pass --patient.",
        )
    return str(found[0])


def cmd_patients_records(args: argparse.Namespace) -> int:
    from app.patient_assignment import get_patient_records

    graph_root, signal_root, uploaded_root = _roots()
    payload = get_patient_records(
        graph_root=graph_root,
        signal_root=signal_root,
        uploaded_root=uploaded_root,
        patient_id=str(args.patient),
        signal_id=str(args.signal),
        graph_path=str(args.kb or "") or None,
    )
    records = payload.get("records") if isinstance(payload, dict) else None
    if records is None:
        _print(payload, args.json, "re-run extraction to build records")
        return 0
    labs = records.get("labs") if isinstance(records, dict) else []
    meds = records.get("meds") if isinstance(records, dict) else []
    visits = records.get("visits") if isinstance(records, dict) else []
    n_labs = len(labs) if isinstance(labs, list) else 0
    n_meds = len(meds) if isinstance(meds, list) else 0
    n_visits = len(visits) if isinstance(visits, list) else 0
    _print(payload, args.json, f"{n_labs} labs, {n_meds} meds, {n_visits} visits")
    return 0


def cmd_patients_assign(args: argparse.Namespace) -> int:
    from app.patient_assignment import assign_patient_nodes

    graph_root, signal_root, uploaded_root = _roots()
    patient_id = _patient_id_for_signal(str(args.signal), str(args.patient or ""))
    payload = assign_patient_nodes(
        graph_root=graph_root,
        signal_root=signal_root,
        uploaded_root=uploaded_root,
        graph_path=str(args.kb),
        patient_id=patient_id,
        signal_id=str(args.signal),
    )
    count = 0
    if isinstance(payload, dict) and isinstance(payload.get("assignments"), list):
        count = len(payload["assignments"])
    _print(payload, args.json, f"{patient_id} {args.signal}: {count} assignments")
    return 0


def _patient_roots() -> tuple[Path, Path]:
    _graph_root, signal_root, uploaded_root = _roots()
    return signal_root, uploaded_root


def _read_named(path: str, label: str) -> tuple[str, bytes]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    return file_path.name, file_path.read_bytes()


def _exclusive_text(args: argparse.Namespace) -> str:
    path = str(getattr(args, "text_file", "") or "").strip()
    if path:
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Text file not found: {path}")
        return file_path.read_text(encoding="utf-8")
    if getattr(args, "text", None) is None:
        raise ValueError("Pass --text or --text-file.")
    return str(args.text)


def _chars_line(label: str, text: object) -> str:
    count = len(text) if isinstance(text, str) else 0
    return f"{label}: {count} characters"


def cmd_patients_list(args: argparse.Namespace) -> int:
    from app.patients import list_patients

    payload = list_patients(*_patient_roots())
    patients = payload.get("patients") if isinstance(payload, dict) else []
    rows = [item for item in patients if isinstance(item, dict)] if isinstance(patients, list) else []
    if rows:
        listed = ", ".join(f"{item.get('id')} {item.get('name')}" for item in rows)
        text = f"{len(rows)} patients: {listed}"
    else:
        text = "0 patients"
    _print(payload, args.json, text)
    return 0


def cmd_patients_create(args: argparse.Namespace) -> int:
    from app.patients import create_patient

    payload = create_patient(*_patient_roots(), str(args.name))
    _print(payload, args.json, f"{payload.get('id')} {payload.get('name')}")
    return 0


def cmd_patients_rename(args: argparse.Namespace) -> int:
    from app.patients import rename_patient

    payload = rename_patient(*_patient_roots(), str(args.patient), str(args.name))
    _print(payload, args.json, f"{payload.get('id')} {payload.get('name')}")
    return 0


def cmd_patients_delete(args: argparse.Namespace) -> int:
    from app.patients import delete_patient

    payload = delete_patient(*_patient_roots(), str(args.patient))
    _print(payload, args.json, f"deleted {payload.get('deleted')}")
    return 0


def cmd_patients_documents_add(args: argparse.Namespace) -> int:
    from app.patients import add_patient_documents

    files = [_read_named(path, "Document") for path in args.files]
    payload = add_patient_documents(*_patient_roots(), str(args.patient), files)
    documents = payload.get("documents") if isinstance(payload, dict) else []
    count = len(documents) if isinstance(documents, list) else 0
    warnings = payload.get("warnings") if isinstance(payload, dict) else []
    warning_count = len(warnings) if isinstance(warnings, list) else 0
    text = f"{payload.get('patient_id')}: {count} documents"
    if warning_count:
        text = f"{text}, {warning_count} warnings"
    _print(payload, args.json, text)
    return 0


def cmd_patients_documents_rename(args: argparse.Namespace) -> int:
    from app.patients import rename_patient_document

    payload = rename_patient_document(
        *_patient_roots(),
        str(args.patient),
        str(args.link),
        str(args.name),
    )
    _print(payload, args.json, f"{payload.get('link')} {payload.get('name')}")
    return 0


def cmd_patients_documents_remove(args: argparse.Namespace) -> int:
    from app.patients import remove_patient_document

    payload = remove_patient_document(*_patient_roots(), str(args.patient), str(args.link))
    _print(payload, args.json, f"removed {args.link}")
    return 0


def cmd_patients_documents_text_set(args: argparse.Namespace) -> int:
    from app.patients import update_patient_document_text

    payload = update_patient_document_text(
        *_patient_roots(),
        str(args.patient),
        str(args.link),
        _exclusive_text(args),
    )
    _print(payload, args.json, _chars_line(str(payload.get("link") or args.link), payload.get("text")))
    return 0


def cmd_patients_documents_text_reset(args: argparse.Namespace) -> int:
    from app.patients import reset_patient_document_text

    payload = reset_patient_document_text(*_patient_roots(), str(args.patient), str(args.link))
    _print(payload, args.json, _chars_line(str(payload.get("link") or args.link), payload.get("text")))
    return 0


def cmd_signals_upload(args: argparse.Namespace) -> int:
    from app.patients import upload_patient_signal

    filename, raw_bytes = _read_named(str(args.npy), "Recording")
    metadata_filename, metadata_bytes = _read_named(str(args.metadata), "Metadata")
    context_filename = None
    context_bytes = None
    context_path = str(args.context or "").strip()
    if context_path:
        context_filename, context_bytes = _read_named(context_path, "Context file")
    payload = upload_patient_signal(
        *_patient_roots(),
        str(args.patient),
        filename,
        raw_bytes,
        metadata_filename,
        metadata_bytes,
        context_filename=context_filename,
        context_bytes=context_bytes,
    )
    _print(payload, args.json, str(payload.get("signal_id")))
    return 0


def cmd_signals_rename(args: argparse.Namespace) -> int:
    from app.patients import rename_patient_signal

    payload = rename_patient_signal(
        *_patient_roots(),
        str(args.patient),
        str(args.signal),
        str(args.name),
    )
    _print(payload, args.json, f"{payload.get('signal_id')} {payload.get('name')}")
    return 0


def cmd_signals_delete(args: argparse.Namespace) -> int:
    from app.patients import delete_patient_signal

    payload = delete_patient_signal(*_patient_roots(), str(args.patient), str(args.signal))
    _print(payload, args.json, f"deleted {payload.get('deleted')}")
    return 0


def cmd_signals_reset_cache(args: argparse.Namespace) -> int:
    from app.signal_service import reset_signal_caches

    payload = reset_signal_caches(str(args.signal), *_patient_roots())
    deleted = 0
    if isinstance(payload, dict):
        for key in ("deleted_delineation", "deleted_rules", "deleted_reasoning"):
            value = payload.get(key)
            if isinstance(value, int):
                deleted += value
    _print(payload, args.json, f"reset {args.signal}: {deleted} cached files")
    return 0


def cmd_signals_context_get(args: argparse.Namespace) -> int:
    from app.patients import read_signal_context

    payload = read_signal_context(*_patient_roots(), str(args.patient), str(args.signal))
    _print(payload, args.json, _chars_line(str(payload.get("signal_id") or args.signal), payload.get("text")))
    return 0


def cmd_signals_context_add(args: argparse.Namespace) -> int:
    from app.patients import add_signal_context

    filename, data = _read_named(str(args.path), "Context file")
    payload = add_signal_context(
        *_patient_roots(),
        str(args.patient),
        str(args.signal),
        filename,
        data,
    )
    warning = " ".join(str(payload.get("warning") or "").split()) if isinstance(payload, dict) else ""
    text = f"{args.signal} context"
    if warning:
        text = f"{text}: {warning}"
    _print(payload, args.json, text)
    return 0


def cmd_signals_context_set(args: argparse.Namespace) -> int:
    from app.patients import update_signal_context_text

    payload = update_signal_context_text(
        *_patient_roots(),
        str(args.patient),
        str(args.signal),
        _exclusive_text(args),
    )
    _print(payload, args.json, _chars_line(str(payload.get("signal_id") or args.signal), payload.get("text")))
    return 0


def cmd_signals_context_reset(args: argparse.Namespace) -> int:
    from app.patients import reset_signal_context_text

    payload = reset_signal_context_text(*_patient_roots(), str(args.patient), str(args.signal))
    _print(payload, args.json, _chars_line(str(payload.get("signal_id") or args.signal), payload.get("text")))
    return 0


def cmd_signals_context_delete(args: argparse.Namespace) -> int:
    from app.patients import delete_signal_context

    payload = delete_signal_context(*_patient_roots(), str(args.patient), str(args.signal))
    _print(payload, args.json, f"deleted context {payload.get('deleted')}")
    return 0


def _annotation_count(payload: dict[str, Any]) -> int:
    return (
        len(payload.get("diagnoses") or [])
        + len(payload.get("events") or [])
        + len(payload.get("ranges") or [])
    )


def cmd_signals_annotations_get(args: argparse.Namespace) -> int:
    from app.annotations import read_signal_annotations

    payload = read_signal_annotations(*_patient_roots(), str(args.patient), str(args.signal))
    count = _annotation_count(payload) if isinstance(payload, dict) else 0
    _print(payload, args.json, f"{payload.get('signal_id') or args.signal}: {count} annotations")
    return 0


def cmd_signals_annotations_set(args: argparse.Namespace) -> int:
    from app.annotations import AnnotationsPutRequest, update_signal_annotations

    raw = json.loads(_exclusive_text(args))
    if not isinstance(raw, dict):
        raise ValueError("Annotations JSON must be an object")
    body = AnnotationsPutRequest.model_validate(raw)
    payload = update_signal_annotations(
        *_patient_roots(),
        str(args.patient),
        str(args.signal),
        body,
    )
    count = _annotation_count(payload) if isinstance(payload, dict) else 0
    _print(payload, args.json, f"{payload.get('signal_id') or args.signal}: {count} annotations")
    return 0


def _require_upload_label(signal_id: str) -> Path:
    from fastapi import HTTPException, status

    from app.config import settings
    from symptom_detection.signal_catalog import decode_signal_id, find_record

    text = str(signal_id or "").strip()
    if ":" not in text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Invalid signal id {text!r}. "
                "Uploaded ids look like uploaded:patient/recording."
            ),
        )
    kind = text.split(":", 1)[0]
    if kind != "uploaded":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"{text} is a dataset recording, not an upload. "
                "Diagnosis labels can only be edited on uploaded recordings."
            ),
        )
    decode_signal_id(text)
    record = find_record(
        text,
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
    )
    if record.json_path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Uploaded recording {text} has no label.json.",
        )
    return record.json_path


def _diagnosis_entry(label: str, *, must_not_call: bool) -> dict[str, str]:
    from ecgpipeline.signal_labels import parse_signal_labels

    raw: dict[str, str] = {"label": label}
    if must_not_call:
        raw["group"] = MUST_NOT_CALL_GROUP
    parsed = parse_signal_labels({"diagnoses": [raw]})["diagnoses"]
    if not parsed:
        raise ValueError(f"Diagnosis label {label!r} is empty.")
    return parsed[0]


def _edit_diagnoses(
    diagnoses: list[dict[str, Any]],
    *,
    add: list[str],
    remove: list[str],
    must_not_call: list[str],
) -> list[dict[str, str]]:
    from ecgpipeline.signal_labels import parse_signal_labels

    overlap = sorted(set(add) & set(must_not_call))
    if overlap:
        raise ValueError(f"{overlap[0]} cannot be both --add and --must-not-call.")
    rows = [dict(item) for item in diagnoses if isinstance(item, dict)]
    for label in remove:
        rows = [row for row in rows if row.get("label") != label]
    for label in add:
        rows = [row for row in rows if row.get("label") != label]
        rows.append(_diagnosis_entry(label, must_not_call=False))
    for label in must_not_call:
        rows = [row for row in rows if row.get("label") != label]
        rows.append(_diagnosis_entry(label, must_not_call=True))
    return list(parse_signal_labels({"diagnoses": rows})["diagnoses"])


def _split_diagnoses(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    positive: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if row.get("group") == MUST_NOT_CALL_GROUP:
            blocked.append(row)
        else:
            positive.append(row)
    return positive, blocked


def _label_payload(signal_id: str, path: Path, diagnoses: list[dict[str, Any]]) -> dict[str, Any]:
    positive, blocked = _split_diagnoses(diagnoses)
    return {
        "signal_id": signal_id,
        "label_path": str(path),
        "diagnoses": positive,
        "must_not_call": blocked,
    }


def _label_text(payload: dict[str, Any]) -> str:
    diagnoses = ", ".join(str(item.get("label")) for item in payload["diagnoses"]) or "(none)"
    blocked = ", ".join(str(item.get("label")) for item in payload["must_not_call"]) or "(none)"
    return f"diagnoses: {diagnoses} | must_not_call: {blocked}"


def _read_labels(path: Path) -> list[dict[str, Any]]:
    from app.signal_labels import load_companion_json
    from ecgpipeline.signal_labels import empty_labels, parse_signal_labels

    raw = load_companion_json(path)
    parsed = parse_signal_labels(raw if isinstance(raw, dict) else None)
    base = empty_labels()
    base["diagnoses"] = list(parsed.get("diagnoses") or [])
    return list(base["diagnoses"])


def cmd_labels_get(args: argparse.Namespace) -> int:
    path = _require_upload_label(str(args.signal))
    payload = _label_payload(str(args.signal), path, _read_labels(path))
    _print(payload, args.json, _label_text(payload))
    return 0


def cmd_labels_set(args: argparse.Namespace) -> int:
    add = [str(item) for item in (args.add or [])]
    remove = [str(item) for item in (args.remove or [])]
    blocked = [str(item) for item in (args.must_not_call or [])]
    if not add and not remove and not blocked:
        raise ValueError("Pass --add, --remove, or --must-not-call.")
    path = _require_upload_label(str(args.signal))
    from app.signal_labels import load_companion_json

    raw = load_companion_json(path)
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name} must be a JSON object.")
    edited = _edit_diagnoses(_read_labels(path), add=add, remove=remove, must_not_call=blocked)
    raw["diagnoses"] = edited
    path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    payload = _label_payload(str(args.signal), path, edited)
    _print(payload, args.json, _label_text(payload))
    return 0


def cmd_sources_versions(args: argparse.Namespace) -> int:
    from app.extractor_service import create_package_version, get_extractor_source

    name = str(args.name)
    if args.create:
        mode = str(args.mode or "empty")
        if mode not in {"empty", "copy"}:
            raise ValueError("--mode must be empty or copy.")
        copy_from = str(args.copy_from or "").strip() or None
        dest = str(args.dest or "").strip() or None
        if mode == "copy" and not copy_from:
            raise ValueError("Copy mode needs --copy-from VERSION.")
        payload = create_package_version(name, mode, copy_from, dest)
        created = payload.get("created_version") if isinstance(payload, dict) else ""
        _print(payload, args.json, f"created {created}".strip())
        return 0
    if args.mode or args.copy_from or args.dest:
        raise ValueError("Pass --create to make a version. Without it, versions only lists editions.")
    payload = get_extractor_source(name)
    versions = payload.get("versions") if isinstance(payload, dict) else None
    if args.json:
        _print(payload, True, "")
        return 0
    if not versions:
        print("no versions")
        return 0
    for version in versions:
        print(version)
    return 0


def cmd_sources_rebuild(args: argparse.Namespace) -> int:
    from app.extractor_service import rebuild_generated_documents

    version = str(args.version or "").strip() or None
    payload = rebuild_generated_documents(str(args.name), version)
    text = f"{payload.get('version')} {payload.get('n_documents')} documents"
    _print(payload, args.json, text)
    return 0


def cmd_sources_extract(args: argparse.Namespace) -> int:
    from app.extractor_service import run_status, start_run

    version = str(args.version or "").strip() or None
    mode = str(args.mode or "").strip() or None
    if mode is not None and mode not in {"extract", "toc", "plan", "outline"}:
        raise ValueError("--mode must be extract, toc, plan, or outline.")
    payload = start_run(str(args.name), version, mode)
    if args.wait:
        run_id = str(payload.get("id") or "")
        if not run_id:
            raise ValueError("Extraction start did not return a run id.")
        while str(payload.get("status") or "") not in _EXTRACT_DONE:
            _pause(0.5)
            payload = run_status(run_id)
    if args.wait:
        text = f"{payload.get('id')} {payload.get('status')}"
    else:
        text = str(payload.get("id") or "")
    _print(payload, args.json, text)
    failed = _failure(payload, {"failed"}, "Extraction failed.")
    if failed:
        print(failed, file=sys.stderr)
        return 1
    return 0


def cmd_sources_extract_status(args: argparse.Namespace) -> int:
    from app.extractor_service import run_status

    payload = run_status(str(args.run_id))
    _print(payload, args.json, f"{payload.get('id')} {payload.get('status')}")
    return 0


def cmd_sources_extract_stop(args: argparse.Namespace) -> int:
    from app.extractor_service import stop_run

    payload = stop_run(str(args.run_id))
    _print(payload, args.json, f"{payload.get('id')} {payload.get('status')}")
    return 0


def case_requested_limit(raw: str | None) -> float | None:
    from ecgpipeline.cli_eval import CLI_DEFAULT_COST_LIMIT_USD, _parse_cost_limit

    if raw is None or not str(raw).strip():
        return CLI_DEFAULT_COST_LIMIT_USD
    return _parse_cost_limit(raw)


def _case_session_start_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    graph_root, signal_root, uploaded_root = _roots()
    start, end = _window(getattr(args, "window", None))
    return {
        "patient_id": str(args.patient),
        "signal_id": str(args.signal),
        "graph_path": str(args.kb),
        "graph_root": graph_root,
        "signal_root": signal_root,
        "uploaded_root": uploaded_root,
        "delineation_strategy": _delineator(getattr(args, "delineator", None)),
        "window_start_sample": start,
        "window_end_sample": end,
    }


def _load_mapping_picks(path: str) -> list[dict[str, Any]]:
    file_path = Path(str(path or ""))
    if not file_path.is_file():
        raise FileNotFoundError(f"Picks file not found: {path}")
    try:
        parsed = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"--picks must be a JSON list ({exc.msg}).") from exc
    if not isinstance(parsed, list):
        raise ValueError("--picks must be a JSON list.")
    return [dict(item) for item in parsed if isinstance(item, dict)]


def _wait_case_run_ready(session_id: str, *, timeout: float = 600.0) -> None:
    from app.case_session import get_case_session

    deadline = time.time() + timeout
    while time.time() < deadline:
        state = get_case_session(str(session_id)).public_state()
        if state.get("run_ready"):
            return
        status_text = str(state.get("status") or "")
        if status_text in {"error", "stopped"}:
            raise ValueError(f"Case session {session_id} ended before a run could start.")
        _pause(0.25)
    raise ValueError(f"Case session {session_id} did not become run-ready in time.")


def _wait_reasoning_run(run_id: str) -> dict[str, Any]:
    from app.reasoning_service import reasoning_run_status

    payload = reasoning_run_status(str(run_id))
    while str(payload.get("status") or "") == "running":
        _pause(0.25)
        payload = reasoning_run_status(str(run_id))
    return payload


def _case_report_payload(session_id: str) -> dict[str, Any]:
    from app.case_session import get_case_session
    from app.reasoning_service import reasoning_run_dir_for_id, reasoning_run_status
    from reasoning.paths import REPORT_JSON_FILENAME

    session = get_case_session(str(session_id))
    run_id = str(session.reasoning_run_id or "")
    if not run_id:
        raise ValueError(f"Case session {session_id} has no reasoning run.")
    status = reasoning_run_status(run_id)
    run_dir = reasoning_run_dir_for_id(run_id)
    report_path = run_dir / REPORT_JSON_FILENAME
    return {
        "session_id": session.id,
        "reasoning_run_id": run_id,
        "status": status.get("status"),
        "report_submitted": status.get("report_submitted"),
        "stop_reason": status.get("stop_reason"),
        "report_path": str(report_path) if report_path.is_file() else None,
    }


def cmd_case_start(args: argparse.Namespace) -> int:
    from app.case_session import start_case_session
    from reasoning.context_tabs import builtin_context_tabs_fn

    session = start_case_session(
        **_case_session_start_kwargs(args),
        context_tabs_fn=builtin_context_tabs_fn,
        synchronous=False,
    )
    payload = session.public_state()
    _print(payload, args.json, f"{payload.get('id')} {payload.get('status')}")
    return 0


def cmd_case_status(args: argparse.Namespace) -> int:
    from app.case_session import get_case_session

    payload = get_case_session(str(args.session)).public_state()
    _print(payload, args.json, f"{payload.get('id')} {payload.get('status')}")
    return 0


def cmd_case_review_show(args: argparse.Namespace) -> int:
    from app.case_session import get_case_session

    payload = get_case_session(str(args.session)).mapping_review_payload()
    _print(payload, args.json, f"{args.session} review")
    return 0


def cmd_case_review_accept(args: argparse.Namespace) -> int:
    from app.case_session import get_case_session

    picks = _load_mapping_picks(str(args.picks))
    payload = get_case_session(str(args.session)).accept_mapping_review(picks)
    _print(payload, args.json, f"{payload.get('id')} {payload.get('status')}")
    return 0


def cmd_case_run(args: argparse.Namespace) -> int:
    from app.case_session import get_case_session

    cost_limit = case_requested_limit(getattr(args, "cost_limit", None))
    _wait_case_run_ready(str(args.session))
    session = get_case_session(str(args.session))
    agent = str(args.agent or "").strip() or None
    state = session.request_run(agent=agent, cost_limit_usd=cost_limit)
    run_id = str(state.get("reasoning_run_id") or session.reasoning_run_id or "")
    if not args.no_wait and run_id:
        run_status = _wait_reasoning_run(run_id)
        merged = {**state, "reasoning_run": run_status}
        _print(merged, args.json, f"{run_id} {run_status.get('status')}")
        if str(run_status.get("status") or "") == "failed":
            print("Reasoning run failed.", file=sys.stderr)
            return 1
        return 0
    _print(state, args.json, f"{state.get('id')} {run_id} running")
    return 0


def cmd_case_set_value(args: argparse.Namespace) -> int:
    from app.case_session import get_case_session

    payload = get_case_session(str(args.session)).save_patient_draft(
        {str(args.node): _cli_value(args.value)},
    )
    _print(payload, args.json, "drafted")
    return 0


def cmd_case_set_lab(args: argparse.Namespace) -> int:
    from app.case_session import get_case_session

    lab = {
        "metric": str(args.metric or "troponin"),
        "value": _cli_value(args.value),
        "unit": str(args.unit or ""),
        "url": _cli_value(args.url) if args.url not in (None, "") else None,
        "assay": str(args.assay or ""),
        "time": str(args.time or ""),
        "role": str(args.role or ""),
        "hours_after_procedure": _cli_value(args.hours) if args.hours not in (None, "") else None,
    }
    payload = get_case_session(str(args.session)).save_patient_draft(labs=[lab])
    _print(payload, args.json, "drafted")
    return 0


def cmd_case_update_report(args: argparse.Namespace) -> int:
    from app.case_session import REPORT_UPDATE_COST_LIMIT_DETAIL, get_case_session
    from app.reasoning_service import llm_for_reasoning_run
    from graph_building.cost import CostLimitReached

    from fastapi import HTTPException

    session = get_case_session(str(args.session))
    try:
        session.require_run_agent()  # before any model is resolved
    except HTTPException as exc:
        print(exc.detail, file=sys.stderr)
        return 1
    llm, _name = llm_for_reasoning_run()
    try:
        payload = session.update_report(llm)
    except CostLimitReached:
        print(REPORT_UPDATE_COST_LIMIT_DETAIL, file=sys.stderr)
        return 1
    deleted = isinstance(payload, dict) and payload.get("run_deleted") is True
    saved = not (isinstance(payload, dict) and payload.get("saved") is False)
    text = "updated; run_deleted: true (the report run is gone, the values were applied)" if deleted else "updated"
    if not saved:
        text += "; values applied but not saved to disk, close the file"
    _print(payload, args.json, text)
    return 0


def _cli_value(raw: Any) -> Any:
    text = str(raw if raw is not None else "").strip()
    if text.lower() in {"true", "false"}:
        return text.lower() == "true"
    try:
        if "." in text:
            return float(text)
        return int(text)
    except ValueError:
        return text


MAPPING_RUN_ONE_DOCUMENTED_MODEL = "openai/gpt-6-luna"


def _mapping_run_one_cost_limit(raw: str | None) -> float:
    from ecgpipeline.cli_eval import CLI_DEFAULT_COST_LIMIT_USD, _parse_cost_limit

    text = str(raw if raw is not None else "").strip()
    if not text:
        return CLI_DEFAULT_COST_LIMIT_USD
    value = _parse_cost_limit(text)
    if value is None:
        return CLI_DEFAULT_COST_LIMIT_USD
    return value


def _mapping_run_one_model(raw: str) -> str:
    explicit = str(raw or "").strip()
    if explicit:
        return explicit
    from ecgpipeline.llm_settings import connection_for

    saved = str(connection_for("patient_assignment").model or "").strip()
    if saved:
        return saved
    return MAPPING_RUN_ONE_DOCUMENTED_MODEL


def cmd_mapping_run_one(args: argparse.Namespace) -> int:
    """Paid single-patient mapping V2. Stan runs this; tests do not."""
    import uuid

    from app.evaluation_cost import cost_path, job_budget, load_rows, note_open_budget, summarize_rows

    cost_limit = _mapping_run_one_cost_limit(getattr(args, "cost_limit", None))
    from app.mapping_service import run_patient_mapping
    from app.patient_assignment import leaf_patient_nodes
    from app.graph_service import validate_graph_path
    from app.patients import documents_for_signal
    from app.config import settings
    from ecgpipeline.atomic_io import replace_text
    from ecgpipeline.demo_fixture import load_meta
    from ecgpipeline.paths import GENERATED_ROOT
    from mapping.paths import AGENT_NAME

    meta = load_meta()
    patient = str(args.patient or meta["patient_id"])
    signal = str(args.signal or meta["signal_id"])
    graph = str(args.graph or meta["kb_rel"])
    from app.evaluation_agents import default_version

    from app.mapping_service import require_mapping_version

    version = require_mapping_version(str(args.version or default_version("patient_values") or AGENT_NAME))
    path = validate_graph_path(graph, settings.graph_root_resolved)
    nodes = leaf_patient_nodes(path)
    documents = documents_for_signal(signal, settings.signal_root_resolved, settings.uploaded_signal_root_resolved)
    model = _mapping_run_one_model(str(getattr(args, "model", "") or ""))
    ledger_dir = GENERATED_ROOT / "mapping_cli_runs" / uuid.uuid4().hex
    ledger_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "kind": "mapping_run_one",
        "patient_id": patient,
        "signal_id": signal,
        "model": model,
        "cost_limit_usd": cost_limit,
    }
    replace_text(
        ledger_dir / "run_manifest.json",
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
    )
    with job_budget(cost_limit, run_path=ledger_dir, phase="mapping") as budget:
        note_open_budget(ledger_dir, budget, source="request", phase="mapping")
        artifact = run_patient_mapping(
            documents,
            nodes,
            model=model,
            graph_path=graph,
            patient_id=patient,
            signal_id=signal,
            publish=True,
            prompt_version=version,
        )
    spend = summarize_rows(load_rows(ledger_dir))
    ledger_path = cost_path(ledger_dir)
    summary = {
        "version": version,
        "model": model,
        "cost_limit_usd": cost_limit,
        "cost_ledger_path": str(ledger_path),
        "cost_total_usd": spend.get("usd"),
        "cost_usd_known": spend.get("usd_known"),
        "patient_id": patient,
        "signal_id": signal,
        "status": artifact.get("status"),
        "lead_invoked": artifact.get("lead_invoked"),
        "note_count": len(artifact.get("notes") or []),
        "rules_projection_digest": artifact.get("rules_projection_digest"),
    }
    _print(summary, args.json, f"{version} {summary['status']} notes={summary['note_count']}")
    return 0 if artifact.get("status") == "complete" else 1


def cmd_case_report(args: argparse.Namespace) -> int:
    payload = _case_report_payload(str(args.session))
    text = f"{payload.get('reasoning_run_id')} {payload.get('status')} {payload.get('report_path') or '-'}"
    _print(payload, args.json, text)
    return 0


def cmd_case_run_all(args: argparse.Namespace) -> int:
    from app.case_session import get_case_session, start_case_session
    from reasoning.context_tabs import builtin_context_tabs_fn

    session = start_case_session(
        **_case_session_start_kwargs(args),
        context_tabs_fn=builtin_context_tabs_fn,
        synchronous=True,
    )
    picks = _load_mapping_picks(str(args.picks))
    mapping_state = str(session.public_state().get("stages", {}).get("mapping", {}).get("state") or "")
    if mapping_state == "action_required":
        session.accept_mapping_review(picks)
    agent = str(args.agent or "").strip() or None
    cost_limit = case_requested_limit(getattr(args, "cost_limit", None))
    state = session.request_run(agent=agent, cost_limit_usd=cost_limit)
    run_id = str(state.get("reasoning_run_id") or session.reasoning_run_id or "")
    if not run_id:
        raise ValueError("Case run-all did not start a reasoning run.")
    run_status = _wait_reasoning_run(run_id)
    report = _case_report_payload(session.id)
    payload = {
        "session_id": session.id,
        "reasoning_run_id": run_id,
        "reasoning_status": run_status.get("status"),
        "stop_reason": run_status.get("stop_reason"),
        "report": report,
    }
    _print(payload, args.json, f"{session.id} {run_id} {run_status.get('status')}")
    if str(run_status.get("status") or "") == "failed":
        print("Reasoning run failed.", file=sys.stderr)
        return 1
    return 0


def _add_case_session_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--patient", required=True, help="Patient id")
    parser.add_argument("--signal", required=True, help="Recording id")
    parser.add_argument("--kb", required=True, help="Knowledge-graph path")
    parser.add_argument("--delineator", default="", help="Delineation strategy name")
    parser.add_argument(
        "--window",
        default="",
        help="Analysis window as START:END sample indexes",
    )


def _add_case_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--agent",
        default="",
        help="Reasoning agent (default: saved UI preference or V10)",
    )
    parser.add_argument(
        "--cost-limit",
        default="",
        metavar="USD",
        help="Reasoning spend cap for this run (default: 2.0). 0 refuses every paid call.",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Return after starting the reasoning run without waiting for completion",
    )


def _json_parent() -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--json", action="store_true", help="Print one JSON object on stdout")
    return parent


def _add_patient_signal(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--patient", required=True, help="Patient id")
    parser.add_argument("--signal", required=True, help="Recording id")


def _add_text_source(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Replacement text. An empty string is a real save.")
    group.add_argument("--text-file", help="Read replacement text from this file")


def _add_run_inputs(parser: argparse.ArgumentParser, *, agent_required: bool) -> None:
    parser.add_argument("--agent", required=agent_required, default="", help="Agent package name")
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="NAME:VERSION",
        help="Source edition to include (repeatable). Omit to use the saved selection.",
    )
    parser.add_argument(
        "--source-note",
        action="append",
        default=[],
        metavar="NAME:VERSION=TEXT",
        help="Operator note for one source edition (repeatable)",
    )
    parser.add_argument("--prompt", default="", help="Operator instructions")
    parser.add_argument("--prompt-file", default="", help="Read operator instructions from this file")


def add_app_commands(sub: argparse._SubParsersAction) -> None:
    json_parent = _json_parent()

    kb = sub.add_parser("kb", help="Knowledge-graph builds without the viewer")
    kb_sub = kb.add_subparsers(dest="kb_cmd", required=True)

    start = kb_sub.add_parser("start", parents=[json_parent], help="Start a graph-builder run")
    _add_run_inputs(start, agent_required=True)
    start.add_argument("--fork-from", default="", help="Parent run folder name")
    start.add_argument("--continue-from", default="", help="Prepared run folder to launch")
    start.add_argument("--graph", default="", help="Graph path passed through to the builder")
    start.add_argument(
        "--wait",
        action="store_true",
        help="Stay in the foreground until the run ends",
    )
    start.set_defaults(func=_guard(cmd_kb_start))

    fork = kb_sub.add_parser("fork", parents=[json_parent], help="Copy a run into a new folder")
    fork.add_argument("--graph", required=True, help="Saved run or checkpoint to copy")
    _add_run_inputs(fork, agent_required=False)
    fork.set_defaults(func=_guard(cmd_kb_fork))

    carry = kb_sub.add_parser("continue", parents=[json_parent], help="Resume an unfinished run")
    carry.add_argument("run_id")
    _add_run_inputs(carry, agent_required=False)
    carry.set_defaults(func=_guard(cmd_kb_continue))

    stop = kb_sub.add_parser("stop", parents=[json_parent], help="Stop a builder run")
    stop.add_argument("run_id")
    stop.add_argument(
        "--mode",
        choices=["checkpoint", "end_of_turn", "immediate"],
        default="checkpoint",
    )
    stop.set_defaults(func=_guard(cmd_kb_stop))

    abandon = kb_sub.add_parser("abandon", parents=[json_parent], help="Kill a run and restore its last checkpoint")
    abandon.add_argument("run_id")
    abandon.set_defaults(func=_guard(cmd_kb_abandon))

    status = kb_sub.add_parser("status", parents=[json_parent], help="Read one builder run")
    status.add_argument("run_id")
    status.set_defaults(func=_guard(cmd_kb_status))

    listing = kb_sub.add_parser("list", parents=[json_parent], help="List builder runs")
    listing.set_defaults(func=_guard(cmd_kb_list))

    compare = kb_sub.add_parser("compare", parents=[json_parent], help="Compare two graphs")
    compare.add_argument("graph_a")
    compare.add_argument("graph_b")
    compare.add_argument(
        "--match-diagnoses",
        action="store_true",
        help="Run the diagnosis matcher and replace the saved decisions for this pair.",
    )
    compare.add_argument(
        "--matcher",
        choices=("earlier", "kb_matching-V1"),
        default="earlier",
        help="earlier keeps the saved matcher. kb_matching-V1 runs the new agent.",
    )
    compare.add_argument(
        "--cost-limit",
        default="",
        help="USD limit for the whole compare. Empty: a match refuses before any send.",
    )
    compare.set_defaults(func=_guard(cmd_kb_compare))

    sex_enum = kb_sub.add_parser(
        "make-sex-enum",
        help="Build run_20261028_175641_sex_enum from the committed demo patch (STA-335)",
    )
    sex_enum.add_argument(
        "--force",
        action="store_true",
        help="Delete the output run folder if it already exists",
    )
    sex_enum.add_argument("--source", default="", help="Override source run directory")
    sex_enum.add_argument("--output", default="", help="Override output run directory")
    sex_enum.add_argument("--patch", default="", help="Override sex_enum.patch path")
    sex_enum.add_argument("--stamp", default="", help="Override kb_stamp.json path")
    sex_enum.add_argument(
        "--no-git-check",
        action="store_true",
        help="Skip git status check on the source folder (tests only)",
    )
    sex_enum.set_defaults(func=_guard(cmd_kb_make_sex_enum))

    demo = sub.add_parser("demo", help="Committed demo fixtures")
    demo_sub = demo.add_subparsers(dest="demo_cmd", required=True)
    load_e = demo_sub.add_parser(
        "load-e",
        help="Load data/demo/E (patient E + Run 12 mapping/reasoning/report) with zero LLM calls",
    )
    load_e.add_argument(
        "--kb",
        required=True,
        help="Active KB graph path (must hash to the fixture kb_hash)",
    )
    load_e.add_argument("--fixture", default="", help="Override data/demo/E")
    load_e.add_argument("--uploaded-root", default="", help="Override data/uploaded")
    load_e.add_argument("--generated-root", default="", help="Override data/generated")
    load_e.set_defaults(func=_guard(cmd_demo_load_e))
    build_showcase = demo_sub.add_parser(
        "build-showcase",
        help="Build the showcase crops, twins and scenario records of data/datasets/demo",
    )
    build_showcase.add_argument("--out", default="", help="Output dataset folder (default: data/datasets/demo)")
    build_showcase.add_argument("--datasets", default="", help="Datasets root with the parents (default: data/datasets)")
    build_showcase.add_argument("--force", action="store_true", help="Rebuild records that already exist")
    build_showcase.set_defaults(func=_guard(cmd_demo_build_showcase))



    signals = sub.add_parser("signals", help="Recordings, evaluation, and reasoning")
    signals_sub = signals.add_subparsers(dest="signals_cmd", required=True)
    evaluate = signals_sub.add_parser(
        "evaluate",
        parents=[json_parent],
        help="Free-mode rule evaluation for one recording window",
    )
    evaluate.add_argument("--kb", required=True, help="Graph path")
    evaluate.add_argument("--signal", required=True, help="Recording id")
    evaluate.add_argument(
        "--delineator",
        default="",
        help="Delineator name, or ground_truth. Stored on the result.",
    )
    evaluate.add_argument("--window", default="", help="START:END sample indexes")
    evaluate.add_argument("--patient-values", default="", help="JSON object of patient values")
    evaluate.set_defaults(func=_guard(cmd_signals_evaluate))

    reason = signals_sub.add_parser(
        "reason",
        parents=[json_parent],
        help="Run diagnosis reasoning for one window in this process",
    )
    reason.add_argument("--kb", required=True, help="Graph path")
    reason.add_argument("--signal", required=True, help="Recording id")
    reason.add_argument("--agent", default="V10", help="Reasoning agent package (default: V10)")
    reason.add_argument("--delineator", default="", help="Delineator name, or ground_truth")
    reason.add_argument("--window", default="", help="START:END sample indexes")
    reason.set_defaults(func=_guard(cmd_signals_reason))

    migrate = signals_sub.add_parser(
        "migrate-labels",
        parents=[json_parent],
        help="Keep context.txt to age, sex, height, and weight and move every other field into label.json",
    )
    migrate.add_argument(
        "--folder",
        required=True,
        help="Dataset folder. Nested recordings are rewritten. The folder itself is rewritten when it is one recording.",
    )
    migrate.set_defaults(func=_guard(cmd_signals_migrate_labels))

    upload = signals_sub.add_parser(
        "upload",
        parents=[json_parent],
        help="Upload a recording for one patient",
    )
    upload.add_argument("--patient", required=True, help="Patient id")
    upload.add_argument("--npy", required=True, help="ECG matrix .npy")
    upload.add_argument("--metadata", required=True, help="Companion .json with fs and channels")
    upload.add_argument(
        "--context",
        default="",
        help="Optional patient context .txt, .md, or .pdf. Stored as written (age, sex, height, weight). Not filtered.",
    )
    upload.set_defaults(func=_guard(cmd_signals_upload))

    signal_rename = signals_sub.add_parser(
        "rename",
        parents=[json_parent],
        help="Rename an uploaded recording",
    )
    signal_rename.add_argument("--patient", required=True, help="Patient id")
    signal_rename.add_argument("--signal", required=True, help="Recording id")
    signal_rename.add_argument("--name", required=True, help="New recording name")
    signal_rename.set_defaults(func=_guard(cmd_signals_rename))

    signal_delete = signals_sub.add_parser(
        "delete",
        parents=[json_parent],
        help="Delete an uploaded recording",
    )
    signal_delete.add_argument("--patient", required=True, help="Patient id")
    signal_delete.add_argument("--signal", required=True, help="Recording id")
    signal_delete.set_defaults(func=_guard(cmd_signals_delete))

    reset_cache = signals_sub.add_parser(
        "reset-cache",
        parents=[json_parent],
        help="Drop cached delineation, rules, and reasoning for one recording",
    )
    reset_cache.add_argument("--signal", required=True, help="Recording id")
    reset_cache.set_defaults(func=_guard(cmd_signals_reset_cache))

    context = signals_sub.add_parser("context", help="Per-recording context text")
    context_sub = context.add_subparsers(dest="signals_context_cmd", required=True)
    context_get = context_sub.add_parser("get", parents=[json_parent], help="Read context text")
    _add_patient_signal(context_get)
    context_get.set_defaults(func=_guard(cmd_signals_context_get))
    context_add = context_sub.add_parser("add", parents=[json_parent], help="Attach a context document")
    _add_patient_signal(context_add)
    context_add.add_argument("path", metavar="FILE", help="Context .txt, .md, or .pdf")
    context_add.set_defaults(func=_guard(cmd_signals_context_add))
    context_set = context_sub.add_parser("set", parents=[json_parent], help="Replace context text")
    _add_patient_signal(context_set)
    _add_text_source(context_set)
    context_set.set_defaults(func=_guard(cmd_signals_context_set))
    context_reset = context_sub.add_parser("reset", parents=[json_parent], help="Restore the uploaded context")
    _add_patient_signal(context_reset)
    context_reset.set_defaults(func=_guard(cmd_signals_context_reset))
    context_delete = context_sub.add_parser("delete", parents=[json_parent], help="Remove context text")
    _add_patient_signal(context_delete)
    context_delete.set_defaults(func=_guard(cmd_signals_context_delete))

    annotations = signals_sub.add_parser("annotations", help="Clinician annotations")
    annotations_sub = annotations.add_subparsers(dest="signals_annotations_cmd", required=True)
    annotations_get = annotations_sub.add_parser("get", parents=[json_parent], help="Read annotations")
    _add_patient_signal(annotations_get)
    annotations_get.set_defaults(func=_guard(cmd_signals_annotations_get))
    annotations_set = annotations_sub.add_parser("set", parents=[json_parent], help="Replace annotations")
    _add_patient_signal(annotations_set)
    _add_text_source(annotations_set)
    annotations_set.set_defaults(func=_guard(cmd_signals_annotations_set))

    patients = sub.add_parser("patients", help="Patients, documents, and assignment")
    patients_sub = patients.add_subparsers(dest="patients_cmd", required=True)
    patient_list = patients_sub.add_parser("list", parents=[json_parent], help="List patients")
    patient_list.set_defaults(func=_guard(cmd_patients_list))
    patient_create = patients_sub.add_parser("create", parents=[json_parent], help="Create a patient")
    patient_create.add_argument("--name", required=True, help="Display name")
    patient_create.set_defaults(func=_guard(cmd_patients_create))
    patient_rename = patients_sub.add_parser("rename", parents=[json_parent], help="Rename a patient")
    patient_rename.add_argument("--patient", required=True, help="Patient id")
    patient_rename.add_argument("--name", required=True, help="New display name")
    patient_rename.set_defaults(func=_guard(cmd_patients_rename))
    patient_delete = patients_sub.add_parser(
        "delete",
        parents=[json_parent],
        help="Delete a patient that has no recordings",
    )
    patient_delete.add_argument("--patient", required=True, help="Patient id")
    patient_delete.set_defaults(func=_guard(cmd_patients_delete))

    documents = patients_sub.add_parser("documents", help="Documents attached to a patient")
    documents_sub = documents.add_subparsers(dest="documents_cmd", required=True)
    documents_add = documents_sub.add_parser(
        "add",
        parents=[json_parent],
        help="Attach .txt, .md, or .pdf files",
    )
    documents_add.add_argument("--patient", required=True, help="Patient id")
    documents_add.add_argument("files", nargs="+", metavar="FILE", help="Document files")
    documents_add.set_defaults(func=_guard(cmd_patients_documents_add))
    documents_rename = documents_sub.add_parser("rename", parents=[json_parent], help="Rename a document")
    documents_rename.add_argument("--patient", required=True, help="Patient id")
    documents_rename.add_argument("--link", required=True, help="Document link")
    documents_rename.add_argument("--name", required=True, help="New display name")
    documents_rename.set_defaults(func=_guard(cmd_patients_documents_rename))
    documents_remove = documents_sub.add_parser("remove", parents=[json_parent], help="Remove a document")
    documents_remove.add_argument("--patient", required=True, help="Patient id")
    documents_remove.add_argument("--link", required=True, help="Document link")
    documents_remove.set_defaults(func=_guard(cmd_patients_documents_remove))
    documents_text = documents_sub.add_parser("text", help="Edit or restore document text")
    documents_text_sub = documents_text.add_subparsers(dest="documents_text_cmd", required=True)
    documents_text_set = documents_text_sub.add_parser(
        "set",
        parents=[json_parent],
        help="Replace the readable text",
    )
    documents_text_set.add_argument("--patient", required=True, help="Patient id")
    documents_text_set.add_argument("--link", required=True, help="Document link")
    _add_text_source(documents_text_set)
    documents_text_set.set_defaults(func=_guard(cmd_patients_documents_text_set))
    documents_text_reset = documents_text_sub.add_parser(
        "reset",
        parents=[json_parent],
        help="Restore the uploaded text",
    )
    documents_text_reset.add_argument("--patient", required=True, help="Patient id")
    documents_text_reset.add_argument("--link", required=True, help="Document link")
    documents_text_reset.set_defaults(func=_guard(cmd_patients_documents_text_reset))

    records = patients_sub.add_parser(
        "records",
        parents=[json_parent],
        help="Read typed labs, meds, and visits for one recording",
    )
    records.add_argument("--patient", required=True, help="Patient id")
    records.add_argument("--signal", required=True, help="Recording id")
    records.add_argument("--kb", default="", help="Graph path when several caches exist")
    records.set_defaults(func=_guard(cmd_patients_records))

    assign = patients_sub.add_parser(
        "assign",
        parents=[json_parent],
        help="Assign patient values for one recording",
    )
    assign.add_argument("--kb", required=True, help="Graph path")
    assign.add_argument("--signal", required=True, help="Recording id")
    assign.add_argument(
        "--patient",
        default="",
        help="Patient id. Omit when the upload registry already owns the recording.",
    )
    assign.set_defaults(func=_guard(cmd_patients_assign))

    labels = sub.add_parser("labels", help="Diagnosis labels on uploaded recordings")
    labels_sub = labels.add_subparsers(dest="labels_cmd", required=True)
    get_labels = labels_sub.add_parser("get", parents=[json_parent], help="Read diagnosis labels")
    get_labels.add_argument("--signal", required=True, help="Uploaded recording id")
    get_labels.set_defaults(func=_guard(cmd_labels_get))
    set_labels = labels_sub.add_parser("set", parents=[json_parent], help="Edit diagnosis labels")
    set_labels.add_argument("--signal", required=True, help="Uploaded recording id")
    set_labels.add_argument("--add", action="append", default=[], metavar="DX", help="Add a diagnosis label")
    set_labels.add_argument("--remove", action="append", default=[], metavar="DX", help="Remove a diagnosis label")
    set_labels.add_argument(
        "--must-not-call",
        action="append",
        default=[],
        metavar="DX",
        help="Record a diagnosis the test must not call",
    )
    set_labels.set_defaults(func=_guard(cmd_labels_set))

    sources = sub.add_parser("sources", help="Source versions and extraction")
    sources_sub = sources.add_subparsers(dest="sources_cmd", required=True)

    versions = sources_sub.add_parser(
        "versions",
        parents=[json_parent],
        help="List source editions, or create one with --create",
    )
    versions.add_argument("name", help="Source package name")
    versions.add_argument("--create", action="store_true", help="Create an edition instead of listing")
    versions.add_argument("--mode", default="", help="With --create: empty (default) or copy")
    versions.add_argument("--copy-from", default="", help="Edition to copy when --mode copy")
    versions.add_argument("--dest", default="", help="Name of the edition to create")
    versions.set_defaults(func=_guard(cmd_sources_versions))

    rebuild = sources_sub.add_parser("rebuild", parents=[json_parent], help="Rebuild generated documents")
    rebuild.add_argument("name", help="Source package name")
    rebuild.add_argument("--version", default="", help="Edition folder (default: latest)")
    rebuild.set_defaults(func=_guard(cmd_sources_rebuild))

    extract = sources_sub.add_parser("extract", parents=[json_parent], help="Start source extraction")
    extract.add_argument("name", help="Source package name")
    extract.add_argument("--version", default="", help="Edition folder (default: latest)")
    extract.add_argument("--mode", default="", help="extract (default), toc, plan, or outline")
    extract.add_argument("--wait", action="store_true", help="Stay in the foreground until extraction ends")
    extract.set_defaults(func=_guard(cmd_sources_extract))

    extract_status = sources_sub.add_parser(
        "extract-status",
        parents=[json_parent],
        help="Read an extraction run",
    )
    extract_status.add_argument("run_id")
    extract_status.set_defaults(func=_guard(cmd_sources_extract_status))

    extract_stop = sources_sub.add_parser(
        "extract-stop",
        parents=[json_parent],
        help="Stop an extraction run",
    )
    extract_stop.add_argument("run_id")
    extract_stop.set_defaults(func=_guard(cmd_sources_extract_stop))

    case = sub.add_parser("case", help="Case sessions without the viewer")
    case_sub = case.add_subparsers(dest="case_cmd", required=True)

    case_start = case_sub.add_parser("start", parents=[json_parent], help="Start a case session")
    _add_case_session_inputs(case_start)
    case_start.set_defaults(func=_guard(cmd_case_start))

    case_status = case_sub.add_parser("status", parents=[json_parent], help="Read one case session")
    case_status.add_argument("session", help="Case session id")
    case_status.set_defaults(func=_guard(cmd_case_status))

    case_review = case_sub.add_parser("review", help="Mapping review for a case session")
    case_review_sub = case_review.add_subparsers(dest="case_review_cmd", required=True)

    case_review_show = case_review_sub.add_parser(
        "show",
        parents=[json_parent],
        help="Show mapping review picks and counts",
    )
    case_review_show.add_argument("session", help="Case session id")
    case_review_show.set_defaults(func=_guard(cmd_case_review_show))

    case_review_accept = case_review_sub.add_parser(
        "accept",
        parents=[json_parent],
        help="Accept mapping review picks",
    )
    case_review_accept.add_argument("session", help="Case session id")
    case_review_accept.add_argument(
        "--picks",
        required=True,
        help="JSON file with a list of mapping picks (same shape as the API body)",
    )
    case_review_accept.set_defaults(func=_guard(cmd_case_review_accept))

    case_run = case_sub.add_parser("run", parents=[json_parent], help="Start reasoning for a case session")
    case_run.add_argument("session", help="Case session id")
    _add_case_run_options(case_run)
    case_run.set_defaults(func=_guard(cmd_case_run))

    case_report = case_sub.add_parser("report", parents=[json_parent], help="Report status and file path")
    case_report.add_argument("session", help="Case session id")
    case_report.set_defaults(func=_guard(cmd_case_report))

    case_set_value = case_sub.add_parser(
        "set-value",
        parents=[json_parent],
        help="Draft one clinician node value. Nothing runs until update-report",
    )
    case_set_value.add_argument("session")
    case_set_value.add_argument("node")
    case_set_value.add_argument("value")
    case_set_value.set_defaults(func=_guard(cmd_case_set_value))

    case_set_lab = case_sub.add_parser(
        "set-lab",
        parents=[json_parent],
        help="Draft one raw lab row. Nothing runs until update-report",
    )
    case_set_lab.add_argument("session")
    case_set_lab.add_argument("metric")
    case_set_lab.add_argument("value")
    case_set_lab.add_argument("--unit", default="ng/L")
    case_set_lab.add_argument("--url", default="")
    case_set_lab.add_argument("--assay", default="")
    case_set_lab.add_argument("--time", default="")
    case_set_lab.add_argument("--role", default="post")
    case_set_lab.add_argument("--hours", default="")
    case_set_lab.set_defaults(func=_guard(cmd_case_set_lab))

    case_update = case_sub.add_parser(
        "update-report",
        parents=[json_parent],
        help="Apply drafted values and labs in one report update",
    )
    case_update.add_argument("session")
    case_update.set_defaults(func=_guard(cmd_case_update_report))

    mapping = sub.add_parser("mapping", help="Patient-context mapping")
    mapping_sub = mapping.add_subparsers(dest="mapping_cmd", required=True)
    run_one = mapping_sub.add_parser(
        "run-one",
        parents=[json_parent],
        help="Paid single-patient mapping V2 check on demo patient E",
        description=(
            "Paid single-patient mapping V2 check (about $0.02). "
            "See data/demo/README.md for the kb, load-e, and run-one commands. "
            "Defaults are demo patient E, its signal, mapping V2, and a $2.00 cap. "
            "Stan runs this; the test suite does not."
        ),
    )
    run_one.add_argument("--patient", default="")
    run_one.add_argument("--signal", default="")
    run_one.add_argument("--graph", default="")
    run_one.add_argument("--model", default="")
    run_one.add_argument("--version", default="V2")
    run_one.add_argument(
        "--cost-limit",
        default="",
        metavar="USD",
        help=(
            "Mapping spend cap for this run in USD "
            "(default: 2.0)"
        ),
    )
    run_one.set_defaults(func=_guard(cmd_mapping_run_one))

    case_run_all = case_sub.add_parser(
        "run-all",
        parents=[json_parent],
        help="Start session, accept picks, run reasoning, and report in one process",
    )
    _add_case_session_inputs(case_run_all)
    case_run_all.add_argument(
        "--picks",
        required=True,
        help="JSON file with mapping picks when review is required",
    )
    _add_case_run_options(case_run_all)
    case_run_all.set_defaults(func=_guard(cmd_case_run_all))

    from ecgpipeline.cli_eval import add_evaluate_commands

    add_evaluate_commands(sub, json_parent, _guard)
