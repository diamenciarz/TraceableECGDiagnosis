"""HTTP helpers for the Diagnosis Reasoning V5 run overlay (STA-122 / R12)."""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import threading
from datetime import datetime, timezone

import psutil
from pathlib import Path
from typing import Any, Callable, Mapping

from fastapi import HTTPException, status

logger = logging.getLogger(__name__)

from ecgpipeline.llm_cost import empty_cost as _empty_cost
from ecgpipeline.paths import REPO_ROOT
from graph_building.abandon import disk_run_status, unclean_exit_run
from graph_building.continuation import (
    CONTINUATION_FILENAME,
    load_continuation,
    load_progress,
    write_continuation,
    write_progress,
)
from graph_building.control import (
    clear_stop,
    parse_stop_mode,
    request_stop,
    stop_mode,
    stop_requested,
)
from graph_building.cost import align_cost_turns, cost_breakdowns, load_step_cost_series
from graph_building.workers import is_subagent_row
from graph_building.paths import RUN_MANIFEST_NAME
from ecgpipeline.step_records import execution_rows
from graph_building.progress import TURN_BUCKET, history_outline, history_window
from graph_building.run_metadata import note_run_finished, note_run_started, run_runtime
from graph_building.run_state import thaw
from reasoning.coverage import evidence_coverage_payload
from reasoning.checks import check_warnings_from_store
from reasoning.paths import (
    DEFAULT_AGENT_VERSION,
    REASONING_PID_FILENAME,
    REASONING_RUNS_ROOT,
    REPORT_JSON_FILENAME,
    parse_reasoning_run_id,
    reasoning_run_dir,
    resolve_reasoning_run_dir,
)
from reasoning.report_tools import _assemble
from reasoning.run_state import (
    CASE_STORE,
    CHECKS_STORE,
    LEDGER_STORE,
    EVIDENCE_STORE,
    MEMORY_STORE,
    REPORT_STORE,
    TASKS_STORE,
    ReasoningRunState,
    discard_reasoning_run_state,
    peek_reasoning_run_state,
)
from reasoning.run_scope import load_run_scope, save_run_scope, stamp_run_origin, union_slot_range
from reasoning.packages import load_package_run
from reasoning.seed import MissingWindowInput, seed_reasoning_run
from reasoning.turn_context import turn_context_for_run

REASONING_AGENTS_ROOT = REPO_ROOT / "data" / "reasoning_agents"
CASE_SESSION_REASONING_AGENT_DEFAULT = "V10"


def _registered_reasoning_agents() -> list[str]:
    from app.evaluation_agents import registered_versions

    return list(registered_versions("reasoning"))


def normalize_case_session_reasoning_agent(value: object) -> str:
    """Map a stored picker value onto a listed ``V<n>`` package.

    An empty value stays empty. ``rules_only`` and any name that is not a
    listed reasoning package become ``CASE_SESSION_REASONING_AGENT_DEFAULT``.
    """
    text = str(value or "").strip()
    if not text:
        return ""
    if text in _registered_reasoning_agents():
        return text
    return CASE_SESSION_REASONING_AGENT_DEFAULT


def resolve_case_session_reasoning_agent(
    requested: str | None = None,
    *,
    prefs: Mapping[str, Any] | None = None,
) -> str:
    """Resolve the reasoning package for a run.

    Explicit ``requested`` wins. Otherwise the stored preference is used only
    when ``case_session_reasoning_agent_chosen`` is true. A missing flag is
    false. The fallback is ``CASE_SESSION_REASONING_AGENT_DEFAULT`` (V10).
    Unknown names are a 400, not a silent fallback.
    """
    from app.ui_preferences import load_ui_preferences

    raw = str(requested or "").strip()
    if not raw:
        blob = prefs if prefs is not None else load_ui_preferences()
        if blob.get("case_session_reasoning_agent_chosen") is True:
            raw = normalize_case_session_reasoning_agent(blob.get("case_session_reasoning_agent"))
    name = raw or CASE_SESSION_REASONING_AGENT_DEFAULT
    registered = _registered_reasoning_agents()
    if name not in registered:
        _raise(
            status.HTTP_400_BAD_REQUEST,
            f"Unknown reasoning agent {name!r}. Registered: {', '.join(registered) or '(none)'}",
        )
    agent_path = REASONING_AGENTS_ROOT / name
    if not (agent_path / "run.py").is_file():
        _raise(
            status.HTTP_404_NOT_FOUND,
            f"Unknown agent {name!r}",
        )
    return name


EVALUATION_RUN_PREFIX = "evaluation:"


_LOCK = threading.Lock()
_RUNS: dict[str, dict[str, Any]] = {}
_RUN_FINISHED_LISTENERS: list[Callable[[str, str], None]] = []
RUN_EXECUTOR: Callable[..., None] | None = None
LLM_FACTORY: Callable[[], Any] | None = None


def _raise(status_code: int, detail: str) -> None:
    raise HTTPException(status_code=status_code, detail=detail)


def _file_stamp(path: Path) -> tuple[int, int]:
    try:
        st = path.stat()
        return int(st.st_mtime_ns), int(st.st_size)
    except OSError:
        return (0, 0)


def _skip_background_run() -> bool:
    if os.environ.get("ECGPIPELINE_TEST_WORKER"):
        return False
    return "pytest" in sys.modules


def _run_key_from_dir(run_dir: Path) -> str:
    root = REASONING_RUNS_ROOT.resolve()
    folder = Path(run_dir).resolve()
    try:
        rel = folder.relative_to(root)
        return str(rel).replace("\\", "/")
    except ValueError:
        return folder.name


def _stamp_run_kb_hash(run_dir: Path, graph_path: str) -> None:
    relative = str(graph_path or "").strip()
    if not relative:
        return
    try:
        from app.cache_resolve import kb_hash_for

        ident = kb_hash_for(relative)
    except Exception:
        return
    if not ident:
        return
    try:
        (Path(run_dir) / "kb_hash.txt").write_text(ident + "\n", encoding="utf-8")
    except OSError:
        return


def _reasoning_path_roots() -> list[Path]:
    return [REASONING_RUNS_ROOT.resolve()]


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _confine_run_id(raw: str) -> None:
    """Lexical confinement. No resolve of ``raw`` until this returns."""
    from app.folder_confine import refuse_unconfined
    from ecgpipeline.portable_paths import InvalidFolderPath, OutsideFolderPath

    roots = _reasoning_path_roots()
    try:
        refuse_unconfined(raw, roots, base=roots[0], allow_exact_root=True)
    except (InvalidFolderPath, OutsideFolderPath):
        _raise(status.HTTP_400_BAD_REQUEST, "Path escapes reasoning runs root")


def _run_dir_for_id(run_id: str) -> Path:
    original = str(run_id or "").strip()
    if not original:
        _raise(status.HTTP_400_BAD_REQUEST, "run id is required")
    _confine_run_id(original)
    raw = original.replace("\\", "/")
    given = Path(raw)
    if given.is_absolute():
        resolved = given.resolve()
        if any(_is_under(resolved, root) for root in _reasoning_path_roots()):
            return resolved
        _raise(status.HTTP_400_BAD_REQUEST, "Path escapes reasoning runs root")
    raw = raw.strip("/")
    if not raw:
        _raise(status.HTTP_400_BAD_REQUEST, "run id is required")
    try:
        graph_run_key, kind, dataset, name, agent_version = parse_reasoning_run_id(raw)
    except ValueError as exc:
        _raise(status.HTTP_400_BAD_REQUEST, str(exc))
    root = REASONING_RUNS_ROOT.resolve()
    resolved = resolve_reasoning_run_dir(
        graph_run_key,
        kind,
        dataset,
        name,
        agent_version,
    ).resolve()
    if resolved.is_dir():
        if root not in resolved.parents and resolved != root:
            _raise(status.HTTP_400_BAD_REQUEST, "Path escapes reasoning runs root")
        return resolved
    for allowed in _reasoning_path_roots():
        folder = (allowed / raw).resolve()
        if _is_under(folder, allowed) and folder.is_dir():
            return folder
    direct = (REASONING_RUNS_ROOT / raw).resolve()
    if direct.is_dir():
        if root not in direct.parents and direct != root:
            _raise(status.HTTP_400_BAD_REQUEST, "Path escapes reasoning runs root")
        return direct
    if root not in resolved.parents and resolved != root:
        _raise(status.HTTP_400_BAD_REQUEST, "Path escapes reasoning runs root")
    return resolved


def reasoning_run_dir_for_id(run_id: str) -> Path:
    """Resolve the on-disk folder for a reasoning run id."""
    return _run_dir_for_id(run_id)


def _run_dir_for_path(path: str) -> Path:
    original = str(path or "").strip()
    folded = original.replace("\\", "/")
    if not folded or folded.strip("/").lower() in {"empty", "new"}:
        _raise(status.HTTP_400_BAD_REQUEST, "No run path")
    return _run_dir_for_id(original)


def viewable_run_dir(path: str) -> Path:
    """Folder for a read-only view: an app run, or an evaluation run by its inspector id."""
    original = str(path or "").strip()
    if not original.startswith(EVALUATION_RUN_PREFIX):
        return _run_dir_for_path(original)
    from app.inspector_service import resolve_run_dir

    source, _relative, folder = resolve_run_dir(original)
    if source != "evaluation" or load_run_scope(folder).get("origin") != "evaluation":
        _raise(status.HTTP_404_NOT_FOUND, f"Unknown run {original!r}")
    return folder


def _run_parts(run_id: str) -> dict[str, str]:
    raw = str(run_id or "").replace("\\", "/").strip("/")
    parts = [item for item in raw.split("/") if item]
    if len(parts) < 4:
        return {
            "graph_run_key": parts[0] if parts else "",
            "kind": parts[1] if len(parts) > 1 else "",
            "dataset": parts[2] if len(parts) > 2 else "",
            "name": "",
            "agent_version": DEFAULT_AGENT_VERSION,
        }
    try:
        graph_run_key, kind, dataset, name, agent_version = parse_reasoning_run_id(raw)
    except ValueError:
        return {
            "graph_run_key": parts[0],
            "kind": parts[1],
            "dataset": parts[2],
            "name": "/".join(parts[3:]),
            "agent_version": DEFAULT_AGENT_VERSION,
        }
    return {
        "graph_run_key": graph_run_key,
        "kind": kind,
        "dataset": dataset,
        "name": name,
        "agent_version": agent_version,
    }


def _case_is_empty(run_dir: Path) -> bool:
    case = _store_payload(run_dir, CASE_STORE)
    return not case.get("candidates")


def _seed_run_case(
    run_dir: Path,
    *,
    agent_name: str,
    graph_run_key: str,
    recording_id: str,
    graph_path: str,
    slot_range: str,
    mapping_bundle: Mapping[str, Any] | None = None,
) -> None:
    try:
        seed_reasoning_run(
            run_dir,
            graph_path=graph_path,
            graph_run_key=graph_run_key,
            recording_id=recording_id,
            slot_range=slot_range,
            signal_id=recording_id,
            agent_name=agent_name,
            mapping_bundle=mapping_bundle if isinstance(mapping_bundle, Mapping) else None,
        )
    except MissingWindowInput as exc:
        _raise(status.HTTP_409_CONFLICT, str(exc))


def llm_for_reasoning_run() -> tuple[Any, str]:
    """The model for a reasoning or report-patch call. Tests replace ``LLM_FACTORY``."""
    return _llm_for_run()


def _llm_for_run() -> tuple[Any, str]:
    from app.evaluation_cost import bind_paid_llm

    if LLM_FACTORY is not None:
        llm = bind_paid_llm(LLM_FACTORY())
        name = (
            getattr(llm, "model_name", None)
            or getattr(llm, "model", None)
            or getattr(llm, "_llm_type", None)
            or "scripted-fake"
        )
        return llm, str(name)
    from ecgpipeline.llm_settings import chat_openai, connection_for
    from app.evaluation_job import frozen_route

    route = frozen_route("diagnosis_reasoning")
    conn = connection_for("diagnosis_reasoning")
    llm = bind_paid_llm(chat_openai(
        "diagnosis_reasoning",
        model=route.get("model") or conn.model,
        provider=route.get("provider") or None,
        base_url=route.get("base_url") or None,
    ))
    return llm, str(route.get("model") or conn.model or "unknown")


def _cost_for_run(run_dir: Path, history: dict[str, Any]) -> dict[str, Any]:
    cost_rows = align_cost_turns(load_step_cost_series(run_dir), history)
    if not cost_rows:
        return _empty_cost()
    breakdown = cost_breakdowns(cost_rows)
    points = [row for row in cost_rows if not is_subagent_row(row)]
    return {"points": points, **breakdown}


def _history_for_run(run_dir: Path) -> dict[str, Any]:
    return history_outline(execution_rows(run_dir))


def add_run_finished_listener(callback: Callable[[str, str], None]) -> Callable[[str, str], None]:
    """Call ``callback(run_id, status)`` once after a run leaves ``running``.

    The session callback must only wake its worker. ``RUN_EXECUTOR`` runs
    inside ``_spawn_run``, so starting another run from this hook would nest.
    """
    with _LOCK:
        _RUN_FINISHED_LISTENERS.append(callback)
    return callback


def remove_run_finished_listener(callback: Callable[[str, str], None]) -> None:
    with _LOCK:
        _RUN_FINISHED_LISTENERS[:] = [item for item in _RUN_FINISHED_LISTENERS if item is not callback]


def _notify_run_finished(run_id: str, status_text: str) -> None:
    with _LOCK:
        listeners = list(_RUN_FINISHED_LISTENERS)
    for callback in listeners:
        try:
            callback(str(run_id), str(status_text or "failed"))
        except Exception:
            continue


def run_token_total(run_id: str) -> int:
    """Tokens recorded for a finished run. Start-time accounting still reads 0."""
    try:
        run_dir = _run_dir_for_id(run_id)
    except Exception:
        return 0
    if not run_dir.is_dir():
        return 0
    from ecgpipeline.llm_cost import token_totals

    prompt, completion = token_totals(load_step_cost_series(run_dir))
    return int(prompt) + int(completion)


def _settle_unfinished_run(run_id: str) -> str:
    """A pre-agent exception used to leave status ``running`` and stick ``_live()`` at 409."""
    with _LOCK:
        record = _RUNS.get(run_id)
        if record is not None and str(record.get("status") or "") == "running":
            record["status"] = "failed"
            record["thread"] = None
            record["llm"] = None
        if record is None:
            return "failed"
        return str(record.get("status") or "failed")


def run_session_key(run_id: str) -> str:
    """Session that owns this run. Empty when the run was not started for a live session."""
    with _LOCK:
        record = _RUNS.get(str(run_id)) or {}
        return str(record.get("session_key") or "")


def _live() -> dict[str, Any] | None:
    with _LOCK:
        for record in _RUNS.values():
            if str(record.get("status") or "") == "running":
                return dict(record)
    return None


def _pid_payload(run_dir: Path) -> tuple[int, str]:
    path = run_dir / REASONING_PID_FILENAME
    if not path.is_file():
        return 0, ""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        pid = int(payload.get("pid") or 0)
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return 0, ""
    at = str(payload.get("at") or "") if isinstance(payload, dict) else ""
    return (pid if pid > 0 else 0), at


def _pid_alive(run_dir: Path) -> bool:
    """True when ``reasoning.pid`` names a process that still exists.

    ``os.kill(pid, 0)`` is a no-op on POSIX and ``TerminateProcess`` on Windows,
    so a status poll must not use it. A reused pid whose process started after
    the file's ``at`` does not count.
    """
    pid, at = _pid_payload(run_dir)
    if pid <= 0 or not psutil.pid_exists(pid):
        return False
    if not at:
        return False
    try:
        started = datetime.strptime(at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return False
    try:
        created = float(psutil.Process(pid).create_time())
    except Exception:
        return False
    return created <= started + 1.0


def _run_record_is_live(run_id: str) -> bool:
    with _LOCK:
        record = _RUNS.get(str(run_id))
        return record is not None and str(record.get("status") or "") == "running"


def reasoning_run_is_running(run_dir: Path) -> bool:
    """Continuation says running, and the pid is this process or this run is live.

    A stale ``running`` continuation with a dead pid is not running.
    """
    continuation = load_continuation(run_dir) or {}
    if str(continuation.get("status") or "") != "running":
        return False
    if _pid_alive(run_dir):
        return True
    return _run_record_is_live(_run_key_from_dir(run_dir))


def clear_stale_run_pid(run_dir: Path) -> None:
    """Drop a pid file whose process is gone. A live pid is left in place."""
    if _pid_alive(run_dir):
        return
    path = Path(run_dir) / REASONING_PID_FILENAME
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.exception("could not clear stale pid file in %s", run_dir)


def _reasoning_process_alive(run_dir: Path) -> bool:
    """True while this process still owns the run, or ``reasoning.pid`` is live.

    The process-wide check registered by the builder only reads builder pids.
    A reasoning run holds ``reasoning.pid`` and an entry in ``_RUNS``. A status
    read discards in-memory state and drops a pid owned by this process, so the
    in-process record has to count even after that file is gone.
    """
    run_id = _run_key_from_dir(run_dir)
    with _LOCK:
        record = _RUNS.get(run_id)
        if record is not None and str(record.get("status") or "") == "running":
            return True
    return _pid_alive(run_dir)


def _store_payload(run_dir: Path, store: str) -> dict[str, Any]:
    state = peek_reasoning_run_state(run_dir)
    if state is not None:
        try:
            payload = state.read().payload(store)
            return payload if isinstance(payload, dict) else {}
        except Exception:
            return {}
    try:
        loaded = ReasoningRunState.load(run_dir, register=False, acquire_lock=False, log_resume=False)
        try:
            payload = loaded.read().payload(store)
            return payload if isinstance(payload, dict) else {}
        finally:
            discard_reasoning_run_state(run_dir)
    except Exception:
        return {}


def _read_agent_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _list_agent_doc_files(folder: Path) -> list[dict[str, str]]:
    if not folder.is_dir():
        return []
    items: list[dict[str, str]] = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
            continue
        items.append(
            {
                "id": path.stem,
                "title": path.stem.replace("_", " "),
                "filename": path.name,
                "content": _read_agent_text(path),
            }
        )
    return items


HUMAN_PROMPT_PENDING_NOTE = "Recording, graph, and slot values are filled when you Start the run."


def _agent_config(agent_path: Path) -> dict[str, Any]:
    config_path = agent_path / "config.yaml"
    if not config_path.is_file():
        return {}
    import yaml

    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}


def _list_agent_prompts(
    agent_path: Path,
    *,
    recording_id: str = "",
    graph: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    preview: bool = True,
) -> list[dict[str, str]]:
    from reasoning.turn_loop import build_system_prompt, fill_human_task

    config = _agent_config(agent_path)
    items = _list_agent_doc_files(agent_path / "prompts")
    selected = bool(str(recording_id or "").strip() and str(graph or "").strip())
    for item in items:
        if item["id"] == "system_prompt":
            item["content"] = build_system_prompt(agent_path, config)
        elif item["id"] == "human_prompt":
            if selected:
                item["content"] = fill_human_task(
                    item["content"],
                    recording_id=str(recording_id).strip() or "recording",
                    graph=str(graph).strip() or "graph",
                    slot_range=str(slot_range).strip() or "all",
                    operator_goal=operator_goal,
                )
            elif preview:
                item["content"] = f"{item['content'].strip()}\n\n_{HUMAN_PROMPT_PENDING_NOTE}_"
    return items


def _agent_payload(
    path: Path,
    *,
    recording_id: str = "",
    graph: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    preview: bool = True,
) -> dict[str, Any]:
    from reasoning.tool_catalog import catalog_for_reasoning_agent

    config = _agent_config(path)
    description = str(config.get("agent_description") or config.get("agent_name") or path.name)
    readme = path / "README.md"
    return {
        "name": path.name,
        "description": description,
        "readme": _read_agent_text(readme) if readme.is_file() else description,
        "preview": preview,
        "prompts": _list_agent_prompts(
            path,
            recording_id=recording_id,
            graph=graph,
            slot_range=slot_range,
            operator_goal=operator_goal,
            preview=preview,
        ),
        "skills": _list_agent_doc_files(path / "skills"),
        "tools": catalog_for_reasoning_agent(path),
    }


def list_reasoning_agents(
    *,
    recording_id: str = "",
    graph: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    preview: bool = True,
) -> dict[str, Any]:
    """List reasoning packages.

    ``preview`` false returns names and descriptions only. The agent picker
    uses that list and does not build prompt, skill, or tool previews.
    """
    agents: list[dict[str, Any]] = []
    root = REASONING_AGENTS_ROOT
    if root.is_dir():
        for path in sorted(root.iterdir()):
            if not path.is_dir() or path.name.startswith("_"):
                continue
            if not (path / "run.py").is_file():
                continue
            if preview:
                agents.append(
                    _agent_payload(
                        path,
                        recording_id=recording_id,
                        graph=graph,
                        slot_range=slot_range,
                        operator_goal=operator_goal,
                        preview=True,
                    )
                )
            else:
                config = _agent_config(path)
                description = str(config.get("agent_description") or config.get("agent_name") or path.name)
                agents.append({"name": path.name, "description": description})
    return {"description": "Diagnosis reasoning agents", "preview": bool(preview), "agents": agents}


def reasoning_agent_docs_for_run(run_id: str) -> dict[str, Any]:
    """Exact system/human/tools that run sent, from its execution log and tools.json."""
    from graph_building.turn_context import logged_system_and_task
    from reasoning.tool_catalog import catalog_from_bound_records, load_bound_tool_records

    run_dir = viewable_run_dir(run_id)
    if not run_dir.is_dir():
        _raise(status.HTTP_404_NOT_FOUND, f"Unknown run {run_id!r}")
    continuation = load_continuation(run_dir) or {}
    agent_name = str(continuation.get("agent_name") or "V8").strip() or "V8"
    agent_path = REASONING_AGENTS_ROOT / agent_name
    payload = _agent_payload(agent_path, preview=False) if (agent_path / "run.py").is_file() else {
        "name": agent_name,
        "description": agent_name,
        "readme": "",
        "preview": False,
        "prompts": [],
        "skills": [],
        "tools": [],
    }
    payload["preview"] = False
    rows = execution_rows(run_dir)
    system_text, human_text = logged_system_and_task(rows)
    prompts = list(payload.get("prompts") or [])
    if system_text:
        replaced = False
        for item in prompts:
            if item.get("id") == "system_prompt":
                item["content"] = system_text
                replaced = True
        if not replaced:
            prompts.insert(
                0,
                {
                    "id": "system_prompt",
                    "title": "system prompt",
                    "filename": "system_prompt.txt",
                    "content": system_text,
                },
            )
    if human_text:
        replaced = False
        for item in prompts:
            if item.get("id") == "human_prompt":
                item["content"] = human_text
                replaced = True
        if not replaced:
            prompts.append(
                {
                    "id": "human_prompt",
                    "title": "human prompt",
                    "filename": "human_prompt.txt",
                    "content": human_text,
                },
            )
    payload["prompts"] = prompts
    records = load_bound_tool_records(run_dir)
    if records:
        payload["tools"] = catalog_from_bound_records(records)
    return payload


def _hidden_run_path(path: Path) -> bool:
    from app.tree_delete import hidden_part, path_is_marked

    if hidden_part(path):
        return True
    return path_is_marked(REASONING_RUNS_ROOT, path)


def list_reasoning_runs() -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    root = REASONING_RUNS_ROOT
    if not root.is_dir():
        return {"runs": runs}
    for manifest in root.rglob(str(RUN_MANIFEST_NAME)):
        run_dir = manifest.parent
        if _hidden_run_path(run_dir):
            continue
        run_id = _run_key_from_dir(run_dir)
        continuation = load_continuation(run_dir) or {}
        status_text = str(continuation.get("status") or disk_run_status(run_dir) or "unknown")
        agent_name = str(continuation.get("agent_name") or DEFAULT_AGENT_VERSION).strip() or DEFAULT_AGENT_VERSION
        runs.append(
            {
                "id": run_id,
                "status": status_text,
                "agent": agent_name,
                "path": run_id,
            }
        )
    runs.sort(key=lambda row: str(row["id"]))
    return {"runs": runs}


def _case_recording_id(case: Mapping[str, Any]) -> str:
    direct = str(case.get("signal_id") or "").strip()
    if direct:
        return direct
    recording = case.get("recording")
    if isinstance(recording, dict):
        return str(recording.get("signal_id") or "").strip()
    return ""


def _case_matches_kb_and_recording(
    case: Mapping[str, Any],
    *,
    graph_path: str,
    recording_id: str,
) -> bool:
    if _case_recording_id(case) != str(recording_id or "").strip():
        return False
    stored = str(case.get("graph_path") or "").replace("\\", "/").strip()
    if not stored:
        from reasoning.seed import stored_graph_path

        stored = stored_graph_path(case).replace("\\", "/")
    if not stored:
        return False
    return _graph_parts_for_run(stored)[0] == _graph_parts_for_run(graph_path)[0]


def _reasoning_run_dirs() -> list[Path]:
    root = REASONING_RUNS_ROOT
    if not root.is_dir():
        return []
    found: dict[str, Path] = {}
    for name in ("run_manifest.json", "continuation.json"):
        for path in root.rglob(name):
            if path.is_file() and not _hidden_run_path(path.parent):
                found[str(path.parent)] = path.parent
    return list(found.values())


def _manifest_sort_key(run_dir: Path, run_id: str) -> tuple[int, str, str]:
    """Runs with ``started_at`` rank above manifest-mtime fallbacks. Ties use the id."""
    from run_records.names import manifest_path

    path = manifest_path(run_dir)
    started = ""
    mtime = 0.0
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        if isinstance(payload, dict):
            raw = payload.get("started_at")
            if isinstance(raw, str) and raw.strip():
                started = raw.strip()
        try:
            mtime = float(path.stat().st_mtime)
        except OSError:
            mtime = 0.0
    if started:
        return (1, started, run_id)
    return (0, f"{mtime:020.6f}", run_id)


def latest_reasoning_run(*, graph_path: str, recording_id: str) -> dict[str, Any] | None:
    """Newest seeded run for this KB run key and recording, or null.

    Status is not a filter. ``started_at`` decides newest; a manifest with no
    ``started_at`` uses its mtime and ranks below any run that has one. A tie
    goes to the higher id. Click-time ``{name}-run-{suffix}`` folders match
    through the seeded case, not the folder name.
    """
    graph = str(graph_path or "").strip()
    recording = str(recording_id or "").strip()
    if not graph or not recording:
        return None
    best: tuple[int, str, str] | None = None
    chosen: dict[str, Any] | None = None
    for run_dir in _reasoning_run_dirs():
        case = _store_payload(run_dir, CASE_STORE)
        if not case or not _case_matches_kb_and_recording(
            case, graph_path=graph, recording_id=recording
        ):
            continue
        run_id = _run_key_from_dir(run_dir)
        continuation = load_continuation(run_dir) or {}
        status_text = str(continuation.get("status") or "").strip()
        if not status_text:
            manifest_file = run_dir / RUN_MANIFEST_NAME
            try:
                manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.is_file() else {}
            except (OSError, json.JSONDecodeError):
                manifest = {}
            status_text = str((manifest or {}).get("status") or "unknown") if isinstance(manifest, dict) else "unknown"
        agent_name = str(continuation.get("agent_name") or "").strip() or run_dir.name
        key = _manifest_sort_key(run_dir, run_id)
        if best is None or key > best:
            best = key
            chosen = {"id": run_id, "status": status_text or "unknown", "agent": agent_name}
    return chosen


def abort_in_flight_model(llm: Any) -> bool:
    """Close the HTTP client on a ChatOpenAI-like LLM so a live request is dropped.

    Returns True when a closer ran. If the client has no close(), the current
    model call still finishes and is billed.
    """
    if llm is None:
        return False
    closed = False
    seen: set[int] = set()
    for name in (
        "client",
        "async_client",
        "root_client",
        "root_async_client",
        "http_client",
        "http_async_client",
    ):
        obj = getattr(llm, name, None)
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        closer = getattr(obj, "close", None)
        if not callable(closer):
            nested = getattr(obj, "_client", None)
            if nested is not None and id(nested) not in seen:
                seen.add(id(nested))
                closer = getattr(nested, "close", None)
        if not callable(closer):
            continue
        try:
            closer()
            closed = True
        except Exception:
            continue
    return closed


def _record_run_inputs(run_id: str, *, graph_path: str, signal_id: str) -> None:
    from symptom_detection.cache_input_versions import record_job

    record_job(
        kind="reasoning",
        run_id=str(run_id or ""),
        graph_path=str(graph_path or ""),
        signal_id=str(signal_id or ""),
    )


def _discard_stale_run_dir(run_dir: Path, run_id: str) -> bool:
    from symptom_detection.cache_input_versions import job_still_current
    from app.tree_delete import retire_tree

    if job_still_current(run_id):
        return False
    try:
        retire_tree(run_dir, trash_root=REASONING_RUNS_ROOT, background=True)
    except Exception:
        logger.exception("could not discard stale reasoning run %s", run_id)
        from app.tree_delete import write_delete_marker

        write_delete_marker(REASONING_RUNS_ROOT, run_dir)
    return True


def _reasoning_manifest_status(run_dir: Path) -> str:
    continuation = load_continuation(run_dir) or {}
    text = str(continuation.get("status") or "").strip()
    if text in {"completed", "stopped", "failed"}:
        return text
    return "failed"


def _execute_run(
    run_dir: Path,
    *,
    agent_name: str,
    recording_id: str,
    graph_label: str,
    slot_range: str,
    operator_goal: str,
) -> None:
    from app.evaluation_cost import phase_run_budget
    from run_records.gitinfo import git_snapshot
    from run_records.manifest import finalize_manifest, start_manifest
    from symptom_detection.cache_input_versions import bound_job, job_for_run, unregister_job

    from app.app_lock import note_sensitive

    note_sensitive("model")
    run_id = ""
    manifest_open = False
    try:
        run_id = _run_key_from_dir(run_dir)
        start_manifest(
            run_dir,
            kind="reasoning",
            git=git_snapshot(),
            run_id=run_id or run_dir.name,
        )
        manifest_open = True
        snapshot = job_for_run(run_id)
        scope = load_run_scope(run_dir)
        run_limit = scope.get("cost_limit_usd")
        budget_limit = float(run_limit) if run_limit is not None else None
        with bound_job(snapshot):
            with phase_run_budget("reasoning", run_dir, requested=budget_limit):
                owned = True
                _run_recorded_agent(
                    run_dir,
                    run_id=run_id,
                    agent_name=agent_name,
                    recording_id=recording_id,
                    graph_label=graph_label,
                    slot_range=slot_range,
                    operator_goal=operator_goal,
                    owned_budget=owned,
                )
        unregister_job(run_id)
    except Exception as exc:
        logger.exception("reasoning run %s failed before the agent finished", run_id or run_dir.name)
        reason = f"{type(exc).__name__}: {exc}"
        if run_id:
            with _LOCK:
                record = _RUNS.get(run_id)
                if record is not None:
                    record["error"] = reason
            try:
                write_continuation(
                    run_dir,
                    status="failed",
                    agent_name=agent_name,
                    note=reason,
                    extra={"error": reason},
                )
            except Exception:
                logger.exception("could not record the error on reasoning run %s", run_id)
    finally:
        if manifest_open:
            try:
                finalize_manifest(run_dir, status=_reasoning_manifest_status(run_dir))
            except Exception:
                logger.exception(
                    "could not finalize the reasoning manifest for %s",
                    run_id or run_dir.name,
                )
        if run_id:
            status_text = _settle_unfinished_run(run_id)
            _notify_run_finished(run_id, status_text)


def _stop_reason_extra(run_dir: Path) -> dict[str, Any]:
    continuation = load_continuation(run_dir) or {}
    extra = continuation.get("extra") if isinstance(continuation.get("extra"), dict) else {}
    merged = dict(extra)
    merged["stop_reason"] = "cost limit reached"
    return merged


def _run_recorded_agent(
    run_dir: Path,
    *,
    run_id: str,
    agent_name: str,
    recording_id: str,
    graph_label: str,
    slot_range: str,
    operator_goal: str,
    owned_budget: bool = False,
) -> None:
    from app.evaluation_cost import CostLimitReached
    from symptom_detection.cache_input_versions import job_still_current

    try:
        llm, model_name = _llm_for_run()
        with _LOCK:
            record = _RUNS.get(run_id)
            if record is not None:
                record["llm"] = llm
        state = ReasoningRunState.load(run_dir)
        try:
            note_run_started(run_dir)
            write_progress(run_dir, 5.0, note="Running")
            _apply_rerun_if_needed(
                state,
                llm=llm,
                model_name=model_name,
                agent_name=agent_name,
                recording_id=recording_id,
                graph_label=graph_label,
                slot_range=slot_range,
                operator_goal=operator_goal,
            )
            run_fn = load_package_run(agent_name)

            def should_stop(_result: Any) -> bool:
                from symptom_detection.cache_input_versions import job_still_current

                return stop_requested(run_dir) or not job_still_current(run_id)

            result = run_fn(
                None,
                state=state,
                llm=llm,
                model_name=model_name,
                recording_id=recording_id,
                graph_label=graph_label,
                slot_range=slot_range,
                operator_goal=operator_goal,
                should_stop=should_stop,
            )
            keep = job_still_current(run_id)
            if keep:
                cost_limited = str(getattr(result, "stopped_reason", "") or "") == "cost_limit"
                final_status = "stopped" if stop_requested(run_dir) else "completed"
                extra = _stop_reason_extra(run_dir) if cost_limited else None
                write_continuation(
                    run_dir,
                    status=final_status,
                    agent_name=agent_name,
                    note="cost limit reached" if cost_limited else "Run finished",
                    extra=extra,
                )
                write_progress(run_dir, 100.0 if final_status == "completed" else 0.0, note=final_status)
        finally:
            keep = job_still_current(run_id)
            if keep:
                try:
                    state.persist(label="run")
                except Exception:
                    pass
            discard_reasoning_run_state(run_dir)
            note_run_finished(run_dir)
            if not keep:
                _discard_stale_run_dir(run_dir, run_id)
    except CostLimitReached:
        if not owned_budget:
            raise
        from reasoning.report_fallback import apply_ledger_fallback_report_if_needed

        if job_still_current(run_id):
            state = peek_reasoning_run_state(run_dir) or ReasoningRunState.load(run_dir)
            apply_ledger_fallback_report_if_needed(state, stopped_reason="cost_limit")
            state.persist(label="run")
            write_continuation(
                run_dir,
                status="completed",
                agent_name=agent_name,
                note="cost limit reached",
                extra=_stop_reason_extra(run_dir),
            )
            write_progress(run_dir, 100.0, note="completed")
            discard_reasoning_run_state(run_dir)
            note_run_finished(run_dir)
        else:
            _discard_stale_run_dir(run_dir, run_id)
    except CostLimitReached as exc:
        if job_still_current(run_id):
            write_continuation(
                run_dir,
                status="failed",
                agent_name=agent_name,
                note=str(exc),
                extra=_stop_reason_extra(run_dir),
            )
            discard_reasoning_run_state(run_dir)
            note_run_finished(run_dir)
        else:
            _discard_stale_run_dir(run_dir, run_id)
    except Exception as exc:
        from ecgpipeline.llm_settings import ModelUnreachable
        from reasoning.turn_loop import load_model_unreachable_notice, write_model_unreachable_notice

        if job_still_current(run_id):
            extra: dict[str, Any] | None = None
            if isinstance(exc, ModelUnreachable):
                notice = load_model_unreachable_notice(run_dir) or write_model_unreachable_notice(
                    run_dir, exc
                )
                extra = {"model_unreachable_notice": notice}
            unclean_exit_run(run_dir)
            write_continuation(
                run_dir,
                status="failed",
                agent_name=agent_name,
                note=str(exc),
                extra=extra,
            )
        else:
            _discard_stale_run_dir(run_dir, run_id)
    finally:
        with _LOCK:
            record = _RUNS.get(run_id)
            if record is not None:
                status_text = "stopped"
                if run_dir.is_dir():
                    status_text = str((load_continuation(run_dir) or {}).get("status") or "failed")
                record["status"] = status_text
                record["thread"] = None
                record["llm"] = None


def _spawn_run(
    run_dir: Path,
    *,
    agent_name: str,
    recording_id: str,
    graph_label: str,
    slot_range: str,
    operator_goal: str,
    session_key: str = "",
) -> None:
    run_id = _run_key_from_dir(run_dir)

    def _mark_running(*, thread: threading.Thread | None = None) -> None:
        with _LOCK:
            previous = _RUNS.get(run_id) or {}
            previous.update(
                {
                    "id": run_id,
                    "status": "running",
                    "agent": agent_name,
                    "thread": thread,
                }
            )
            if session_key:
                previous["session_key"] = str(session_key)
            _RUNS[run_id] = previous

    if RUN_EXECUTOR is not None:
        _mark_running()
        from app.app_lock import note_sensitive

        note_sensitive("model")
        RUN_EXECUTOR(
            run_dir,
            agent_name=agent_name,
            recording_id=recording_id,
            graph_label=graph_label,
            slot_range=slot_range,
            operator_goal=operator_goal,
        )
        return
    if _skip_background_run():
        write_continuation(run_dir, status="running", agent_name=agent_name, note="pytest: no background thread")
        _mark_running()
        return

    def target() -> None:
        _execute_run(
            run_dir,
            agent_name=agent_name,
            recording_id=recording_id,
            graph_label=graph_label,
            slot_range=slot_range,
            operator_goal=operator_goal,
        )

    thread = threading.Thread(target=target, name=f"reasoning-{run_id}", daemon=True)
    _mark_running(thread=thread)
    thread.start()


def start_reasoning_run(
    *,
    agent: str,
    graph_run_key: str,
    kind: str,
    dataset: str,
    name: str,
    recording_id: str = "",
    graph_path: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    mapping_bundle: Mapping[str, Any] | None = None,
    cost_limit_usd: float | None = None,
) -> dict[str, Any]:
    from app.app_lock import user_app_lock
    from app.tree_delete import TreeBusy, finish_marked_delete

    with user_app_lock():
        live = _live()
        if live is not None:
            _raise(status.HTTP_409_CONFLICT, f"A reasoning run is already in progress: {live['id']}")
        agent_name = resolve_case_session_reasoning_agent(agent)

        from reasoning.paths import reasoning_run_dir

        run_dir = reasoning_run_dir(graph_run_key, kind, dataset, name, agent_name)
        try:
            finish_marked_delete(REASONING_RUNS_ROOT, run_dir)
        except TreeBusy as exc:
            _raise(status.HTTP_409_CONFLICT, exc.detail)
        run_dir.mkdir(parents=True, exist_ok=True)
        run_id = _run_key_from_dir(run_dir)
        _stamp_run_kb_hash(run_dir, graph_path)

        _seed_run_case(
            run_dir,
            agent_name=agent_name,
            graph_run_key=graph_run_key,
            recording_id=recording_id,
            graph_path=graph_path,
            slot_range=slot_range,
            mapping_bundle=mapping_bundle,
        )
        from reasoning.run_scope import load_run_scope, save_run_scope

        scope = load_run_scope(run_dir)
        scope["cost_limit_usd"] = cost_limit_usd
        save_run_scope(run_dir, scope)
        stamp_run_origin(run_dir, "app")

        write_continuation(
            run_dir,
            status="running",
            agent_name=agent_name,
            note="Started",
            extra={
                "recording_id": recording_id,
                "graph_path": graph_path,
                "graph_run_key": graph_run_key,
                "slot_range": slot_range,
                "operator_goal": operator_goal,
                "mapping_request_key": str((mapping_bundle or {}).get("request_key") or ""),
            },
        )
        write_progress(run_dir, 1.0, note="Starting")
        discard_reasoning_run_state(run_dir)
        _record_run_inputs(run_id, graph_path=graph_path, signal_id=recording_id)
        with _LOCK:
            _RUNS[run_id] = {
                "id": run_id,
                "status": "running",
                "agent": agent_name,
            }
    _spawn_run(
        run_dir,
        agent_name=agent_name,
        recording_id=recording_id,
        graph_label=graph_path or run_id,
        slot_range=slot_range,
        operator_goal=operator_goal,
    )
    return {"id": run_id, "agent": agent_name, "status": "running"}


def _surface_failed_slots(run_dir: Path) -> None:
    """Write failed windows onto the case the run's read tools and prompt use."""
    from reasoning.run_scope import attach_failed_slots, failed_slot_rows, load_run_scope
    from reasoning.run_state import CASE_STORE, ReasoningRunState, discard_reasoning_run_state

    scope = load_run_scope(run_dir)
    if not failed_slot_rows(scope):
        return
    state = ReasoningRunState.load(run_dir)
    try:
        case = state.read().payload(CASE_STORE)
        if not isinstance(case, dict):
            case = {}
        attach_failed_slots(case, scope)
        with state.write("failed_slots") as tx:
            tx.replace(CASE_STORE, case)
        state.persist(label="failed_slots")
    finally:
        discard_reasoning_run_state(run_dir)


def _click_run_dir(
    graph_run_key: str,
    kind: str,
    dataset: str,
    name: str,
    agent_name: str,
    *,
    rerun: bool,
) -> Path:
    """Run folder of a click-time run. A live update never reuses the folder of the run it continues.

    One folder for both runs merged their step records by step name (``started`` kept from the
    first run, ``finished`` taken from the last), so the update looked as long as every step it
    re-ran and a tree of the first run looked like it ended during the update.
    """
    run_dir = reasoning_run_dir(graph_run_key, kind, dataset, name, agent_name)
    counter = 1
    while rerun and (run_dir / CONTINUATION_FILENAME).exists():
        counter += 1
        run_dir = reasoning_run_dir(graph_run_key, kind, dataset, f"{name}-{counter}", agent_name)
    return run_dir


def start_click_time_reasoning_run(
    *,
    graph_path: str,
    signal_id: str,
    case: Mapping[str, Any] | None,
    scope: Mapping[str, Any],
    graph: Any = None,
    previous_run_id: str = "",
    graph_root: Path | None = None,
    signal_root: Path | None = None,
    uploaded_root: Path | None = None,
    delineation_strategy: str | None = None,
    agent: str = "",
    session_key: str = "",
    cost_limit_usd: float | None = None,
    mapping_bundle: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Start a V5 run whose case and sample range are frozen at click time."""
    from app.evaluation_cost import validate_cost_limit
    from app.app_lock import user_app_lock
    from app.tree_delete import TreeBusy, finish_marked_delete

    with user_app_lock():
        live = _live()
        if live is not None:
            _raise(status.HTTP_409_CONFLICT, f"A reasoning run is already in progress: {live['id']}")
        agent_name = resolve_case_session_reasoning_agent(agent)
        graph_run_key, resolved_graph = _graph_parts_for_run(graph_path)
        kind, dataset, record_name = _signal_parts(signal_id)
        suffix = str(session_key or secrets_token())
        name = f"{record_name}-run-{suffix}"
        run_dir = _click_run_dir(
            graph_run_key,
            kind,
            dataset,
            name,
            agent_name,
            rerun=bool(previous_run_id or scope.get("previous_run_id")),
        )
        try:
            finish_marked_delete(REASONING_RUNS_ROOT, run_dir)
        except TreeBusy as exc:
            _raise(status.HTTP_409_CONFLICT, exc.detail)
        run_dir.mkdir(parents=True, exist_ok=True)
        run_id = _run_key_from_dir(run_dir)
        _stamp_run_kb_hash(run_dir, graph_path)
        slot_pairs = [
            (int(row["start_sample"]), int(row["end_sample"]))
            for row in (scope.get("covered_ranges") or [])
            if isinstance(row, dict)
        ]
        slot_pairs.extend(
            (int(row["start_sample"]), int(row["end_sample"]))
            for row in (scope.get("failed_ranges") or [])
            if isinstance(row, dict)
        )
        slot_range = union_slot_range(slot_pairs)
        body = dict(scope)
        body["previous_run_id"] = str(previous_run_id or body.get("previous_run_id") or "")
        body["rerun"] = bool(body["previous_run_id"])
        body["cost_limit_usd"] = validate_cost_limit(cost_limit_usd)
        save_run_scope(run_dir, body)
        _install_click_case(
            run_dir,
            agent_name=agent_name,
            graph_path=resolved_graph or graph_path,
            graph_run_key=graph_run_key,
            signal_id=signal_id,
            slot_range=slot_range,
            case=case,
            graph=graph,
            graph_root=graph_root,
            signal_root=signal_root,
            uploaded_root=uploaded_root,
            delineation_strategy=delineation_strategy,
            previous_run_id=str(body["previous_run_id"] or ""),
            mapping_bundle=mapping_bundle,
        )
        _surface_failed_slots(run_dir)
        stamp_run_origin(run_dir, "app")
        write_continuation(
            run_dir,
            status="running",
            agent_name=agent_name,
            note="Started",
            extra={
                "recording_id": signal_id,
                "graph_path": resolved_graph or graph_path,
                "graph_run_key": graph_run_key,
                "slot_range": slot_range,
                "operator_goal": "",
                "previous_run_id": body["previous_run_id"],
                "cost_limit_usd": body["cost_limit_usd"],
                "mapping_request_key": str((mapping_bundle or {}).get("request_key") or ""),
            },
        )
        write_progress(run_dir, 1.0, note="Starting")
        discard_reasoning_run_state(run_dir)
        _record_run_inputs(
            run_id,
            graph_path=resolved_graph or graph_path,
            signal_id=signal_id,
        )
        with _LOCK:
            previous = _RUNS.get(run_id) or {}
            previous.update(
                {
                    "id": run_id,
                    "status": "running",
                    "agent": agent_name,
                    "session_key": str(session_key or ""),
                }
            )
            _RUNS[run_id] = previous
    _spawn_run(
        run_dir,
        agent_name=agent_name,
        recording_id=signal_id,
        graph_label=resolved_graph or graph_path or run_id,
        slot_range=slot_range,
        operator_goal="",
        session_key=str(session_key or ""),
    )
    return {"id": run_id, "agent": agent_name, "status": "running"}


def _graph_parts_for_run(graph_path: str) -> tuple[str, str]:
    from graph_building.paths import GRAPH_NAME

    text = str(graph_path or "").strip().replace("\\", "/")
    relative = Path(text)
    if relative.suffix.lower() == ".graphml":
        parent = relative.parent.as_posix()
        return (parent if parent not in {".", ""} else text, text)
    if text:
        return text, f"{text.rstrip('/')}/{GRAPH_NAME.as_posix()}"
    return "case", ""


def _signal_parts(signal_id: str) -> tuple[str, str, str]:
    from symptom_detection.signal_catalog import decode_signal_id

    try:
        return decode_signal_id(signal_id)
    except Exception:
        return "uploaded", "case", str(signal_id or "run").replace(":", "-").replace("/", "-")


def secrets_token() -> str:
    import secrets

    return secrets.token_hex(3)


def _install_click_case(
    run_dir: Path,
    *,
    agent_name: str,
    graph_path: str,
    graph_run_key: str,
    signal_id: str,
    slot_range: str,
    case: Mapping[str, Any] | None,
    graph: Any,
    graph_root: Path | None,
    signal_root: Path | None,
    uploaded_root: Path | None,
    delineation_strategy: str | None,
    previous_run_id: str,
    mapping_bundle: Mapping[str, Any] | None = None,
) -> None:
    from reasoning.preclose import apply_preclose
    from reasoning.run_config import load_effective_config

    payload = dict(case or {})
    if payload:
        payload = _with_mapping_bundle(
            payload,
            mapping_bundle,
            agent_name=agent_name,
            graph=graph,
            signal_id=signal_id,
        )
        payload.setdefault("signal_id", signal_id)
        payload.setdefault("graph_path", graph_path)
        payload.setdefault("slot_range", slot_range or "all")
        state = ReasoningRunState.load(run_dir)
        with state.write("click_case") as tx:
            tx.replace(CASE_STORE, payload)
        if graph is not None and not previous_run_id:
            apply_preclose(
                state,
                graph=graph,
                visualization=list(payload.get("visualization") or []),
                config=load_effective_config(run_dir, agent_name, initialize=True),
                case=payload,
            )
        else:
            load_effective_config(run_dir, agent_name, initialize=True)
        if previous_run_id:
            _seed_rerun_from_previous(state, previous_run_id, graph=graph)
        state.persist(label="click_case")
        discard_reasoning_run_state(run_dir)
        return
    if previous_run_id:
        _seed_run_case(
            run_dir,
            agent_name=agent_name,
            graph_run_key=graph_run_key,
            recording_id=signal_id,
            graph_path=graph_path,
            slot_range=slot_range,
            mapping_bundle=mapping_bundle,
        )
        state = ReasoningRunState.load(run_dir)
        _seed_rerun_from_previous(state, previous_run_id, graph=graph)
        state.persist(label="click_case")
        discard_reasoning_run_state(run_dir)
        return
    _seed_run_case(
        run_dir,
        agent_name=agent_name,
        graph_run_key=graph_run_key,
        recording_id=signal_id,
        graph_path=graph_path,
        slot_range=slot_range,
        mapping_bundle=mapping_bundle,
    )


def _with_mapping_bundle(
    case: Mapping[str, Any],
    bundle: Mapping[str, Any] | None,
    *,
    agent_name: str = "",
    graph: Any = None,
    signal_id: str = "",
) -> dict[str, Any]:
    """Copy ``case`` with ``reads.mapping`` set from the live artifact."""
    body = dict(case)
    from reasoning.mapped_context import install_on_case, mapped_context_only
    from reasoning.turn_loop import load_package_config

    config = load_package_config(agent_name) if agent_name else None
    if mapped_context_only(config) or mapped_context_only(body):
        return install_on_case(
            body,
            bundle if isinstance(bundle, Mapping) else None,
            config=config,
            graph=graph,
            signal_id=signal_id or str(body.get("signal_id") or ""),
        )
    if not isinstance(bundle, Mapping) or not bundle:
        return body
    reads = dict(body.get("reads") or {}) if isinstance(body.get("reads"), Mapping) else {}
    reads["mapping"] = dict(bundle)
    body["reads"] = reads
    return body


def _mapping_bundle_from_extra(extra: Mapping[str, Any] | None) -> dict[str, Any] | None:
    key = str((extra or {}).get("mapping_request_key") or "").strip()
    if not key:
        return None
    from app.mapping_service import load_saved_artifact

    return load_saved_artifact(key)


def _seed_rerun_from_previous(state: ReasoningRunState, previous_run_id: str, *, graph: Any = None) -> None:
    from reasoning.live_rerun import apply_live_rerun

    previous_dir = _run_dir_for_id(previous_run_id)
    if not previous_dir.is_dir():
        return
    previous = peek_reasoning_run_state(previous_dir) or ReasoningRunState.load(
        previous_dir, register=False, acquire_lock=False
    )
    apply_live_rerun(state, previous, llm=None, graph=graph, previous_run_id=previous_run_id)


def _apply_rerun_if_needed(
    state: ReasoningRunState,
    *,
    llm: Any,
    model_name: str,
    agent_name: str,
    recording_id: str,
    graph_label: str,
    slot_range: str,
    operator_goal: str,
) -> None:
    scope = load_run_scope(state)
    previous_run_id = str(scope.get("previous_run_id") or "")
    if not previous_run_id:
        return
    from reasoning.live_rerun import apply_live_rerun

    previous_dir = _run_dir_for_id(previous_run_id)
    if not previous_dir.is_dir():
        return
    previous = peek_reasoning_run_state(previous_dir) or ReasoningRunState.load(
        previous_dir, register=False, acquire_lock=False
    )
    apply_live_rerun(
        state,
        previous,
        llm=llm,
        graph=None,
        model_name=model_name,
        agent_name=agent_name,
        recording_id=recording_id,
        graph_label=graph_label,
        slot_range=slot_range,
        operator_goal=operator_goal,
        previous_run_id=previous_run_id,
    )


def continue_reasoning_run(
    run_id: str,
    *,
    agent: str = "",
    operator_goal: str = "",
) -> dict[str, Any]:
    from app.app_lock import user_app_lock
    from app.tree_delete import path_is_marked

    with user_app_lock():
        live = _live()
        if live is not None:
            _raise(status.HTTP_409_CONFLICT, f"A reasoning run is already in progress: {live['id']}")
        run_dir = _run_dir_for_id(run_id)
        if not run_dir.is_dir() or path_is_marked(REASONING_RUNS_ROOT, run_dir):
            _raise(status.HTTP_404_NOT_FOUND, f"Unknown run {run_id!r}")
        continuation = load_continuation(run_dir) or {}
        status_text = str(continuation.get("status") or "")
        if status_text == "running" and reasoning_run_is_running(run_dir):
            _raise(status.HTTP_409_CONFLICT, "Run is already running")
        agent_name = str(agent or continuation.get("agent_name") or "V10").strip()
        extra = continuation.get("extra") if isinstance(continuation.get("extra"), dict) else {}
        parts = _run_parts(run_id)
        recording_id = str(extra.get("recording_id") or "")
        graph_path = str(extra.get("graph_path") or "")
        slot_range = str(extra.get("slot_range") or "")
        if _case_is_empty(run_dir):
            _seed_run_case(
                run_dir,
                agent_name=agent_name,
                graph_run_key=str(extra.get("graph_run_key") or parts["graph_run_key"]),
                recording_id=recording_id,
                graph_path=graph_path,
                slot_range=slot_range,
                mapping_bundle=_mapping_bundle_from_extra(extra),
            )
        clear_stop(run_dir)
        goal = str(operator_goal or extra.get("operator_goal") or "")
        write_continuation(
            run_dir,
            status="running",
            agent_name=agent_name,
            note="Continued",
            extra={
                "recording_id": recording_id,
                "graph_path": graph_path,
                "graph_run_key": str(extra.get("graph_run_key") or parts["graph_run_key"]),
                "slot_range": slot_range,
                "operator_goal": goal,
            },
        )
        discard_reasoning_run_state(run_dir)
        _record_run_inputs(run_id, graph_path=graph_path, signal_id=recording_id)
        with _LOCK:
            previous = _RUNS.get(run_id) or {}
            previous.update({"id": run_id, "status": "running", "agent": agent_name})
            _RUNS[run_id] = previous
        spawn = {
            "run_dir": run_dir,
            "agent_name": agent_name,
            "recording_id": recording_id,
            "graph_label": graph_path or run_id,
            "slot_range": slot_range,
            "operator_goal": goal,
        }
    _spawn_run(**spawn)
    return {"id": run_id, "agent": agent_name, "status": "running"}


def stop_reasoning_run(run_id: str, mode: str = "checkpoint", reason: str = "user") -> dict[str, Any]:
    from symptom_detection.cache_input_versions import job_for_run, job_still_current

    chosen = parse_stop_mode(mode)
    stop_reason = str(reason or "user")
    with _LOCK:
        record = _RUNS.get(run_id)
        llm = record.get("llm") if record else None
    if chosen == "immediate":
        abort_in_flight_model(llm)
    _confine_run_id(run_id)
    try:
        run_dir = _run_dir_for_id(run_id)
    except HTTPException:
        run_dir = None
    known = record is not None or job_for_run(run_id) is not None
    if (run_dir is None or not run_dir.is_dir()) and not known:
        _raise(status.HTTP_404_NOT_FOUND, f"Unknown run {run_id!r}")
    if run_dir is not None and run_dir.is_dir():
        request_stop(run_dir, reason=stop_reason, mode=chosen)
        keep = job_still_current(run_id)
        if keep:
            try:
                state = peek_reasoning_run_state(run_dir) or ReasoningRunState.for_run(run_dir)
                state.persist(label="stop")
            except Exception:
                pass
            continuation = load_continuation(run_dir) or {}
            agent_name = str(continuation.get("agent_name") or "V8")
            write_continuation(
                run_dir,
                status="stopped",
                agent_name=agent_name,
                note=f"Stop requested ({chosen}: {stop_reason})",
            )
    with _LOCK:
        record = _RUNS.get(run_id)
        thread = record.get("thread") if record else None
        if record is not None:
            record["status"] = "stopped"
            record["llm"] = None
    if chosen == "immediate" and thread is None and not job_still_current(run_id):
        from symptom_detection.cache_input_versions import unregister_job

        if run_dir is not None:
            _discard_stale_run_dir(run_dir, run_id)
        unregister_job(run_id)
    return {
        "id": run_id,
        "status": "stopped",
        "stop_mode": (stop_mode(run_dir) if run_dir is not None else None) or chosen,
    }


def reasoning_run_status(run_id: str) -> dict[str, Any]:
    run_dir = viewable_run_dir(run_id)
    if not run_dir.is_dir():
        _raise(status.HTTP_404_NOT_FOUND, f"Unknown run {run_id!r}")
    with _LOCK:
        live = dict(_RUNS[run_id]) if run_id in _RUNS else None
        live_status = live.get("status") if live else None
    continuation = load_continuation(run_dir) or {}
    progress = load_progress(run_dir)
    history = _history_for_run(run_dir)
    cost = _cost_for_run(run_dir, history)
    manifest: dict[str, Any] = {}
    manifest_path = run_dir / RUN_MANIFEST_NAME
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
    status_text = str(
        live_status
        or continuation.get("status")
        or manifest.get("status")
        or disk_run_status(run_dir)
        or "unknown"
    )
    report = _store_payload(run_dir, REPORT_STORE)
    submitted = bool(report.get("submitted"))
    check_warnings = check_warnings_from_store(_store_payload(run_dir, CHECKS_STORE))
    extra = continuation.get("extra") if isinstance(continuation.get("extra"), dict) else {}
    notice = extra.get("model_unreachable_notice") if isinstance(extra, dict) else None
    if not isinstance(notice, dict):
        from reasoning.turn_loop import load_model_unreachable_notice

        notice = load_model_unreachable_notice(run_dir)
    stop_reason = str(extra.get("stop_reason") or report.get("fallback_reason") or "").strip()
    payload = {
        "id": run_id,
        "status": status_text,
        "agent": continuation.get("agent_name") or manifest.get("agent_name"),
        "has_graph": False,
        "progress": progress,
        "history": history,
        "cost": cost,
        "subagents": {"queue_count": 0, "workers": [], "cache_hits": []},
        "runtime": run_runtime(run_dir, process_alive=_reasoning_process_alive),
        "documents": [],
        "section_visits": [],
        "section_ledger": {"sections": {}},
        "continuation": continuation,
        "metrics": manifest.get("metrics"),
        "stop_mode": stop_mode(run_dir),
        "report_submitted": submitted,
        "check_warnings": check_warnings,
        "inspector_run_id": None,
        "origin": load_run_scope(run_dir).get("origin") or "",
    }
    from app.inspector_service import run_id_for_path

    payload["inspector_run_id"] = run_id_for_path(run_dir)
    if stop_reason:
        payload["stop_reason"] = stop_reason
    if isinstance(notice, dict):
        payload["model_unreachable"] = True
        payload["model_unreachable_notice"] = notice
    return payload


def reasoning_history(
    path: str,
    checkpoint: int = 0,
    from_turn: int = 0,
    to_turn: int = TURN_BUCKET,
) -> dict[str, Any]:
    folder = viewable_run_dir(path)
    start = max(0, int(from_turn))
    end = int(to_turn)
    if end <= start:
        end = start + TURN_BUCKET
    if end - start > TURN_BUCKET:
        end = start + TURN_BUCKET
    rows = execution_rows(folder)
    payload = history_window(rows, int(checkpoint), start, end)
    payload["checkpoint"] = int(checkpoint)
    payload["from_turn"] = start
    payload["to_turn"] = end
    return payload


def reasoning_turn_context(path: str, checkpoint: int = 0, turn: int = 0) -> dict[str, Any]:
    folder = viewable_run_dir(path)
    return turn_context_for_run(folder, checkpoint=int(checkpoint), turn=int(turn))


def reasoning_memory(path: str) -> dict[str, Any]:
    folder = viewable_run_dir(path)
    memory = _store_payload(folder, MEMORY_STORE)
    tasks = _store_payload(folder, TASKS_STORE)
    bullets = memory.get("memory") if isinstance(memory.get("memory"), list) else []
    return {
        "global_rules": {"rules": []},
        "draft": {"nodes": [], "problems": [], "status": ""},
        "memory": bullets,
        "tasks": tasks.get("tasks") if isinstance(tasks.get("tasks"), list) else [],
    }


def reasoning_coverage(path: str) -> dict[str, Any]:
    folder = viewable_run_dir(path)
    case = _store_payload(folder, CASE_STORE)
    ledger = _store_payload(folder, LEDGER_STORE)
    evidence = _store_payload(folder, EVIDENCE_STORE)
    return evidence_coverage_payload(
        folder,
        case=case,
        ledger=ledger,
        evidence=evidence,
    )


def reasoning_decision_changes(path: str) -> dict[str, Any]:
    folder = viewable_run_dir(path)
    report = _store_payload(folder, REPORT_STORE)
    changes = report.get("decision_changes") if isinstance(report.get("decision_changes"), list) else []
    check_warnings = check_warnings_from_store(_store_payload(folder, CHECKS_STORE))
    return {"decision_changes": changes, "check_warnings": check_warnings}


def reasoning_case(path: str) -> dict[str, Any]:
    """Left-pane inputs only (no live ledger rows)."""
    folder = viewable_run_dir(path)
    case = thaw(_store_payload(folder, CASE_STORE))
    evaluability = case.get("evaluability") if isinstance(case.get("evaluability"), dict) else {}
    candidates = []
    for item in case.get("candidates") or []:
        if not isinstance(item, dict):
            continue
        math_status = item.get("math_status") or item.get("status")
        row = {
            "id": item.get("id") or item.get("diagnosis"),
            "math_status": math_status,
            "name": item.get("name") or item.get("id"),
        }
        if str(math_status or "").strip().lower() == "pending":
            missing = item.get("missing_patient")
            if missing:
                row["missing_patient"] = missing
        candidates.append(row)
    return {
        "signal_id": case.get("signal_id") or "",
        "graph_path": case.get("graph_path") or "",
        "slot_range": case.get("slot_range") or "",
        "evaluability": evaluability,
        "candidates": candidates,
        "patient_fields": case.get("patient_fields") or {},
        "documents": case.get("documents") or [],
        "case_facts": list(evaluability.get("case_facts") or []),
    }


def _load_report_document(folder: Path) -> dict[str, Any] | None:
    json_path = folder / REPORT_JSON_FILENAME
    if json_path.is_file():
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = None
        if isinstance(payload, dict):
            return payload
    try:
        state = ReasoningRunState.load(folder, register=False, acquire_lock=False, log_resume=False)
        try:
            return _assemble(state, graph=None, config=None)
        finally:
            discard_reasoning_run_state(folder)
    except (OSError, TypeError, ValueError, KeyError):
        return None


def reasoning_workers(path: str) -> dict[str, Any]:
    """Worker index for a V5 run (STA-144 / W3), with per-worker event logs for the viewer."""
    from reasoning.worker_log import START_ERROR_WORKER_ID, load_worker_events, load_worker_index

    folder = viewable_run_dir(path)
    index = load_worker_index(folder)
    workers_out: list[dict[str, Any]] = []
    for row in index.get("workers") or []:
        if not isinstance(row, dict):
            continue
        worker_id = str(row.get("id") or "").strip()
        if not worker_id or worker_id == START_ERROR_WORKER_ID:
            continue
        events = load_worker_events(folder, worker_id)
        workers_out.append({**row, "events": events})
    index = {**index, "workers": workers_out}
    return index


def reasoning_report(path: str) -> dict[str, Any]:
    folder = viewable_run_dir(path)
    report = _store_payload(folder, REPORT_STORE)
    continuation = load_continuation(folder) or {}
    status_text = str(continuation.get("status") or "")
    submitted = bool(report.get("submitted"))
    if not submitted and status_text == "completed" and report.get("submitted") is None:
        submitted = bool((folder / REPORT_JSON_FILENAME).is_file())
    draft = not submitted
    sections = report.get("sections") if isinstance(report.get("sections"), dict) else {}
    document = _load_report_document(folder)
    checks = _store_payload(folder, CHECKS_STORE)
    code_checks = checks if isinstance(checks, dict) and checks.get("by_evidence_id") is not None else None
    doc_sections = document.get("sections") if isinstance(document, dict) else None
    extra = continuation.get("extra") if isinstance(continuation.get("extra"), dict) else {}
    incomplete = bool(report.get("incomplete") or (document or {}).get("incomplete"))
    fallback_reason = str(
        report.get("fallback_reason")
        or (document or {}).get("fallback_reason")
        or extra.get("stop_reason")
        or ""
    ).strip()
    payload = {
        "submitted": submitted,
        "draft": draft,
        "sections": sections,
        "status": status_text,
        "document": {
            "schema_version": document.get("schema_version") if isinstance(document, dict) else 1,
            "sections": doc_sections if isinstance(doc_sections, list) else [],
            "decision_changes": document.get("decision_changes") if isinstance(document, dict) else [],
        }
        if document
        else None,
        "code_checks": code_checks,
        "origin": load_run_scope(folder).get("origin") or "",
    }
    if incomplete:
        payload["incomplete"] = True
        payload["draft"] = False
    if fallback_reason:
        payload["fallback_reason"] = fallback_reason
        payload["stop_reason"] = fallback_reason
    return payload


