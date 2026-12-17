"""HTTP helpers for the Build Knowledge Base overlay."""

from __future__ import annotations

import atexit
import asyncio
import ctypes
import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from fastapi.responses import StreamingResponse

from ecgpipeline.llm_cost import empty_cost as _empty_cost
from ecgpipeline.paths import AGENTS_DIR, REPO_ROOT, RUNS_DIR
from ecgpipeline.step_records import RECORD_FILENAME, execution_log_path, standalone_work_dir, steps_root
from graph_building.abandon import (
    LIVE_STATUSES,
    disk_run_status,
    unclean_exit_run,
)
from graph_building.continuation import (
    ARTIFACTS,
    apply_operator_prompt,
    copy_continuation_artifacts,
    load_continuation,
    load_progress,
    resolve_parent_run,
    seed_run_workspace,
    write_continuation,
)
from graph_building.control import parse_stop_mode, request_stop, stop_mode
from graph_building.paths import (
    AGENT_LOG_NAME,
    BUILDER_PID_FILENAME,
    CONTINUATION_FILENAME,
    GRAPH_NAME,
    MESSAGES_FILENAME,
    NODE_HISTORY_FILENAME,
    PROGRESS_FILENAME,
    RUN_MANIFEST_NAME,
    SOURCE_CATALOG_FILENAME,
    SECTION_LEDGER_FILENAME,
    SOURCE_SELECTION_FILENAME,
    STOP_FILENAME,
    WORKERS_FILENAME,
    generate_run_name,
)
from graph_building.run_metadata import set_run_process_alive_check
from graph_building.thread_state import has_resumable_thread
from graph_building.progress import (
    TURN_BUCKET,
    history_outline,
    history_window,
    read_execution_rows,
)
from graph_building.section_reasoning import section_visit_heatmap
from graph_building.sources import coerce_sources, is_builtin_source, parse_source_id
from graph_building.run_files import (
    current_state,
    parse_run_ref,
    read_run_file,
    read_run_json,
    resolve_graph_file,
    state_for,
    state_manifest_stamp,
    store_file_path,
)
from graph_building.run_state import (
    GRAPH_STORE,
    LEDGER_STORE,
    PENDING_TREE_STORE,
    RULES_STORE,
    discard_run_state,
)


_LOCK = threading.Lock()
_RUNS: dict[str, dict[str, Any]] = {}
_HOOK_SNAPSHOT: dict[str, tuple[Any, ...]] = {}
_JOB_HANDLE = None
_WORKER_LOCK = threading.Lock()
_WORKER: dict[str, Any] | None = None
_WORKER_WANTED = False

PREPARED_STATUSES = {"forked", "continuing", "ready"}
UNFINISHED_STATUSES = {"stopped", "failed"}
TERMINAL_RUN_STATUSES = {"completed", "failed", "stopped"}
# Cooperative persist first; then terminate the worker so an in-flight LLM call
# cannot hold Stop immediately for minutes.
IMMEDIATE_STOP_TIMEOUT_S = 15.0
BUILDER_EVENTS_POLL_S = 0.6
_STATUS_CACHE_LOCK = threading.Lock()
_STATUS_CACHE: dict[str, dict[str, Any]] = {}


def _raise(status_code: int, detail: str) -> None:
    raise HTTPException(status_code=status_code, detail=detail)


def _file_stamp(path: Path) -> tuple[int, int]:
    """mtime_ns and size, or (0, 0) when the file is missing."""
    try:
        st = path.stat()
        return int(st.st_mtime_ns), int(st.st_size)
    except OSError:
        return (0, 0)


def _cached_part(cache_key: str, part: str, stamp: Any, factory: Any) -> Any:
    """Reuse a computed status fragment while its source files are unchanged."""
    with _STATUS_CACHE_LOCK:
        bucket = _STATUS_CACHE.get(cache_key)
        entry = bucket.get(part) if bucket else None
        if entry is not None and entry["stamp"] == stamp:
            return entry["value"]
    value = factory()
    with _STATUS_CACHE_LOCK:
        bucket = _STATUS_CACHE.setdefault(cache_key, {})
        bucket[part] = {"stamp": stamp, "value": value}
    return value


def _cheap_run_status(run_id: str) -> str:
    """Live-record or continuation status without parsing logs or the graph."""
    with _LOCK:
        live = _RUNS.get(run_id)
        live_status = str(live.get("status") or "") if live else ""
    if live_status:
        return live_status
    run_dir = RUNS_DIR / run_id
    return str(disk_run_status(run_dir) or "unknown")


def _lead_record_path(run_dir: Path) -> Path:
    """The lead's step record of a standalone builder run: its turn rows and model calls."""
    return execution_log_path(standalone_work_dir(run_dir))


def _steps_stamp(run_dir: Path) -> tuple[Any, ...]:
    """Changes whenever any step record of the run grows (the run's history, cost and subagents inputs)."""
    root = steps_root(standalone_work_dir(run_dir))
    if root is None or not root.is_dir():
        return ()
    return tuple(
        (folder.name, _file_stamp(folder / RECORD_FILENAME))
        for folder in sorted(path for path in root.iterdir() if path.is_dir())
    )


def _status_inputs_stamp(run_dir: Path) -> tuple[Any, ...]:
    state_version, state_stamp = state_manifest_stamp(run_dir)
    return (
        _steps_stamp(run_dir),
        _file_stamp(run_dir / CONTINUATION_FILENAME),
        _file_stamp(run_dir / PROGRESS_FILENAME),
        state_version,
        state_stamp,
        _file_stamp(run_dir / SOURCE_CATALOG_FILENAME),
        _file_stamp(run_dir / SOURCE_SELECTION_FILENAME),
        _file_stamp(run_dir / STOP_FILENAME),
        _file_stamp(run_dir / RUN_MANIFEST_NAME),
        _file_stamp(run_dir / WORKERS_FILENAME),
    )


def _pid_path(run_dir: Path) -> Path:
    return Path(run_dir) / BUILDER_PID_FILENAME


def _write_pid(run_dir: Path, pid: int, run_id: str) -> None:
    _pid_path(run_dir).write_text(
        json.dumps({"pid": int(pid), "run_id": run_id}) + "\n",
        encoding="utf-8",
    )


def _read_pid(run_dir: Path) -> int | None:
    path = _pid_path(run_dir)
    if not path.is_file():
        return None
    try:
        raw = path.read_text(encoding="utf-8").strip()
        payload = json.loads(raw) if raw.startswith("{") else {"pid": int(raw)}
        pid = int(payload.get("pid"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return pid if pid > 0 else None


def _clear_pid(run_dir: Path) -> None:
    path = _pid_path(run_dir)
    try:
        if path.is_file():
            path.unlink()
    except OSError:
        pass


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if sys.platform == "win32":
        synchronize = 0x00100000
        handle = ctypes.windll.kernel32.OpenProcess(synchronize, False, int(pid))
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)
            return True
        return False
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def _kill_pid(pid: int | None) -> None:
    if not pid or not _pid_alive(pid):
        return
    if sys.platform == "win32":
        terminate = 0x0001
        handle = ctypes.windll.kernel32.OpenProcess(terminate, False, int(pid))
        if handle:
            ctypes.windll.kernel32.TerminateProcess(handle, 1)
            ctypes.windll.kernel32.CloseHandle(handle)
        return
    try:
        os.kill(int(pid), signal.SIGKILL)
    except OSError:
        try:
            os.killpg(int(pid), signal.SIGKILL)
        except OSError:
            pass


def _kill_process(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    if sys.platform != "win32":
        try:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
            return
        except (OSError, ProcessLookupError, subprocess.TimeoutExpired):
            pass
    try:
        process.kill()
        process.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _ensure_job() -> Any:
    """Windows job that kills agent children when this API process dies."""
    global _JOB_HANDLE
    if sys.platform != "win32":
        return None
    if _JOB_HANDLE:
        return _JOB_HANDLE
    kernel32 = ctypes.windll.kernel32
    job_object_extended_limit_information = 9
    job_object_limit_kill_on_job_close = 0x2000

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    handle = kernel32.CreateJobObjectW(None, None)
    if not handle:
        return None
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = job_object_limit_kill_on_job_close
    ok = kernel32.SetInformationJobObject(
        handle,
        job_object_extended_limit_information,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if not ok:
        kernel32.CloseHandle(handle)
        return None
    _JOB_HANDLE = handle
    return handle


def _assign_job(pid: int) -> None:
    handle = _ensure_job()
    if not handle:
        return
    access = 0x0001 | 0x0100  # PROCESS_TERMINATE | PROCESS_SET_QUOTA
    process = ctypes.windll.kernel32.OpenProcess(access, False, int(pid))
    if not process:
        return
    try:
        ctypes.windll.kernel32.AssignProcessToJobObject(handle, process)
    finally:
        ctypes.windll.kernel32.CloseHandle(process)


def _child_pdeathsig() -> None:
    if hasattr(os, "prctl"):
        try:
            os.prctl(1, signal.SIGKILL)
        except OSError:
            pass


def _skip_real_worker() -> bool:
    if os.environ.get("ECGPIPELINE_TEST_WORKER"):
        return False
    return "pytest" in sys.modules


def _worker_cmd() -> list[str]:
    extra = os.environ.get("ECGPIPELINE_BUILDER_WORKER_ARGS", "").split()
    return [sys.executable, "-m", "graph_building.builder_worker", *extra]


def _append_log_line(path: Path, text: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(text if text.endswith("\n") else text + "\n")
    except OSError:
        pass


def _live_run_dir() -> Path | None:
    live = _live()
    if live is None:
        return None
    return RUNS_DIR / str(live["id"])


def _close_interrupted_run_runtime(run_dir: Path) -> None:
    from graph_building.run_metadata import note_run_finished, run_last_activity_at

    note_run_finished(run_dir, ended_at=run_last_activity_at(run_dir))


def _mark_stopped_keep_disk(run_dir: Path, *, note: str) -> None:
    """Operator stop that killed the worker: keep autosaved files, do not rewind."""
    _close_interrupted_run_runtime(run_dir)
    continuation = load_continuation(run_dir) or {}
    extra = continuation.get("extra") if isinstance(continuation.get("extra"), dict) else {}
    write_continuation(
        run_dir,
        status="stopped",
        agent_name=str(continuation.get("agent_name") or ""),
        note=note,
        extra=dict(extra) if extra else None,
    )


def _on_job_finished(run_id: str, *, ok: bool, error: str | None = None) -> None:
    ended_dir = RUNS_DIR / run_id
    continuation = load_continuation(ended_dir) if ended_dir.is_dir() else None
    status = str((continuation or {}).get("status") or "")
    mark_keep = False
    mark_unclean = False
    with _LOCK:
        record = _RUNS.get(run_id)
        if record is None:
            completed = False
        else:
            stop = record.get("stop_mode")
            if stop == "abandon":
                record["status"] = "stopped"
            elif status in {"stopped", "completed", "failed"}:
                record["status"] = status
            elif stop in {"immediate", "checkpoint"}:
                if status not in {"stopped", "completed", "failed"}:
                    mark_keep = True
                record["status"] = "stopped"
            elif ok:
                record["status"] = "completed"
            else:
                mark_unclean = True
                record["status"] = "stopped"
                record["error"] = error or "worker job failed"
            record["job_active"] = False
            completed = record.get("status") == "completed"
    if record is None:
        _clear_pid(ended_dir)
        return
    if mark_keep:
        _mark_stopped_keep_disk(
            ended_dir,
            note="Stopped by operator. Graph, memory, tasks, and thread were kept.",
        )
    if mark_unclean:
        unclean_exit_run(ended_dir)
    _clear_pid(ended_dir)
    if completed:
        try:
            from app.kb_identity import stamp_completed_run

            stamp_completed_run(ended_dir)
        except Exception:
            pass


def _handle_worker_message(msg: dict[str, Any]) -> None:
    op = str(msg.get("op") or "")
    if op == "ready":
        worker = _WORKER
        if worker is not None:
            worker["ready"].set()
        return
    if op in {"finished", "failed"}:
        run_id = str(msg.get("run_name") or "")
        if run_id:
            _on_job_finished(
                run_id,
                ok=op == "finished",
                error=None if op == "finished" else str(msg.get("error") or "failed"),
            )


def _pump_worker_stdout(process: subprocess.Popen) -> None:
    stream = process.stdout
    if stream is None:
        return
    for raw in stream:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(msg, dict):
            _handle_worker_message(msg)


def _pump_worker_stderr(process: subprocess.Popen) -> None:
    stream = process.stderr
    if stream is None:
        return
    for raw in stream:
        run_dir = _live_run_dir()
        if run_dir is not None:
            _append_log_line(run_dir / AGENT_LOG_NAME, raw)


def _on_worker_exit(process: subprocess.Popen) -> None:
    global _WORKER
    process.wait()
    live = _live()
    if live is not None and live.get("job_active"):
        _on_job_finished(
            str(live["id"]),
            ok=False,
            error=f"worker exited {process.returncode}",
        )
    restart = False
    with _WORKER_LOCK:
        if _WORKER is not None and _WORKER.get("process") is process:
            _WORKER = None
            restart = bool(_WORKER_WANTED)
    if restart:
        try:
            ensure_builder_worker()
        except Exception:
            pass


def _spawn_builder_worker() -> dict[str, Any]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["LANGSMITH_TRACING"] = env.get("LANGSMITH_TRACING", "false")
    popen_kwargs: dict[str, Any] = {
        "cwd": str(REPO_ROOT),
        "env": env,
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "bufsize": 1,
        "encoding": "utf-8",
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True
        popen_kwargs["preexec_fn"] = _child_pdeathsig
    process = subprocess.Popen(_worker_cmd(), **popen_kwargs)
    try:
        _assign_job(process.pid)
    except OSError:
        pass
    worker = {
        "process": process,
        "stdin_lock": threading.Lock(),
        "ready": threading.Event(),
    }
    threading.Thread(target=_pump_worker_stdout, args=(process,), name="builder-worker-stdout", daemon=True).start()
    threading.Thread(target=_pump_worker_stderr, args=(process,), name="builder-worker-stderr", daemon=True).start()
    threading.Thread(target=_on_worker_exit, args=(process,), name="builder-worker-wait", daemon=True).start()
    return worker


def _kill_builder_worker() -> None:
    global _WORKER
    with _WORKER_LOCK:
        worker = _WORKER
        _WORKER = None
    if worker is None:
        return
    process = worker.get("process")
    if process is None:
        return
    stdin = process.stdin
    if stdin is not None:
        try:
            stdin.close()
        except OSError:
            pass
    _kill_process(process)


def _warm_builder_worker() -> None:
    try:
        ensure_builder_worker()
    except Exception:
        pass


def start_builder_worker_background() -> None:
    """Load openai/AgentRunner in the worker while the API is already serving."""
    if _skip_real_worker():
        return
    threading.Thread(
        target=_warm_builder_worker,
        name="builder-worker-warm",
        daemon=True,
    ).start()


def ensure_builder_worker() -> dict[str, Any] | None:
    """Start the persistent builder worker if the overlay needs it."""
    global _WORKER, _WORKER_WANTED
    _WORKER_WANTED = True
    if _skip_real_worker():
        return _WORKER
    with _WORKER_LOCK:
        worker = _WORKER
        process = worker.get("process") if worker else None
        if process is not None and process.poll() is None:
            return worker
        worker = _spawn_builder_worker()
        _WORKER = worker
        return worker


def _submit_builder_job(job: dict[str, Any]) -> subprocess.Popen:
    worker = ensure_builder_worker()
    if worker is None:
        raise RuntimeError("builder worker is not running")
    process = worker["process"]
    stdin = process.stdin
    if process.poll() is not None or stdin is None:
        raise RuntimeError("builder worker stdin is closed")
    with worker["stdin_lock"]:
        stdin.write(json.dumps(job, ensure_ascii=False) + "\n")
        stdin.flush()
    return process


def _has_live_process(run_id: str) -> bool:
    with _LOCK:
        record = _RUNS.get(run_id)
        process = record.get("process") if record else None
        status = record.get("status") if record else None
    return (
        process is not None
        and process.poll() is None
        and status in LIVE_STATUSES
    )


def reclaim_if_orphaned(run_dir: Path) -> bool:
    """If this run is marked live on disk but this API is not running it, abort it."""
    root = Path(run_dir)
    if not root.is_dir():
        return False
    if _has_live_process(root.name):
        return False
    if disk_run_status(root) not in LIVE_STATUSES:
        return False
    _kill_pid(_read_pid(root))
    _close_interrupted_run_runtime(root)
    unclean_exit_run(root)
    with _LOCK:
        record = _RUNS.get(root.name)
        if record is not None:
            record["status"] = "stopped"
            record["stop_mode"] = "abandon"
    _clear_pid(root)
    return True


def reclaim_orphaned_builder_runs() -> list[str]:
    """Mark leftover live runs as stopped. Skipped under pytest so tests do not rewrite data/."""
    if "pytest" in sys.modules:
        return []
    reclaimed: list[str] = []
    if not RUNS_DIR.is_dir():
        return reclaimed
    for path in RUNS_DIR.iterdir():
        if path.is_dir() and reclaim_if_orphaned(path):
            reclaimed.append(path.name)
    return reclaimed


def abandon_builder_run(run_id: str, *, missing_ok: bool = False) -> dict[str, Any]:
    """Kill the agent immediately, restore the last checkpoint, and mark the run stopped."""
    chosen = str(run_id or "").strip()
    run_dir = RUNS_DIR / chosen
    if not chosen or not run_dir.is_dir():
        if missing_ok:
            return {"id": chosen, "status": "unknown"}
        _raise(status.HTTP_404_NOT_FOUND, f"Unknown run {chosen!r}")
    with _LOCK:
        record = _RUNS.get(chosen)
        process = record.get("process") if record else None
        if record is not None:
            record["status"] = "stopped"
            record["stop_mode"] = "abandon"
    _kill_process(process)
    _kill_pid(_read_pid(run_dir))
    _close_interrupted_run_runtime(run_dir)
    result = unclean_exit_run(run_dir)
    _clear_pid(run_dir)
    final_status = str(result.get("status") or "stopped")
    with _LOCK:
        record = _RUNS.get(chosen)
        if record is not None and result.get("skipped"):
            record["status"] = final_status
    return {
        "id": chosen,
        "status": final_status,
        "restored_checkpoint": result.get("restored"),
    }


def shutdown_builder_runs() -> None:
    """API exit: kill every live agent and restore each run from its last checkpoint."""
    global _WORKER_WANTED
    _WORKER_WANTED = False
    with _LOCK:
        ids = [
            run_id
            for run_id, record in _RUNS.items()
            if record.get("status") in LIVE_STATUSES
        ]
    for run_id in ids:
        try:
            abandon_builder_run(run_id, missing_ok=True)
        except Exception:
            continue
    _kill_builder_worker()


atexit.register(shutdown_builder_runs)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _list_doc_files(folder: Path) -> list[dict[str, str]]:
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
                "content": _read_text(path),
            }
        )
    return items


def list_builder_agents() -> dict[str, Any]:
    from graph_building.tool_catalog import catalog_for_agent

    try:
        ensure_builder_worker()
    except Exception:
        pass
    description = ""
    overview = AGENTS_DIR / "DESCRIPTION.md"
    if overview.is_file():
        description = _read_text(overview)
    agents: list[dict[str, Any]] = []
    if AGENTS_DIR.is_dir():
        for path in sorted(AGENTS_DIR.iterdir()):
            if not path.is_dir() or not (path / "run.py").is_file():
                continue
            readme = path / "README.md"
            agents.append(
                {
                    "name": path.name,
                    "readme": _read_text(readme) if readme.is_file() else "",
                    "prompts": _list_doc_files(path / "prompts"),
                    "skills": _list_doc_files(path / "skills"),
                    "tools": catalog_for_agent(path),
                }
            )
    return {"description": description, "agents": agents}


def list_builder_runs() -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    if not RUNS_DIR.is_dir():
        return {"runs": runs}
    for path in sorted(RUNS_DIR.iterdir(), reverse=True):
        if not path.is_dir():
            continue
        cs = current_state(path)
        has_graph = cs is not None and GRAPH_STORE in cs.files
        manifest_path = path / RUN_MANIFEST_NAME
        continuation = load_continuation(path)
        if not has_graph and not manifest_path.is_file() and continuation is None:
            continue
        reclaim_if_orphaned(path)
        continuation = load_continuation(path)
        manifest: dict[str, Any] = {}
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                manifest = {}
        status = str(
            (continuation or {}).get("status")
            or manifest.get("status")
            or ("ready" if has_graph else "unknown")
        )
        graphs = [f"{path.name}/{GRAPH_NAME}"] if has_graph else []
        agent_name = manifest.get("agent_name") or (continuation or {}).get("agent_name")
        parent = None
        if isinstance(continuation, dict):
            inherited = continuation.get("inherited_from")
            if isinstance(inherited, str) and inherited.strip():
                parent = inherited.strip()
        runs.append(
            {
                "id": path.name,
                "agent_name": agent_name,
                "builder": agent_name,
                "parent": parent,
                "status": status,
                "has_graph": has_graph,
                "progress": load_progress(path),
                "graphs": graphs,
                "continuable": status in UNFINISHED_STATUSES and has_graph,
                "resumable": status in UNFINISHED_STATUSES
                and has_graph
                and has_resumable_thread(path),
                "forkable": has_graph,
                "open_flags": _open_flag_count(manifest),
            }
        )
    return {"runs": runs}


def _open_flag_count(manifest: dict[str, Any] | None) -> int:
    extra = (manifest or {}).get("extra") if isinstance(manifest, dict) else None
    audit = extra.get("audit") if isinstance(extra, dict) else None
    if not isinstance(audit, dict):
        return 0
    if "open_count" in audit:
        try:
            return int(audit.get("open_count") or 0)
        except (TypeError, ValueError):
            return 0
    by_check = audit.get("open_by_check")
    if not isinstance(by_check, dict):
        return 0
    total = 0
    for value in by_check.values():
        try:
            total += int(value or 0)
        except (TypeError, ValueError):
            continue
    return total


def _live() -> dict[str, Any] | None:
    with _LOCK:
        for record in _RUNS.values():
            if record.get("status") in {"running", "stopping"}:
                return dict(record)
    return None


def _normalize_run_sources(raw: Any) -> list[dict[str, str]] | None:
    if raw is None:
        return None
    if not isinstance(raw, list):
        return []
    files: list[dict[str, str]] = []
    for row in raw:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        version = str(row.get("version") or "").strip()
        if name and version:
            item: dict[str, Any] = {"name": name, "version": version}
            note = str(row.get("note") or "").strip()
            if note:
                item["note"] = note
            if isinstance(row.get("sections"), list):
                item["sections"] = row["sections"]
            files.append(item)
    return files


def _apply_source_notes(files: list[dict[str, str]], notes: Any) -> list[dict[str, str]]:
    mapping: dict[tuple[str, str], str] = {}
    if isinstance(notes, dict):
        for key, value in notes.items():
            name = str(key or "").strip()
            if not name or not isinstance(value, dict):
                continue
            for ver, text in value.items():
                version = str(ver or "").strip()
                note = str(text or "").strip()
                if version and note:
                    mapping[(name, version)] = note
    applied: list[dict[str, str]] = []
    for item in files:
        row = dict(item)
        row.pop("note", None)
        note = mapping.get((item["name"], item["version"])) or str(item.get("note") or "").strip()
        if note:
            row["note"] = note
        applied.append(row)
    return applied


def _normalize_graph_ref(raw: str) -> str:
    value = str(raw or "").strip().replace("\\", "/")
    if value.lower() in {"", "empty", "new"}:
        return ""
    if value.lower().endswith("/graph.graphml"):
        value = value[: -len("/Graph.graphml")]
    return value


def _is_run_root(folder: Path) -> bool:
    try:
        return folder.resolve().parent.resolve() == RUNS_DIR.resolve()
    except OSError:
        return False


def _prepared_workspace(graph_ref: str) -> Path | None:
    if not graph_ref:
        return None
    try:
        folder = resolve_parent_run(graph_ref, runs_dir=RUNS_DIR)
    except (FileNotFoundError, ValueError):
        return None
    if not _is_run_root(folder):
        return None
    status = disk_run_status(folder)
    if status in PREPARED_STATUSES:
        return folder
    return None


def _write_run_sources(run_dir: Path, sources: Any, source_notes: Any) -> Path:
    from graph_building.corpus import snapshot_builder_selection, with_every_section
    from graph_building.paths import default_documents_root
    from graph_building.source_selection import write_source_selection_file

    selected = _normalize_run_sources(sources)
    if selected is None:
        selected = snapshot_builder_selection()
    else:
        # A source picked without a cut reads every section; the list says so explicitly.
        root = default_documents_root()
        selected = [row if row.get("sections") else with_every_section(row, root) for row in selected]
    selected = _apply_source_notes(selected, source_notes)
    selection_path = run_dir / SOURCE_SELECTION_FILENAME
    write_source_selection_file(selection_path, selected)
    return selection_path


def _launch_builder_job(
    run_id: str,
    run_dir: Path,
    job: dict[str, Any],
    *,
    fork_from: str | None = None,
    continue_from: str | None = None,
) -> dict[str, Any]:
    try:
        process = _submit_builder_job(job)
    except RuntimeError as exc:
        _raise(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc))
    record = {
        "id": run_id,
        "pid": process.pid,
        "agent": job.get("agent"),
        "status": "running",
        "process": process,
        "fork_from": fork_from,
        "continue_from": continue_from,
        "stop_mode": None,
        "job_active": True,
    }
    with _LOCK:
        _RUNS[run_id] = record
    return {
        "id": run_id,
        "agent": job.get("agent"),
        "status": "running",
        "pid": process.pid,
    }


def start_builder_run(
    agent: str,
    *,
    fork_from: str = "",
    continue_from: str = "",
    graph_path: str = "",
    sources: Any = None,
    user_prompt: str = "",
    source_notes: Any = None,
) -> dict[str, Any]:
    live = _live()
    if live is not None:
        _raise(status.HTTP_409_CONFLICT, f"A graph builder run is already in progress: {live['id']}")
    agent_name = str(agent or "").strip()
    agent_path = AGENTS_DIR / agent_name
    if not agent_name or not (agent_path / "run.py").is_file():
        _raise(status.HTTP_404_NOT_FOUND, f"Unknown agent {agent_name!r}")
    graph_ref = _normalize_graph_ref(continue_from or graph_path)
    prepared = _prepared_workspace(graph_ref)
    prompt = str(user_prompt or "").strip()

    if prepared is not None:
        run_dir = prepared
        run_id = run_dir.name
        continuation = load_continuation(run_dir) or {}
        extra = continuation.get("extra") if isinstance(continuation.get("extra"), dict) else {}
        inherited = str(
            continuation.get("inherited_from") or (extra or {}).get("inherited_from") or ""
        ).strip()
        selection_path = _write_run_sources(run_dir, sources, source_notes)
        apply_operator_prompt(run_dir, prompt)
        seed_run_workspace(run_dir, agent_name=agent_name)
        discard_run_state(run_dir)
        (run_dir / AGENT_LOG_NAME).touch()
        job = {
            "op": "run",
            "agent": agent_name,
            "run_name": run_id,
            "continue_from": "",
            "fork": inherited or str(fork_from or "").strip(),
            "user_prompt": prompt,
            "source_selection": str(selection_path),
        }
        return _launch_builder_job(
            run_id,
            run_dir,
            job,
            fork_from=inherited or fork_from or None,
        )

    if graph_ref:
        _raise(
            status.HTTP_409_CONFLICT,
            "Fork this graph first, or Continue an unfinished run.",
        )

    run_id = generate_run_name().name
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    selection_path = _write_run_sources(run_dir, sources, source_notes)
    apply_operator_prompt(run_dir, prompt)
    seed_run_workspace(run_dir, agent_name=agent_name)
    discard_run_state(run_dir)
    (run_dir / AGENT_LOG_NAME).touch()
    job = {
        "op": "run",
        "agent": agent_name,
        "run_name": run_id,
        "continue_from": "",
        "fork": str(fork_from or "").strip(),
        "user_prompt": prompt,
        "source_selection": str(selection_path),
    }
    return _launch_builder_job(run_id, run_dir, job, fork_from=fork_from or None)


def fork_builder_run(
    *,
    graph_path: str,
    agent: str = "",
    sources: Any = None,
    user_prompt: str = "",
    source_notes: Any = None,
) -> dict[str, Any]:
    """Copy a run or checkpoint into a new folder. Does not start the agent."""
    graph_ref = _normalize_graph_ref(graph_path)
    if not graph_ref:
        _raise(status.HTTP_400_BAD_REQUEST, "Fork needs a saved run or checkpoint.")
    try:
        parent = resolve_parent_run(graph_ref, runs_dir=RUNS_DIR)
    except (FileNotFoundError, ValueError) as exc:
        _raise(status.HTTP_404_NOT_FOUND, str(exc))
    agent_name = str(agent or "").strip()
    continuation = load_continuation(parent) or {}
    if not agent_name:
        agent_name = str(continuation.get("agent_name") or "").strip()
    if agent_name:
        agent_path = AGENTS_DIR / agent_name
        if not (agent_path / "run.py").is_file():
            _raise(status.HTTP_404_NOT_FOUND, f"Unknown agent {agent_name!r}")
    run_id = generate_run_name().name
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    copy_continuation_artifacts(
        parent,
        run_dir,
        skip=(str(MESSAGES_FILENAME), "kb_stamp.json"),
        status="forked",
    )
    for stamp in run_dir.rglob("kb_stamp.json"):
        try:
            stamp.unlink()
        except OSError:
            continue
    _write_run_sources(run_dir, sources, source_notes)
    apply_operator_prompt(run_dir, str(user_prompt or "").strip())
    seed_run_workspace(run_dir, agent_name=agent_name)
    discard_run_state(run_dir)
    try:
        inherited = str(parent.resolve().relative_to(RUNS_DIR.resolve())).replace("\\", "/")
    except ValueError:
        inherited = parent.name
    write_continuation(
        run_dir,
        status="forked",
        agent_name=agent_name,
        note=f"Forked from {inherited}. Start Run to begin a new conversation.",
        extra={"inherited_from": inherited},
    )
    return {"id": run_id, "agent": agent_name, "status": "forked"}


def continue_builder_run(
    run_id: str,
    *,
    agent: str = "",
    sources: Any = None,
    user_prompt: str = "",
    source_notes: Any = None,
) -> dict[str, Any]:
    """Resume an unfinished run in the same folder, restoring the LLM thread."""
    live = _live()
    if live is not None:
        _raise(status.HTTP_409_CONFLICT, f"A graph builder run is already in progress: {live['id']}")
    chosen = str(run_id or "").strip()
    run_dir = RUNS_DIR / chosen
    if not chosen or not run_dir.is_dir() or not _is_run_root(run_dir):
        _raise(status.HTTP_404_NOT_FOUND, f"Unknown run {chosen!r}")
    reclaim_if_orphaned(run_dir)
    status_now = disk_run_status(run_dir)
    if status_now not in UNFINISHED_STATUSES:
        _raise(
            status.HTTP_409_CONFLICT,
            "Only a stopped or failed run can be continued. Fork a completed run instead.",
        )
    if not has_resumable_thread(run_dir):
        _raise(
            status.HTTP_409_CONFLICT,
            "This run has no saved conversation thread. Fork it to start a new conversation.",
        )
    continuation = load_continuation(run_dir) or {}
    agent_name = str(agent or continuation.get("agent_name") or "").strip()
    agent_path = AGENTS_DIR / agent_name
    if not agent_name or not (agent_path / "run.py").is_file():
        _raise(status.HTTP_404_NOT_FOUND, f"Unknown agent {agent_name!r}")
    if sources is not None:
        _write_run_sources(run_dir, sources, source_notes)
    prompt = str(user_prompt or "").strip()
    if prompt:
        apply_operator_prompt(run_dir, prompt)
    (run_dir / AGENT_LOG_NAME).touch()
    selection_path = run_dir / SOURCE_SELECTION_FILENAME
    job: dict[str, Any] = {
        "op": "run",
        "agent": agent_name,
        "run_name": chosen,
        "continue_from": "",
        "fork": "",
        "resume_thread": True,
        "source_selection": str(selection_path) if selection_path.is_file() else "",
    }
    if prompt:
        job["user_prompt"] = prompt
    return _launch_builder_job(chosen, run_dir, job)


def _timeout_immediate_stop(run_id: str) -> None:
    with _LOCK:
        record = _RUNS.get(run_id)
        if record is None or record.get("status") != "stopping":
            return
        if record.get("stop_mode") != "immediate":
            return
        process = record.get("process")
    if process is not None:
        _force_stop(process)
    run_dir = RUNS_DIR / run_id
    if run_dir.is_dir():
        _close_interrupted_run_runtime(run_dir)
    _kill_builder_worker()
    if _WORKER_WANTED:
        try:
            ensure_builder_worker()
        except Exception:
            pass


def stop_builder_run(run_id: str, mode: str = "checkpoint") -> dict[str, Any]:
    """Write the stop flag. Must stay cheap: the HTTP handler is async and must not wait."""
    run_dir = RUNS_DIR / run_id
    if not run_dir.is_dir():
        _raise(status.HTTP_404_NOT_FOUND, f"Unknown run {run_id!r}")
    chosen = parse_stop_mode(mode)
    request_stop(run_dir, mode=chosen)
    with _LOCK:
        record = _RUNS.get(run_id)
        if record is not None:
            record["status"] = "stopping"
            record["stop_mode"] = chosen
    if chosen == "immediate":
        timer = threading.Timer(IMMEDIATE_STOP_TIMEOUT_S, _timeout_immediate_stop, args=(run_id,))
        timer.daemon = True
        timer.start()
    return {"id": run_id, "status": "stopping", "stop_mode": chosen}


def _force_stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def _document_node_stats_from_graph(graph: Any) -> list[dict[str, Any]]:
    counts: dict[str, dict[str, int]] = {}
    totals: dict[str, int] = {}
    for _, data in graph.nodes(data=True):
        sources = coerce_sources(data.get("sources"))
        if any(is_builtin_source(item) for item in sources) and not any(
            parse_source_id(item) for item in sources
        ):
            continue
        kind = str(data.get("type") or "Unknown")
        files = set()
        for item in sources:
            parsed = parse_source_id(item)
            if parsed:
                files.add(parsed[0])
        if not files:
            continue
        totals[kind] = totals.get(kind, 0) + 1
        for file_name in files:
            bucket = counts.setdefault(file_name, {})
            bucket[kind] = bucket.get(kind, 0) + 1
    rows = []
    for file_name, by_type in sorted(counts.items()):
        types = {}
        for kind, n in by_type.items():
            denom = totals.get(kind) or 1
            types[kind] = {"count": n, "percent": round(100.0 * n / denom, 2)}
        rows.append({"file_name": file_name, "types": types})
    return rows


def _document_node_stats(run_dir: Path, graph: Any | None = None) -> list[dict[str, Any]]:
    from graph_building.graph_saving import load_graphml

    if graph is None:
        try:
            graph = load_graphml(resolve_graph_file(run_dir))
        except Exception:
            return []
    return _document_node_stats_from_graph(graph)


def _notify_builder_progress(
    run_id: str,
    run_dir: Path,
    status_text: str,
    progress: dict[str, Any] | None,
) -> None:
    """Tell a connected UI about this status read. No UI and hook errors are ignored."""
    try:
        from run_records.hooks import notify_progress, notify_status

        payload = progress if isinstance(progress, dict) else {}
        try:
            percent = float(payload.get("percent") or 0)
        except (TypeError, ValueError):
            percent = 0.0
        note = str(payload.get("note") or "")
        snapshot = (status_text, percent, note)
        with _LOCK:
            if _HOOK_SNAPSHOT.get(run_id) == snapshot:
                return
            _HOOK_SNAPSHOT[run_id] = snapshot
        notify_status(run_dir, status_text, note)
        if payload:
            notify_progress(run_dir, percent, note)
    except Exception:
        return


def _history_for_run(run_dir: Path, cache_key: str) -> dict[str, Any]:
    stamp = _file_stamp(_lead_record_path(run_dir))
    return _cached_part(
        cache_key,
        "history",
        stamp,
        lambda: history_outline(read_execution_rows(run_dir)),
    )


def _cost_for_run(run_dir: Path, cache_key: str, history: dict[str, Any]) -> dict[str, Any]:
    from graph_building.cost import align_cost_turns, cost_breakdowns, load_cost_series

    stamp = _steps_stamp(run_dir)

    def compute() -> dict[str, Any]:
        cost_rows = align_cost_turns(load_cost_series(run_dir), history)
        breakdown = cost_breakdowns(cost_rows)
        return {"points": cost_rows, **breakdown}

    return _cached_part(cache_key, "cost", stamp, compute)


def _subagents_for_run(
    run_dir: Path, cache_key: str, cost_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    from graph_building.workers import subagents_payload

    stamp = (_file_stamp(run_dir / WORKERS_FILENAME), _steps_stamp(run_dir))
    return _cached_part(cache_key, "subagents", stamp, lambda: subagents_payload(run_dir, cost_rows))


def _section_ledger_payload(run_dir: Path) -> dict[str, Any]:
    from graph_building.section_ledger import LedgerError, ledger_visits_from_payload

    cs = current_state(run_dir)
    if cs is None or LEDGER_STORE not in cs.files:
        return {"sections": {}}
    try:
        payload = read_run_json(
            cs.files[LEDGER_STORE],
            run_dir=run_dir,
            store_name=LEDGER_STORE,
        )
        return ledger_visits_from_payload(payload)
    except (OSError, json.JSONDecodeError, LedgerError):
        return {"sections": {}}


def _graph_bundle_for_run(run_dir: Path, cache_key: str) -> dict[str, Any]:
    from graph_building.evaluation import compute_graph_metrics
    from graph_building.graph_saving import load_graphml

    try:
        graph_file = resolve_graph_file(run_dir)
    except FileNotFoundError:
        graph_file = None
    state_version, state_stamp = state_manifest_stamp(run_dir)
    ledger_path = store_file_path(run_dir, LEDGER_STORE)
    stamp = (
        _file_stamp(graph_file) if graph_file is not None else (0, 0),
        state_version,
        state_stamp,
        _file_stamp(run_dir / SOURCE_CATALOG_FILENAME),
        _file_stamp(run_dir / SOURCE_SELECTION_FILENAME),
        _file_stamp(ledger_path) if ledger_path else (0, 0),
    )

    def compute() -> dict[str, Any]:
        has_graph = graph_file is not None and graph_file.is_file()
        graph = None
        metrics = None
        documents: list[dict[str, Any]] = []
        if has_graph:
            try:
                graph = load_graphml(graph_file)
                metrics = compute_graph_metrics(graph)
                documents = _document_node_stats_from_graph(graph)
            except Exception:
                graph = None
                metrics = None
                documents = []
        return {
            "has_graph": has_graph,
            "metrics": metrics,
            "documents": documents,
            "section_visits": section_visit_heatmap(run_dir, graph=graph),
            "section_ledger": _section_ledger_payload(run_dir),
        }

    return _cached_part(cache_key, "graph_bundle", stamp, compute)


def _detailed_stats_for_graph(graph_file: Path, cache_key: str) -> dict[str, Any]:
    from graph_building.evaluation import detailed_graph_stats
    from graph_building.graph_saving import load_graphml

    def compute() -> dict[str, Any]:
        try:
            graph = load_graphml(graph_file)
        except Exception:
            import networkx as nx

            graph = nx.DiGraph()
        return detailed_graph_stats(graph)

    return _cached_part(cache_key, "detailed_stats", _file_stamp(graph_file), compute)


def builder_run_status(run_id: str) -> dict[str, Any]:
    from graph_building.run_metadata import run_runtime

    run_dir = RUNS_DIR / run_id
    if not run_dir.is_dir():
        _raise(status.HTTP_404_NOT_FOUND, f"Unknown run {run_id!r}")
    reclaim_if_orphaned(run_dir)
    with _LOCK:
        live = dict(_RUNS[run_id]) if run_id in _RUNS else None
        live_status = live.get("status") if live else None
    continuation = load_continuation(run_dir)
    progress = load_progress(run_dir)
    cache_key = str(run_dir)
    history = _history_for_run(run_dir, cache_key)
    cost = _cost_for_run(run_dir, cache_key, history)
    bundle = _graph_bundle_for_run(run_dir, cache_key)
    subagents = _subagents_for_run(run_dir, cache_key, cost.get("points") or [])
    manifest: dict[str, Any] = {}
    manifest_path = run_dir / RUN_MANIFEST_NAME
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
    status_text = str(
        live_status
        or (continuation or {}).get("status")
        or manifest.get("status")
        or "unknown"
    )
    _notify_builder_progress(run_id, run_dir, status_text, progress)
    from app.inspector_service import run_id_for_path

    return {
        "id": run_id,
        "inspector_run_id": run_id_for_path(run_dir),
        "status": status_text,
        "agent": (continuation or {}).get("agent_name") or manifest.get("agent_name"),
        "has_graph": bundle["has_graph"],
        "progress": progress,
        "history": history,
        "cost": cost,
        "subagents": subagents,
        "runtime": run_runtime(run_dir),
        "documents": bundle["documents"],
        "section_visits": bundle["section_visits"],
        "section_ledger": bundle.get("section_ledger") or {"sections": {}},
        "selected_sources": _selected_sources_for_folder(run_dir),
        "continuation": continuation,
        "metrics": bundle["metrics"],
        "artifacts": ARTIFACTS,
        "stop_mode": (live or {}).get("stop_mode") or stop_mode(run_dir),
        "open_flags": _open_flag_count(manifest),
    }


def builder_book(path: str) -> dict[str, Any]:
    """Source Viewer payload: every selected source and section for a run."""
    from app.book_service import get_run_selected_book

    folder = _folder_for_history_path(path)
    return get_run_selected_book(folder).model_dump()


def _read_new_log_lines(
    log_path: Path,
    offset: int,
    leftover: bytes,
) -> tuple[list[str], int, bytes]:
    """Return complete lines appended since ``offset``.

    Reads only newly written bytes. A trailing fragment without a newline stays
    in ``leftover`` until the next read. ``offset`` is a byte position; if the
    file shrinks, reading starts over.
    """
    try:
        if not log_path.is_file():
            return [], offset, leftover
        size = log_path.stat().st_size
    except OSError:
        return [], offset, leftover
    if size < offset:
        offset = 0
        leftover = b""
    if size == offset:
        return [], offset, leftover
    try:
        with log_path.open("rb") as handle:
            handle.seek(offset)
            chunk = handle.read()
    except OSError:
        return [], offset, leftover
    new_offset = offset + len(chunk)
    data = leftover + chunk
    last_nl = data.rfind(b"\n")
    if last_nl < 0:
        return [], new_offset, data
    complete = data[: last_nl + 1]
    leftover = data[last_nl + 1 :]
    text = complete.decode("utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    return lines, new_offset, leftover


def _is_turn_row(line: str) -> bool:
    """A lead turn row (it carries a ``checkpoint_index``); the lead's other step records are not events."""
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return False
    return isinstance(row, dict) and "checkpoint_index" in row


def _status_event_payload(run_id: str) -> tuple[dict[str, Any], str]:
    payload = builder_run_status(run_id)
    return payload, json.dumps(payload, default=str)


async def builder_run_events(run_id: str) -> StreamingResponse:
    run_dir = RUNS_DIR / run_id
    if not run_dir.is_dir():
        _raise(status.HTTP_404_NOT_FOUND, f"Unknown run {run_id!r}")
    log_path = _lead_record_path(run_dir)
    worker_path = run_dir / WORKERS_FILENAME

    async def gen():
        offset = 0
        leftover = b""
        last_stamp: tuple[Any, ...] | None = None
        worker_offset = 0
        worker_leftover = b""
        while True:
            lines, offset, leftover = await asyncio.to_thread(
                _read_new_log_lines, log_path, offset, leftover
            )
            for line in lines:
                if _is_turn_row(line):
                    yield f"data: {line}\n\n"
            worker_lines, worker_offset, worker_leftover = await asyncio.to_thread(
                _read_new_log_lines, worker_path, worker_offset, worker_leftover
            )
            for line in worker_lines:
                yield f"data: {line}\n\n"
            stamp = _status_inputs_stamp(run_dir)
            if stamp != last_stamp:
                last_stamp = stamp
                status_payload, encoded = await asyncio.to_thread(_status_event_payload, run_id)
                yield f"event: status\ndata: {encoded}\n\n"
                if status_payload.get("status") in TERMINAL_RUN_STATUSES:
                    break
            elif _cheap_run_status(run_id) in TERMINAL_RUN_STATUSES:
                break
            await asyncio.sleep(BUILDER_EVENTS_POLL_S)

    return StreamingResponse(gen(), media_type="text/event-stream")


def _selected_sources_for_folder(folder: Path) -> list[dict[str, str]]:
    """Operator-selected source editions for a run or checkpoint folder."""
    from graph_building.source_selection import SelectionError, load_source_selection

    candidates: list[Path] = [folder]
    log_dir = _execution_log_dir(folder)
    if log_dir not in candidates:
        candidates.append(log_dir)
    if folder.parent.name == "checkpoints":
        run_dir = folder.parent.parent
        if run_dir not in candidates:
            candidates.append(run_dir)

    for root in candidates:
        selection_path = root / SOURCE_SELECTION_FILENAME
        if selection_path.is_file():
            try:
                selection = load_source_selection(selection_path)
            except SelectionError:
                # An older run's file has no allow-list. It is listed from its catalog below.
                selection = None
            if selection is not None:
                latest: dict[str, str] = {}
                for row in selection.rows:
                    latest[row.name] = row.version
                return [{"name": name, "version": latest[name]} for name in sorted(latest, key=str.lower)]
        catalog_path = root / SOURCE_CATALOG_FILENAME
        if not catalog_path.is_file():
            continue
        try:
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue
        files = catalog.get("files") if isinstance(catalog, dict) else None
        if not isinstance(files, list):
            continue
        rows = []
        for raw in files:
            if not isinstance(raw, dict):
                continue
            name = str(raw.get("name") or "").strip()
            if not name:
                continue
            item = {"name": name}
            version = str(raw.get("latest_version") or raw.get("version") or "").strip()
            if version:
                item["version"] = version
            rows.append(item)
        if rows:
            rows.sort(key=lambda row: str(row["name"]).lower())
            return rows
    return []


def builder_graph_stats(path: str) -> dict[str, Any]:
    from graph_building.run_metadata import run_runtime
    from graph_building.evaluation import detailed_graph_stats
    from graph_building.GraphBuilder import GraphBuilder

    raw = str(path or "empty").strip().replace("\\", "/")
    loaded = raw or "empty"
    if loaded.lower() in {"empty", "new"}:
        folder = None
        stats = detailed_graph_stats(GraphBuilder().G)
    else:
        run_rel, label = parse_run_ref(loaded)
        folder = (RUNS_DIR / run_rel).resolve()
        root = RUNS_DIR.resolve()
        if root not in folder.parents and folder != root:
            _raise(status.HTTP_400_BAD_REQUEST, "Path escapes runs root")
        try:
            graph_file = resolve_graph_file(folder, label)
        except FileNotFoundError:
            _raise(status.HTTP_404_NOT_FOUND, f"Graph not found: {loaded}")
            raise
        stats = dict(_detailed_stats_for_graph(graph_file, str(folder)))
    stats["loaded"] = "empty" if folder is None else loaded
    stats["history"] = {"checkpoints": []}
    stats["cost"] = _empty_cost()
    stats["subagents"] = {"queue_count": 0, "workers": [], "cache_hits": []}
    stats["section_visits"] = []
    stats["section_ledger"] = {"sections": {}}
    stats["selected_sources"] = []
    if folder is not None:
        stats["selected_sources"] = _selected_sources_for_folder(folder)
        continuation = load_continuation(folder)
        if continuation:
            stats["last_checkpoint"] = (continuation.get("extra") or {}).get("last_checkpoint")
            stats["progress"] = continuation.get("last_progress") or {}
            stats["agent_name"] = continuation.get("agent_name")
        log_dir = _execution_log_dir(folder)
        cache_key = str(log_dir)
        stats["history"] = _history_for_run(log_dir, cache_key)
        bundle = _graph_bundle_for_run(log_dir, cache_key)
        stats["section_visits"] = bundle["section_visits"]
        stats["section_ledger"] = bundle.get("section_ledger") or {"sections": {}}
        stats["cost"] = _cost_for_run(log_dir, cache_key, stats["history"])
        stats["subagents"] = _subagents_for_run(log_dir, cache_key, stats["cost"].get("points") or [])
        timer_root = folder.parent.parent if folder.parent.name == "checkpoints" else folder
        stats["runtime"] = run_runtime(timer_root)
    return stats


def _execution_log_dir(folder: Path) -> Path:
    """Folder whose step records (``work/steps``) belong to this graph.

    A checkpoint snapshot keeps no step records of its own: it reads its parent run's.
    """
    if _lead_record_path(folder).is_file():
        return folder
    if folder.parent.name == "checkpoints":
        return folder.parent.parent
    return folder


def _folder_for_history_path(path: str) -> Path:
    raw = str(path or "").strip().replace("\\", "/")
    if not raw or raw.lower() in {"empty", "new"}:
        _raise(status.HTTP_400_BAD_REQUEST, "No run path")
    run_rel, _label = parse_run_ref(raw)
    folder = (RUNS_DIR / run_rel).resolve()
    root = RUNS_DIR.resolve()
    if root not in folder.parents and folder != root:
        _raise(status.HTTP_400_BAD_REQUEST, "Path escapes runs root")
    if not folder.is_dir():
        _raise(status.HTTP_404_NOT_FOUND, f"Run not found: {raw}")
    return folder


def builder_history(
    path: str,
    checkpoint: int = 0,
    from_turn: int = 0,
    to_turn: int = TURN_BUCKET,
) -> dict[str, Any]:
    folder = _folder_for_history_path(path)
    log_dir = _execution_log_dir(folder)
    start = max(0, int(from_turn))
    end = int(to_turn)
    if end <= start:
        end = start + TURN_BUCKET
    if end - start > TURN_BUCKET:
        end = start + TURN_BUCKET
    rows = read_execution_rows(log_dir)
    payload = history_window(rows, int(checkpoint), start, end)
    payload["checkpoint"] = int(checkpoint)
    payload["from_turn"] = start
    payload["to_turn"] = end
    return payload


def builder_turn_context(path: str, checkpoint: int = 0, turn: int = 0) -> dict[str, Any]:
    from graph_building.turn_context import turn_context_for_run

    folder = _folder_for_history_path(path)
    log_dir = _execution_log_dir(folder)
    return turn_context_for_run(log_dir, checkpoint=int(checkpoint), turn=int(turn))


def _memory_quotes(quote: Any) -> list[dict[str, str]]:
    spans = quote if isinstance(quote, list) else [quote]
    rows: list[dict[str, str]] = []
    for span in spans:
        if not isinstance(span, dict):
            continue
        rows.append(
            {
                "text": str(span.get("text") or ""),
                "source_id": str(span.get("source_id") or ""),
            }
        )
    return rows


def _memory_rule(rule: dict[str, Any]) -> dict[str, Any]:
    applies = rule.get("applies_to")
    sources = rule.get("source_ids")
    return {
        "id": str(rule.get("id") or ""),
        "statement": str(rule.get("statement") or ""),
        "scope": str(rule.get("scope") or ""),
        "applies_to": [str(item) for item in applies] if isinstance(applies, list) else [],
        "source_ids": [str(item) for item in sources] if isinstance(sources, list) else [],
        "status": str(rule.get("status") or ""),
        "quotes": _memory_quotes(rule.get("quote")),
    }


def builder_memory(path: str) -> dict[str, Any]:
    """Read global rules and draft for a history path.

    Uses the same folder as turn context. A missing file is an empty list.
    ``status`` is copied through; it records whether a node edit used the rule.
    Legacy playbook state in old runs is ignored.
    """
    from graph_building.global_rules import RulesError, _blank as rules_blank, _normalize_rules, _rows

    _run_rel, label = parse_run_ref(path)
    folder = _folder_for_history_path(path)

    def _store_payload(store: str, blank: Any) -> dict[str, Any]:
        cs = state_for(folder, label)
        if cs is None or store not in cs.files:
            return blank()
        try:
            raw = read_run_json(cs.files[store], run_dir=folder, store_name=store)
        except (OSError, json.JSONDecodeError):
            return blank()
        return raw if isinstance(raw, dict) else blank()

    try:
        payload = _normalize_rules(_store_payload(RULES_STORE, rules_blank))
    except RulesError as exc:
        _raise(status.HTTP_400_BAD_REQUEST, str(exc))
    rows = _rows(payload)
    if isinstance(rows, str):
        _raise(status.HTTP_400_BAD_REQUEST, rows)
    from graph_building.graph_saving import load_graphml
    from graph_building.tree_write import draft_from_payload

    graph = None
    cs = state_for(folder, label)
    if cs is not None and GRAPH_STORE in cs.files:
        try:
            graph = load_graphml(cs.files[GRAPH_STORE])
        except Exception:
            graph = None
    pending = _store_payload(
        PENDING_TREE_STORE,
        lambda: {"schema_version": 3, "draft": {}, "problems": []},
    )
    return {
        "global_rules": {"rules": [_memory_rule(row) for row in rows]},
        "draft": draft_from_payload(pending, graph),
    }


def _graph_file(raw: str) -> Path:
    text = str(raw or "").strip().replace("\\", "/")
    run_rel, label = parse_run_ref(text)
    folder = (RUNS_DIR / run_rel).resolve()
    root = RUNS_DIR.resolve()
    if root not in folder.parents and folder != root:
        _raise(status.HTTP_400_BAD_REQUEST, "Path escapes runs root")
    try:
        return resolve_graph_file(folder, label)
    except FileNotFoundError:
        _raise(status.HTTP_404_NOT_FOUND, f"Graph not found: {text}")
        raise


def compare_builder_graphs(path_a: str, path_b: str) -> dict[str, Any]:
    from app.diagnosis_match_cache import load_match_cache
    from graph_building.repeatability import compare_repeatability

    return compare_repeatability(
        _graph_file(path_a),
        _graph_file(path_b),
        legacy_decisions=load_match_cache(path_a, path_b),
    )


def _load_kb_matching_v1() -> Any:
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "data" / "kb_matching_agents" / "V1" / "run.py"
    spec = importlib.util.spec_from_file_location("kb_matching_v1", path)
    if spec is None or spec.loader is None:
        _raise(status.HTTP_503_SERVICE_UNAVAILABLE, "kb_matching V1 is not available in this build")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _kb_match_cache_file(key: dict[str, Any]) -> Path:
    from ecgpipeline.content_hash import key_disk_path
    from ecgpipeline.paths import GENERATED_ROOT
    from ecgpipeline.portable_paths import full_digest

    folder = GENERATED_ROOT / "kb_match_cache"
    return key_disk_path(folder, full_digest(key), ".json")


def _other_model_note(packet_digest: str, model: str) -> str:
    from ecgpipeline.paths import GENERATED_ROOT
    from ecgpipeline.store_writer import read_json

    folder = GENERATED_ROOT / "kb_match_cache"
    if not folder.is_dir():
        return ""
    for path in folder.glob("*.json"):
        payload = read_json(path) or {}
        if not isinstance(payload, dict):
            continue
        if str(payload.get("packet") or "") != packet_digest:
            continue
        other = str(payload.get("model") or "")
        if other and other != model:
            return f"matched with model {other}; current model is {model}; not reused"
    return ""


def _run_kb_matching_v1(left: Path, right: Path, *, run_dir: Path, model: str) -> dict[str, Any]:
    """Run V1 and cache under kb-match-1. Never writes diagnosis_match_cache."""
    from ecgpipeline.atomic_io import cache_write, replace_text
    from ecgpipeline.portable_paths import full_digest
    from ecgpipeline.store_writer import read_json
    from graph_building.graph_saving import load_graphml
    from graph_building.repeatability import kb_matching_packet

    packet = kb_matching_packet(load_graphml(left), load_graphml(right))
    digest = full_digest(packet)
    key = {
        "schema": "kb-match-1",
        "agent": "kb_matching",
        "version": "V1",
        "task": "diagnoses",
        "model": model,
        "packet": digest,
    }
    path = _kb_match_cache_file(key)
    cached = read_json(path) if path.is_file() else None
    if isinstance(cached, dict) and isinstance(cached.get("decisions"), dict):
        found = dict(cached["decisions"])
        found["cache"] = "hit"
        return found
    note = _other_model_note(digest, model)
    module = _load_kb_matching_v1()
    decisions = module.run(packet, run_root=run_dir)
    if not isinstance(decisions, dict):
        decisions = {"status": "incomplete", "incomplete_decisions": True, "reason": "incomplete_decisions"}
    if note:
        decisions["note"] = note
    if decisions.get("status") == "complete":
        body = json.dumps({**key, "decisions": decisions}, ensure_ascii=False, indent=2) + "\n"

        def _write() -> None:
            replace_text(path, body)

        cache_write("kb_match_cache", _write)
    return decisions


def match_builder_diagnoses(
    path_a: str,
    path_b: str,
    *,
    cost_limit_usd: float | None = None,
    matcher: str = "earlier",
) -> dict[str, Any]:
    """Run the selected matcher under one compare budget and return the comparison.

    A missing limit refuses before any send. The earlier matcher still writes
    ``diagnosis_match_cache`` only after a normal return. A cap stop leaves
    the previous entry in place. Saved earlier pairs are listed, not scored.
    """
    import uuid

    from graph_building.cost import CostLimitReached, RunCostCallback
    from graph_building.graph_saving import load_graphml
    from graph_building.repeatability import compare_repeatability

    from app.diagnosis_match_cache import save_match_cache
    from app.diagnosis_matcher import _API_KEY_MESSAGE, run_diagnosis_matcher
    from app.evaluation_cost import PriceUnknown, phase_run_budget
    from ecgpipeline.llm_recording import record_model_io
    from ecgpipeline.llm_settings import connection_for
    from ecgpipeline.paid_attempt import client_callbacks
    from ecgpipeline.paths import GENERATED_ROOT

    chosen = str(matcher or "earlier").strip() or "earlier"
    if chosen not in {"earlier", "kb_matching-V1"}:
        _raise(status.HTTP_422_UNPROCESSABLE_ENTITY, "matcher must be earlier or kb_matching-V1")
    left = _graph_file(path_a)
    right = _graph_file(path_b)
    run_dir = GENERATED_ROOT / "kb_compare_runs" / uuid.uuid4().hex
    run_dir.mkdir(parents=True, exist_ok=True)
    recording = run_dir / "recording.jsonl"
    model = ""
    try:
        model = str(connection_for("diagnosis_matching").model or "")
    except Exception:
        model = ""
    try:
        with phase_run_budget("kb_compare", run_dir, requested=cost_limit_usd):
            with record_model_io(recording):
                with client_callbacks([RunCostCallback(run_dir, model)]):
                    if chosen == "kb_matching-V1":
                        decisions = _run_kb_matching_v1(left, right, run_dir=run_dir, model=model)
                    else:
                        decisions = run_diagnosis_matcher(load_graphml(left), load_graphml(right))
    except CostLimitReached as exc:
        message = "price unknown: cannot reserve" if isinstance(exc, PriceUnknown) else (str(exc) or "needs a cost limit")
        return {
            "status": "incomplete",
            "incomplete": True,
            "reason": message,
            "stopped_reason": None if message in {"needs a cost limit", "cost limit 0", "price unknown: cannot reserve"} else "cost_limit",
            "recording": str(recording),
        }
    except HTTPException:
        raise
    except RuntimeError as exc:
        if str(exc) == _API_KEY_MESSAGE:
            _raise(status.HTTP_503_SERVICE_UNAVAILABLE, _API_KEY_MESSAGE)
        _raise(status.HTTP_503_SERVICE_UNAVAILABLE, "Diagnosis matching failed.")
    except Exception as exc:
        if chosen == "kb_matching-V1":
            _raise(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc) or type(exc).__name__)
        _raise(status.HTTP_503_SERVICE_UNAVAILABLE, "Diagnosis matching failed.")
    if chosen == "kb_matching-V1":
        if not isinstance(decisions, dict) or decisions.get("status") == "incomplete":
            return {
                "status": "incomplete",
                "incomplete": True,
                "incomplete_decisions": bool(isinstance(decisions, dict) and decisions.get("incomplete_decisions")),
                "reason": str((decisions or {}).get("reason") or "incomplete_decisions") if isinstance(decisions, dict) else "incomplete_decisions",
                "undecided_a": list((decisions or {}).get("undecided_a") or []) if isinstance(decisions, dict) else [],
                "undecided_b": list((decisions or {}).get("undecided_b") or []) if isinstance(decisions, dict) else [],
                "recording": str(recording),
                "note": str((decisions or {}).get("note") or "") if isinstance(decisions, dict) else "",
            }
        report = compare_repeatability(left, right, decisions={"pairs": list(decisions.get("pairs") or [])})
        report["recording"] = str(recording)
        if decisions.get("note"):
            report["note"] = decisions["note"]
        return report
    save_match_cache(path_a, path_b, decisions)
    report = compare_repeatability(left, right, decisions=decisions)
    report["recording"] = str(recording)
    return report


def _builder_run_process_alive(run_path: Path) -> bool:
    run_id = Path(run_path).name
    if _has_live_process(run_id):
        return True
    return _pid_alive(_read_pid(Path(run_path)))


set_run_process_alive_check(_builder_run_process_alive)
