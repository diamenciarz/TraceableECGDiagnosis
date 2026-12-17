#!/usr/bin/env python3
"""STA-504: time a live "new heartbeats" reasoning update against the initial run.

Drives the REAL live HTTP path (``/api/live/replay``, ``/chunks``, ``/run``) of the
app server and nothing else. It never imports ``live_session``, so a measurement
cannot skip the routes. Tooling only: no pipeline, live-session, rerun-scope or
reasoning behaviour is changed.

Flow::

    start (or reuse) the server
    POST /api/live/replay   reasoning_auto=false, first --initial-seconds only
    wait until the window is ingested
    POST /api/live/{id}/run                 -> initial run (timed, costed)
    POST /api/live/{id}/chunks              --chunk-seconds of NEW beats
    wait until the new slot is ingested
    POST /api/live/{id}/run                 -> update run (timed, costed)
    write --output JSON, POST /api/live/{id}/stop, stop the server we started

Why the replay is parked: a replay session seals itself at end of file and then
answers ``/chunks`` with 409. The script therefore replays a temporary record
(initial window + the chunk to append) with ``chunk_seconds = initial_seconds`` and
a tiny speed. The live worker analyses a slot only after 2 s more samples are in
(``DELINEATION_EDGE_PAD_SECONDS``), so that first chunk is the initial window plus
that lookahead; it is delivered at once
whatever the speed, so ingest is not confused with reasoning time, and the second
chunk never arrives; the script appends it itself over ``/chunks``.

Real money: a live run on a real KB calls the paid reasoning model. ``--cost-limit``
(default 2.0 USD) is a hard watchdog. Spend is read from each run's cost payload
(``GET /api/reasoning/runs/{id}``) while waiting and after each call. At the limit
the script stops the run and the session, writes what it has and exits 3. The
watchdog itself is never written to any ledger.

Exit codes: 0 ok, 1 a run or step failed, 2 bad arguments or setup, 3 watchdog tripped.
"""

from __future__ import annotations

import argparse
import json
import secrets
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

TERMINAL = {"completed", "failed", "stopped"}
EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_WATCHDOG = 0, 1, 2, 3
TMP_DATASET = "sta504_tmp"
PARKED_SPEED = 1e-6  # replay interval = chunk_seconds / speed: the 2nd chunk never arrives


class TimingError(RuntimeError):
    """A step of the measurement failed; ``exit_code`` is what main returns."""

    def __init__(self, message: str, exit_code: int = EXIT_FAILED) -> None:
        super().__init__(message)
        self.exit_code = exit_code


class WatchdogTripped(TimingError):
    def __init__(self, spent: float, limit: float) -> None:
        super().__init__(f"cost watchdog tripped: spent ${spent:.4f} >= limit ${limit:.4f}", EXIT_WATCHDOG)
        self.spent = spent
        self.limit = limit


# --- HTTP -------------------------------------------------------------------


class Http:
    """Minimal JSON client over urllib. Tests hand ``run`` an adapter with the same ``request``."""

    def __init__(self, base_url: str, timeout: float = 600.0) -> None:
        self.base = base_url.rstrip("/")
        self.timeout = timeout

    def request(self, method: str, path: str, body: Any = None) -> Any:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            self.base + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"} if data is not None else {},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                text = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise TimingError(f"{method} {path} -> HTTP {exc.code}: {detail[:500]}") from exc
        except OSError as exc:
            raise TimingError(f"{method} {path} failed: {exc}") from exc
        return json.loads(text) if text.strip() else {}


# --- server -----------------------------------------------------------------


def free_port(host: str) -> int:
    with socket.socket() as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def start_server(host: str, port: int, wait: float = 120.0) -> subprocess.Popen:
    """``python -m ecgpipeline viewer`` (uvicorn app.main:app) as a child process."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "ecgpipeline", "viewer", "--host", host, "--port", str(port)],
        cwd=str(REPO),
        stdin=subprocess.DEVNULL,
    )
    http = Http(f"http://{host}:{port}", timeout=5.0)
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise TimingError(f"app server exited early with code {proc.returncode}", EXIT_USAGE)
        try:
            http.request("GET", "/openapi.json")
            return proc
        except TimingError:
            time.sleep(0.5)
    stop_server(proc)
    raise TimingError("app server did not become ready", EXIT_USAGE)


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=15)


# --- recordings (files only, to build the prefix record and the chunk) ------


def _uploaded_root() -> Path:
    from app.config import settings

    return Path(settings.uploaded_signal_root_resolved)


def load_recording(record: str, uploaded_root: Path):
    """``(array[channels, samples], fs, channels, label_json)`` of a ``dataset/name`` record."""
    import numpy as np

    from app.signal_labels import recording_from_mapping
    from symptom_detection.signal_catalog import find_record

    text = str(record).strip()
    signal_id = text if ":" in text else f"uploaded:{text}"
    try:
        found = find_record(signal_id, uploaded_root, uploaded_root)
    except Exception as exc:  # HTTPException from the catalog
        raise TimingError(f"record {record!r} not found: {getattr(exc, 'detail', exc)}", EXIT_USAGE) from exc
    raw = json.loads(Path(found.json_path).read_text(encoding="utf-8"))
    fs, channels = recording_from_mapping(raw, Path(found.json_path).name)
    array = np.asarray(np.load(found.npy_path), dtype=np.float32)
    if array.ndim != 2:
        raise TimingError(f"record {record!r} is not a 2-D matrix", EXIT_USAGE)
    if array.shape[0] != len(channels) and array.shape[1] == len(channels):
        array = array.T
    if array.shape[0] != len(channels):
        raise TimingError(f"record {record!r}: channel count does not match its label", EXIT_USAGE)
    return array, fs, channels, raw


def due_end(n: int, window: int, pad: int) -> int:
    """Samples the live worker has analysed once ``n`` are ingested (same slot rule as the session)."""
    return 0 if window <= 0 or n <= pad else ((n - pad) // window) * window


def build_slices(args: argparse.Namespace, uploaded_root: Path) -> dict[str, Any]:
    """Initial feed and the chunk to append, as arrays (never altered server-side).

    The live worker analyses a slot only once ``DELINEATION_EDGE_PAD_SECONDS`` more
    samples are in. The first feed is therefore ``initial_seconds`` plus that
    lookahead, taken from the continuation; the chunk follows it.
    """
    from symptom_detection.analysis_window import DELINEATION_EDGE_PAD_SECONDS, samples_for_seconds

    array, fs, channels, raw = load_recording(args.record, uploaded_root)
    window = samples_for_seconds(args.window_seconds or args.initial_seconds, fs)
    pad = samples_for_seconds(DELINEATION_EDGE_PAD_SECONDS, fs)
    n_initial = samples_for_seconds(args.initial_seconds, fs)
    n_chunk = samples_for_seconds(args.chunk_seconds, fs)
    if n_initial <= 0 or n_chunk <= 0:
        raise TimingError("--initial-seconds and --chunk-seconds must be positive", EXIT_USAGE)
    if array.shape[1] < n_initial:
        raise TimingError(
            f"{args.record} has {array.shape[1] / fs:.1f} s, less than --initial-seconds {args.initial_seconds}",
            EXIT_USAGE,
        )
    if args.chunk_record:
        other, fs2, channels2, _ = load_recording(args.chunk_record, uploaded_root)
        if fs2 != fs or channels2 != channels:
            raise TimingError("--chunk-record must have the same fs and channels as --record", EXIT_USAGE)
        continuation, chunk_from = other, args.chunk_record
    else:
        continuation, chunk_from = array[:, n_initial:], args.record
    if continuation.shape[1] < pad + n_chunk:
        raise TimingError(
            f"{chunk_from} has {continuation.shape[1] / fs:.1f} s of new beats; need "
            f"{(pad + n_chunk) / fs:.1f} s ({DELINEATION_EDGE_PAD_SECONDS:g} s analysis lookahead + "
            f"--chunk-seconds {args.chunk_seconds:g}). Pass --chunk-record with a later slice.",
            EXIT_USAGE,
        )
    import numpy as np

    first = np.concatenate([array[:, :n_initial], continuation[:, :pad]], axis=1)
    chunk = continuation[:, pad : pad + n_chunk]
    n_first = int(first.shape[1])
    end_first = due_end(n_first, window, pad)
    end_total = due_end(n_first + n_chunk, window, pad)
    if end_first <= 0:
        raise TimingError("the initial feed does not complete a live slot; raise --initial-seconds", EXIT_USAGE)
    if end_total - end_first < window:
        raise TimingError(
            f"--chunk-seconds {args.chunk_seconds:g} does not complete another {window / fs:g} s live slot "
            "(the update run needs a full new slot)",
            EXIT_USAGE,
        )
    return {
        "fs": fs,
        "channels": channels,
        "label": raw,
        "prefix": first,
        "chunk": chunk,
        "chunk_from": chunk_from,
        "expected_end_initial": end_first,
        "expected_end_update": end_total,
    }


def write_temp_record(uploaded_root: Path, slices: dict[str, Any]) -> tuple[str, Path]:
    """Prefix + chunk as an uploaded record. Only ``prefix`` is ever replayed."""
    import numpy as np

    name = f"prefix-{secrets.token_hex(4)}"
    folder = uploaded_root / TMP_DATASET / name
    folder.mkdir(parents=True, exist_ok=False)
    both = np.concatenate([slices["prefix"], slices["chunk"]], axis=1)
    from symptom_detection.signal_catalog import LABEL_FILENAME, SIGNAL_FILENAME

    np.save(folder / SIGNAL_FILENAME, both)
    label = dict(slices["label"])
    label["n_samples"] = int(both.shape[1])
    label.pop("content_identity", None)
    (folder / LABEL_FILENAME).write_text(json.dumps(label), encoding="utf-8")
    return f"{TMP_DATASET}/{name}", folder


# --- measurement ------------------------------------------------------------


def iso_seconds(start: str | None, end: str | None) -> float | None:
    try:
        return round((datetime.fromisoformat(str(end)) - datetime.fromisoformat(str(start))).total_seconds(), 6)
    except (TypeError, ValueError):
        return None


def read_spans(run_id: str, runs_root: Path | None) -> dict[str, Any]:
    """``timings.jsonl`` rows of one run folder; step-record timings when that file is absent."""
    if runs_root is None or not run_id:
        return {"source": "unavailable", "spans": []}
    run_dir = Path(runs_root) / run_id
    try:
        from ecgpipeline import step_records
    except ImportError:
        return {"source": "unavailable", "spans": []}
    rows = step_records.read_timings(run_dir) if run_dir.is_dir() else []
    if rows:
        return {"source": "timings.jsonl", "spans": rows}
    spans = []
    if run_dir.is_dir():
        for item in step_records.timing_table(run_dir):
            spans.append(
                {
                    "step": item.get("step_id"),
                    "parent": None,
                    "start": item.get("ts_start"),
                    "end": item.get("ts_end"),
                    "duration_s": iso_seconds(item.get("ts_start"), item.get("ts_end")),
                    "status": item.get("status"),
                    "cache_hit": None,
                }
            )
    return {"source": "step_records" if spans else "none", "spans": spans}


def run_fully_finished(run_id: str, runs_root: Path | None) -> tuple[bool, str]:
    """True when ``progress.json`` is terminal and every step that started has a ``finished`` record.

    A run reports a terminal status while its lead and tree workers may still be running, so the
    HTTP status alone is not the end of the run. With no readable run folder there is nothing more
    to wait for, so the answer is True.
    """
    if runs_root is None or not run_id:
        return True, "no run folder"
    run_dir = Path(runs_root) / run_id
    if not run_dir.is_dir():
        return True, "no run folder"
    try:
        progress = json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        progress = None
    if isinstance(progress, dict) and str(progress.get("note") or "").strip().lower() not in TERMINAL:
        return False, f"progress.json note {progress.get('note')!r}"
    try:
        from ecgpipeline import step_records
    except ImportError:
        return True, "step records unavailable"
    open_steps = []
    for step_id in step_records.list_steps(run_dir):
        kinds = [str(r.get("kind") or "") for r in step_records.load_records(run_dir, step_id)]
        last_started = max((i for i, k in enumerate(kinds) if k == "started"), default=-1)
        last_finished = max((i for i, k in enumerate(kinds) if k == "finished"), default=-1)
        if last_started > last_finished:
            open_steps.append(step_id)
    if open_steps:
        return False, f"{len(open_steps)} step(s) not finished, e.g. {open_steps[0]}"
    return True, "finished"


def read_scope(run_id: str, runs_root: Path | None) -> dict[str, Any]:
    """Rerun scope the live session froze for this run (read only)."""
    if runs_root is None or not run_id:
        return {}
    try:
        from reasoning.run_scope import load_run_scope

        scope = load_run_scope(Path(runs_root) / run_id)
    except Exception:
        return {}
    return {
        key: scope.get(key)
        for key in ("rerun", "previous_run_id", "new_range", "covered_ranges", "failed_ranges")
        if key in scope
    }


def step_states(spans: list[dict[str, Any]]) -> dict[str, str]:
    """``ran`` (did the work), ``cached`` (cache_hit), ``error``; a step with no span is absent."""
    states: dict[str, str] = {}
    for row in spans:
        step = str(row.get("step") or "")
        if not step:
            continue
        if row.get("status") == "error":
            state = "error"
        elif row.get("cache_hit") is True:
            state = "cached"
        else:
            state = "ran"
        if states.get(step) in {None, "cached"} or state == "error":
            states[step] = state
    return states


def compare_steps(initial: list[dict[str, Any]], update: list[dict[str, Any]]) -> dict[str, Any]:
    a, b = step_states(initial), step_states(update)
    steps = {}
    for name in sorted(set(a) | set(b)):
        steps[name] = {"initial": a.get(name, "skipped"), "update": b.get(name, "skipped")}
    return {
        "per_step": steps,
        "initial_ran": sorted(k for k, v in a.items() if v == "ran"),
        "update_ran": sorted(k for k, v in b.items() if v == "ran"),
        "update_skipped": sorted(k for k in a if b.get(k, "skipped") in {"skipped", "cached"}),
    }


def span_seconds(spans: list[dict[str, Any]]) -> dict[str, float]:
    total: dict[str, float] = {}
    for row in spans:
        step = str(row.get("step") or "")
        if step and isinstance(row.get("duration_s"), (int, float)):
            total[step] = round(total.get(step, 0.0) + float(row["duration_s"]), 6)
    return total


class Driver:
    def __init__(
        self,
        http: Any,
        *,
        cost_limit: float,
        poll_seconds: float,
        ingest_timeout: float,
        run_timeout: float,
        runs_root: Path | None,
    ) -> None:
        self.http = http
        self.cost_limit = float(cost_limit)
        self.poll = float(poll_seconds)
        self.ingest_timeout = float(ingest_timeout)
        self.run_timeout = float(run_timeout)
        self.runs_root = runs_root
        self.run_ids: list[str] = []
        self.session_id = ""

    # spend ---------------------------------------------------------------
    def run_cost(self, run_id: str) -> float | None:
        status = self.http.request("GET", f"/api/reasoning/runs/{run_id}")
        cost = status.get("cost") if isinstance(status, dict) else None
        value = cost.get("total_usd") if isinstance(cost, dict) else None
        return None if value is None else float(value)

    def total_spend(self) -> float:
        return round(sum(self.run_cost(rid) or 0.0 for rid in self.run_ids), 8)

    def check_watchdog(self) -> None:
        spent = self.total_spend()
        if spent >= self.cost_limit:
            raise WatchdogTripped(spent, self.cost_limit)

    # session -------------------------------------------------------------
    def state(self) -> dict[str, Any]:
        return self.http.request("GET", f"/api/live/{self.session_id}")

    def wait_ingested(self, samples: int) -> dict[str, Any]:
        deadline = time.monotonic() + self.ingest_timeout
        while time.monotonic() < deadline:
            state = self.state()
            if int(state.get("analysed_end") or 0) >= samples and state.get("run_ready"):
                return state
            if state.get("status") in {"flush_failed", "stopped", "finished"}:
                raise TimingError(f"live session is {state.get('status')} before ingest completed")
            time.sleep(min(self.poll, 0.2))
        raise TimingError(f"ingest of {samples} samples did not finish in {self.ingest_timeout:.0f} s")

    def timed_run(self, label: str) -> dict[str, Any]:
        """POST /run, wait for the run to leave ``running``. Wall time excludes ingest."""
        t0 = time.perf_counter()
        # The watchdog limit is also the run's V10 budget: cost admission refuses a null cap.
        response = self.http.request(
            "POST", f"/api/live/{self.session_id}/run", {"cost_limit_usd": self.cost_limit}
        )
        reasoning = response.get("reasoning") if isinstance(response, dict) else None
        run_id = str((reasoning or {}).get("id") or response.get("last_reasoning_run_id") or "")
        if not run_id:
            raise TimingError(f"{label} run: /run returned no run id")
        self.run_ids.append(run_id)
        status = ""
        while True:
            self.check_watchdog()
            info = self.http.request("GET", f"/api/reasoning/runs/{run_id}")
            status = str(info.get("status") or "")
            if status in TERMINAL:
                break
            if time.perf_counter() - t0 > self.run_timeout:
                raise TimingError(f"{label} run {run_id} still {status!r} after {self.run_timeout:.0f} s")
            time.sleep(self.poll)
        first_terminal = round(time.perf_counter() - t0, 6)
        # The status can turn terminal while the lead and tree workers still run: wait for them.
        while True:
            done, why = run_fully_finished(run_id, self.runs_root)
            if done:
                break
            self.check_watchdog()
            if time.perf_counter() - t0 > self.run_timeout:
                raise TimingError(f"{label} run {run_id} terminal but not finished after {self.run_timeout:.0f} s: {why}")
            time.sleep(self.poll)
        wall = round(time.perf_counter() - t0, 6)
        self.check_watchdog()
        cost = info.get("cost") if isinstance(info.get("cost"), dict) else {}
        timings = read_spans(run_id, self.runs_root)
        return {
            "run_id": run_id,
            "status": status,
            "wall_seconds": wall,
            "first_terminal_seconds": first_terminal,
            "cost_usd": cost.get("total_usd"),
            "cost_known": bool(cost.get("cost_known")),
            "prompt_tokens": cost.get("prompt_tokens"),
            "completion_tokens": cost.get("completion_tokens"),
            "timings_source": timings["source"],
            "spans": timings["spans"],
            "span_seconds": span_seconds(timings["spans"]),
            "scope": read_scope(run_id, self.runs_root),
        }


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True, timeout=10
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def summarize(initial: dict[str, Any] | None, update: dict[str, Any] | None) -> dict[str, Any] | None:
    if not initial or not update:
        return None
    ic, uc = initial.get("cost_usd"), update.get("cost_usd")
    return {
        "first_terminal_seconds": {
            "initial": initial.get("first_terminal_seconds"),
            "update": update.get("first_terminal_seconds"),
        },
        "wall_seconds": {
            "initial": initial["wall_seconds"],
            "update": update["wall_seconds"],
            "update_over_initial": round(update["wall_seconds"] / initial["wall_seconds"], 4)
            if initial["wall_seconds"]
            else None,
        },
        "cost_usd": {"initial": ic, "update": uc},
        "span_seconds": {"initial": initial["span_seconds"], "update": update["span_seconds"]},
        "steps": compare_steps(initial["spans"], update["spans"]),
    }


def write_summary(path: Path, summary: dict[str, Any]) -> None:
    from ecgpipeline.atomic_io import write_text_atomic

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, json.dumps(summary, indent=2, ensure_ascii=False) + "\n")


def measure(args: argparse.Namespace, http: Any, summary: dict[str, Any]) -> int:
    """Run the whole measurement over ``http``. Fills ``summary`` as it goes."""
    uploaded_root = _uploaded_root()
    slices = build_slices(args, uploaded_root)
    fs = int(slices["fs"])
    n_first = int(slices["prefix"].shape[1])
    runs_root = Path(args.runs_root) if args.runs_root else None
    if runs_root is None:
        from reasoning.paths import REASONING_RUNS_ROOT

        runs_root = Path(REASONING_RUNS_ROOT)
    driver = Driver(
        http,
        cost_limit=args.cost_limit,
        poll_seconds=args.poll_seconds,
        ingest_timeout=args.ingest_timeout,
        run_timeout=args.run_timeout,
        runs_root=runs_root,
    )
    temp_folder: Path | None = None
    try:
        temp_record, temp_folder = write_temp_record(uploaded_root, slices)
        summary["temp_record"] = temp_record
        body: dict[str, Any] = {
            "record": temp_record,
            "speed": args.replay_speed,
            "chunk_seconds": n_first / fs,
            "window_seconds": args.window_seconds or args.initial_seconds,
            "reasoning_auto": False,
            "patient_id": args.patient_id,
        }
        if args.graph_path:
            body["graph_path"] = args.graph_path
        if args.delineation_strategy:
            body["delineation_strategy"] = args.delineation_strategy
        started = http.request("POST", "/api/live/replay", body)
        driver.session_id = str(started["id"])
        summary["session_id"] = driver.session_id
        if not started.get("sampling_rate") == fs:
            raise TimingError(f"session fs {started.get('sampling_rate')} != record fs {fs}")

        t0 = time.perf_counter()
        driver.wait_ingested(slices["expected_end_initial"])
        summary["ingest_seconds"] = {"initial": round(time.perf_counter() - t0, 6)}

        summary["initial"] = driver.timed_run("initial")
        if summary["initial"]["status"] != "completed":
            raise TimingError(f"initial run ended {summary['initial']['status']!r}")

        before = driver.state()
        summary["update_scope_before"] = {
            "last_run_end_sample": before.get("last_run_end_sample"),
            "analysed_end": before.get("analysed_end"),
            "last_reasoning_run_id": before.get("last_reasoning_run_id"),
        }
        chunk = slices["chunk"]
        http.request(
            "POST",
            f"/api/live/{driver.session_id}/chunks",
            {"data": {name: chunk[i].astype(float).tolist() for i, name in enumerate(slices["channels"])}},
        )
        t0 = time.perf_counter()
        after = driver.wait_ingested(slices["expected_end_update"])
        summary["ingest_seconds"]["chunk"] = round(time.perf_counter() - t0, 6)
        summary["update_scope_before"]["analysed_end_after_chunk"] = after.get("analysed_end")

        summary["update"] = driver.timed_run("update")
        if summary["update"]["status"] != "completed":
            raise TimingError(f"update run ended {summary['update']['status']!r}")
        summary["status"] = "ok"
        return EXIT_OK
    except WatchdogTripped as exc:
        summary["status"] = "watchdog"
        summary["error"] = str(exc)
        summary["spent_usd"] = exc.spent
        return exc.exit_code
    except TimingError as exc:
        summary["status"] = "failed"
        summary["error"] = str(exc)
        return exc.exit_code
    finally:
        summary["run_ids"] = list(driver.run_ids)
        try:
            summary["spent_usd"] = driver.total_spend() if driver.run_ids else 0.0
        except TimingError:
            summary.setdefault("spent_usd", None)
        if driver.session_id:
            if summary.get("status") == "watchdog":
                for run_id in driver.run_ids:
                    try:
                        http.request("POST", f"/api/reasoning/runs/{run_id}/stop", {"mode": "now"})
                    except TimingError:
                        pass
            try:
                summary["session_stop"] = http.request("POST", f"/api/live/{driver.session_id}/stop").get("status")
            except TimingError as exc:
                summary["session_stop"] = f"error: {exc}"
        if temp_folder is not None:
            shutil.rmtree(temp_folder, ignore_errors=True)


def normalize_kb(kb: str, graph_root: Path | None = None) -> str:
    """Relative KB form (``run_x/Graph.graphml``) the live route resolves under the graph root.

    An absolute path under the graph runs root is made relative; any other absolute
    path is rejected with a message naming the relative form.
    """
    text = (kb or "").strip()
    if not text:
        return ""
    path = Path(text).expanduser()
    if not path.is_absolute():
        return text
    if graph_root is None:
        from app.config import settings

        graph_root = settings.graph_root_resolved
    try:
        return path.resolve().relative_to(Path(graph_root).resolve()).as_posix()
    except ValueError:
        raise TimingError(
            f"--kb {text} is outside the graph runs root {graph_root}; pass the relative form "
            "like run_20261203_051654/Graph.graphml",
            EXIT_USAGE,
        ) from None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="time_live_update.py",
        description="Time a live 'new heartbeats' reasoning update against the initial run over the real HTTP routes.",
    )
    p.add_argument("--record", required=True, help="Replay record, e.g. demo/077c-t243 (dataset/name under the uploaded root).")
    p.add_argument("--kb", "--graph-path", dest="graph_path", default="", help="KB graph, sent as graph_path on the replay request.")
    p.add_argument("--initial-seconds", type=float, default=10.0, help="Prefix of --record replayed as the initial window (default 10).")
    p.add_argument("--chunk-seconds", type=float, default=10.0, help="New beats appended before the update run (default 10).")
    p.add_argument(
        "--chunk-record",
        default="",
        help="Slice to append when --record has no samples after the initial window (same fs and channels).",
    )
    p.add_argument("--cost-limit", type=float, default=2.0, help="Hard watchdog in USD (default 2.0), also sent as cost_limit_usd on each /run. Exit 3 when spend reaches it.")
    p.add_argument("--output", required=True, help="JSON summary path.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=0, help="Port for the server the script starts (0 = a free port).")
    p.add_argument("--base-url", default="", help="Use a server that is already up; the script then starts and stops none.")
    p.add_argument("--patient-id", default="", help="patient_id on the replay request.")
    p.add_argument("--delineation-strategy", default="", help="delineation_strategy on the replay request.")
    p.add_argument("--window-seconds", type=float, default=0.0, help="Live window (default: --initial-seconds).")
    p.add_argument("--replay-speed", type=float, default=PARKED_SPEED, help="Replay speed; keep tiny so the replay never seals the session.")
    p.add_argument("--runs-root", default="", help="Reasoning runs folder for timings.jsonl (default: the app's).")
    p.add_argument("--poll-seconds", type=float, default=1.0)
    p.add_argument("--ingest-timeout", type=float, default=600.0)
    p.add_argument("--run-timeout", type=float, default=3600.0)
    return p


def main(argv: list[str] | None = None, *, http: Any = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cost_limit <= 0:
        print("--cost-limit must be positive", file=sys.stderr)
        return EXIT_USAGE
    try:
        args.graph_path = normalize_kb(args.graph_path)
    except TimingError as exc:
        print(str(exc), file=sys.stderr)
        return exc.exit_code
    output = Path(args.output).expanduser()
    summary: dict[str, Any] = {
        "record": args.record,
        "chunk_record": args.chunk_record or None,
        "kb_graph_path": args.graph_path or None,
        "initial_seconds": args.initial_seconds,
        "chunk_seconds": args.chunk_seconds,
        "cost_limit_usd": args.cost_limit,
        "git_commit": git_commit(),
        "status": "failed",
    }
    server: subprocess.Popen | None = None
    code = EXIT_USAGE
    try:
        if http is None:
            base = args.base_url.strip()
            if not base:
                port = args.port or free_port(args.host)
                server = start_server(args.host, port)
                base = f"http://{args.host}:{port}"
            summary["base_url"] = base
            http = Http(base)
        code = measure(args, http, summary)
    except TimingError as exc:
        summary["error"] = str(exc)
        code = exc.exit_code
    finally:
        stop_server(server)
        summary["exit_code"] = code
        if summary.get("initial") and summary.get("update"):
            summary["comparison"] = summarize(summary["initial"], summary["update"])
        try:
            write_summary(output, summary)
        except OSError as exc:
            print(f"could not write {output}: {exc}", file=sys.stderr)
            code = code or EXIT_FAILED
    print(f"{summary['status']}: summary at {output}")
    return code


if __name__ == "__main__":
    sys.exit(main())
