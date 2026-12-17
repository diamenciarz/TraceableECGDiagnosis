"""Repo-root defaults so viewer tests do not need OneDrive paths."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

os.environ.setdefault("GRAPH_ROOT", str(REPO_ROOT / "tests" / "viewer" / "data"))
os.environ.setdefault("ECG_SIGNAL_ROOT", str(REPO_ROOT / "data" / "evaluation" / "processed"))
os.environ.setdefault("DOCUMENTS_ROOT", str(REPO_ROOT / "data" / "literature"))
os.environ.setdefault("UPLOADED_SIGNAL_ROOT", str(REPO_ROOT / "data" / "uploaded"))
os.environ.setdefault("ECG_LOCK_TEST_MODE", "1")


# STA-434: refuse AMX tile permission before anything can import onnxruntime.
# The filter is inherited by child processes, so a pristine launcher is started
# first. Tests that need a process without the guard run through it.
_LAUNCHER_SOURCE = r"""
import json, os, signal, subprocess, sys
for line in sys.stdin:
    job = json.loads(line)
    # Own session: a timeout kills the driver AND everything it spawned (busy loops, pool workers).
    proc = subprocess.Popen(job["argv"], env=job["env"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", start_new_session=True)
    try:
        stdout, stderr = proc.communicate(timeout=job["timeout"])
        out = {"returncode": proc.returncode, "stdout": stdout, "stderr": stderr}
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            pass  # a survivor holds the pipes; the cleanup test reports it
        out = {"returncode": -9, "stdout": "", "stderr": "timeout"}
    print(json.dumps(out), flush=True)
"""
_PRISTINE_LAUNCHER: Any = None


def _start_pristine_launcher() -> None:
    global _PRISTINE_LAUNCHER
    if not sys.platform.startswith("linux"):
        return
    _PRISTINE_LAUNCHER = subprocess.Popen(
        [sys.executable, "-I", "-c", _LAUNCHER_SOURCE],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )


_start_pristine_launcher()
sys.path.insert(0, str(REPO_ROOT / "src"))
from delineation.ort_import import install_guard  # noqa: E402

install_guard()


@pytest.fixture(autouse=True)
def _bind_app_layer_for_each_test():
    """The harness binds the app-layer resolvers explicitly, as app start-up and the CLI do.

    Per test, so a test that replaced a resolver slot cannot leak it into the next one.
    """
    from app.app_bind import bind_app_layer

    bind_app_layer()


def pytest_configure(config) -> None:
    """Record the seccomp mode before any test runs (STA-434: the conftest guard has its own test)."""
    mode = None
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
                if line.startswith("Seccomp:"):
                    mode = line.split(":", 1)[1].strip()
        except OSError:
            pass
    config._sta434_seccomp_at_start = mode
    config.addinivalue_line("markers", "no_selection_env_guard: the test manages GRAPH_SOURCE_SELECTION itself")


@pytest.fixture(scope="session")
def pristine_python():
    """Run ``python`` in a child that does not carry the seccomp guard.

    Returns ``run(argv_tail, *, env=None, timeout=120)`` giving a result dict
    with ``returncode``, ``stdout`` and ``stderr``. Linux only.
    """
    if _PRISTINE_LAUNCHER is None:
        pytest.skip("the pristine launcher is Linux only")
    lock = threading.Lock()

    def run(argv_tail: list[str], *, env: dict[str, str] | None = None, timeout: int = 120) -> dict:
        child_env = dict(os.environ)
        child_env["PYTHONPATH"] = str(REPO_ROOT / "src")
        child_env.update(env or {})
        job = {"argv": [sys.executable, *argv_tail], "env": child_env, "timeout": timeout}
        with lock:
            _PRISTINE_LAUNCHER.stdin.write(json.dumps(job) + "\n")
            _PRISTINE_LAUNCHER.stdin.flush()
            return json.loads(_PRISTINE_LAUNCHER.stdout.readline())

    return run


@pytest.fixture(scope="session", autouse=True)
def _stop_pristine_launcher():
    yield
    if _PRISTINE_LAUNCHER is not None:
        try:
            _PRISTINE_LAUNCHER.stdin.close()
            _PRISTINE_LAUNCHER.wait(timeout=10)
        except Exception:
            _PRISTINE_LAUNCHER.kill()


@pytest.fixture(scope="session", autouse=True)
def _shutdown_ecg_script_worker():
    yield
    try:
        from symptom_detection.ecg_script_sandbox import shutdown_script_worker

        shutdown_script_worker()
    except Exception:
        pass


@pytest.fixture(autouse=True)
def _analysis_job_isolation():
    """Keep evaluate from spawning whole-recording jobs that outlive a test."""
    from app.analysis_job import clear_jobs, set_auto_start
    from app.case_session import clear_case_sessions

    set_auto_start(False)
    yield
    clear_jobs()
    clear_case_sessions()
    set_auto_start(True)


@pytest.fixture(autouse=True)
def _ecg_scripts_enabled_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer shell must not flip the suite. Tests set the variable themselves."""
    monkeypatch.delenv("ECG_SCRIPTS_ENABLED", raising=False)


@pytest.fixture(autouse=True)
def _isolate_mapping_reviews(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep mapping A5 review files out of data/generated during tests."""
    root = tmp_path / "isolated_mapping_reviews"
    root.mkdir()
    monkeypatch.setattr("mapping.paths.REVIEWS_DIR", root)


@pytest.fixture(autouse=True)
def _generated_root_stays_out_of_the_data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Typed patient values, session folders and the app lock live under ``GENERATED_ROOT``.

    A test that does not set its own root gets a temp one, so nothing is written to ``data/generated``.
    A test that patches ``ecgpipeline.paths.GENERATED_ROOT`` itself still wins.
    """
    import ecgpipeline.paths as paths

    root = tmp_path / "isolated_generated_root"
    root.mkdir()
    monkeypatch.setattr(paths, "GENERATED_ROOT", root)


@pytest.fixture(autouse=True)
def _live_buffers_stay_out_of_the_data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A live session with no explicit root must not write ``data/uploaded/live``.

    ``set_live_root(None)`` used to fall through to that directory. A worker
    that outlived its test then kept writing there, and the next test could
    observe those files or the shared write counters.
    """
    from app import live_session as live

    fallback = tmp_path / "isolated_live_root"
    fallback.mkdir()
    live.clear_sessions()
    live.set_live_root(None)

    def live_root() -> Path:
        if live._ROOT_OVERRIDE is not None:
            return Path(live._ROOT_OVERRIDE)
        return fallback

    monkeypatch.setattr(live, "live_root", live_root)
    yield
    live.clear_sessions()
    live.set_live_root(None)


def _join_and_clear_reasoning_runs() -> None:
    """Finish any worker this process still has, then drop the running-run registry."""
    from app import reasoning_service

    with reasoning_service._LOCK:
        threads = [
            record.get("thread")
            for record in reasoning_service._RUNS.values()
            if isinstance(record, dict) and record.get("thread") is not None
        ]
    for thread in threads:
        if thread.is_alive():
            thread.join(timeout=2)
    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()


@pytest.fixture(autouse=True)
def _reset_reasoning_run_registry(tmp_path: Path) -> None:
    """Each test's temp dir gets an empty running-run registry.

    Click-time start records the run as running before the worker is spawned.
    A test that replaces that worker used to leave the entry for the next test.
    """
    del tmp_path
    _join_and_clear_reasoning_runs()
    yield
    _join_and_clear_reasoning_runs()



REAL_GENERATED = REPO_ROOT / "data" / "generated"
GUARDED_CACHES = ("rule_cache", "reasoning_cache")


def snapshot_real_caches() -> dict[str, dict[str, tuple[int, int]]]:
    """Every file under the real rule and reasoning cache dirs, by size and mtime."""
    state: dict[str, dict[str, tuple[int, int]]] = {}
    for name in GUARDED_CACHES:
        root = REAL_GENERATED / name
        files: dict[str, tuple[int, int]] = {}
        if root.is_dir():
            for path in root.rglob("*"):
                if path.is_file():
                    stat = path.stat()
                    files[path.relative_to(root).as_posix()] = (stat.st_size, stat.st_mtime_ns)
        state[name] = files
    return state


@pytest.fixture(scope="session", autouse=True)
def _real_caches_stay_unchanged():
    """Fail the run if any test writes into data/generated/{rule,reasoning}_cache."""
    before = snapshot_real_caches()
    yield
    after = snapshot_real_caches()
    for name in GUARDED_CACHES:
        added = sorted(set(after[name]) - set(before[name]))
        removed = sorted(set(before[name]) - set(after[name]))
        changed = sorted(k for k in set(after[name]) & set(before[name]) if after[name][k] != before[name][k])
        assert not (added or removed or changed), (
            f"data/generated/{name} changed during the suite: "
            f"added={added[:5]} removed={removed[:5]} changed={changed[:5]}"
        )


@pytest.fixture(autouse=True)
def isolate_cache_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point rule_cache and reasoning_cache at this test's temp dir.

    ``rule_cache.CACHE_DIR`` is bound to the backend root, not to
    ``GENERATED_ROOT``, so patching ``GENERATED_ROOT`` alone never moved it.
    A test that wants a different location patches ``CACHE_DIR`` after this.
    """
    from app import reasoning_cache
    from symptom_detection import rule_cache

    root = tmp_path / "isolated_caches"
    monkeypatch.setattr(rule_cache, "CACHE_DIR", root / "rule_cache")
    monkeypatch.setattr(reasoning_cache, "CACHE_DIR", root / "reasoning_cache")
    return root


@pytest.fixture(autouse=True)
def _restore_source_selection_env(request):
    """The runner sets GRAPH_SOURCE_SELECTION for its process. A test must not leak it into the next.

    A test marked ``no_selection_env_guard`` manages the variable itself.
    """
    import os

    name = "GRAPH_SOURCE_SELECTION"
    before = os.environ.get(name)
    if request.node.get_closest_marker("no_selection_env_guard"):
        yield
        return
    yield
    if before is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = before


# ---------------------------------------------------------------------------
# Public release: tests that need private assets (pre-built GraphML knowledge
# bases, copyrighted literature, KB run records, full-length dataset records)
# are listed in public_release_skips.txt and skipped. Tests that also fail on
# the private source branch (environment-specific) are listed in
# public_release_known_failures.txt and marked xfail. Set
# ECG_RUN_PRIVATE_TESTS=1 after placing your own assets to run them all.
# ---------------------------------------------------------------------------
def _release_list(name: str) -> set[str]:
    path = Path(__file__).resolve().parent / name
    if not path.is_file():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")}


def pytest_collection_modifyitems(config, items):  # noqa: D401 - pytest hook
    if os.environ.get("ECG_RUN_PRIVATE_TESTS") == "1":
        return
    skips = _release_list("public_release_skips.txt")
    known = _release_list("public_release_known_failures.txt")
    skip_marker = pytest.mark.skip(
        reason="public release: needs a private KB, copyrighted literature, KB run record or unshipped dataset record"
    )
    xfail_marker = pytest.mark.xfail(
        reason="public release: also fails on the source branch in this environment", strict=False
    )
    for item in items:
        if item.nodeid in skips:
            item.add_marker(skip_marker)
        elif item.nodeid in known:
            item.add_marker(xfail_marker)
