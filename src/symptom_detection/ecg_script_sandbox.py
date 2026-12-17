"""AST gate and spawn-worker isolation for Knowledge Base Builder ECG scripts.

Layer 1 rejects imports and names the builder must not emit. Layer 2 runs
``compute`` in a killed child because an AST gate is bypassable. See
``docs/graph_building/SCHEMA.md``.
"""

from __future__ import annotations

import ast
import atexit
import builtins
import importlib
import logging
import multiprocessing as mp
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
import traceback
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MEMORY_LIMIT_BYTES = 1024 * 1024 * 1024
DEFAULT_CPU_LIMIT_S = 120

# Deployment switch. Read on each call; nothing caches the value at import.
ECG_SCRIPTS_ENV = "ECG_SCRIPTS_ENABLED"
SCRIPTS_DISABLED_ERROR = "numeric programs disabled (ECG_SCRIPTS_ENABLED)"
SCRIPTS_DISABLED_LINE = "Numeric programs are disabled (ECG_SCRIPTS_ENABLED)."
_ON_TOKENS = frozenset({"", "1", "true", "yes", "on"})
_OFF_TOKENS = frozenset({"0", "false", "no", "off"})
_unknown_warned = False

FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "open",
        "compile",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "input",
        "breakpoint",
        "help",
    }
)

_SAFE_BUILTIN_NAMES: frozenset[str] = frozenset(
    {
        "ArithmeticError",
        "AssertionError",
        "AttributeError",
        "BaseException",
        "Exception",
        "False",
        "FloatingPointError",
        "IndexError",
        "KeyError",
        "LookupError",
        "MemoryError",
        "NameError",
        "None",
        "NotImplementedError",
        "OSError",
        "OverflowError",
        "RuntimeError",
        "StopAsyncIteration",
        "StopIteration",
        "True",
        "TypeError",
        "UnicodeDecodeError",
        "UnicodeEncodeError",
        "UnicodeError",
        "ValueError",
        "ZeroDivisionError",
        "abs",
        "all",
        "any",
        "ascii",
        "bin",
        "bool",
        "bytearray",
        "bytes",
        "callable",
        "chr",
        "classmethod",
        "complex",
        "dict",
        "divmod",
        "enumerate",
        "filter",
        "float",
        "format",
        "frozenset",
        "hash",
        "hex",
        "int",
        "isinstance",
        "issubclass",
        "iter",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "object",
        "oct",
        "ord",
        "pow",
        "print",
        "property",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "staticmethod",
        "str",
        "sum",
        "super",
        "tuple",
        "type",
        "zip",
    }
)

_NETWORK_SOCKET_ATTRS: tuple[str, ...] = (
    "socket",
    "create_connection",
    "create_server",
    "socketpair",
    "fromfd",
)

_worker_lock = threading.Lock()
_worker: ScriptWorker | None = None
_platform_logged = False
_atexit_registered = False


def _script_error(message: str) -> Exception:
    from symptom_detection.ecg_scripts import ScriptError

    return ScriptError(message)


def _is_dunder(name: str) -> bool:
    return len(name) >= 4 and name.startswith("__") and name.endswith("__")


def _allowed_module(name: str | None) -> bool:
    if not name:
        return False
    if name == "math":
        return True
    return name == "numpy" or name.startswith("numpy.")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
    except ValueError:
        logger.warning("Invalid %s=%r; using default %s", name, raw, default)
        return default
    if value <= 0:
        logger.warning("Non-positive %s=%r; using default %s", name, raw, default)
        return default
    return value


def scripts_enabled() -> bool:
    """Whether the builder may write numeric programs and the engine may run them.

    Unset, empty, ``1``, ``true``, ``yes`` and ``on`` are on. ``0``, ``false``,
    ``no`` and ``off`` are off. Any other value is off, with one warning per process.
    The read is ``strip()`` then ``casefold()``. Callers ask this function; the
    result is not stored at import.
    """
    global _unknown_warned
    raw = os.environ.get(ECG_SCRIPTS_ENV)
    if raw is None:
        return True
    token = str(raw).strip().casefold()
    if token in _ON_TOKENS:
        return True
    if token in _OFF_TOKENS:
        return False
    if not _unknown_warned:
        _unknown_warned = True
        logger.warning(
            "ECG_SCRIPTS_ENABLED=%r is not recognised; numeric programs are off.",
            raw,
        )
    return False


def with_scripts_notice(prefix: str) -> str:
    """Prefix the off line. When scripts are on, ``prefix`` is returned unchanged."""
    if scripts_enabled():
        return prefix
    body = str(prefix or "")
    if body.startswith(SCRIPTS_DISABLED_LINE):
        return body
    if not body:
        return SCRIPTS_DISABLED_LINE
    return f"{SCRIPTS_DISABLED_LINE}\n\n{body}"


def ecg_scripts_rule_fields(scripts_hash: str) -> dict[str, str]:
    """Rule-key token. Empty unless scripts are off and this KB has a script."""
    from symptom_detection.ecg_scripts import NO_SCRIPTS_HASH

    if scripts_enabled():
        return {}
    if scripts_hash == NO_SCRIPTS_HASH:
        return {}
    return {"ecg_scripts": "disabled"}


def _refuse_if_disabled() -> None:
    if not scripts_enabled():
        raise _script_error(SCRIPTS_DISABLED_ERROR)


def memory_limit_bytes() -> int:
    return _env_int("ECG_SCRIPT_MEMORY_LIMIT_BYTES", DEFAULT_MEMORY_LIMIT_BYTES)


def cpu_limit_s() -> int:
    return _env_int("ECG_SCRIPT_CPU_LIMIT_S", DEFAULT_CPU_LIMIT_S)


def _warn_platform_once() -> None:
    global _platform_logged
    if _platform_logged:
        return
    _platform_logged = True
    if sys.platform.startswith("linux"):
        return
    logger.warning(
        "ECG script sandbox: RLIMIT_AS and RLIMIT_CPU are Linux-only; "
        "%s uses wall-clock timeout-kill only.",
        sys.platform,
    )


class _SafetyVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.has_compute = False

    def _error(self, node: ast.AST, reason: str) -> None:
        line = int(getattr(node, "lineno", 0) or 0)
        self.errors.append(f"Line {line}: {reason}")

    def _check_name(self, node: ast.AST, name: str, *, kind: str = "name") -> None:
        if name in FORBIDDEN_NAMES:
            self._error(node, f"use of {name!r} is not allowed.")
            return
        if _is_dunder(name):
            label = "attribute" if kind == "attribute" else "name"
            self._error(
                node,
                f"{label} {name!r} is not allowed (dunder names are blocked).",
            )

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if not _allowed_module(alias.name):
                self._error(
                    node,
                    f"import of {alias.name!r} is not allowed. "
                    "Only numpy and math may be imported.",
                )
            if alias.asname:
                self._check_name(node, alias.asname)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            self._error(node, "relative imports are not allowed.")
        elif not _allowed_module(node.module):
            shown = node.module if node.module else ""
            self._error(
                node,
                f"import of {shown!r} is not allowed. "
                "Only numpy and math may be imported.",
            )
        for alias in node.names:
            if alias.name != "*":
                self._check_name(node, alias.name)
            if alias.asname:
                self._check_name(node, alias.asname)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        self._check_name(node, node.id)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._check_name(node, node.attr, kind="attribute")
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name == "compute":
            self.has_compute = True
        self._check_name(node, node.name)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._check_name(node, node.name)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._check_name(node, node.name)
        self.generic_visit(node)

    def visit_Global(self, node: ast.Global) -> None:
        for name in node.names:
            self._check_name(node, name)
        self.generic_visit(node)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        for name in node.names:
            self._check_name(node, name)
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self._check_name(node, node.name)
        self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> None:
        self._check_name(node, node.arg)
        self.generic_visit(node)

    def visit_keyword(self, node: ast.keyword) -> None:
        if node.arg:
            self._check_name(node, node.arg)
        self.generic_visit(node)

    def visit_alias(self, node: ast.alias) -> None:
        # Imports are handled on Import / ImportFrom so messages stay on that line.
        return


def collect_script_issues(source: str) -> list[str]:
    """Return human-readable AST findings. Empty means the source is allowed."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        line = int(exc.lineno or 0)
        detail = exc.msg or "syntax error"
        return [f"Line {line}: syntax error: {detail}"]
    visitor = _SafetyVisitor()
    visitor.visit(tree)
    if not visitor.has_compute:
        visitor.errors.append("The script must define compute(ecg).")
    return visitor.errors


def validate_script_source(source: str) -> None:
    """Raise ``ScriptError`` listing every AST rejection."""
    issues = collect_script_issues(source)
    if issues:
        raise _script_error("\n".join(issues))


def _restricted_import(
    name: str,
    globals: Any = None,
    locals: Any = None,
    fromlist: tuple[str, ...] | list[str] = (),
    level: int = 0,
) -> Any:
    if level:
        raise ImportError("Relative imports are not allowed in ECG scripts.")
    if not _allowed_module(name):
        raise ImportError(
            f"import of {name!r} is not allowed. Only numpy and math may be imported."
        )
    return importlib.import_module(name)


def _safe_builtins() -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    for name in _SAFE_BUILTIN_NAMES:
        if hasattr(builtins, name):
            mapping[name] = getattr(builtins, name)
    mapping["__import__"] = _restricted_import
    mapping["__build_class__"] = builtins.__build_class__
    return mapping


def apply_resource_limits(memory_bytes: int, cpu_seconds: int) -> None:
    """RLIMIT_AS and RLIMIT_CPU in this process. Linux only; no-op elsewhere."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import resource
    except ImportError:
        return
    mem = max(int(memory_bytes), 1)
    cpu = max(int(cpu_seconds), 1)
    resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))


def install_network_guard() -> dict[str, Any]:
    """Replace socket constructors so they raise. Returns originals for tests."""
    import socket

    originals: dict[str, Any] = {}

    def _blocked(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("Network access is disabled in ECG scripts.")

    class _BlockedSocket:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise OSError("Network access is disabled in ECG scripts.")

    for attr in _NETWORK_SOCKET_ATTRS:
        if not hasattr(socket, attr):
            continue
        originals[attr] = getattr(socket, attr)
        setattr(socket, attr, _BlockedSocket if attr == "socket" else _blocked)
    if hasattr(socket, "getaddrinfo"):
        originals["getaddrinfo"] = socket.getaddrinfo
        socket.getaddrinfo = _blocked  # type: ignore[method-assign, assignment]
    return originals


def restore_network_guard(originals: dict[str, Any]) -> None:
    import socket

    for attr, value in originals.items():
        setattr(socket, attr, value)


def pack_ecg(ecg: Any) -> dict[str, Any]:
    import numpy as np

    return {
        "signal": np.ascontiguousarray(ecg.signal, dtype=np.float64),
        "lead_names": list(ecg.lead_names),
        "sampling_rate": int(ecg.sampling_rate),
        "beats": [
            (int(beat.beat_id), int(beat.start), int(beat.end), dict(beat.fiducials))
            for beat in ecg.beats
        ],
        "mean_rr_samples": float(ecg.mean_rr_samples),
        "per_lead_mean_rr": {str(key): float(value) for key, value in ecg.per_lead_mean_rr.items()},
    }


def _unpack_ecg(packed: dict[str, Any]) -> Any:
    from symptom_detection.ecg_scripts import BeatView, EcgScriptInputs

    beats = [
        BeatView(int(beat_id), int(start), int(end), fiducials)
        for beat_id, start, end, fiducials in packed["beats"]
    ]
    return EcgScriptInputs(
        packed["signal"],
        list(packed["lead_names"]),
        int(packed["sampling_rate"]),
        beats,
        float(packed["mean_rr_samples"]),
        dict(packed["per_lead_mean_rr"]),
    )


def exec_compute(source: str, filename: str, ecg: Any) -> Any:
    """Run ``compute(ecg)`` in this process after the AST check (child path)."""
    validate_script_source(source)
    namespace: dict[str, Any] = {
        "__builtins__": _safe_builtins(),
        "__name__": "ecg_script",
        "__doc__": None,
    }
    compiled = compile(source, filename or "<ecg_script>", "exec")
    exec(compiled, namespace, namespace)  # noqa: S102  # isolated worker / restricted builtins
    compute = namespace.get("compute")
    if not callable(compute):
        raise _script_error("The script must define compute(ecg).")
    return compute(ecg)


def _format_child_error(exc: BaseException) -> str:
    frames = traceback.format_exception(type(exc), exc, exc.__traceback__)
    tail = "".join(frames[-6:]).strip()
    message = f"{type(exc).__name__}: {exc}"
    if tail:
        return f"{message}\n{tail}"
    return message


def _execute_job(job: dict[str, Any]) -> Any:
    source = str(job.get("source") or "")
    filename = str(job.get("filename") or "<ecg_script>")
    packed = job["ecg"]
    ecg = _unpack_ecg(packed)
    return exec_compute(source, filename, ecg)


def _worker_loop(
    in_q: Any,
    out_q: Any,
    memory_bytes: int,
    cpu_seconds: int,
) -> None:
    apply_resource_limits(memory_bytes, cpu_seconds)
    import numpy  # noqa: F401  — Queue payloads carry ndarray
    install_network_guard()
    workdir = tempfile.mkdtemp(prefix="ecg_script_sandbox_")
    try:
        os.chdir(workdir)
        while True:
            job = in_q.get()
            if job is None:
                break
            try:
                result = _execute_job(job)
                out_q.put(("ok", result))
            except Exception as exc:
                from symptom_detection.ecg_scripts import ScriptError

                if isinstance(exc, ScriptError):
                    out_q.put(("err", str(exc)))
                else:
                    out_q.put(("err", _format_child_error(exc)))
    finally:
        try:
            os.chdir(tempfile.gettempdir())
        except OSError:
            pass
        shutil.rmtree(workdir, ignore_errors=True)


class ScriptWorker:
    """One spawn child that runs many ``compute`` jobs until it is killed."""

    def __init__(
        self,
        memory_bytes: int | None = None,
        cpu_seconds: int | None = None,
    ) -> None:
        self.memory_bytes = int(memory_bytes if memory_bytes is not None else memory_limit_bytes())
        self.cpu_seconds = int(cpu_seconds if cpu_seconds is not None else cpu_limit_s())
        self._ctx = mp.get_context("spawn")
        self._proc: mp.Process | None = None
        self._in: Any = None
        self._out: Any = None
        self._lock = threading.Lock()

    def run(
        self,
        source: str,
        packed_ecg: dict[str, Any],
        timeout_s: float,
        filename: str = "<ecg_script>",
    ) -> Any:
        with self._lock:
            return self._run_locked(source, packed_ecg, timeout_s, filename)

    def close(self) -> None:
        with self._lock:
            self._kill()

    def _ensure_started(self) -> None:
        _refuse_if_disabled()
        if self._proc is not None and self._proc.is_alive():
            return
        self._kill()
        self._in = self._ctx.Queue()
        self._out = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_worker_loop,
            args=(self._in, self._out, self.memory_bytes, self.cpu_seconds),
            daemon=True,
            name="ecg-script-worker",
        )
        self._proc.start()

    def _drain_out(self) -> None:
        if self._out is None:
            return
        while True:
            try:
                self._out.get_nowait()
            except queue.Empty:
                return
            except Exception:
                return

    def _run_locked(
        self,
        source: str,
        packed_ecg: dict[str, Any],
        timeout_s: float,
        filename: str,
    ) -> Any:
        self._ensure_started()
        self._drain_out()
        assert self._in is not None
        self._in.put(
            {"source": source, "filename": filename, "ecg": packed_ecg}
        )
        deadline = time.monotonic() + max(float(timeout_s), 0.0)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._kill()
                raise _script_error(f"Script exceeded {timeout_s:g}s.")
            try:
                status, payload = self._out.get(timeout=min(0.1, remaining))
            except queue.Empty:
                if self._proc is None or not self._proc.is_alive():
                    code = None if self._proc is None else self._proc.exitcode
                    self._kill()
                    raise _script_error(
                        f"Script worker exited (code {code}). "
                        "Memory or CPU limit may have been hit."
                    )
                continue
            except Exception as exc:
                alive = self._proc is not None and self._proc.is_alive()
                self._kill()
                if not alive:
                    raise _script_error(
                        "Script worker exited. Memory or CPU limit may have been hit."
                    ) from exc
                raise _script_error(f"Script worker failed: {type(exc).__name__}: {exc}") from exc
            if status == "ok":
                return payload
            raise _script_error(str(payload))

    def _kill(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
        for handle in (self._in, self._out):
            if handle is None:
                continue
            try:
                handle.close()
            except Exception:
                pass
            try:
                handle.cancel_join_thread()
            except Exception:
                pass
        self._in = None
        self._out = None


def _register_atexit() -> None:
    global _atexit_registered
    if _atexit_registered:
        return
    atexit.register(shutdown_script_worker)
    _atexit_registered = True


def get_script_worker(
    memory_bytes: int | None = None,
    cpu_seconds: int | None = None,
) -> ScriptWorker:
    global _worker
    _refuse_if_disabled()
    _warn_platform_once()
    mem = int(memory_bytes if memory_bytes is not None else memory_limit_bytes())
    cpu = int(cpu_seconds if cpu_seconds is not None else cpu_limit_s())
    with _worker_lock:
        if (
            _worker is None
            or _worker.memory_bytes != mem
            or _worker.cpu_seconds != cpu
        ):
            if _worker is not None:
                _worker.close()
            _worker = ScriptWorker(memory_bytes=mem, cpu_seconds=cpu)
            _register_atexit()
        return _worker


def shutdown_script_worker() -> None:
    global _worker
    with _worker_lock:
        if _worker is not None:
            _worker.close()
            _worker = None


def run_sandboxed(
    source: str,
    ecg: Any,
    timeout_s: float,
    filename: str = "<ecg_script>",
    memory_bytes: int | None = None,
    cpu_seconds: int | None = None,
) -> Any:
    """AST-check ``source`` in the parent, then run ``compute`` in the worker."""
    _refuse_if_disabled()
    validate_script_source(source)
    worker = get_script_worker(memory_bytes=memory_bytes, cpu_seconds=cpu_seconds)
    return worker.run(source, pack_ecg(ecg), timeout_s, filename=filename)
