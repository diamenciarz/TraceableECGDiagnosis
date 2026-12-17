"""STA-434: OpenECG must not run on AMX tiles (nondeterministic under CPU load)."""

from __future__ import annotations

import ast
import errno
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from delineation import ort_import
from delineation.errors import DelineatorUnavailable

REPO_ROOT = Path(__file__).resolve().parents[2]
LINUX_X86 = sys.platform.startswith("linux") and platform.machine().lower() in {"x86_64", "amd64"}
needs_linux_x86 = pytest.mark.skipif(not LINUX_X86, reason="seccomp AMX guard is Linux x86-64 only")


def _host_has_amx() -> bool:
    try:
        return " amx_tile" in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


needs_amx = pytest.mark.skipif(not (LINUX_X86 and _host_has_amx()), reason="needs an AMX host (amx_tile)")

PRELUDE = """
import ctypes, errno, json, sys
libc = ctypes.CDLL(None, use_errno=True)
def arch_prctl(option, arg=0):
    ctypes.set_errno(0)
    if option == 0x1022:
        mask = ctypes.c_uint64(0)
        r = libc.syscall(158, option, ctypes.byref(mask))
        return r, ctypes.get_errno(), mask.value
    return libc.syscall(158, option, arg), ctypes.get_errno(), 0
"""


@needs_linux_x86
def test_pytest_process_already_carries_the_conftest_guard(request: pytest.FixtureRequest) -> None:
    """No helper is called here: the filter comes from tests/conftest.py alone.

    Kept ahead of every test that imports onnxruntime or calls install_guard in this process.
    """
    import ctypes

    assert request.config._sta434_seccomp_at_start == "2", "conftest did not install the filter at startup"
    status = dict(
        line.split(":", 1) for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines() if ":" in line
    )
    assert status["Seccomp"].strip() == "2"
    libc = ctypes.CDLL(None, use_errno=True)
    ctypes.set_errno(0)
    ret = libc.syscall(158, 0x1023, 18)  # ARCH_REQ_XCOMP_PERM, XTILEDATA
    assert (ret, ctypes.get_errno()) == (-1, errno.EPERM)


def _run(pristine_python, body: str, timeout: int = 120) -> dict:
    done = pristine_python(["-c", PRELUDE + body], timeout=timeout)
    assert done["returncode"] == 0, done["stderr"]
    return json.loads(done["stdout"].strip().splitlines()[-1])


@needs_linux_x86
def test_guard_refuses_tile_permission_and_keeps_other_calls(pristine_python) -> None:
    out = _run(pristine_python, """
from delineation.ort_import import install_guard
installed = install_guard()
req = arch_prctl(0x1023, 18)
get = arch_prctl(0x1022)
fs = ctypes.c_uint64(0)
other = libc.syscall(158, 0x1003, ctypes.byref(fs))  # ARCH_GET_FS
print(json.dumps({"installed": installed, "req_ret": req[0], "req_errno": req[1],
                  "get_ret": get[0], "get_errno": get[1], "mask": get[2],
                  "other_ret": other}))
""")
    assert out["installed"] is True
    assert (out["req_ret"], out["req_errno"]) == (-1, errno.EPERM)
    assert out["mask"] & (1 << 18) == 0
    assert out["other_ret"] == 0


@needs_linux_x86
def test_second_install_is_a_noop(pristine_python) -> None:
    out = _run(pristine_python, """
from delineation.ort_import import install_guard
def filters():
    for line in open("/proc/self/status"):
        if line.startswith("Seccomp_filters:"):
            return int(line.split()[1])
    return None
first = install_guard(); n1 = filters()
second = install_guard(); n2 = filters()
print(json.dumps({"first": first, "second": second, "n1": n1, "n2": n2}))
""")
    assert out["first"] is True and out["second"] is True
    assert out["n1"] == out["n2"]


@needs_linux_x86
def test_nothing_is_installed_when_the_platform_is_windows(pristine_python) -> None:
    out = _run(pristine_python, """
sys.platform = "win32"
from delineation import ort_import
installed = ort_import.install_guard()
status = dict(line.split(":", 1) for line in open("/proc/self/status") if ":" in line)
print(json.dumps({"installed": installed, "flag": ort_import._INSTALLED,
                  "seccomp": status["Seccomp"].strip(), "applies": ort_import.amx_guard_applies()}))
""")
    assert out == {"installed": False, "flag": False, "seccomp": "0", "applies": False}


@pytest.mark.parametrize(
    ("plat", "machine"),
    [
        ("win32", "AMD64"),
        ("darwin", "arm64"),
        ("darwin", "x86_64"),
        ("linux", "aarch64"),
    ],
)
def test_guard_is_skipped_off_linux_x86_64(monkeypatch: pytest.MonkeyPatch, plat: str, machine: str) -> None:
    """The platform and machine gates: nothing installed, kernel never asked, no error."""
    monkeypatch.setattr(ort_import, "sys", SimpleNamespace(platform=plat))
    monkeypatch.setattr(ort_import, "platform", SimpleNamespace(machine=lambda: machine))
    monkeypatch.setattr(ort_import, "_INSTALLED", False)

    def _no_install() -> bool:
        raise AssertionError("seccomp filter install attempted off Linux x86-64")

    def _no_kernel_query() -> tuple[int, int]:
        raise AssertionError("arch_prctl queried off Linux x86-64")

    monkeypatch.setattr(ort_import, "_install_filter", _no_install)
    monkeypatch.setattr(ort_import, "_arch_prctl_get_mask", _no_kernel_query)
    assert ort_import.amx_guard_applies() is False
    assert ort_import.install_guard() is False
    assert ort_import._INSTALLED is False
    ort_import.check_amx_refused()


@needs_amx
def test_late_guard_fails_closed(pristine_python) -> None:
    """onnxruntime imported before the helper: tile permission is granted, session creation refuses."""
    out = _run(pristine_python, """
import onnxruntime  # raw, before the guard
mask = arch_prctl(0x1022)[2]
from delineation.ort_import import import_onnxruntime, check_amx_refused
import_onnxruntime()
try:
    check_amx_refused()
    raised = ""
except Exception as exc:
    raised = type(exc).__name__ + ": " + str(exc)
print(json.dumps({"granted": bool(mask & (1 << 18)), "raised": raised}))
""")
    assert out["granted"] is True
    assert out["raised"] == "DelineatorUnavailable: AMX tile permission is granted in this process; restart it"


@needs_amx
def test_forced_install_failure_still_refuses_session_creation(pristine_python) -> None:
    """The install fails, ORT imports with tiles granted, and the kernel check decides."""
    out = _run(pristine_python, """
from delineation import ort_import
ort_import._install_filter = lambda: False
from delineation.delineation_models.OpenEcg import build_openecg_session
print(json.dumps({"installed": ort_import.install_guard()}), flush=True)
try:
    build_openecg_session(b"not a model")
    raised = ""
except Exception as exc:
    raised = type(exc).__name__
mask = arch_prctl(0x1022)[2]
print(json.dumps({"raised": raised, "granted": bool(mask & (1 << 18))}))
""")
    assert out == {"raised": "DelineatorUnavailable", "granted": True}


@needs_linux_x86
def test_einval_from_the_get_call_is_safe_and_other_errors_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ort_import, "_arch_prctl_get_mask", lambda: (0, errno.EINVAL))
    ort_import.check_amx_refused()
    monkeypatch.setattr(ort_import, "_arch_prctl_get_mask", lambda: (0x202E7, 0))
    ort_import.check_amx_refused()
    monkeypatch.setattr(ort_import, "_arch_prctl_get_mask", lambda: (0x602E7, 0))
    with pytest.raises(DelineatorUnavailable, match="AMX tile permission is granted"):
        ort_import.check_amx_refused()
    monkeypatch.setattr(ort_import, "_arch_prctl_get_mask", lambda: (0, errno.EPERM))
    with pytest.raises(DelineatorUnavailable):
        ort_import.check_amx_refused()


@needs_linux_x86
def test_einval_lets_session_creation_go_ahead(monkeypatch: pytest.MonkeyPatch) -> None:
    from delineation.delineation_models.OpenEcg import build_openecg_session, openecg_imports_ok

    if not openecg_imports_ok():
        pytest.skip("openecg is not installed")
    from delineation.openecg_pin import hashed_model_bytes, require_verified

    require_verified("OpenEcg")
    monkeypatch.setattr(ort_import, "_arch_prctl_get_mask", lambda: (0, errno.EINVAL))
    assert build_openecg_session(hashed_model_bytes()) is not None


@needs_linux_x86
def test_this_process_has_no_tile_permission() -> None:
    """tests/conftest.py installs the guard before any import can take AMX."""
    ort_import.import_onnxruntime()
    ort_import.check_amx_refused()
    mask, err = ort_import._arch_prctl_get_mask()
    assert err in (0, errno.EINVAL)
    assert mask & (1 << 18) == 0


def test_only_the_helper_imports_onnxruntime() -> None:
    helper = (REPO_ROOT / "src" / "delineation" / "ort_import.py").resolve()
    offenders: list[str] = []
    for path in sorted((REPO_ROOT / "src").rglob("*.py")):
        if path.resolve() == helper:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(a.name.split(".")[0] == "onnxruntime" for a in node.names):
                offenders.append(f"{path}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "onnxruntime":
                offenders.append(f"{path}:{node.lineno}")
            elif isinstance(node, ast.Call):
                name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                if name in {"import_module", "__import__"} and node.args:
                    arg = node.args[0]
                    if isinstance(arg, ast.Constant) and str(arg.value).split(".")[0] == "onnxruntime":
                        offenders.append(f"{path}:{node.lineno}")
    assert not offenders, offenders


@needs_linux_x86
def test_identity_and_cache_key_do_not_depend_on_the_guard(pristine_python) -> None:
    """Same machine: identity digest, cpu_class and a delineation cache key match with and without the guard.

    The unguarded child stubs out ``install_guard`` (``current_identity`` imports onnxruntime through the
    helper), so it really is unguarded; each run reports the seccomp mode and the AMX permission bit it saw.
    """
    probe = """
def _seccomp():
    for line in open("/proc/self/status"):
        if line.startswith("Seccomp:"):
            return line.split()[1]
from delineation.cpu_class import cpu_class
from delineation.openecg_pin import current_identity
from symptom_detection.delineation_cache import cache_key
ident = current_identity("OpenEcg")
key = cache_key("uploaded:sta434/fixed", "OpenEcg", content_hash="ab" * 32)
mask = arch_prctl(0x1022)[2]
print(json.dumps({"seccomp": _seccomp(), "bit18": bool(mask & (1 << 18)),
                  "fields": {"digest": ident.get("digest"), "cpu_class": cpu_class(),
                             "onnxruntime_version": ident.get("onnxruntime_version"), "key": list(key)}}))
"""
    unguarded = _run(pristine_python, "from delineation import ort_import\nort_import.install_guard = lambda: False\n" + probe)
    guarded = _run(pristine_python, "from delineation.ort_import import install_guard; install_guard()\n" + probe)
    assert unguarded["seccomp"] == "0"
    assert guarded["seccomp"] == "2"
    assert guarded["bit18"] is False
    if _host_has_amx():
        assert unguarded["bit18"] is True  # the permission this guard exists to refuse
    assert unguarded["fields"] == guarded["fields"]
    assert unguarded["fields"]["digest"]


def _run_driver(request: pytest.FixtureRequest, timeout: int, env: dict[str, str] | None = None) -> dict:
    """Run the load driver without the seccomp guard where there is one to avoid (Linux), else plainly."""
    driver = REPO_ROOT / "tests" / "viewer" / "sta434_load_driver.py"
    if sys.platform.startswith("linux"):
        return request.getfixturevalue("pristine_python")([str(driver)], env=env, timeout=timeout)
    child_env = dict(os.environ)
    child_env["PYTHONPATH"] = str(REPO_ROOT / "src")
    child_env.update(env or {})
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    try:
        done = subprocess.run(
            [sys.executable, str(driver)], env=child_env, capture_output=True, text=True,
            encoding="utf-8", timeout=timeout, creationflags=flags,
        )
    except subprocess.TimeoutExpired:
        return {"returncode": -9, "stdout": "", "stderr": "timeout"}
    return {"returncode": done.returncode, "stdout": done.stdout, "stderr": done.stderr}


def test_openecg_output_is_bitwise_equal_under_cpu_load(request: pytest.FixtureRequest) -> None:
    """8 workers x 20 runs of the real pinned session under 2 x cpu_count busy processes."""
    from delineation.delineation_models.OpenEcg import openecg_imports_ok

    if not openecg_imports_ok():
        pytest.skip("openecg / onnxruntime are not installed")
    done = _run_driver(request, timeout=240)
    assert done["returncode"] == 0, done["stderr"][-2000:]
    out = json.loads(done["stdout"].strip().splitlines()[-1])
    assert out["runs"] == 160
    assert len(out["distinct"]) == 1, f"{len(out['distinct'])} distinct output hashes in {out['runs']} runs"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@pytest.mark.skipif(os.name != "posix", reason="pid liveness is checked with os.kill(pid, 0), POSIX only")
def test_load_driver_leaves_no_busy_process_after_a_timeout(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    pids_file = tmp_path / "busy_pids.json"
    done = _run_driver(request, timeout=4, env={"STA434_PIDS_FILE": str(pids_file)})
    assert done["returncode"] == -9, "the driver was expected to be killed by the 4 s timeout"
    pids = json.loads(pids_file.read_text(encoding="utf-8"))
    assert len(pids) == 2 * (os.cpu_count() or 1)
    deadline = time.monotonic() + 8
    alive = list(pids)
    while alive and time.monotonic() < deadline:
        alive = [pid for pid in alive if _pid_alive(pid)]
        if alive:
            time.sleep(0.25)
    assert not alive, f"busy-loop processes survived the timeout: {alive}"
