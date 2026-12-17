"""AST gate, killed worker, and builder-facing errors for ECG scripts."""

from __future__ import annotations

import socket
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from delineation.signal_utils import _STANDARD_12_LEAD_ORDER
from symptom_detection.ecg_script_sandbox import (
    collect_script_issues,
    install_network_guard,
    restore_network_guard,
    shutdown_script_worker,
    validate_script_source,
)
from symptom_detection.ecg_scripts import (
    BeatView,
    EcgScriptInputs,
    ScriptError,
    check_script,
    run_script,
    load_compute,
)


@pytest.fixture(scope="module", autouse=True)
def _shutdown_worker_after_module():
    yield
    shutdown_script_worker()


def _example() -> EcgScriptInputs:
    beats = [
        BeatView(1, 0, 50, {"V1": {"R_peaks": 10}, "II": {"R_peaks": 11}}),
        BeatView(2, 50, 100, {"II": {"R_peaks": 60}}),
    ]
    return EcgScriptInputs(
        np.arange(12 * 100, dtype=np.float64).reshape(12, 100),
        list(_STANDARD_12_LEAD_ORDER),
        250,
        beats,
        50.0,
        {"II": 50.0},
    )


def _write(path: Path, source: str) -> Path:
    path.write_text(source, encoding="utf-8")
    return path


def _in_process(source: str, ecg: EcgScriptInputs):
    namespace: dict = {}
    exec(source, namespace, namespace)  # noqa: S102  — reference path for tests
    return namespace["compute"](ecg)


ALLOWED_NUMPY = """\
import numpy as np
from numpy import abs as np_abs
import math
from math import sqrt

def compute(ecg):
    total = float(np.sum(ecg.signal))
    peak = float(np_abs(ecg.signal[0, 10]))
    return float(total + peak + sqrt(4.0) + math.floor(1.2))
"""


def test_allowed_numpy_script_matches_in_process_output(tmp_path: Path):
    ecg = _example()
    path = _write(tmp_path / "ok.py", ALLOWED_NUMPY)
    expected = _in_process(ALLOWED_NUMPY, ecg)
    result = check_script(path, ecg, "recording", timeout_s=10.0)
    assert result.ok, result.error
    compute = load_compute(path)
    value = run_script(compute, ecg, "recording", 10.0)
    assert value == expected
    assert value == pytest.approx(expected)


def test_import_os_rejected():
    source = "import os\ndef compute(ecg):\n    return 1.0\n"
    issues = collect_script_issues(source)
    assert any("import of 'os'" in item and "Line 1" in item for item in issues)
    with pytest.raises(ScriptError) as exc:
        validate_script_source(source)
    assert "Line 1" in str(exc.value)
    assert "os" in str(exc.value)


def test_dunder_subclass_walk_rejected():
    source = "def compute(ecg):\n    return ().__class__.__base__.__subclasses__()\n"
    issues = collect_script_issues(source)
    text = "\n".join(issues)
    assert "__class__" in text
    assert "Line 2" in text
    with pytest.raises(ScriptError):
        validate_script_source(source)


def test_dunder_import_rejected():
    source = "def compute(ecg):\n    return __import__('os').name\n"
    issues = collect_script_issues(source)
    text = "\n".join(issues)
    assert "__import__" in text
    assert "Line 2" in text
    with pytest.raises(ScriptError):
        validate_script_source(source)


def test_eval_and_open_rejected():
    eval_src = "def compute(ecg):\n    return eval('1')\n"
    open_src = "def compute(ecg):\n    open('/etc/passwd')\n    return 1.0\n"
    assert any("eval" in item for item in collect_script_issues(eval_src))
    assert any("open" in item for item in collect_script_issues(open_src))


def test_numpy_submodule_import_allowed():
    source = (
        "from numpy.linalg import norm\n"
        "def compute(ecg):\n"
        "    return float(norm(ecg.signal[0, :3]))\n"
    )
    validate_script_source(source)


def test_check_script_rejects_import_os(tmp_path: Path):
    path = _write(tmp_path / "bad.py", "import os\ndef compute(ecg):\n    return 1.0\n")
    result = check_script(path, _example(), "recording")
    assert not result.ok
    assert "import of 'os'" in result.error
    assert "Line 1" in result.error


def test_infinite_loop_killed_and_worker_recovers(tmp_path: Path):
    ecg = _example()
    hung = _write(
        tmp_path / "hung.py",
        "def compute(ecg):\n    while True:\n        pass\n",
    )
    good = _write(tmp_path / "good.py", "def compute(ecg):\n    return 7.0\n")
    started = time.perf_counter()
    hung_result = check_script(hung, ecg, "recording", timeout_s=1.0)
    elapsed = time.perf_counter() - started
    assert not hung_result.ok
    assert "exceeded" in hung_result.error.lower()
    assert elapsed < 8.0
    recovered = check_script(good, ecg, "recording", timeout_s=10.0)
    assert recovered.ok, recovered.error
    assert "7.0" in recovered.summary


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="RLIMIT_AS is Linux-only",
)
def test_memory_hog_killed_on_linux(tmp_path: Path):
    path = _write(
        tmp_path / "hog.py",
        "def compute(ecg):\n"
        "    import numpy as np\n"
        "    return float(np.ones(10 ** 10).sum())\n",
    )
    started = time.perf_counter()
    result = check_script(path, _example(), "recording", timeout_s=8.0)
    elapsed = time.perf_counter() - started
    assert not result.ok
    text = result.error.lower()
    assert (
        "worker" in text
        or "memory" in text
        or "exceeded" in text
        or "memoryerror" in text
    )
    assert elapsed < 12.0
    recovered = check_script(
        _write(tmp_path / "ok.py", "def compute(ecg):\n    return 1.0\n"),
        _example(),
        "recording",
        timeout_s=10.0,
    )
    assert recovered.ok, recovered.error


def test_network_guard_blocks_socket():
    originals = install_network_guard()
    try:
        with pytest.raises(OSError, match="Network access is disabled"):
            socket.socket()
        with pytest.raises(OSError, match="Network access is disabled"):
            socket.create_connection(("127.0.0.1", 9), timeout=0.1)
    finally:
        restore_network_guard(originals)
    sock = socket.socket()
    sock.close()
