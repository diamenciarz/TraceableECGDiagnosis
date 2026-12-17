#!/usr/bin/env python3
"""AST-check every data/ ecg_features script and compare sandbox vs in-process exec."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from delineation.signal_utils import load_npy_with_metadata
from symptom_detection.ecg_script_sandbox import collect_script_issues, shutdown_script_worker
from symptom_detection.ecg_scripts import (
    ScriptError,
    load_compute,
    run_script,
    script_inputs_from_ir,
    stack_lead_signals,
)
from symptom_detection.evaluate_recording import evaluate_recording, signal_from_arrays
from delineation.signal_utils import _STANDARD_12_LEAD_ORDER

from ecgpipeline.paths import DATASETS_ROOT, UPLOADED_SIGNAL_FILENAME

RECORDING = DATASETS_ROOT / "ludb" / "records" / "10" / UPLOADED_SIGNAL_FILENAME


def _in_process_compute(source: str, ecg):
    namespace: dict = {}
    exec(compile(source, "<ref>", "exec"), namespace, namespace)
    compute = namespace.get("compute")
    if not callable(compute):
        raise RuntimeError("reference exec has no compute")
    return compute(ecg)


def _values_equal(left, right) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            return False
        return all(_values_equal(left[key], right[key]) for key in left)
    if isinstance(left, (float, np.floating)) or isinstance(right, (float, np.floating)):
        return bool(np.isclose(float(left), float(right), equal_nan=True))
    return left == right


def _guess_scope(source: str) -> str:
    lowered = source.lower()
    if "beat.beat_id" in source or "for beat in" in lowered:
        return "beat"
    return "recording"


def main() -> int:
    scripts = sorted(REPO.joinpath("data").rglob("ecg_features/*.py"))
    samples, fs, channels = load_npy_with_metadata(RECORDING)
    signal = signal_from_arrays(samples, fs, channels)
    bundle = evaluate_recording(signal, detector=None, include_trace=False)
    stacked, lead_names = stack_lead_signals(
        {name: np.asarray(values) for name, values in bundle["cleaned"]["channels"].items()},
        list(_STANDARD_12_LEAD_ORDER),
    )
    ecg = script_inputs_from_ir(stacked, lead_names, int(fs), bundle["ir"])

    rejected: list[dict] = []
    passed = 0
    differing: list[dict] = []
    eval_errors: list[dict] = []
    for path in scripts:
        source = path.read_text(encoding="utf-8")
        issues = collect_script_issues(source)
        rel = path.relative_to(REPO).as_posix()
        if issues:
            rejected.append({"path": rel, "reasons": issues})
            continue
        passed += 1
        scope = _guess_scope(source)
        try:
            sandboxed = run_script(load_compute(path), ecg, scope, 30.0)
        except ScriptError as exc:
            other = "recording" if scope == "beat" else "beat"
            try:
                sandboxed = run_script(load_compute(path), ecg, other, 30.0)
                scope = other
            except ScriptError:
                eval_errors.append({"path": rel, "error": str(exc)})
                continue
        try:
            reference = _in_process_compute(source, ecg)
            from symptom_detection.ecg_scripts import normalize_script_result

            reference = normalize_script_result(reference, scope, ecg)
        except Exception as exc:
            eval_errors.append({"path": rel, "error": f"reference: {type(exc).__name__}: {exc}"})
            continue
        if not _values_equal(sandboxed, reference):
            differing.append({"path": rel, "sandbox": repr(sandboxed)[:200], "reference": repr(reference)[:200]})

    payload = {
        "recording": str(RECORDING.relative_to(REPO)),
        "checked": len(scripts),
        "ast_passed": passed,
        "ast_rejected": len(rejected),
        "eval_errors": len(eval_errors),
        "differing": len(differing),
        "rejected": rejected,
        "eval_error_details": eval_errors,
        "differing_details": differing,
        "paths": [path.relative_to(REPO).as_posix() for path in scripts],
    }
    out = REPO / "scripts" / "check_ecg_script_sandbox_last.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    shutdown_script_worker()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
