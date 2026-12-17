"""Run Knowledge Base Builder ECG scripts against a 12-lead recording.

A script is an ECG leaf. ``compute(ecg)`` sees the samples, the delineation,
and the beat boundaries. It returns one recording value or one value per beat.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from delineation.signal_utils import _STANDARD_12_LEAD_ORDER
from ecgpipeline.atomic_io import replace_file, replace_text
from ecgpipeline.file_queue import file_access
from symptom_detection.beat_ir import DelineationIR, is_finite_fiducial
from symptom_detection.paths import BACKEND_ROOT
from symptom_detection.ecg_script_sandbox import (
    run_sandboxed,
    shutdown_script_worker,
    validate_script_source,
)

FEATURES_DIRNAME = "ecg_features"
EXAMPLE_SECONDS = 10
EXAMPLE_TIMEOUT_S = 10.0
EVAL_TIMEOUT_S = 30.0
EXAMPLE_CACHE = BACKEND_ROOT / "data" / "generated" / "ecg_script_example"

FIDUCIAL_NAMES: tuple[str, ...] = (
    "P_peaks",
    "P2_peaks",
    "Q_peaks",
    "R_peaks",
    "S_peaks",
    "T_peaks",
    "T2_peaks",
    "P_onsets",
    "P_offsets",
    "R_onsets",
    "R_offsets",
    "T_onsets",
    "T_offsets",
)


class ScriptError(Exception):
    """The script could not be loaded, finished, or returned a usable value."""


class BeatView:
    """One detected heartbeat handed to ``compute``."""

    def __init__(self, beat_id: int, start: int, end: int, fiducials: dict[str, dict[str, int]]):
        self.beat_id = int(beat_id)
        self.start = int(start)
        self.end = int(end)
        self.fiducials = fiducials

    def __repr__(self) -> str:
        return f"BeatView(beat_id={self.beat_id}, start={self.start}, end={self.end})"


class EcgScriptInputs:
    """Everything ``compute(ecg)`` may read. Fields are documented in the ecg_scripts skill."""

    def __init__(
        self,
        signal: np.ndarray,
        lead_names: list[str],
        sampling_rate: int,
        beats: list[BeatView],
        mean_rr_samples: float,
        per_lead_mean_rr: dict[str, float],
    ):
        array = np.asarray(signal, dtype=np.float64)
        if array.ndim != 2:
            raise ScriptError(f"ecg.signal must be 2-D, got shape {array.shape}.")
        self.signal = array
        self.lead_names = [str(name) for name in lead_names]
        self.sampling_rate = int(sampling_rate)
        self.n_samples = int(array.shape[1]) if array.ndim == 2 else 0
        self.beats = list(beats)
        self.mean_rr_samples = float(mean_rr_samples)
        self.per_lead_mean_rr = {str(key): float(value) for key, value in per_lead_mean_rr.items()}

    def beat_ids(self) -> set[int]:
        return {beat.beat_id for beat in self.beats}


@dataclass
class ScriptCheckResult:
    ok: bool
    summary: str
    error: str = ""
    datatype: type = float


def script_path(run_dir: Path, label: str) -> Path:
    return Path(run_dir) / FEATURES_DIRNAME / f"{label}.py"


def relative_script(label: str) -> str:
    return f"{FEATURES_DIRNAME}/{label}.py"


# Identity of a KB with no ECG scripts: sha256 of nothing. A value, never "missing".
NO_SCRIPTS_HASH = hashlib.sha256(b"").hexdigest()


def scripts_hash(run_dir: Path) -> str:
    """sha256 of every file under ``ecg_features/``; ``NO_SCRIPTS_HASH`` when there are none."""
    root = Path(run_dir) / FEATURES_DIRNAME
    if not root.is_dir():
        return NO_SCRIPTS_HASH
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        return NO_SCRIPTS_HASH
    for path in files:
        digest.update(str(path.relative_to(root)).replace("\\", "/").encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def stack_lead_signals(
    channels: dict[str, Any],
    lead_names: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Stack named channels into ``(n_leads, n_samples)`` using the engine lead order."""
    order = list(lead_names) if lead_names else list(_STANDARD_12_LEAD_ORDER)
    rows: list[np.ndarray] = []
    length = 0
    for name in order:
        raw = channels.get(name)
        if raw is None:
            continue
        channel = np.asarray(raw, dtype=np.float64).ravel()
        length = max(length, int(channel.size))
        rows.append(channel)
    if not rows:
        raise ScriptError("No ECG channels were available for the script.")
    stacked = np.zeros((len(order), length), dtype=np.float64)
    for index, name in enumerate(order):
        raw = channels.get(name)
        if raw is None:
            continue
        channel = np.asarray(raw, dtype=np.float64).ravel()
        stacked[index, : channel.size] = channel
    return stacked, order


def script_inputs_from_ir(
    signal: np.ndarray,
    lead_names: list[str],
    sampling_rate: int,
    delineation: DelineationIR,
) -> EcgScriptInputs:
    beats: list[BeatView] = []
    for beat in delineation.beats:
        # A missing key means that fiducial was not detected. NaN and inf are
        # absent, same as flatten_delineation_ir; int(NaN) would crash the script.
        fiducials: dict[str, dict[str, int]] = {}
        for lead, feats in (beat.leads or {}).items():
            kept: dict[str, int] = {}
            for name, sample in feats.items():
                if not is_finite_fiducial(sample):
                    continue
                kept[str(name)] = int(sample)
            fiducials[str(lead)] = kept
        beats.append(
            BeatView(
                beat_id=int(beat.beat_id),
                start=int(beat.boundary.start),
                end=int(beat.boundary.end),
                fiducials=fiducials,
            )
        )
    return EcgScriptInputs(
        signal=signal,
        lead_names=list(lead_names),
        sampling_rate=int(sampling_rate),
        beats=beats,
        mean_rr_samples=float(delineation.mean_rr_samples),
        per_lead_mean_rr=dict(delineation.per_lead_mean_rr),
    )


def script_inputs_from_channels(
    channels: dict[str, Any],
    sampling_rate: int,
    delineation: DelineationIR,
) -> EcgScriptInputs:
    names = list(delineation.lead_names) or list(_STANDARD_12_LEAD_ORDER)
    signal, lead_names = stack_lead_signals(channels, names)
    return script_inputs_from_ir(signal, lead_names, sampling_rate, delineation)


@dataclass
class LoadedScript:
    """Source that has passed the AST gate. ``run_script`` executes it in the worker."""

    source: str
    filename: str = "<ecg_script>"

    def __call__(self, ecg: EcgScriptInputs, timeout_s: float = EVAL_TIMEOUT_S) -> Any:
        return run_sandboxed(self.source, ecg, timeout_s=timeout_s, filename=self.filename)


def load_compute(path: Path) -> Callable[..., Any]:
    path = Path(path)
    if not path.is_file():
        raise ScriptError(f"Script file is missing: {path.name}")
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ScriptError(f"Could not read script {path.name}: {exc}") from exc
    validate_script_source(source)
    return LoadedScript(source=source, filename=path.name)


def _scalar(value: Any) -> int | float | bool:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ScriptError("A script returned NaN or infinity. Omit that beat instead.")
        return value
    raise ScriptError(
        f"A script value must be int, float, or bool, got {type(value).__name__}."
    )


def normalize_script_result(value: Any, scope: str, ecg: EcgScriptInputs) -> Any:
    scope = str(scope or "").strip().lower()
    if scope == "recording":
        return _scalar(value)
    if scope != "beat":
        raise ScriptError("feature_scope must be 'beat' or 'recording'.")
    if not isinstance(value, dict):
        raise ScriptError(
            "A beat script must return dict[beat_id, int | float | bool]. "
            f"Got {type(value).__name__}."
        )
    known = ecg.beat_ids()
    cleaned: dict[int, int | float | bool] = {}
    for key, item in value.items():
        try:
            beat_id = int(key)
        except (TypeError, ValueError) as exc:
            raise ScriptError(f"Beat id {key!r} is not an int.") from exc
        if known and beat_id not in known:
            continue
        if item is None:
            continue
        cleaned[beat_id] = _scalar(item)
    return cleaned


def result_datatype(value: Any) -> type:
    if isinstance(value, dict):
        values = list(value.values())
    else:
        values = [value]
    if not values:
        return float
    if all(isinstance(item, bool) for item in values):
        return bool
    if all(isinstance(item, int) and not isinstance(item, bool) for item in values):
        return int
    return float


def summarize_result(scope: str, value: Any) -> str:
    if scope == "recording":
        return f"Example recording result: {type(value).__name__} = {value!r}"
    pairs = list(value.items())[:5]
    shown = ", ".join(f"{beat_id}: {item!r}" for beat_id, item in pairs)
    extra = "" if len(value) <= 5 else f" (+{len(value) - 5} more)"
    kind = type(next(iter(value.values()))).__name__ if value else "empty"
    return f"Example beat result: {kind}, {len(value)} beats. First values: {shown}{extra}"


def run_script(
    compute: Callable[..., Any],
    ecg: EcgScriptInputs,
    scope: str,
    timeout_s: float,
) -> Any:
    try:
        if isinstance(compute, LoadedScript):
            value = run_sandboxed(
                compute.source,
                ecg,
                timeout_s=float(timeout_s),
                filename=compute.filename,
            )
        else:
            raise ScriptError("Scripts must be loaded with load_compute.")
    except ScriptError:
        raise
    except Exception as exc:
        raise ScriptError(f"{type(exc).__name__}: {exc}") from exc
    return normalize_script_result(value, scope, ecg)


def check_script(
    path: Path,
    ecg: EcgScriptInputs,
    scope: str,
    timeout_s: float = EXAMPLE_TIMEOUT_S,
) -> ScriptCheckResult:
    try:
        compute = load_compute(path)
        value = run_script(compute, ecg, scope, timeout_s)
    except ScriptError as exc:
        return ScriptCheckResult(ok=False, summary="", error=str(exc))
    return ScriptCheckResult(
        ok=True,
        summary=summarize_result(scope, value),
        datatype=result_datatype(value),
    )


def _example_stamp(
    signal_name: str,
    sampling_rate: int,
    n_samples: int,
    strategy: str,
    identity_digest: str = "",
) -> str:
    return f"{signal_name}|{sampling_rate}|{n_samples}|{strategy}|{identity_digest}|{EXAMPLE_SECONDS}"


def load_example_ecg() -> EcgScriptInputs:
    """Delineate the first 10 seconds of the default recording and cache that bundle."""
    from delineation.signal_utils import DEFAULT_SIGNAL_NAME, load_default_signal
    from symptom_detection.beat_ir import build_ir_from_heartbeat_records
    from symptom_detection.delineation_runtime import get_delineator

    try:
        signal, sampling_rate, lead_names = load_default_signal()
    except Exception as exc:
        raise ScriptError(
            "The example ECG could not be loaded, so the script was not saved. "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    array = np.asarray(signal, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != len(lead_names):
        raise ScriptError(
            f"The example ECG has shape {array.shape} for leads {lead_names}."
        )
    n_samples = min(int(array.shape[1]), int(sampling_rate) * EXAMPLE_SECONDS)
    excerpt = np.ascontiguousarray(array[:, :n_samples])
    from symptom_detection.delineation_runtime import resolve_delineator

    resolved = resolve_delineator(None)
    delineator, strategy = get_delineator(resolved.strategy)
    digest = str((resolved.identity or {}).get("digest") or "")
    stamp = _example_stamp(str(DEFAULT_SIGNAL_NAME), int(sampling_rate), n_samples, strategy, digest)
    stamp_path = EXAMPLE_CACHE / "stamp.txt"
    bundle_path = EXAMPLE_CACHE / "example.pkl"
    with file_access(stamp_path, bundle_path):
        EXAMPLE_CACHE.mkdir(parents=True, exist_ok=True)
        if stamp_path.is_file() and bundle_path.is_file() and stamp_path.read_text(encoding="utf-8") == stamp:
            import pickle

            with bundle_path.open("rb") as handle:
                cached = pickle.load(handle)
            if isinstance(cached, EcgScriptInputs):
                return cached
        channels = {name: excerpt[index] for index, name in enumerate(lead_names)}
        _clean, heartbeats = delineator.delineate(
            {"sampling_rate": int(sampling_rate), "channels": channels}
        )
        from symptom_detection.delineation_cache import delineation_is_non_evaluable

        example_status = str((_clean.get("metadata") or {}).get("delineation_status") or "")
        if delineation_is_non_evaluable(example_status):
            raise ScriptError(f"{example_status}; example ECG is not evaluable")
        delineation = build_ir_from_heartbeat_records(
            heartbeats,
            fs=int(sampling_rate),
            lead_names=list(lead_names),
            signal_length=n_samples,
            delineation_status=example_status or None,
        )
        ecg = script_inputs_from_ir(excerpt, list(lead_names), int(sampling_rate), delineation)
        import pickle

        from ecgpipeline.atomic_io import write_pickle_atomic

        write_pickle_atomic(bundle_path, ecg)
        replace_text(stamp_path, stamp)
        return ecg


TOOL_DOC = """Define or replace an ECG script leaf. Read the ecg_scripts skill before writing code.

Use this when the value must be measured from the waveform or from delineation fiducials
(Q duration, QRS notch pattern, ST concavity, PR-segment depression, rhythm class).
Use define_ecg_node instead when the value is an expression over ECG labels that already
exist, such as ST_deviation_J_point_lead_V2 / R_amplitude_lead_V2.
Use a Rule when the value also needs a patient field (age, sex, a lab flag).

compute(ecg) may import numpy and math only (import numpy, import numpy as np,
from numpy import ..., numpy submodules, import math, from math import ...).
Any other import, eval/exec/open, or a dunder name such as __class__ is rejected
before the file is kept. The engine runs compute in a separate process with a
hard timeout. It is called with one object:

- ecg.signal: float64 array shaped (12, n_samples), millivolts.
  Row order: V1, V2, V3, V4, V5, V6, I, II, III, aVR, aVL, aVF.
- ecg.lead_names: those twelve names, same row order.
- ecg.sampling_rate: samples per second. ecg.n_samples: signal.shape[1].
- ecg.beats: detected heartbeats in time order.
  beat.beat_id is the engine id.
  beat.start, beat.end is the half-open sample interval [start, end).
  beat.fiducials[lead][name] is a sample index.
  Fiducial names: P_peaks, P2_peaks, Q_peaks, R_peaks, S_peaks, T_peaks, T2_peaks,
  P_onsets, P_offsets, R_onsets, R_offsets, T_onsets, T_offsets.
  A missing key means that fiducial was not detected on that lead.
- ecg.mean_rr_samples: global mean RR in samples (NaN when unknown).
- ecg.per_lead_mean_rr: mean RR in samples per lead.

feature_scope "beat" returns dict[beat_id, int | float | bool]. Omit a beat you cannot
measure. Do not pad with NaN.
feature_scope "recording" returns one int, float, or bool.

Beat example (fraction of beats whose R peak is present in V1):

def compute(ecg):
    found = {}
    for beat in ecg.beats:
        lead = beat.fiducials.get("V1") or {}
        if "R_peaks" in lead:
            found[beat.beat_id] = True
    return found

Recording example (mean heart rate from lead-II R peaks, in beats per minute):

def compute(ecg):
    import numpy as np
    peaks = []
    for beat in ecg.beats:
        lead = beat.fiducials.get("II") or {}
        if "R_peaks" in lead:
            peaks.append(lead["R_peaks"])
    if len(peaks) < 2:
        return 0.0
    rr = np.diff(np.asarray(peaks, dtype=float))
    return float(60.0 * ecg.sampling_rate / np.median(rr))

The tool AST-checks the source, then runs it on the first 10 seconds of the
default patient recording in an isolated worker (10 s timeout). A rejection
names the line and the reason (import of 'os' is not allowed; use of 'eval'
is not allowed; attribute '__class__' is not allowed) and does not keep a new
file. A failed revision keeps the previous script. thoughts and quote are
required, same as define_ecg_node.
"""
