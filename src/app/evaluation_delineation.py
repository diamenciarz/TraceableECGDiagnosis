"""The es2 delineation producer, split in two.

``delineate_to_cache`` runs the pin checks, loads the record, builds the technical
digest, picks the cache and fills it. ``wrap_delineation_output`` turns a filled
cache into the stage output. A job and the expert-fiducial status check both call
both functions, so the check can only ever agree or disagree with the run on the
inputs, never on how the output is built.

The expert block travels as an argument and on the ``Signal`` of one call. The
shared ``GroundTruthLudb`` instance never holds it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, MutableMapping, Mapping

from ecgpipeline.content_hash import BEAT_POLICY, GROUND_TRUTH_DELINEATORS
from evaluation.ground_truth import ExpertFiducialsError, expert_fiducials

LABELS_CHANGED_REASON = "labels changed during the run"
_NO_USAGE = {"usd": None, "calls": None, "usd_known": False}


@dataclass(frozen=True)
class Delineated:
    """One record's delineation inputs and its filled cache, or the refusal that stopped it."""

    early: dict[str, Any] | None = None
    # Why ``early`` was returned: "expert_fiducials", "refusal" or "error". Not part of any output.
    kind: str = ""
    error: BaseException | None = None
    cache: Any = None
    package_version: str = ""
    openecg_actual: dict[str, Any] | None = None
    live: dict[str, Any] | None = None
    frozen: dict[str, Any] | None = None
    signal_id: str = ""
    waveform: str = ""
    fs: int = 0
    leads: tuple[str, ...] = ()
    n_samples: int = 0
    channels: Any = None
    # STA-500: True when the analysis window was already covered and nothing was delineated.
    window_cache_hit: bool = False


def delineate_to_cache(
    *,
    manifest: Mapping[str, Any],
    strategy: str,
    signal_id: str,
    signal_root: Path,
    uploaded_root: Path,
    waveform: str,
    fs: int,
    leads: list[str],
    expert_block: dict[str, Any] | None,
    expert_hash: str | None,
    keyed_expert_hash: str | None,
    fresh_cache: bool,
    states: MutableMapping[Any, Any] | None = None,
) -> Delineated:
    """Pin checks, load, technical digest, cache choice and ``fill_delineation``.

    ``fresh_cache`` delineates into a new in-memory cache and writes nothing. With
    ``states`` a filled cache is kept by its technical digest and served to the
    next caller with the same inputs.
    """
    from delineation.delineator_identity import delineator_identity, differing_fields
    from delineation.errors import DelineatorRefusal
    from delineation.openecg_pin import is_openecg, pin_is_verified, require_verified
    from ecgpipeline.portable_paths import full_digest
    from symptom_detection.delineation_cache import SignalDelineationCache, get_cache
    from symptom_detection.delineation_runtime import get_delineator
    from symptom_detection.signal_eval import fill_delineation, load_signal, resolve_signal_path

    delineator_block = manifest.get("delineator") if isinstance(manifest.get("delineator"), dict) else {}
    provenance = delineator_block.get("provenance") if isinstance(delineator_block.get("provenance"), dict) else {}
    frozen = delineator_identity(manifest)
    package_version = str(frozen.get("package_version") or delineator_block.get("package_version") or "")
    openecg_actual = None
    live = None
    if is_openecg(strategy):
        checksum = str(delineator_block.get("model_checksum") or provenance.get("model_sha256") or "")
        if not checksum.strip() or not pin_is_verified(provenance if isinstance(provenance, dict) else None):
            return Delineated(kind="refusal", early={
                "status": "incomplete",
                "incomplete": True,
                "reason": "OpenECG provenance is not verified",
                "strategy": strategy,
                "status_name": "unverified",
                "usage": dict(_NO_USAGE),
            })
        try:
            live = require_verified(strategy)
        except DelineatorRefusal as exc:
            return Delineated(kind="refusal", early={
                "status": "incomplete",
                "incomplete": True,
                "reason": exc.reason,
                "strategy": strategy,
                "status_name": exc.status,
                "usage": dict(_NO_USAGE),
            })
        mismatched = differing_fields(live, frozen)
        if not str(delineator_block.get("pin_sha") or "").strip():
            mismatched = [name for name in mismatched if name != "pin_sha"]
        if not str(delineator_block.get("cpu_class") or "").strip():
            session_fields = {
                "onnxruntime_version",
                "graph_optimization_level",
                "thread_count",
                "cpu_class",
                "cpu_class_scheme",
                "neurokit2_version",
                "scipy_version",
                "adapter_revision",
            }
            mismatched = [name for name in mismatched if name not in session_fields]
        if mismatched:
            names = ", ".join(mismatched)
            return Delineated(kind="refusal", early={
                "status": "incomplete",
                "incomplete": True,
                "reason": f"delineator identity does not match ({names})",
                "strategy": strategy,
                "differing_fields": mismatched,
                "usage": dict(_NO_USAGE),
            })
        openecg_actual = dict(provenance)
        package_version = str(live["package_version"])
    try:
        loaded = load_signal(signal_id, signal_root, uploaded_root)
        channels = {str(lead): values for lead, values in dict(getattr(loaded, "signal", {}) or {}).items()}
        n_samples = int(next(iter(channels.values())).shape[-1]) if channels else 0
        _kind, source_path = resolve_signal_path(signal_id, signal_root, uploaded_root)
        delineator, selected = get_delineator(strategy)
        expert_arm = strategy in GROUND_TRUTH_DELINEATORS
        if expert_arm:
            if expert_block is None or keyed_expert_hash != expert_hash:
                raise ExpertFiducialsError(LABELS_CHANGED_REASON)
            from app.evaluation_job import _label_path

            label_now = _label_path(signal_id, signal_root, uploaded_root)
            if label_now is None or expert_fiducials(label_now.parent)[1] != keyed_expert_hash:
                raise ExpertFiducialsError(LABELS_CHANGED_REASON)
        technical = full_digest({
            "waveform": str(waveform),
            "fs": fs,
            "lead_order": list(leads),
            **({"expert_fiducial_hash": str(expert_hash or "")} if expert_arm else {}),
            "delineator_identity": {
                name: frozen.get(name, "")
                for name in (
                    "strategy",
                    "package_version",
                    "model_sha256",
                    "pin_sha",
                    "onnxruntime_version",
                    "graph_optimization_level",
                    "thread_count",
                    "cpu_class",
                    "cpu_class_scheme",
                    "neurokit2_version",
                    "scipy_version",
                    "numpy_version",
                    "adapter_revision",
                )
            },
        })
        reused = False
        state_key = (technical, selected, BEAT_POLICY, str(frozen.get("digest") or ""))
        if fresh_cache:
            cache = states.get(state_key) if states is not None else None
            reused = cache is not None
            if cache is None:
                cache = SignalDelineationCache(n_samples=n_samples)
            persist = False
        else:
            cache = get_cache(
                signal_id,
                selected,
                content_hash=technical,
                n_samples=n_samples,
                identity_digest=str(frozen.get("digest") or ""),
                ground_truth_block=expert_block if expert_arm else None,
            )
            persist = True
        window_hit = reused or not cache.uncovered(0, n_samples)
        if not reused:
            fill_delineation(
                cache=cache,
                delineator=delineator,
                selected_strategy=selected,
                loaded_signal=loaded,
                full_channels=channels,
                start=0,
                end=n_samples,
                n_samples=n_samples,
                fs=fs,
                source_path=source_path,
                signal_id=signal_id,
                persist=persist,
                include_expert_locator=expert_arm,
                content_hash=technical,
                expert_block=expert_block if expert_arm else None,
            )
            if fresh_cache and states is not None:
                states[state_key] = cache
    except ExpertFiducialsError as exc:
        return Delineated(kind="expert_fiducials", error=exc, early={
            "status": "incomplete",
            "incomplete": True,
            "reason": str(exc),
            "strategy": strategy,
            "usage": dict(_NO_USAGE),
        })
    except DelineatorRefusal as exc:
        return Delineated(kind="refusal", error=exc, early={
            "status": "incomplete",
            "incomplete": True,
            "reason": exc.reason,
            "strategy": exc.strategy or strategy,
            "status_name": exc.status,
            "usage": dict(_NO_USAGE),
        })
    except Exception as exc:
        return Delineated(kind="error", error=exc, early={
            "status": "incomplete",
            "incomplete": True,
            "reason": f"DelineatorInferenceError: {exc}",
            "strategy": strategy,
            "fs": fs,
            "lead_order": leads,
            "waveform_digest": str(waveform),
            "usage": dict(_NO_USAGE),
        })
    return Delineated(
        cache=cache,
        package_version=package_version,
        openecg_actual=openecg_actual,
        live=live,
        frozen=frozen,
        signal_id=signal_id,
        waveform=str(waveform),
        fs=fs,
        leads=tuple(leads),
        n_samples=n_samples,
        channels=channels,
        window_cache_hit=window_hit,
    )


def wrap_delineation_output(
    delineated: Delineated,
    manifest: Mapping[str, Any],
    strategy: str,
) -> dict[str, Any]:
    """The stage output of a filled cache: coverage and stamp refusals, else the artifact."""
    from symptom_detection.delineation_selection import artifact_from_cache
    from symptom_detection.signal_eval import signal_looks_nonflat
    from delineation.openecg_pin import is_openecg

    cache = delineated.cache
    leads = list(delineated.leads)
    fs = delineated.fs
    waveform = delineated.waveform
    n_samples = delineated.n_samples
    channels = delineated.channels
    openecg_actual = delineated.openecg_actual
    live = delineated.live
    frozen = delineated.frozen or {}
    package_version = delineated.package_version
    uncovered = cache.uncovered(0, n_samples) if n_samples else []
    if uncovered and signal_looks_nonflat(channels, 0, n_samples):
        return {
            "status": "incomplete",
            "incomplete": True,
            "reason": str(getattr(cache, "inference_reason", "") or "") or "delineator left a non-flat span uncovered",
            "strategy": strategy,
            "fs": fs,
            "lead_order": leads,
            "waveform_digest": waveform,
            "coverage": [list(pair) for pair in cache.covered_ranges],
            "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
        }
    if is_openecg(strategy) and str(getattr(cache, "stamped_strategy", "") or "") != "OpenEcg":
        return {
            "status": "incomplete",
            "incomplete": True,
            "reason": "OpenECG used-strategy stamp is missing or is a fallback",
            "strategy": strategy,
            "used_strategy": str(getattr(cache, "stamped_strategy", "") or ""),
            "fs": fs,
            "lead_order": leads,
            "waveform_digest": waveform,
            "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
        }
    recorded = dict(manifest.get("delineator") or {})
    if package_version:
        recorded["package_version"] = package_version
    used_name = str(getattr(cache, "stamped_strategy", "") or strategy)
    recorded["used_strategy"] = used_name
    if openecg_actual is not None:
        recorded["provenance"] = dict(openecg_actual)
        recorded["model_sha256"] = openecg_actual["model_sha256"]
    body = artifact_from_cache(cache)
    artifact_beats = body.get("beats") if isinstance(body.get("beats"), list) else []
    fallback = ""
    if artifact_beats and isinstance(artifact_beats[0], dict):
        fallback = str(artifact_beats[0].get("baseline_fallback") or "")
    body.update({
        "strategy": strategy,
        "used_strategy": used_name,
        "fs": fs,
        "lead_order": leads,
        "waveform_digest": waveform,
        "package_version": package_version,
        "beat_count": len(artifact_beats),
        "signal_id": delineated.signal_id,
        "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
        "delineator_identity": dict(live) if isinstance(live, dict) else dict(frozen),
    })
    if openecg_actual is not None:
        body["provenance"] = dict(openecg_actual)
        body["confound"] = {
            "baseline_fallback": fallback,
            "beat_count": len(artifact_beats),
        }
    if str(body.get("delineation_status") or "") == "no_qrs":
        body["status"] = "not_evaluable"
        return body
    body["status"] = "complete"
    return body
