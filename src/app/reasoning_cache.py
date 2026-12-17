"""Per-signal reasoning overlay and Diagnosis Reasoning history.

Pickles and JSON logs live at
``data/generated/reasoning_cache/<run_key>/<kind>/<dataset>/<name>_reasoning.pkl``.
The run trace is the ``.jsonl`` sibling of that file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import pickle
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from symptom_detection.cache_input_versions import kb_dir, kb_id, kb_id_from_record
from symptom_detection.delineation_cache import SignalDelineationCache, disk_path as delineation_disk_path
from app.signal_sources import source_for
from symptom_detection.rule_cache import safe_component
from symptom_detection.signal_catalog import decode_signal_id
from ecgpipeline.paths import GENERATED_ROOT
from ecgpipeline.content_hash import key_disk_path
from ecgpipeline.atomic_io import cache_write, read_bytes_locked, read_text_locked, write_pickle_atomic, write_text_atomic

run_key_from_graph_path = kb_dir

CACHE_DIR = GENERATED_ROOT / "reasoning_cache"
# V2 stored completed runs as sessions. V3 adds ``labels_digest`` to every
# reasoning key (STA-395). An older file is a miss.
REASONING_CACHE_VERSION = 3
# Every version bump names the issues that caused it. The batch ships as one 2→3 bump.
REASONING_CACHE_BUMPS: dict[int, tuple[str, ...]] = {3: ("STA-395", "STA-422", "STA-423", "STA-424")}
CACHE_NAME = "reasoning_results"
CACHE_INPUTS = frozenset({
    "signal_context",
    "kb_hash",
    "signal_content",
    "reasoning_documents",
    "patient_id",
    "signal_id",
    "delineation_strategy",
    "values_snapshot",
})
_MEM: Dict[Tuple[str, str], "ReasoningCacheEntry"] = {}


def disk_path(signal_id: str, run_key: str, *, key: str = "") -> Path:
    if key:
        return key_disk_path(CACHE_DIR, key, ".pkl")
    kind, dataset, name = decode_signal_id(signal_id)
    return CACHE_DIR / safe_component(run_key) / kind / dataset / f"{name}_reasoning.pkl"


def log_path(signal_id: str, run_key: str) -> Path:
    return disk_path(signal_id, run_key).with_suffix(".json")


def reasoning_cache_identity(agent: str | None = None, strategy: str | None = None) -> tuple[str, str]:
    """The (agent, strategy) a reasoning result is stored and read under.

    Agent: the explicit name, else the stored preference, else V10
    (``resolve_case_session_reasoning_agent``). Strategy: the explicit name,
    else the default delineator (``resolve_strategy_name``). Every reader uses
    this, so the file a run writes is the file the viewer reads.
    """
    from app.reasoning_service import resolve_case_session_reasoning_agent
    from symptom_detection.delineation_runtime import resolve_strategy_name

    return resolve_case_session_reasoning_agent(agent), resolve_strategy_name(strategy)


def sidecar_path_for(
    signal_id: str,
    graph_path: str,
    *,
    run_key: str = "",
    agent_version: str,
    strategy: str,
) -> Path:
    """JSON sidecar next to the content-hash pickle for this reasoning key."""
    key = _content_key(signal_id, graph_path, agent_version=agent_version, strategy=strategy)
    folder = str(run_key or kb_dir(graph_path) or "")
    return disk_path(signal_id, folder, key=key).with_suffix(".json")


@dataclass
class DiagnosisReasoning:
    active_r_peaks: List[int] = field(default_factory=list)
    motivations: List[dict[str, Any]] = field(default_factory=list)
    action: str = ""
    # True/False when the diagnosis is recording-scoped and has no beat peaks.
    # None means activity still follows active_r_peaks.
    recording_active: bool | None = None


@dataclass
class RuleReasoning:
    active_r_peaks: List[int] = field(default_factory=list)
    motivations: List[dict[str, Any]] = field(default_factory=list)
    # Scalar override for a recording-scoped rule. None leaves the math value.
    value: bool | None = None


@dataclass
class ReasoningCacheEntry:
    order: List[str] = field(default_factory=list)
    diagnoses: Dict[str, DiagnosisReasoning] = field(default_factory=dict)
    rules: Dict[str, RuleReasoning] = field(default_factory=dict)
    covered_r_peaks: List[int] = field(default_factory=list)
    delineation_path: str = ""
    graph_mtime: float = 0.0
    source_mtime: float = 0.0
    n_samples: int = 0
    applied: str = "math"
    math_snapshot: dict = field(default_factory=dict)
    math_values: dict = field(default_factory=dict)
    corrected_values: dict = field(default_factory=dict)
    log: dict = field(default_factory=dict)
    sessions: List[dict] = field(default_factory=list)
    graph_path: str = ""
    signal_id: str = ""
    agent_version: str = ""
    inputs: dict = field(default_factory=dict)
    legacy: bool = False

    def uncovered(self, window_peaks: Iterable[int]) -> List[int]:
        known = set(int(p) for p in self.covered_r_peaks)
        return [int(p) for p in window_peaks if int(p) not in known]

    def remember_peaks(self, peaks: Iterable[int]) -> None:
        known = set(int(p) for p in self.covered_r_peaks)
        for peak in peaks:
            known.add(int(peak))
        self.covered_r_peaks = sorted(known)


def _mem_key(signal_id: str, content_key: str) -> Tuple[str, str]:
    return (str(signal_id), str(content_key))


def _reasoning_inputs(
    signal_id: str,
    graph_path: str,
    *,
    agent_version: str,
    strategy: str,
) -> dict[str, str]:
    from symptom_detection.cache_input_versions import patient_id_from_signal
    from app.cache_keys import IncompleteCacheInputs, build_reasoning_inputs
    from app.cache_resolve import (
        annotation_documents_for,
        delineation_key_for,
        kb_hash_for,
        labels_digest_for,
        patient_documents_for,
        reasoning_model_id,
        reasoning_prompt_version,
        signal_content_for,
    )
    from app.patient_assignment_cache import _inputs_for, patient_values_key_hash

    version = str(agent_version or "").strip()
    if not version:
        raise IncompleteCacheInputs("reasoning cache inputs need the run's agent")
    patient = patient_id_from_signal(signal_id)
    try:
        pv_inputs = _inputs_for(graph_path, patient, signal_id)
        values_key = patient_values_key_hash(pv_inputs)
    except Exception:
        values_key = ""
    if not values_key:
        from ecgpipeline.content_hash import cache_key_hash as _key_hash

        values_key = _key_hash({"patient_values": "empty"})
    hashed = str(kb_hash_for(graph_path) or "").strip()
    if not hashed:
        import hashlib

        hashed = "kb1:" + hashlib.sha256(str(graph_path or "unknown").encode("utf-8")).hexdigest()[:16]
    prompt_version = reasoning_prompt_version(version)
    from reasoning.turn_loop import config_flag, load_package_config

    if config_flag(load_package_config(version), "mapped_context_only"):
        from reasoning.mapped_context import cache_view, v10_key_inputs

        scope_id = ""
        artifact: dict[str, Any] | None = None
        try:
            from app.mapping_service import artifact_for_signal

            loaded_artifact = artifact_for_signal(
                signal_id,
                patient_id=str(patient or ""),
                graph_path=str(graph_path or ""),
            )
            if isinstance(loaded_artifact, dict):
                artifact = loaded_artifact
                scope_id = str(artifact.get("scope_id") or "")
        except Exception:
            scope_id = ""
            artifact = None
        values, items, block = cache_view(
            signal_id,
            graph_path,
            scope_id=scope_id,
            artifact=artifact,
        )
        return _with_script_flag(
            v10_key_inputs(
                values=values,
                items=items,
                clinician_block=block,
                kb_hash=hashed,
                model_id=reasoning_model_id() or "diagnosis_reasoning",
                prompt_version=prompt_version,
                signal_content=signal_content_for(signal_id),
                delineation_key=delineation_key_for(signal_id, strategy),
                strategy=str(strategy or ""),
                rules_key=_rules_key_for(signal_id, graph_path, strategy, values_key),
                labels_digest=labels_digest_for(signal_id),
            ),
            graph_path,
        )
    return _with_script_flag(
        build_reasoning_inputs(
            signal_content=signal_content_for(signal_id),
            documents=patient_documents_for(signal_id),
            annotations=annotation_documents_for(signal_id),
            kb_hash=hashed,
            model_id=reasoning_model_id() or "diagnosis_reasoning",
            prompt_version=prompt_version,
            delineation_key=delineation_key_for(signal_id, strategy),
            values_key=values_key,
            rules_key=_rules_key_for(signal_id, graph_path, strategy, values_key),
            labels_digest=labels_digest_for(signal_id),
        ),
        graph_path,
    )


def _with_script_flag(payload: dict[str, str], graph_path: str) -> dict[str, str]:
    """Attach the off token. It is not a reasoning-key field, so the on hash is unchanged."""
    from pathlib import Path

    from symptom_detection.ecg_script_sandbox import ecg_scripts_rule_fields
    from symptom_detection.signal_eval import scripts_hash_for_graph

    payload.update(ecg_scripts_rule_fields(scripts_hash_for_graph(Path(graph_path))))
    return payload


def _rules_key_for(signal_id: str, graph_path: str, strategy: str, values_key: str) -> str:
    """Rules-cache key carried by the V9 and V10 reasoning keys."""
    from pathlib import Path

    from app.cache_keys import build_rule_inputs, rule_key_hash
    from app.cache_resolve import delineation_key_for, kb_hash_for
    from symptom_detection.signal_eval import scripts_hash_for_graph

    return rule_key_hash(
        build_rule_inputs(
            values_key=values_key,
            kb_hash=str(kb_hash_for(graph_path) or ""),
            scripts_hash=scripts_hash_for_graph(Path(graph_path)),
            delineation_key=delineation_key_for(signal_id, strategy),
            strategy=str(strategy or ""),
        )
    )


def current_reasoning_inputs(signal_id: str, graph_path: str, *, agent_version: str, strategy: str) -> dict[str, str]:
    """The inputs a result for this (agent, strategy) is keyed by right now."""
    return _reasoning_inputs(signal_id, graph_path, agent_version=agent_version, strategy=strategy)


def _content_key(
    signal_id: str,
    graph_path: str,
    *,
    agent_version: str,
    strategy: str,
) -> str:
    from app.cache_keys import reasoning_key_hash

    return reasoning_key_hash(
        _reasoning_inputs(signal_id, graph_path, agent_version=agent_version, strategy=strategy)
    )


def _entry_for_content_key(signal_id: str, content_key: str) -> ReasoningCacheEntry | None:
    payload = _read_reasoning_pickle(disk_path(signal_id, "", key=content_key))
    if payload is None or int(payload.get("cache_version") or 0) != REASONING_CACHE_VERSION:
        return None
    json_log = _read_json_log(disk_path(signal_id, "", key=content_key).with_suffix(".json"))
    return _entry_or_none(payload, json_log)


def is_usable(
    entry: ReasoningCacheEntry | None,
    delineation: SignalDelineationCache | None,
    graph_mtime: float = 0.0,
) -> bool:
    del graph_mtime  # freshness is the content-hash key (STA-277)
    if entry is None or delineation is None:
        return False
    if not entry.diagnoses and not entry.order and not entry.log and not entry.rules:
        return False
    have = set(delineation.all_r_peaks())
    return all(int(peak) in have for peak in entry.covered_r_peaks)


def _read_json_log(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(read_text_locked(path))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _entry_from_payload(payload: dict[str, Any], json_log: dict[str, Any] | None = None) -> ReasoningCacheEntry:
    diagnoses: Dict[str, DiagnosisReasoning] = {}
    raw = payload.get("diagnoses") or {}
    if isinstance(raw, dict):
        for name, item in raw.items():
            if not isinstance(item, dict):
                continue
            raw_recording = item.get("recording_active")
            diagnoses[str(name)] = DiagnosisReasoning(
                active_r_peaks=[int(p) for p in item.get("active_r_peaks") or []],
                motivations=list(item.get("motivations") or []),
                action=str(item.get("action") or ""),
                recording_active=raw_recording if isinstance(raw_recording, bool) else None,
            )
    rules: Dict[str, RuleReasoning] = {}
    raw_rules = payload.get("rules") or {}
    if isinstance(raw_rules, dict):
        for name, item in raw_rules.items():
            if not isinstance(item, dict):
                continue
            raw_value = item.get("value")
            rules[str(name)] = RuleReasoning(
                active_r_peaks=[int(p) for p in item.get("active_r_peaks") or []],
                motivations=list(item.get("motivations") or []),
                value=raw_value if isinstance(raw_value, bool) else None,
            )
    log = dict(payload.get("log") or {})
    sidecar = json_log or {}
    if sidecar:
        if not log:
            log = dict(sidecar)
        elif sidecar.get("events") and not log.get("events"):
            log["events"] = list(sidecar.get("events") or [])
        if "report" in log or "report" in sidecar:
            stored = log.get("report")
            sidecar_report = sidecar.get("report")
            if isinstance(stored, list):
                log["report"] = stored
            elif isinstance(sidecar_report, list):
                log["report"] = sidecar_report
            else:
                log["report"] = []
    raw_sessions = payload.get("sessions") or []
    sessions = [item for item in raw_sessions if isinstance(item, dict)] if isinstance(raw_sessions, list) else []
    raw_inputs = payload.get("inputs") if isinstance(payload.get("inputs"), dict) else {}
    agent_version = str(payload.get("agent_version") or "")
    if not agent_version:
        # The one place an agent may be filled in, and only for an older-version
        # pickle. A current-version pickle without an agent is refused.
        if int(payload.get("cache_version") or 0) == REASONING_CACHE_VERSION:
            raise ValueError("reasoning pickle has no agent_version")
        agent_version = "V8"
    return ReasoningCacheEntry(
        order=[str(n) for n in payload.get("order") or []],
        diagnoses=diagnoses,
        rules=rules,
        covered_r_peaks=[int(p) for p in payload.get("covered_r_peaks") or payload.get("referenced_r_peaks") or []],
        delineation_path=str(payload.get("delineation_path") or ""),
        graph_mtime=float(payload.get("graph_mtime") or 0),
        source_mtime=float(payload.get("source_mtime") or 0),
        n_samples=int(payload.get("n_samples") or 0),
        applied=str(payload.get("applied") or "math"),
        math_snapshot=dict(payload.get("math_snapshot") or {}),
        math_values=dict(payload.get("math_values") or {}),
        corrected_values=dict(payload.get("corrected_values") or {}),
        log=log,
        sessions=sessions,
        graph_path=str(payload.get("graph_path") or ""),
        signal_id=str(payload.get("signal_id") or ""),
        agent_version=agent_version,
        inputs=dict(raw_inputs),
    )


def _read_reasoning_pickle(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        loaded = pickle.loads(read_bytes_locked(path))
    except Exception:
        return None
    return loaded if isinstance(loaded, dict) else None


def save_reasoning_cache(signal_id: str, run_key: str, entry: ReasoningCacheEntry) -> None:
    from symptom_detection.cache_input_versions import write_if_current
    from app.cache_resolve import kb_hash_for

    graph_path = str(getattr(entry, "graph_path", "") or "")
    ident = kb_hash_for(graph_path) if graph_path else ""

    def _write() -> None:
        _save_reasoning_cache(signal_id, run_key, entry)

    write_if_current(CACHE_INPUTS, _write, kb_hash=ident)


def _complete_by_shape(inputs: dict[str, Any]) -> dict[str, str]:
    """The key fields for this entry's shape, or ``IncompleteCacheInputs``.

    V10 entries carry ``V10_REASONING_KEY_FIELDS`` plus ``mapped_context_only``.
    Every other agent carries ``APP_REASONING_INPUT_FIELDS``.
    """
    from app.cache_keys import IncompleteCacheInputs, require_complete_inputs
    from evaluation.plan import V10_REASONING_KEY_FIELDS

    if str(inputs.get("mapped_context_only") or "").lower() == "true":
        # A V10 rendering may be empty (no values, no clinician block); the digest may not.
        if not str(inputs.get("labels_digest") or "").strip():
            raise IncompleteCacheInputs("reasoning_results cache write missing inputs: labels_digest")
        payload = {field: str(inputs.get(field) or "") for field in V10_REASONING_KEY_FIELDS}
        payload["mapped_context_only"] = "true"
        return payload
    return require_complete_inputs(CACHE_NAME, inputs)


def _save_reasoning_cache(signal_id: str, run_key: str, entry: ReasoningCacheEntry) -> None:
    """Save by shape and never rebuild inputs: the file key is the key of ``entry.inputs``."""
    from symptom_detection.cache_input_versions import kb_id
    from app.cache_keys import IncompleteCacheInputs, reasoning_key_hash
    from app.cache_resolve import kb_hash_for, signal_sample_count_for

    graph_path = str(getattr(entry, "graph_path", "") or "")
    agent_version = str(getattr(entry, "agent_version", "") or "").strip()
    if not agent_version:
        raise IncompleteCacheInputs("reasoning cache write needs the run's agent")
    if not entry.inputs:
        raise IncompleteCacheInputs("reasoning cache write needs the inputs the entry was read or built with")
    flag = str(entry.inputs.get("ecg_scripts") or "")
    built = _complete_by_shape(dict(entry.inputs))
    if flag:
        built["ecg_scripts"] = flag
    entry.inputs = built
    # The report saw this much of the recording. A later, shorter file misses.
    current_samples = signal_sample_count_for(signal_id)
    if current_samples:
        entry.n_samples = int(current_samples)
    ident = str(built.get("kb_hash") or "") or kb_hash_for(graph_path)
    key = reasoning_key_hash(built)
    path = disk_path(signal_id, run_key, key=key)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kb_id": kb_id(graph_path) or str(run_key or ""),
        "kb_hash": ident,
        "graph_path": graph_path,
        "signal_id": signal_id,
        "agent_version": agent_version,
        "inputs": built,
        "legacy": False,
        "delineation_path": entry.delineation_path,
        "cache_version": REASONING_CACHE_VERSION,
        "covered_r_peaks": list(entry.covered_r_peaks),
        "graph_mtime": entry.graph_mtime,
        "source_mtime": entry.source_mtime,
        "n_samples": entry.n_samples,
        "order": list(entry.order),
        "diagnoses": {
            name: {
                "active_r_peaks": list(item.active_r_peaks),
                "motivations": list(item.motivations),
                "action": item.action,
                "recording_active": item.recording_active,
            }
            for name, item in entry.diagnoses.items()
        },
        "rules": {
            name: {
                "active_r_peaks": list(item.active_r_peaks),
                "motivations": list(item.motivations),
                "value": item.value,
            }
            for name, item in (entry.rules or {}).items()
        },
        "applied": entry.applied,
        "math_snapshot": dict(entry.math_snapshot or {}),
        "math_values": dict(entry.math_values or {}),
        "corrected_values": dict(entry.corrected_values or {}),
        "log": dict(entry.log or {}),
        "sessions": [dict(item) for item in (entry.sessions or []) if isinstance(item, dict)],
    }
    cache_write("reasoning_cache", lambda: write_pickle_atomic(path, payload))
    if entry.log:
        json_path = path.with_suffix(".json")
        log_text = json.dumps(entry.log, indent=2, ensure_ascii=False) + "\n"
        cache_write("reasoning_cache log", lambda: write_text_atomic(json_path, log_text))
    _MEM[_mem_key(signal_id, key)] = entry


@dataclass
class _Current:
    """What a stored entry must match to be served now (one source for both readers)."""

    inputs: dict[str, str]
    content_key: str
    n_samples: int
    agent_version: str


def _current_state(
    signal_id: str,
    graph_path: str,
    *,
    agent_version: str,
    strategy: str,
    fallback_n_samples: int = 0,
) -> _Current:
    """Current keys and sample count for one (agent, strategy), taken once for both readers."""
    from app.cache_keys import reasoning_key_hash
    from app.cache_resolve import signal_sample_count_for

    inputs = _reasoning_inputs(signal_id, graph_path, agent_version=agent_version, strategy=strategy)
    key = reasoning_key_hash(_complete_by_shape(inputs))
    n_samples = signal_sample_count_for(signal_id) or int(fallback_n_samples or 0)
    return _Current(inputs=inputs, content_key=key, n_samples=int(n_samples), agent_version=str(agent_version))


def _fresh(candidate: ReasoningCacheEntry | None, current: _Current) -> bool:
    """The one freshness check for every candidate either reader considers.

    A candidate is served when its delineation key, its rules key (or scripts
    switch), its ``labels_digest`` and its sample count still match. A stored
    entry without ``labels_digest`` is rejected, and so is one saved for a
    longer recording than the current one.
    """
    if candidate is None:
        return False
    stored_inputs = candidate.inputs or {}
    current_inputs = current.inputs
    stored = str(stored_inputs.get("delineation_key") or "")
    if not stored or stored != str(current_inputs.get("delineation_key") or ""):
        candidate.legacy = True
        return False
    stored_labels = str(stored_inputs.get("labels_digest") or "")
    if not stored_labels or stored_labels != str(current_inputs.get("labels_digest") or ""):
        candidate.legacy = True
        return False
    if current.n_samples and int(candidate.n_samples or 0) > int(current.n_samples):
        candidate.legacy = True
        return False
    stored_rules = str(stored_inputs.get("rules_key") or "")
    current_rules = str(current_inputs.get("rules_key") or "")
    # A patient-value edit changes rules_key while scripts stay on.
    # That fallback still serves. Reject only the scripts switch:
    # the lookup is off, or the stored token and the current token differ.
    if stored_rules and current_rules and stored_rules != current_rules:
        from symptom_detection.ecg_script_sandbox import scripts_enabled

        stored_flag = str(stored_inputs.get("ecg_scripts") or "")
        current_flag = str(current_inputs.get("ecg_scripts") or "")
        if not scripts_enabled() or stored_flag != current_flag:
            candidate.legacy = True
            return False
    candidate.legacy = False
    return True


# The inputs an edit may change while the stored report still serves (STA-423 D5).
# V8/V9/V2: patient values, the rules key and the annotations. V10: the rendered
# values, the clinician block and the rules key. Everything else must match.
_FALLBACK_EXEMPT_APP = frozenset({"values_key", "rules_key", "annotations_hash"})
_FALLBACK_EXEMPT_V10 = frozenset({"values_rendered", "clinician_block", "rules_key"})


def _fallback_matches(stored: dict[str, Any], current: dict[str, Any]) -> bool:
    from app.cache_keys import APP_REASONING_INPUT_FIELDS
    from evaluation.plan import V10_REASONING_KEY_FIELDS

    v10 = str(current.get("mapped_context_only") or "").lower() == "true"
    if v10 != (str(stored.get("mapped_context_only") or "").lower() == "true"):
        return False
    fields = V10_REASONING_KEY_FIELDS if v10 else APP_REASONING_INPUT_FIELDS
    exempt = _FALLBACK_EXEMPT_V10 if v10 else _FALLBACK_EXEMPT_APP
    for field in fields:
        if field in exempt:
            continue
        if field not in stored or str(stored.get(field)) != str(current.get(field)):
            return False
    return True


def _entry_or_none(payload: dict[str, Any], json_log: dict[str, Any] | None = None) -> ReasoningCacheEntry | None:
    try:
        return _entry_from_payload(payload, json_log)
    except ValueError:
        return None


def _content_hash_entries(signal_id: str, run_key: str) -> list[ReasoningCacheEntry]:
    """Every content-hash pickle for this signal and KB folder, newest first."""
    if not CACHE_DIR.is_dir():
        return []
    wanted = str(run_key or "")
    recording = str(signal_id or "")
    matches: list[tuple[float, Path, dict[str, Any]]] = []
    for path in CACHE_DIR.glob("*.pkl"):
        payload = _read_reasoning_pickle(path)
        if not isinstance(payload, dict):
            continue
        if str(payload.get("signal_id") or "") != recording:
            continue
        attributed = kb_id_from_record(payload) or str(payload.get("kb_id") or "")
        graph = str(payload.get("graph_path") or "")
        if wanted and attributed not in {"", wanted} and kb_dir(graph) != wanted:
            continue
        if int(payload.get("cache_version") or 0) != REASONING_CACHE_VERSION:
            continue
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        matches.append((mtime, path, payload))
    matches.sort(key=lambda item: item[0], reverse=True)
    entries = [_entry_or_none(payload, _read_json_log(path.with_suffix(".json"))) for _m, path, payload in matches]
    return [entry for entry in entries if entry is not None]


def _fresh_entry(
    signal_id: str,
    graph_path: str,
    current: _Current,
) -> ReasoningCacheEntry | None:
    """The exact-key entry, else the narrow fallback. No run-key alias, no other agent.

    A rejected memory entry is evicted so a later read does not find it again.
    """
    exact = _mem_key(signal_id, current.content_key)
    cached = _MEM.get(exact)
    if cached is not None:
        if _fresh(cached, current):
            return cached
        _MEM.pop(exact, None)
    on_disk = _entry_for_content_key(signal_id, current.content_key)
    if _fresh(on_disk, current):
        return on_disk
    for candidate in _content_hash_entries(signal_id, kb_dir(graph_path)):
        if candidate.agent_version != current.agent_version:
            continue
        if not _fallback_matches(candidate.inputs or {}, current.inputs):
            continue
        if _fresh(candidate, current):
            return candidate
    return None


def load_exact_entry(
    signal_id: str,
    graph_path: str,
    *,
    agent_version: str,
    strategy: str,
) -> ReasoningCacheEntry | None:
    """The entry stored under exactly this (agent, strategy) key, or None. No fallback."""
    current = _current_state(signal_id, graph_path, agent_version=agent_version, strategy=strategy)
    cached = _MEM.get(_mem_key(signal_id, current.content_key))
    if cached is not None:
        return cached
    return _entry_for_content_key(signal_id, current.content_key)


def get_reasoning_cache(
    signal_id: str,
    graph_relative_path: str,
    graph_mtime: float,
    delineation: SignalDelineationCache | None,
    strategy: str,
    agent_version: str,
) -> ReasoningCacheEntry:
    version = str(agent_version or "").strip()
    current = _current_state(
        signal_id,
        graph_relative_path,
        agent_version=version,
        strategy=strategy,
        fallback_n_samples=int(delineation.n_samples) if delineation else 0,
    )
    mem = _mem_key(signal_id, current.content_key)
    entry = _fresh_entry(signal_id, graph_relative_path, current)
    if entry is None:
        entry = ReasoningCacheEntry(
            delineation_path=str(delineation_disk_path(signal_id, strategy, source_for=source_for)),
            graph_mtime=float(graph_mtime),
            source_mtime=float(delineation.source_mtime) if delineation else 0.0,
            n_samples=int(delineation.n_samples) if delineation else 0,
        )
    entry.graph_path = graph_relative_path
    entry.signal_id = signal_id
    entry.agent_version = version
    entry.legacy = False
    entry.inputs = current.inputs
    _MEM[mem] = entry
    return entry


def load_reasoning_log(
    signal_id: str,
    graph_relative_path: str,
    delineation_strategy: str | None = None,
    agent_version: str | None = None,
) -> dict[str, Any] | None:
    """Saved report log, served only when ``_fresh`` accepts it (same rule as the overlay).

    The agent and strategy come from ``reasoning_cache_identity``: the explicit
    value, else the preference or the default. Only that agent's result is shown.
    """
    try:
        agent, strategy = reasoning_cache_identity(agent_version, delineation_strategy)
        current = _current_state(signal_id, graph_relative_path, agent_version=agent, strategy=strategy)
    except Exception:
        return None
    entry = _fresh_entry(signal_id, graph_relative_path, current)
    if entry is None:
        return None
    log = dict(entry.log or {})
    return log or None


def clear_reasoning_cache() -> None:
    _MEM.clear()


def _unlink_reasoning_pair(path: Path) -> int:
    removed = 0
    for target in (path, path.with_suffix(".json"), path.with_suffix(".jsonl")):
        if not target.is_file():
            continue
        try:
            target.unlink()
            if target.suffix == ".pkl":
                removed += 1
        except OSError:
            continue
    return removed


def delete_reasoning_files(signal_id: str) -> int:
    kind, dataset, name = decode_signal_id(signal_id)
    removed = 0
    pattern = f"*/{kind}/{dataset}/{name}_reasoning.pkl"
    if CACHE_DIR.exists():
        for path in CACHE_DIR.glob(pattern):
            removed += _unlink_reasoning_pair(path)
        for path in CACHE_DIR.glob("*.pkl"):
            payload = _read_reasoning_pickle(path)
            if isinstance(payload, dict) and str(payload.get("signal_id") or "") == str(signal_id):
                removed += _unlink_reasoning_pair(path)
    keys = [key for key in _MEM if key[0] == str(signal_id)]
    for key in keys:
        _MEM.pop(key, None)
    return removed


def reasoning_run_dirs_for_signal(signal_id: str) -> list[Path]:
    """The record folder and its ``-run-*`` siblings for one recording."""
    from app.tree_delete import hidden_part
    from reasoning.paths import REASONING_RUNS_ROOT

    kind, dataset, name = decode_signal_id(signal_id)
    if not REASONING_RUNS_ROOT.exists():
        return []
    root = REASONING_RUNS_ROOT
    paths = list(root.glob(f"*/{kind}/{dataset}/{name}"))
    paths.extend(root.glob(f"*/{kind}/{dataset}/{name}-run-*"))
    seen: set[Path] = set()
    found: list[Path] = []
    for path in paths:
        if path in seen or not path.is_dir() or hidden_part(path):
            continue
        seen.add(path)
        found.append(path)
    return found


def delete_reasoning_run_dirs(signal_id: str, *, background: bool = False) -> int:
    """Drop Diagnosis Reasoning run folders (reports included) for this recording.

    A running run refuses the delete (user) or leaves a marker (background).
    The record folder and its ``-run-*`` siblings are checked together, then
    renamed together, so a busy sibling does not leave the finished folder in trash.
    """
    from app.tree_delete import RUN_BUSY_DETAIL, retire_trees
    from reasoning.paths import REASONING_RUNS_ROOT

    folders = reasoning_run_dirs_for_signal(signal_id)
    if not folders:
        return 0
    return retire_trees(
        folders,
        trash_root=REASONING_RUNS_ROOT,
        background=background,
        busy_detail=RUN_BUSY_DETAIL,
    )


def clear_for_signal_context(patient_id: str, signal_id: str) -> int:
    del patient_id
    return delete_reasoning_files(signal_id) + delete_reasoning_run_dirs(signal_id)


def _file_count(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(1 for item in path.rglob("*") if item.is_file())


def clear_for_kb(graph_path: str = "", kb_hash: str = "", *, dry_run: bool = False) -> int:
    """Drop reasoning results keyed by this KB hash. Legacy files with no hash stay."""
    from app.cache_resolve import kb_hash_for

    ident = str(kb_hash or "").strip() or kb_hash_for(graph_path)
    folder_name = kb_id(graph_path) if graph_path else ident
    if not ident and not folder_name:
        return 0
    folder = safe_component(kb_dir(graph_path) if graph_path else ident)
    removed = 0
    keyed = CACHE_DIR / folder
    if keyed.is_dir():
        removed += _file_count(keyed)
        if not dry_run:
            shutil.rmtree(keyed, ignore_errors=True)
    if not dry_run:
        stale = [
            key
            for key, held in _MEM.items()
            if kb_dir(str(held.graph_path or "")) == folder
            or str((held.inputs or {}).get("kb_hash") or "") == ident
        ]
        for key in stale:
            _MEM.pop(key, None)
    if CACHE_DIR.is_dir():
        nested = list(CACHE_DIR.glob("*/*/*_reasoning.pkl"))
        nested.extend(CACHE_DIR.glob("*.pkl"))
        for path in nested:
            payload = _read_reasoning_pickle(path)
            if not isinstance(payload, dict):
                continue
            stored_hash = str(payload.get("kb_hash") or "")
            attributed = kb_id_from_record(payload)
            if stored_hash:
                if stored_hash != ident:
                    continue
            elif attributed is None or (folder_name and attributed != folder_name and attributed != ident):
                continue
            if dry_run:
                removed += 1
            else:
                removed += _unlink_reasoning_pair(path)
    from reasoning.paths import REASONING_RUNS_ROOT

    from app.tree_delete import retire_trees

    run_root = REASONING_RUNS_ROOT / folder
    hashed = REASONING_RUNS_ROOT / "".join(
        ch if ch.isalnum() or ch in "-_" else "_" for ch in ident
    ) if ident else None
    targets: list[Path] = []
    if run_root.is_dir():
        removed += _file_count(run_root)
        targets.append(run_root)
    if hashed is not None and hashed.is_dir() and hashed != run_root:
        removed += _file_count(hashed)
        targets.append(hashed)
    if targets and not dry_run:
        retire_trees(targets, trash_root=REASONING_RUNS_ROOT, background=False)
    return removed
