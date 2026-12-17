"""ECG-rule snapshots for one patient, knowledge base, signal, and delineation strategy.

Files live at
``data/generated/rule_cache/<kb key>/<patient>/<strategy>/<kind>/<dataset>/<name>.pkl``.
Delineation stays in its own cache, keyed only by signal and strategy. One rule
file holds every slot calculated for that quadruple. Snapshots are keyed by
slot index. A read never deletes the file. Accept deletes every strategy file
when the patient values or the graph file changed. A file from an older cache
version is a miss and the next save replaces it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import pickle
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

from symptom_detection.analysis_window import merge_ranges
from symptom_detection.cache_input_versions import kb_dir, kb_id, kb_id_from_record
from symptom_detection.delineation_cache import (
    SignalDelineationCache,
    disk_path as delineation_disk_path,
    identity_digest_for,
    is_unknown_identity,
)
from symptom_detection.signal_catalog import decode_signal_id, encode_signal_id
from symptom_detection.paths import BACKEND_ROOT
from ecgpipeline.content_hash import key_disk_path
from ecgpipeline.atomic_io import cache_write, read_bytes_locked, read_text_locked, write_pickle_atomic

CACHE_DIR = BACKEND_ROOT / "data" / "generated" / "rule_cache"
# Bump when the on-disk key changes (V14: STA-421 past-end J+offset beats are dropped).
RULE_CACHE_VERSION = 14
CACHE_NAME = "rule_snapshots"
CACHE_INPUTS = frozenset({
    "signal_context",
    "kb_hash",
    "scripts_hash",
    "patient_id",
    "signal_id",
    "delineation_strategy",
    "values_snapshot",
})

RULE_MEM: Dict[Tuple[str, str, str, str], "RuleCacheEntry"] = {}

_SOURCE_FOR: Callable[..., Any] | None = None
_RULE_KEY_HASH: Callable[..., Any] | None = None
_BUILD_RULE_INPUTS: Callable[..., Any] | None = None
_DELINEATION_KEY_FOR: Callable[..., Any] | None = None
_KB_HASH_FOR: Callable[..., Any] | None = None


def set_source_for(resolver: Callable[..., Any] | None = None) -> None:
    """Bind the signal-source resolver used when forming a delineation path.

    Default is explicit ``None``. App-layer callers pass
    ``app.signal_sources.source_for``.
    """
    global _SOURCE_FOR
    _SOURCE_FOR = resolver


def bind_app_layer(
    *,
    rule_key_hash: Callable[..., Any] | None = None,
    build_rule_inputs: Callable[..., Any] | None = None,
    delineation_key_for: Callable[..., Any] | None = None,
    kb_hash_for: Callable[..., Any] | None = None,
) -> None:
    """Bind app-layer cache-key helpers. Omit a name to leave its previous binding."""
    global _RULE_KEY_HASH
    global _BUILD_RULE_INPUTS
    global _DELINEATION_KEY_FOR
    global _KB_HASH_FOR
    if rule_key_hash is not None:
        _RULE_KEY_HASH = rule_key_hash
    if build_rule_inputs is not None:
        _BUILD_RULE_INPUTS = build_rule_inputs
    if delineation_key_for is not None:
        _DELINEATION_KEY_FOR = delineation_key_for
    if kb_hash_for is not None:
        _KB_HASH_FOR = kb_hash_for


def _require(resolver: Callable[..., Any] | None, name: str) -> Callable[..., Any]:
    if resolver is None:
        raise TypeError(f"{name} resolver is required")
    return resolver


def _bound_source_for() -> Callable[..., Any]:
    return _require(_SOURCE_FOR, "source_for")


def _bound_rule_key_hash() -> Callable[..., Any]:
    return _require(_RULE_KEY_HASH, "rule_key_hash")


def _bound_build_rule_inputs() -> Callable[..., Any]:
    return _require(_BUILD_RULE_INPUTS, "build_rule_inputs")


def _bound_delineation_key_for() -> Callable[..., Any]:
    return _require(_DELINEATION_KEY_FOR, "delineation_key_for")


def _bound_kb_hash_for() -> Callable[..., Any]:
    return _require(_KB_HASH_FOR, "kb_hash_for")


def safe_component(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(value))
    return cleaned.strip("_") or "unknown"


def run_key_from_graph_path(graph_relative_path: str) -> str:
    """Directory name for this graph path. Same as ``kb_dir`` in cache_input_versions."""
    return kb_dir(graph_relative_path)


def kb_id_from_graph_path(graph_relative_path: str) -> str:
    """KB id for this graph path. Same as ``kb_id`` in cache_input_versions."""
    return kb_id(graph_relative_path)


def kb_id_from_payload(payload: dict[str, Any] | None) -> str | None:
    """KB id stored on a cache file. Same as ``kb_id_from_record`` in cache_input_versions."""
    return kb_id_from_record(payload)


def patient_values_key(values: dict[str, Any] | None) -> str:
    """Stable identity of the Patient-node values used for one evaluation."""
    if not values:
        return ""
    normalized = {
        str(key): value
        for key, value in values.items()
        if value is not None and str(key).strip()
    }
    if not normalized:
        return ""
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _rule_key(
    signal_id: str,
    graph_path: str,
    strategy: str,
    scripts_hash: str,
    values_key: str,
    identity_digest: str | None = None,
) -> str:
    from symptom_detection.ecg_script_sandbox import ecg_scripts_rule_fields
    from symptom_detection.kleene_logic import RULE_LOGIC_VERSION

    payload = {
        "values_key": str(values_key or ""),
        "kb_hash": _bound_kb_hash_for()(graph_path),
        "scripts_hash": str(scripts_hash or ""),
        "delineation_key": _bound_delineation_key_for()(signal_id, strategy, identity_digest),
        "strategy": str(strategy or ""),
        "rule_logic_version": str(RULE_LOGIC_VERSION),
    }
    payload.update(ecg_scripts_rule_fields(scripts_hash))
    return _bound_rule_key_hash()(payload)


def disk_path(signal_id: str, run_key: str, patient_id: str = "", strategy: str = "", *, key: str = "") -> Path:
    if key:
        return key_disk_path(CACHE_DIR, key, ".pkl")
    kind, dataset, name = decode_signal_id(signal_id)
    return (
        CACHE_DIR
        / safe_component(run_key)
        / safe_component(patient_id)
        / safe_component(strategy)
        / kind
        / dataset
        / f"{name}.pkl"
    )


def _legacy_disk_path(signal_id: str, patient_id: str, strategy: str) -> Path:
    """Pre-KB-key layout: ``<patient>/<strategy>/<kind>/<dataset>/<name>.pkl``."""
    kind, dataset, name = decode_signal_id(signal_id)
    return (
        CACHE_DIR
        / safe_component(patient_id)
        / safe_component(strategy)
        / kind
        / dataset
        / f"{name}.pkl"
    )


@dataclass
class GraphRuleStore:
    """Per-graph rule snapshots keyed by slot index."""

    graph_path: str = ""
    graph_mtime: float = 0.0
    covered_ranges: List[Tuple[int, int]] = field(default_factory=list)
    snapshots: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def lookup(self, slot_index: int) -> Dict[str, Any] | None:
        snap = self.snapshots.get(str(int(slot_index)))
        return snap if isinstance(snap, dict) else None

    def store(
        self,
        slot_index: int,
        rules: Dict[str, Any],
        window_start: int,
        window_end: int,
        r_peaks: Sequence[int],
    ) -> None:
        index = int(slot_index)
        self.snapshots[str(index)] = {
            "rules": rules,
            "slot_index": index,
            "start_sample": int(window_start),
            "end_sample": int(window_end),
            "r_peaks": [int(peak) for peak in r_peaks],
        }
        self.covered_ranges = merge_ranges(
            [*self.covered_ranges, (int(window_start), int(window_end))]
        )

    def drop_slot(self, slot_index: int) -> None:
        """Forget a slot snapshot so the next evaluation recomputes it."""
        self.snapshots.pop(str(int(slot_index)), None)
        self.covered_ranges = merge_ranges(
            [
                (int(snap.get("start_sample") or 0), int(snap.get("end_sample") or 0))
                for snap in self.snapshots.values()
                if isinstance(snap, dict)
            ]
        )


@dataclass
class RuleCacheEntry:
    store: GraphRuleStore
    delineation_path: str = ""
    referenced_r_peaks: List[int] = field(default_factory=list)
    source_mtime: float = 0.0
    n_samples: int = 0
    cache_version: int = RULE_CACHE_VERSION
    scripts_hash: str = ""
    patient_id: str = ""
    patient_values_key: str = ""
    strategy: str = ""
    identity_digest: str = ""
    # False when this object must not be written over the file on disk.
    persist: bool = True

    def remember_peaks(self, r_peaks: Iterable[int]) -> None:
        known = set(self.referenced_r_peaks)
        for peak in r_peaks:
            known.add(int(peak))
        self.referenced_r_peaks = sorted(known)


def _mem_key(signal_id: str, run_key: str, patient_id: str, strategy: str) -> Tuple[str, str, str, str]:
    return (
        str(signal_id),
        safe_component(run_key),
        safe_component(patient_id),
        safe_component(strategy),
    )


def _empty_entry(
    signal_id: str,
    graph_relative_path: str,
    graph_mtime: float,
    delineation: SignalDelineationCache | None,
    strategy: str,
    scripts_hash: str,
    patient_id: str,
    patient_values_key: str,
    identity_digest: str = "",
) -> RuleCacheEntry:
    return RuleCacheEntry(
        store=GraphRuleStore(
            graph_path=str(graph_relative_path),
            graph_mtime=float(graph_mtime),
        ),
        delineation_path=str(delineation_disk_path(signal_id, strategy, source_for=_bound_source_for())),
        referenced_r_peaks=[],
        source_mtime=float(delineation.source_mtime) if delineation else 0.0,
        n_samples=int(delineation.n_samples) if delineation else 0,
        cache_version=RULE_CACHE_VERSION,
        scripts_hash=str(scripts_hash or ""),
        patient_id=safe_component(patient_id),
        patient_values_key=str(patient_values_key or ""),
        strategy=safe_component(strategy),
        identity_digest=str(identity_digest or ""),
        persist=True,
    )


def _entry_matches(entry: RuleCacheEntry | None, patient_values_key: str) -> bool:
    """Identity is the cache version and the patient values.

    Sample count and file mtime are not part of the key. A growing
    append-only recording must not wipe windows already stored here.
    """
    if entry is None:
        return False
    if getattr(entry, "cache_version", 0) != RULE_CACHE_VERSION:
        return False
    return str(getattr(entry, "patient_values_key", "") or "") == str(patient_values_key or "")


def _read_rule_payload(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = pickle.loads(read_bytes_locked(path))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _entry_from_rule_payload(
    payload: dict[str, Any],
    patient_id: str,
    strategy: str,
) -> RuleCacheEntry:
    snapshots_raw = payload.get("snapshots") or {}
    snapshots: Dict[str, Dict[str, Any]] = {}
    if isinstance(snapshots_raw, dict):
        for key, snap in snapshots_raw.items():
            if isinstance(snap, dict):
                snapshots[str(key)] = snap
    store = GraphRuleStore(
        graph_path=str(payload.get("graph_path") or ""),
        graph_mtime=float(payload.get("graph_mtime") or 0),
        covered_ranges=[(int(a), int(b)) for a, b in payload.get("covered_ranges") or []],
        snapshots=snapshots,
    )
    peaks = [int(item) for item in payload.get("referenced_r_peaks") or []]
    return RuleCacheEntry(
        store=store,
        delineation_path=str(payload.get("delineation_path") or ""),
        referenced_r_peaks=peaks,
        source_mtime=float(payload.get("source_mtime") or 0),
        n_samples=int(payload.get("n_samples") or 0),
        cache_version=int(payload.get("cache_version") or 0),
        scripts_hash=str(payload.get("scripts_hash") or ""),
        patient_id=safe_component(patient_id),
        patient_values_key=str(payload.get("patient_values_key") or ""),
        strategy=safe_component(strategy),
        identity_digest=str(payload.get("identity_digest") or ""),
        persist=True,
    )


def _load_disk(signal_id: str, run_key: str, patient_id: str, strategy: str) -> RuleCacheEntry | None:
    payload = _read_rule_payload(disk_path(signal_id, run_key, patient_id, strategy))
    if payload is not None:
        return _entry_from_rule_payload(payload, patient_id, strategy)
    payload = _read_rule_payload(_legacy_disk_path(signal_id, patient_id, strategy))
    if payload is None:
        return None
    attributed = kb_id_from_record(payload)
    if attributed is None or attributed != str(run_key):
        return None
    return _entry_from_rule_payload(payload, patient_id, strategy)


def save_rule_cache(signal_id: str, run_key: str, entry: RuleCacheEntry) -> None:
    if not getattr(entry, "persist", True):
        return
    from symptom_detection.cache_input_versions import write_if_current

    ident = _bound_kb_hash_for()(entry.store.graph_path)

    def _write() -> None:
        _save_rule_cache(signal_id, run_key, entry)

    write_if_current(CACHE_INPUTS, _write, kb_hash=ident)


def _save_rule_cache(signal_id: str, run_key: str, entry: RuleCacheEntry) -> None:
    patient_id = safe_component(getattr(entry, "patient_id", "") or "")
    strategy = safe_component(getattr(entry, "strategy", "") or "")
    scripts = str(getattr(entry, "scripts_hash", "") or "")
    values_key = str(getattr(entry, "patient_values_key", "") or "")
    graph_path = entry.store.graph_path
    ident = _bound_kb_hash_for()(graph_path)
    digest = str(getattr(entry, "identity_digest", "") or "")
    if is_unknown_identity(digest):
        return
    inputs = _bound_build_rule_inputs()(
        values_key=values_key,
        kb_hash=ident,
        scripts_hash=scripts,
        delineation_key=_bound_delineation_key_for()(signal_id, strategy, digest),
        strategy=strategy,
    )
    key = _rule_key(signal_id, graph_path, strategy, scripts, values_key, digest)
    path = disk_path(signal_id, run_key, patient_id, strategy, key=key)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "delineation_path": entry.delineation_path,
        "referenced_r_peaks": list(entry.referenced_r_peaks),
        "source_mtime": entry.source_mtime,
        "n_samples": entry.n_samples,
        "cache_version": int(getattr(entry, "cache_version", RULE_CACHE_VERSION) or RULE_CACHE_VERSION),
        "scripts_hash": scripts,
        "patient_values_key": values_key,
        "kb_id": kb_id(graph_path) or str(run_key or ""),
        "kb_hash": ident,
        "graph_path": graph_path,
        "graph_mtime": float(entry.store.graph_mtime),
        "covered_ranges": list(entry.store.covered_ranges),
        "snapshots": entry.store.snapshots,
        "inputs": inputs,
        "signal_id": signal_id,
        "identity_digest": digest,
        "legacy": False,
    }
    cache_write("rule_cache", lambda: write_pickle_atomic(path, payload))
    entry.patient_id = patient_id
    entry.strategy = strategy
    RULE_MEM[_mem_key(signal_id, key, patient_id, strategy)] = entry
    if run_key:
        RULE_MEM[_mem_key(signal_id, run_key, patient_id, strategy)] = entry


def get_rule_cache(
    signal_id: str,
    graph_relative_path: str,
    graph_mtime: float,
    delineation: SignalDelineationCache | None,
    strategy: str,
    scripts_hash: str = "",
    patient_id: str = "",
    patient_values_key: str = "",
    *,
    append_only: bool = False,
    identity_digest: str | None = None,
) -> RuleCacheEntry:
    """Return the strategy file. A mismatch yields an empty object and leaves the file in place.

    ``append_only`` updates the stored sample stamp when the recording grew
    and leaves every snapshot in place. It never replaces a populated file
    with an empty one.
    """
    run_key = kb_dir(graph_relative_path)
    patient = safe_component(patient_id)
    values_key = str(patient_values_key or "")
    if is_unknown_identity(identity_digest):
        missed = _empty_entry(
            signal_id,
            graph_relative_path,
            graph_mtime,
            delineation,
            strategy,
            scripts_hash,
            patient,
            values_key,
        )
        missed.persist = False
        return missed
    resolved = identity_digest_for(strategy, identity_digest)
    content_key = _rule_key(
        signal_id, graph_relative_path, strategy, scripts_hash, values_key, resolved
    )
    key = _mem_key(signal_id, content_key, patient, strategy)
    entry = RULE_MEM.get(key)
    if entry is None:
        loaded = _read_rule_payload(disk_path(signal_id, run_key, patient, strategy, key=content_key))
        if loaded is not None:
            entry = _entry_from_rule_payload(loaded, patient, strategy)
    # Legacy path-keyed files are never served for a new content key.
    if entry is not None and int(getattr(entry, "cache_version", 0) or 0) != RULE_CACHE_VERSION:
        entry = None
    if _entry_matches(entry, values_key):
        assert entry is not None
        entry.patient_id = patient
        entry.strategy = safe_component(strategy)
        # A pickle from before the field existed stores "". Resaving must use
        # the digest this lookup already resolved, or the write is orphaned.
        entry.identity_digest = resolved
        entry.persist = True
        if append_only and delineation is not None and int(delineation.n_samples) >= int(entry.n_samples):
            entry.n_samples = int(delineation.n_samples)
            entry.source_mtime = float(delineation.source_mtime)
        RULE_MEM[key] = entry
        return entry
    fresh = _empty_entry(
        signal_id,
        graph_relative_path,
        graph_mtime,
        delineation,
        strategy,
        scripts_hash,
        patient,
        values_key,
        resolved,
    )
    if entry is None:
        RULE_MEM[key] = fresh
        return fresh
    fresh.persist = False
    return fresh


def stored_stamp_differs(
    signal_id: str,
    graph_relative_path: str,
    patient_id: str,
    graph_mtime: float,
    scripts_hash: str,
) -> bool:
    """Removed: freshness is the content-hash key. Always a miss-or-hit by key."""
    del signal_id, graph_relative_path, patient_id, graph_mtime, scripts_hash
    return False


def clear_rule_cache() -> None:
    RULE_MEM.clear()


def _signal_id_from_rule_path(path: Path) -> str | None:
    kind = path.parent.parent.name
    dataset = path.parent.name
    name = path.stem
    if name.endswith("_reasoning") or kind not in {"builtin", "uploaded"}:
        return None
    return encode_signal_id(kind, dataset, name)


def cached_signal_ids() -> set[str]:
    """Signal ids with an in-memory or on-disk rule pickle."""
    ids = {str(key[0]) for key in RULE_MEM}
    if CACHE_DIR.exists():
        for path in CACHE_DIR.glob("*/*/*/*/*/*.pkl"):
            signal_id = _signal_id_from_rule_path(path)
            if signal_id:
                ids.add(signal_id)
        for path in CACHE_DIR.glob("*.pkl"):
            payload = _read_rule_payload(path)
            if isinstance(payload, dict) and payload.get("signal_id"):
                ids.add(str(payload["signal_id"]))
    return ids


def list_rule_cache_signals(graph_relative_path: str, patient_id: str) -> list[str]:
    """Signal ids with a rule pickle for this knowledge base and patient."""
    run_key = kb_dir(graph_relative_path)
    patient = safe_component(patient_id)
    ident = _bound_kb_hash_for()(graph_relative_path)
    found: set[str] = set()
    root = CACHE_DIR / run_key / patient
    if root.is_dir():
        for path in root.glob("*/*/*/*.pkl"):
            signal_id = _signal_id_from_rule_path(path)
            if signal_id:
                found.add(signal_id)
    if CACHE_DIR.is_dir():
        for path in CACHE_DIR.glob("*.pkl"):
            payload = _read_rule_payload(path)
            if not isinstance(payload, dict):
                continue
            if ident and str(payload.get("kb_hash") or "") not in {"", ident}:
                continue
            recording = str(payload.get("signal_id") or "")
            if recording:
                found.add(recording)
    for (signal_id, key, pid, _strategy), entry in RULE_MEM.items():
        if pid == patient and entry.store.snapshots:
            found.add(str(signal_id))
    return sorted(found)


def delete_rule_cache(signal_id: str, graph_relative_path: str, patient_id: str) -> int:
    """Drop every delineation-strategy file for one patient, knowledge base, and signal."""
    run_key = kb_dir(graph_relative_path)
    patient = safe_component(patient_id)
    kind, dataset, name = decode_signal_id(signal_id)
    ident = _bound_kb_hash_for()(graph_relative_path)
    removed = 0
    root = CACHE_DIR / run_key / patient
    if root.is_dir():
        for path in root.glob(f"*/{kind}/{dataset}/{name}.pkl"):
            try:
                path.unlink()
                removed += 1
            except OSError:
                continue
    if CACHE_DIR.is_dir():
        for path in CACHE_DIR.glob("*.pkl"):
            payload = _read_rule_payload(path)
            if not isinstance(payload, dict):
                continue
            if str(payload.get("signal_id") or "") != str(signal_id):
                continue
            stored_hash = str(payload.get("kb_hash") or "")
            stored_patient = safe_component(str(payload.get("patient_id") or payload.get("patient") or patient))
            if stored_patient and stored_patient != patient:
                continue
            if stored_hash and ident and stored_hash != ident:
                continue
            try:
                path.unlink()
                removed += 1
            except OSError:
                continue
    stale_keys = [
        key for key in RULE_MEM
        if key[0] == str(signal_id) and key[2] == patient
    ]
    for key in stale_keys:
        RULE_MEM.pop(key, None)
    return removed


def delete_rule_files(signal_id: str, patient_id: str = "") -> int:
    kind, dataset, name = decode_signal_id(signal_id)
    patient = safe_component(patient_id) if str(patient_id or "").strip() else "*"
    removed = 0
    if CACHE_DIR.exists():
        for path in CACHE_DIR.glob(f"*/{patient}/*/{kind}/{dataset}/{name}.pkl"):
            try:
                path.unlink()
                removed += 1
            except OSError:
                continue
        for path in CACHE_DIR.glob("*.pkl"):
            payload = _read_rule_payload(path)
            if not isinstance(payload, dict):
                continue
            if str(payload.get("signal_id") or "") != str(signal_id):
                continue
            stored_patient = safe_component(
                str(payload.get("patient_id") or payload.get("patient") or "")
            )
            if patient != "*" and stored_patient and stored_patient != patient:
                continue
            try:
                path.unlink()
                removed += 1
            except OSError:
                continue
    keys = [
        key for key in RULE_MEM
        if key[0] == str(signal_id) and (patient == "*" or key[2] == patient)
    ]
    for key in keys:
        RULE_MEM.pop(key, None)
    return removed


def clear_for_signal_context(patient_id: str, signal_id: str) -> int:
    return delete_rule_files(signal_id, patient_id)


def _file_count(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(1 for item in path.rglob("*") if item.is_file())


def clear_for_kb(graph_path: str = "", kb_hash: str = "", *, dry_run: bool = False) -> int:
    """Drop rule snapshots for this KB hash. Legacy files with no KB hash stay."""
    ident = str(kb_hash or "").strip() or _bound_kb_hash_for()(graph_path)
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
        stale = [key for key in RULE_MEM if key[1] == folder or key[1] == ident]
        for key in stale:
            RULE_MEM.pop(key, None)
    if CACHE_DIR.is_dir():
        for path in list(CACHE_DIR.glob("*.pkl")) + list(CACHE_DIR.glob("*/*/*/*/*.pkl")) + list(
            CACHE_DIR.glob("*/*/*/*/*/*.pkl")
        ):
            payload = _read_rule_payload(path)
            if not isinstance(payload, dict):
                continue
            stored_hash = str(payload.get("kb_hash") or "")
            attributed = kb_id_from_record(payload)
            if stored_hash:
                if stored_hash != ident:
                    continue
            elif attributed is None or (folder_name and attributed != folder_name and attributed != ident):
                continue
            removed += 1
            if not dry_run:
                try:
                    path.unlink()
                except OSError:
                    continue
    return removed
