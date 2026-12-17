"""Content hashes for recordings, knowledge bases, and cache keys.

``record_hash`` follows STA-268 design §6.2: everything an evaluation reads for
one record, with blanks stored as null. Whitespace, key order and ignored
label.json keys do not change the hash because callers pass parsed ground truth.

``compute_kb_hash`` is STA-268 §6.8: ``kb1:`` + 16 hex chars of
sha256(graph_sha256 + scripts_hash + kb_uid).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ecgpipeline.canonical_json import canonical_json

SIGNAL_HASH_PREFIX = "sh1:"
RECORD_HASH_PREFIX = "rh1:"
KB_HASH_PREFIX = "kb1:"
KEY_HASH_PREFIX = "ck1:"
CONTEXT_HASH_PREFIX = "ch1:"
DOCUMENTS_HASH_PREFIX = "dh1:"
NODES_HASH_PREFIX = "pn1:"
DELINEATION_KEY_PREFIX = "dk1:"
LABELS_HASH_PREFIX = "lb1:"
# STA-359 / STA-368: included in every delineation key so cached fiducials
# from before the shared order check or OpenECG QRS-fragment merge are not reused.
FIDUCIAL_ORDER_VERSION = "3"
# STA-364: QRS-anchored segmentation. Layer 0 so delineation and evaluation
# caches read one string. Old keys omit it and are not read.
BEAT_POLICY = "qrs-anchor-1"
# Stamped on the cleaned signal and the beat IR when no lead has an R peak.
# Consumers treat this as non-evaluable. It is not a scored empty finding.
NO_QRS_STATUS = "no_qrs"
# STA-268 §6.2 / §6.8: 16 hex characters after the prefix.
_SHORT_HASH_HEX_CHARS = 16
_RECORD_HASH_HEX_CHARS = _SHORT_HASH_HEX_CHARS

_SIGNAL_HASH_MEMO: dict[tuple[str, int, int], str] = {}
_PATH_HASH_MEMO: dict[tuple[str, int, int, str], str] = {}


def signal_content_hash(npy_path: str | Path) -> str:
    """Return ``sh1:`` + sha256 of the file bytes, memoized on path, size, mtime_ns.

    Delineation and rule keys include this hash. Rewriting a waveform
    (STA-363 LUDB digital/1000 mV) changes the bytes, so old fiducials and
    rule snapshots miss without a global cache-version bump.
    """
    path = Path(npy_path)
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    cached = _SIGNAL_HASH_MEMO.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    value = f"{SIGNAL_HASH_PREFIX}{digest}"
    _SIGNAL_HASH_MEMO[key] = value
    return value


def record_hash(
    signal_hash: str,
    ground_truth: object,
    metadata_row: Mapping[str, Any] | None,
    context_text: str | None,
) -> str:
    """Return ``rh1:`` + 16 hex chars of the canonical record payload."""
    payload = {
        "signal": signal_hash,
        "ground_truth": _canonical_ground_truth(ground_truth),
        "metadata": _canonical_metadata(metadata_row),
        "context": _context_digest(context_text),
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return f"{RECORD_HASH_PREFIX}{digest[:_RECORD_HASH_HEX_CHARS]}"


def _canonical_ground_truth(ground_truth: object) -> Any:
    as_canonical = getattr(ground_truth, "as_canonical", None)
    if callable(as_canonical):
        return as_canonical()
    if isinstance(ground_truth, Mapping):
        return dict(ground_truth)
    return ground_truth


def _canonical_metadata(row: Mapping[str, Any] | None) -> dict[str, Any]:
    if not row:
        return {}
    out: dict[str, Any] = {}
    for key, value in row.items():
        out[str(key)] = None if _is_blank(value) else value
    return out


def _is_blank(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def _context_digest(context_text: str | None) -> str | None:
    if context_text is None:
        return None
    return hashlib.sha256(context_text.encode("utf-8")).hexdigest()


def sha256_text(value: str | bytes) -> str:
    data = value if isinstance(value, bytes) else str(value).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def short_digest(payload: Any, prefix: str) -> str:
    """``prefix`` + first 16 hex chars of sha256(canonical_json(payload))."""
    digest = sha256_text(canonical_json(payload))
    return f"{prefix}{digest[:_SHORT_HASH_HEX_CHARS]}"


def agent_labels_digest(view: Mapping[str, Any] | None, *, append_only: bool = False) -> str:
    """``lb1:`` digest of the label view an agent is shown (STA-395).

    ``view`` is ``AGENT_LABEL_KEYS`` intersected with label.json. An append-only
    recording grows, so its ``n_samples`` is not part of the digest. The result
    is never blank: an empty view hashes like any other.
    """
    payload = {str(key): value for key, value in dict(view or {}).items()}
    if append_only:
        payload.pop("n_samples", None)
    return short_digest(payload, LABELS_HASH_PREFIX)


def graph_content_sha256(graph: Any) -> str:
    """``graph_sha256`` of a loaded graph: sha256 of canonical_json of its nodes and edges.

    ``app.kb_identity.graph_sha256`` is this digest of a graph file. Scorers that
    hold a loaded graph, not a path, call this one.
    """
    nodes = []
    for node_id, data in graph.nodes(data=True):
        nodes.append((str(node_id), {str(k): v for k, v in dict(data).items()}))
    nodes.sort(key=lambda item: item[0])
    edges = []
    for source, target, data in graph.edges(data=True):
        edges.append((str(source), str(target), {str(k): v for k, v in dict(data).items()}))
    edges.sort(key=lambda item: (item[0], item[1], canonical_json(item[2])))
    return sha256_text(canonical_json({"nodes": nodes, "edges": edges}))


_NO_SCRIPTS_HASH = hashlib.sha256(b"").hexdigest()


def compute_kb_hash(graph_sha256: str, scripts_hash: str, kb_uid: str, selection_hash: str) -> str:
    """``kb1:`` + sha256(graph_sha256 + scripts_hash + kb_uid + selection_hash)[:16].

    ``selection_hash`` is the hash of the source selection the KB was built from.
    A KB that was not built from a selection passes the empty string.
    """
    # A KB without ECG scripts has scripts_hash sha256(b""), but contributes nothing to the
    # material: this keeps every existing scriptless kb_hash (and the demo fixtures pinned to
    # one) unchanged. ``symptom_detection.ecg_scripts.NO_SCRIPTS_HASH`` is the same value.
    scripts_part = "" if scripts_hash == _NO_SCRIPTS_HASH else scripts_hash
    material = f"{graph_sha256}{scripts_part}{kb_uid}{selection_hash}"
    return f"{KB_HASH_PREFIX}{sha256_text(material)[:_SHORT_HASH_HEX_CHARS]}"


def key_filename(key: str, suffix: str) -> str:
    """Disk file name for a cache key. ``:`` is illegal in Windows paths, so it becomes ``_``."""
    return f"{str(key).replace(':', '_')}{suffix}"


def key_disk_path(folder: "Path", key: str, suffix: str) -> "Path":
    """``folder/<key>suffix`` with a Windows-safe name; still reads an older ``ck1:`` file if one exists."""
    path = folder / key_filename(key, suffix)
    if not path.exists() and ":" in str(key):
        legacy = folder / f"{key}{suffix}"
        try:
            if legacy.exists():
                return legacy
        except (OSError, ValueError):
            pass
    return path


def cache_key_hash(payload: Mapping[str, Any]) -> str:
    """Stable disk-key hash of a cache's declared inputs."""
    return short_digest(dict(payload), KEY_HASH_PREFIX)


def context_content_hash(
    documents: Sequence[Mapping[str, Any]] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Hash of patient-values context: documents_for_signal plus metadata, no annotations."""
    docs = [
        {"name": str(item.get("name") or ""), "text": str(item.get("text") or "")}
        for item in (documents or [])
        if isinstance(item, Mapping)
    ]
    meta = dict(metadata or {})
    return short_digest({"documents": docs, "metadata": meta}, CONTEXT_HASH_PREFIX)


def documents_content_hash(documents: Sequence[Mapping[str, Any]] | None) -> str:
    """Hash of every document a reasoning session may read, including annotations."""
    docs = [
        {
            "name": str(item.get("name") or ""),
            "link": str(item.get("link") or ""),
            "text": str(item.get("text") or ""),
            "source": str(item.get("source") or ""),
        }
        for item in (documents or [])
        if isinstance(item, Mapping)
    ]
    return short_digest(docs, DOCUMENTS_HASH_PREFIX)


def patient_nodes_hash(nodes: Sequence[Mapping[str, Any]] | None) -> str:
    """Hash of the canonical leaf Patient-node list shown to the assignment model."""
    rows = [dict(item) for item in (nodes or []) if isinstance(item, Mapping)]
    rows.sort(key=lambda item: str(item.get("node_name") or ""))
    return short_digest(rows, NODES_HASH_PREFIX)


LOADING_PREFIX = "ld1:"
LOADING_NONE = LOADING_PREFIX + "none"


def loading_digest(fields: Mapping[str, Any] | None) -> str:
    """``ld1:`` digest of how a recording is read: sampling rate and lead order.

    ``fields`` is what ``signal_loading_fields`` returns for a label.json. No
    readable label is ``ld1:none``, so the key still resolves.
    """
    if not isinstance(fields, Mapping):
        return LOADING_NONE
    try:
        fs = int(fields["fs"])
        lead_order = [str(item) for item in fields["lead_order"]]
    except (KeyError, TypeError, ValueError):
        return LOADING_NONE
    return short_digest({"fs": fs, "lead_order": lead_order}, LOADING_PREFIX)


def delineation_key_payload(
    signal_content: str,
    strategy: str,
    *,
    loading: str,
    ground_truth_hash: str | None = None,
    identity_digest: str | None = None,
) -> dict[str, Any]:
    """The one assembly of the delineation key fields (layer 1).

    ``loading`` is required. Leaving it out is a TypeError and a blank or
    non-``ld1:`` value is rejected, so no caller can key on the waveform alone.
    """
    token = str(loading or "")
    if not token.startswith(LOADING_PREFIX):
        raise ValueError("delineation key needs a loading digest (ld1:...)")
    payload: dict[str, Any] = {
        "signal_content": str(signal_content or ""),
        "strategy": str(strategy or ""),
        "fiducial_order": FIDUCIAL_ORDER_VERSION,
        "beat_policy": BEAT_POLICY,
        "loading": token,
    }
    if ground_truth_hash:
        payload["ground_truth_hash"] = str(ground_truth_hash)
    if identity_digest:
        payload["identity_digest"] = str(identity_digest)
    return payload


def delineation_key_hash(
    signal_content: str,
    strategy: str,
    ground_truth_hash: str | None = None,
    identity_digest: str | None = None,
    *,
    loading: str,
) -> str:
    return short_digest(
        delineation_key_payload(
            signal_content,
            strategy,
            loading=loading,
            ground_truth_hash=ground_truth_hash,
            identity_digest=identity_digest,
        ),
        DELINEATION_KEY_PREFIX,
    )


# STA-291: the one set of delineator names that replay expert fiducials from
# label.json. Every es2 manifest says ``GroundTruthLudb``; ``ground_truth`` is the
# older app-side name. Gates elsewhere import this set instead of comparing names.
GROUND_TRUTH_DELINEATORS = frozenset({"ground_truth", "GroundTruthLudb"})


def expert_delineation_block(label: Any) -> dict[str, Any]:
    """The label.json ``delineation`` block the expert delineator consumes.

    A non-object label, a missing key, ``null`` and a list all read as ``{}``,
    so the key hashes exactly what ``GroundTruthLudb`` replays.
    """
    if not isinstance(label, Mapping):
        return {}
    block = label.get("delineation")
    return block if isinstance(block, dict) else {}


def ground_truth_delineation_hash(block: Any) -> str:
    """Hash of a label.json ``delineation`` block (expert delineators only)."""
    return short_digest(block if isinstance(block, dict) else {}, "gt1:")


def memoized_file_hash(path: str | Path, *, kind: str, factory) -> str:
    """Memoize ``factory(path)`` on resolved path, size, and mtime_ns."""
    target = Path(path)
    stat = target.stat()
    key = (str(target.resolve()), stat.st_size, stat.st_mtime_ns, kind)
    cached = _PATH_HASH_MEMO.get(key)
    if cached is not None:
        return cached
    value = str(factory(target))
    _PATH_HASH_MEMO[key] = value
    return value


def prompt_version_token(version_name: str) -> str:
    """Agent prompt version as stored in paid-cache keys: the version name."""
    return str(version_name or "").strip() or "unknown"
