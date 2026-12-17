"""Resolve signal content, documents, and KB hash for cache keys."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from app.cache_keys import agent_prompt_version, connection_model_id
from ecgpipeline.content_hash import patient_nodes_hash as hash_nodes


def signal_content_for(signal_id: str) -> str:
    try:
        from app.signal_sources import source_for
        from ecgpipeline.signal_ids import parse_signal_id

        sid = parse_signal_id(signal_id)
        return str(source_for(sid).content_hash(sid) or "")
    except Exception:
        return "sh1:" + hashlib.sha256(str(signal_id or "").encode("utf-8")).hexdigest()


def labels_digest_for(signal_id: str, signal_root: Path | None = None, uploaded_root: Path | None = None) -> str:
    """``labels_digest`` of the recording's current label view (STA-395). Never blank."""
    from app.config import settings
    from symptom_detection.signal_eval import agent_labels_digest_for

    return agent_labels_digest_for(
        signal_id,
        signal_root or settings.signal_root_resolved,
        uploaded_root or settings.uploaded_signal_root_resolved,
    )


def signal_sample_count_for(signal_id: str) -> int:
    """Samples in the recording now, or 0 when the recording cannot be read."""
    try:
        from app.signal_sources import source_for
        from ecgpipeline.signal_ids import parse_signal_id

        sid = parse_signal_id(signal_id)
        return int(source_for(sid).load(sid).n_samples or 0)
    except Exception:
        return 0


def documents_for(signal_id: str, signal_root: Path | None = None, uploaded_root: Path | None = None) -> list[dict[str, Any]]:
    try:
        from app.config import settings
        from app.patients import documents_for_signal

        root = signal_root or settings.signal_root_resolved
        uploaded = uploaded_root or settings.uploaded_signal_root_resolved
        docs = list(documents_for_signal(signal_id, root, uploaded) or [])
    except Exception:
        docs = []
    docs.extend(_annotation_documents(signal_id, signal_root, uploaded_root))
    return docs


def patient_documents_for(
    signal_id: str,
    signal_root: Path | None = None,
    uploaded_root: Path | None = None,
) -> list[dict[str, Any]]:
    """documents_for_signal only — annotations are not an input to patient values."""
    try:
        from app.config import settings
        from app.patients import documents_for_signal

        root = signal_root or settings.signal_root_resolved
        uploaded = uploaded_root or settings.uploaded_signal_root_resolved
        return list(documents_for_signal(signal_id, root, uploaded) or [])
    except Exception:
        return []


def reasoning_documents_for(
    signal_id: str,
    signal_root: Path | None = None,
    uploaded_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Documents the reasoning prompt reads: session documents, including annotations.

    The reasoning key does not hash this list. It hashes ``patient_documents_for``
    (``documents_hash``) and ``annotation_documents_for`` (``annotations_hash``)
    separately, so an annotation edit is its own, narrower input (STA-423).
    """
    try:
        from app.config import settings
        from symptom_detection.signal_eval import session_documents

        root = signal_root or settings.signal_root_resolved
        uploaded = uploaded_root or settings.uploaded_signal_root_resolved
        docs = list(session_documents(signal_id, root, uploaded) or [])
    except Exception:
        docs = patient_documents_for(signal_id, signal_root, uploaded_root)
    names = {str(item.get("name") or "") for item in docs if isinstance(item, dict)}
    for item in _annotation_documents(signal_id, signal_root, uploaded_root):
        if str(item.get("name") or "") not in names:
            docs.append(item)
    return docs


def annotation_documents_for(signal_id: str) -> list[dict[str, Any]]:
    """The rendered annotations document for ``annotations_hash`` (an empty list is valid)."""
    return _annotation_documents(signal_id, None, None)


def _annotation_documents(
    signal_id: str,
    signal_root: Path | None,
    uploaded_root: Path | None,
) -> list[dict[str, Any]]:
    """Rendered annotations for the reasoning documents hash. ``dataset:`` never."""
    try:
        from app.annotations import annotations_document_for_signal
        from app.config import settings

        root = signal_root or settings.signal_root_resolved
        uploaded = uploaded_root or settings.uploaded_signal_root_resolved
        rendered = annotations_document_for_signal(str(signal_id), root, uploaded)
    except Exception:
        return []
    return [rendered] if rendered is not None else []


def kb_hash_for(graph_path: str, graph_root: Path | None = None) -> str:
    relative = str(graph_path or "").strip()
    if not relative:
        return ""
    try:
        from app.kb_identity import kb_hash_for_graph, kb_hash_from_relative
        from app.config import settings
        from app.graph_service import validate_graph_path

        root = graph_root or settings.graph_root_resolved
        try:
            resolved = validate_graph_path(relative, root)
        except Exception:
            path = Path(relative)
            if path.is_file():
                return kb_hash_for_graph(path)
            candidate = Path(root) / relative
            if candidate.is_file():
                return kb_hash_for_graph(candidate)
            return kb_hash_from_relative(relative, root)
        return kb_hash_for_graph(resolved)
    except Exception:
        return "kb1:" + hashlib.sha256(relative.encode("utf-8")).hexdigest()[:16]


def nodes_hash_for(graph_path: str, graph_root: Path | None = None) -> str:
    try:
        from app.config import settings
        from app.graph_service import validate_graph_path

        root = graph_root or settings.graph_root_resolved
        try:
            path = validate_graph_path(graph_path, root)
        except Exception:
            path = Path(graph_path)
            if not path.is_file():
                path = Path(root) / graph_path
        from app.patient_assignment import leaf_patient_nodes

        return hash_nodes(leaf_patient_nodes(path))
    except Exception:
        return hash_nodes([])


def patient_values_prompt_version() -> str:
    from app.patient_assignment import patient_values_version

    return agent_prompt_version("patient_values", patient_values_version())


def patient_values_model_id() -> str:
    return connection_model_id("patient_assignment", fallback="patient_assignment")


def reasoning_prompt_version(agent_version: str) -> str:
    return agent_prompt_version("reasoning", agent_version)


def reasoning_model_id() -> str:
    return connection_model_id("diagnosis_reasoning", fallback="diagnosis_reasoning")


def judge_prompt_version() -> str:
    version = "v1"
    try:
        from app.reasoning_judge import load_prompt

        _body, declared, _digest = load_prompt()
        version = declared or version
    except Exception:
        pass
    return agent_prompt_version("judge", version)


def judge_model_id() -> str:
    return connection_model_id("reasoning_judge", fallback="reasoning_judge")


def scope_delineation_key(signal_id: str, strategy: str, cache: Any) -> str:
    """Delineation key for a scope stamp. A failed lookup is an empty key, not an identity."""
    from symptom_detection.delineation_cache import is_unknown_identity

    digest = str(getattr(cache, "identity_digest", "") or "")
    if is_unknown_identity(digest):
        return ""
    try:
        key = delineation_key_for(signal_id, strategy, digest or None)
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    if is_unknown_identity(key):
        return ""
    return key


def delineation_key_for(signal_id: str, strategy: str, identity_digest: str | None = None) -> str:
    """The delineation key, from the one resolver the cache itself uses."""
    from app.signal_sources import source_for
    from symptom_detection.delineation_cache import cache_key

    return cache_key(
        signal_id,
        strategy,
        source_for=source_for,
        identity_digest=identity_digest,
    )[0]


