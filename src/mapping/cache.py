"""Immutable per-document mapping cache.

Key = document sha256 + Patient-node-set hash + prompt version + model.
Entries are created once and never rewritten. Follow-up answers are not stored.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from ecgpipeline.content_hash import cache_key_hash, patient_nodes_hash, prompt_version_token
from evaluation.setup import ENGINE_REVISIONS
from mapping import paths as mapping_paths
from mapping.types import DocumentResult, STATUS_READ
from symptom_detection.rule_cache import safe_component


def document_sha256(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def outside_package_digest(prompt_version: str) -> str:
    """Hash of registered prompt files that live outside this version directory.

    Mapping V3 executes V2's ``run.py``. That file is on the V3 registry list,
    so an edit to it changes this digest and misses the V3 extraction cache.
    Versions whose files all sit in their own directory contribute nothing.
    """
    version = str(prompt_version or "").strip()
    if not version:
        return ""
    from ecgpipeline.paths import AGENT_VERSIONS_PATH, REPO_ROOT

    try:
        registry = json.loads(Path(AGENT_VERSIONS_PATH).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    if not isinstance(registry, dict):
        return ""
    rels: list[str] = []
    for agent in ("patient_values", "mapping"):
        block = registry.get(agent)
        row = block.get(version) if isinstance(block, dict) else None
        files = row.get("files") if isinstance(row, dict) else None
        if isinstance(files, list):
            rels.extend(str(item) for item in files if str(item).strip())
    prefix = f"data/mapping_agents/{version}/"
    outside = sorted({rel for rel in rels if not rel.startswith(prefix)})
    if not outside:
        return ""
    digest = hashlib.sha256()
    for rel in outside:
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        try:
            digest.update((REPO_ROOT / rel).read_bytes())
        except OSError:
            digest.update(b"missing")
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def extraction_cache_key(
    *,
    document_sha256_hex: str,
    nodes_hash: str,
    prompt_version: str,
    model: str,
    config_fingerprint: str = "",
    kb_catalog: Any = None,
) -> str:
    # The active KB node set is not part of the key. A KB build that leaves
    # Patient nodes unchanged does not re-map. Links are checked later.
    del kb_catalog
    payload = {
        "document_sha256": document_sha256_hex,
        "patient_nodes_hash": nodes_hash,
        "prompt_version": prompt_version_token(prompt_version),
        "model": str(model or "").strip(),
    }
    runtime = outside_package_digest(prompt_version)
    if runtime:
        payload["runtime_digest"] = runtime
    if config_fingerprint:
        payload["schema"] = ENGINE_REVISIONS["mapping_worker"]
        payload["config_fingerprint"] = str(config_fingerprint)
    return cache_key_hash(payload)


class MappingExtractionCache:
    """One immutable JSON file per document key."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else mapping_paths.CACHE_DIR

    def path_for(self, key: str) -> Path:
        return self.root / f"{safe_component(key)}.json"

    def get(self, key: str) -> DocumentResult | None:
        path = self.path_for(key)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        result = DocumentResult.from_payload(payload, cache_key=key)
        result.cache_hit = True
        return result

    def put(self, key: str, result: DocumentResult) -> bool:
        """Create the entry if missing. Returns True when this call wrote it."""
        if result.status != STATUS_READ:
            return False
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = result.to_payload()
        payload["cache_key"] = key
        payload["run_dir"] = result.run_dir
        blob = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            fd = os.open(path, flags)
        except FileExistsError:
            return False
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(blob)
        except Exception:
            try:
                path.unlink()
            except OSError:
                pass
            raise
        return True

    def iter_payloads(self) -> list[tuple[Path, dict[str, Any]]]:
        if not self.root.is_dir():
            return []
        rows: list[tuple[Path, dict[str, Any]]] = []
        for path in self.root.glob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                rows.append((path, payload))
        return rows


def nodes_hash_for(nodes: list[dict[str, Any]]) -> str:
    return patient_nodes_hash(nodes)
