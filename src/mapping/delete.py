"""Delete mapping extraction cache entries, resolutions, notes, and run folders."""

from __future__ import annotations

import shutil
from pathlib import Path

from mapping import paths as mapping_paths
from mapping.cache import MappingExtractionCache
from mapping.quotes import document_id_of
from mapping.resolution_cache import MappingResolutionCache
from mapping.review import delete_patient_review
from symptom_detection.rule_cache import safe_component


def delete_patient_extractions(
    patient_id: str,
    *,
    cache: MappingExtractionCache | None = None,
    run_root: Path | None = None,
    resolution_cache: MappingResolutionCache | None = None,
    lead_run_root: Path | None = None,
    review_root: Path | None = None,
) -> int:
    """Drop every extraction, resolution, note, pick, draft, and run folder for ``patient_id``."""
    patient = str(patient_id or "").strip()
    if not patient:
        return 0
    removed = _delete_cache_entries(cache, patient_id=patient, document_id=None)
    removed += _delete_resolution_entries(
        resolution_cache, patient_id=patient, document_id=None
    )
    removed += _delete_run_tree(run_root, patient, None, default_root=mapping_paths.RUNS_DIR)
    removed += _delete_run_tree(
        lead_run_root, patient, None, default_root=mapping_paths.LEAD_RUNS_DIR
    )
    removed += delete_patient_review(patient, root=review_root)
    return removed


def delete_document_extractions(
    patient_id: str,
    document: dict[str, str] | str,
    *,
    cache: MappingExtractionCache | None = None,
    run_root: Path | None = None,
    resolution_cache: MappingResolutionCache | None = None,
    lead_run_root: Path | None = None,
    review_root: Path | None = None,
) -> int:
    """Drop cache entries, resolutions, notes, picks, drafts, and run folders for one document."""
    patient = str(patient_id or "").strip()
    if isinstance(document, dict):
        doc_id = document_id_of(document)
    else:
        doc_id = str(document or "").strip()
    if not patient or not doc_id:
        return 0
    removed = _delete_cache_entries(cache, patient_id=patient, document_id=doc_id)
    removed += _delete_resolution_entries(
        resolution_cache, patient_id=patient, document_id=doc_id
    )
    removed += _delete_run_tree(run_root, patient, doc_id, default_root=mapping_paths.RUNS_DIR)
    removed += _delete_run_tree(
        lead_run_root, patient, None, default_root=mapping_paths.LEAD_RUNS_DIR
    )
    removed += delete_patient_review(patient, root=review_root)
    return removed


def _delete_cache_entries(
    cache: MappingExtractionCache | None,
    *,
    patient_id: str,
    document_id: str | None,
) -> int:
    store = cache or MappingExtractionCache()
    removed = 0
    for path, payload in store.iter_payloads():
        if str(payload.get("patient_id") or "") != patient_id:
            continue
        if document_id is not None and str(payload.get("document_id") or "") != document_id:
            continue
        try:
            path.unlink()
            removed += 1
        except OSError:
            continue
    return removed


def _delete_resolution_entries(
    cache: MappingResolutionCache | None,
    *,
    patient_id: str,
    document_id: str | None,
) -> int:
    store = cache or MappingResolutionCache()
    removed = 0
    for path, payload in store.iter_payloads():
        if str(payload.get("patient_id") or "") != patient_id:
            continue
        if document_id is not None:
            doc_ids = payload.get("document_ids")
            if isinstance(doc_ids, list):
                if document_id not in {str(item) for item in doc_ids}:
                    continue
            elif str(payload.get("document_id") or "") != document_id:
                continue
        try:
            path.unlink()
            removed += 1
        except OSError:
            continue
    return removed


def _delete_run_tree(
    run_root: Path | None,
    patient_id: str,
    document_id: str | None,
    *,
    default_root: Path,
) -> int:
    root = Path(run_root) if run_root is not None else default_root
    patient_dir = root / safe_component(patient_id)
    if document_id is None:
        target = patient_dir
    else:
        target = patient_dir / safe_component(document_id)
    return _remove_tree(target, patient_dir if document_id is not None else None)


def _remove_tree(target: Path, patient_dir: Path | None) -> int:
    if not target.exists():
        return 0
    count = sum(1 for item in target.rglob("*") if item.is_file()) if target.is_dir() else 1
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink()
    if patient_dir is not None and patient_dir.is_dir() and not any(patient_dir.iterdir()):
        patient_dir.rmdir()
    return count
