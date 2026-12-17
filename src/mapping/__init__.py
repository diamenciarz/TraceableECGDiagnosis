"""Patient-context mapping agent (STA-322 A2, STA-323 A3, STA-324 A4, STA-325 A5).

One paging worker per document, a code merge, then a lead on conflicts and
notes. The current single-prompt mapper in ``app.patient_context_mapping``
stays runnable.
"""

from mapping.batch import run_mapping_batch
from mapping.cache import MappingExtractionCache
from mapping.candidates import conflict_subject_keys, lead_conflicts
from mapping.delete import delete_document_extractions, delete_patient_extractions
from mapping.kb import STRING_PATIENT_NODES_MESSAGE, StringPatientNodesError
from mapping.evidence import documents_with_evidence, evidence_documents_block
from mapping.lead import LeadResult, make_lead_runner, run_mapping_lead
from mapping.merge import (
    MergeResult,
    assignment_cache_payload,
    merge_worker_results,
    needs_lead,
    notes_offered_for_review,
)
from mapping.pipeline import run_mapping
from mapping.review import (
    NEEDS_RERUN_MESSAGE,
    accept_review,
    mapping_stage_from_disk,
    publish_review,
    review_payload,
    rules_values_from_picks,
    save_draft,
    unresolved_conflicts_from_picks,
    unresolved_conflicts_from_review,
)
from mapping.resolution_cache import MappingResolutionCache
from mapping.types import POLARITIES, STATUS_FAILED, STATUS_READ

__all__ = [
    "LeadResult",
    "MappingExtractionCache",
    "MappingResolutionCache",
    "MergeResult",
    "POLARITIES",
    "STATUS_FAILED",
    "STATUS_READ",
    "STRING_PATIENT_NODES_MESSAGE",
    "StringPatientNodesError",
    "assignment_cache_payload",
    "conflict_subject_keys",
    "delete_document_extractions",
    "delete_patient_extractions",
    "documents_with_evidence",
    "evidence_documents_block",
    "lead_conflicts",
    "make_lead_runner",
    "merge_worker_results",
    "needs_lead",
    "notes_offered_for_review",
    "NEEDS_RERUN_MESSAGE",
    "accept_review",
    "mapping_stage_from_disk",
    "publish_review",
    "review_payload",
    "rules_values_from_picks",
    "save_draft",
    "unresolved_conflicts_from_picks",
    "unresolved_conflicts_from_review",
    "run_mapping",
    "run_mapping_batch",
    "run_mapping_lead",
]
