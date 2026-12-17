"""Evaluation run plan: phases, prerequisites, and content-hash step keys.

Layer 1. Keys reuse the STA-277 input fields and ``cache_key_hash``. Patient
values is not a phase: it is computed inside Rules under its own key.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from ecgpipeline.content_hash import GROUND_TRUTH_DELINEATORS, cache_key_hash, delineation_key_hash

StepId = Literal["delineation", "rules", "reasoning", "judge"]

STEP_IDS: tuple[StepId, ...] = ("delineation", "rules", "reasoning", "judge")
PHASE_ORDER: tuple[tuple[StepId, bool], ...] = (
    ("delineation", False),
    ("rules", True),
    ("reasoning", True),
    ("judge", True),
)
STEP_LABELS: dict[StepId, str] = {
    "delineation": "Delineation",
    "rules": "Rules",
    "reasoning": "Reasoning",
    "judge": "Judge",
}
PAID_STEPS: frozenset[StepId] = frozenset(step for step, paid in PHASE_ORDER if paid)
FREE_STEPS: frozenset[StepId] = frozenset(step for step, paid in PHASE_ORDER if not paid)
PREREQUISITES: dict[StepId, tuple[StepId, ...]] = {
    "delineation": (),
    "rules": ("delineation",),
    "reasoning": ("rules",),
    "judge": ("reasoning",),
}

PATIENT_VALUES_INPUT_FIELDS = (
    "signal_content",
    "context_hash",
    "patient_nodes_hash",
    "model_id",
    "prompt_version",
)
RULE_INPUT_FIELDS = (
    "values_key",
    "kb_hash",
    "scripts_hash",
    "delineation_key",
    "strategy",
    "rule_logic_version",
)
REASONING_INPUT_FIELDS = (
    "signal_content",
    "documents_hash",
    "kb_hash",
    "model_id",
    "prompt_version",
    "delineation_key",
    "values_key",
    "rules_key",
    "labels_digest",
)
JUDGE_INPUT_FIELDS = (
    "reasoning_key",
    "reasoning_result_hash",
    "judge_model_id",
    "judge_prompt_version",
)
DELINEATION_INPUT_FIELDS = (
    "signal_content",
    "strategy",
    "ground_truth_hash",
    "loading",
)

STEP_KEY_FIELDS: dict[str, tuple[str, ...]] = {
    "delineation": DELINEATION_INPUT_FIELDS,
    "patient_values": PATIENT_VALUES_INPUT_FIELDS,
    "rules": RULE_INPUT_FIELDS,
    "reasoning": REASONING_INPUT_FIELDS,
    "judge": JUDGE_INPUT_FIELDS,
}

# V10 reasoning hashes the signal and delineation the report depends on, plus
# what the model is shown after clinician review. Kept here so layer 1 does
# not import the reasoning package.
V10_REASONING_KEY_FIELDS = (
    "signal_content",
    "delineation_key",
    "strategy",
    "values_rendered",
    "items_rendered",
    "clinician_block",
    "kb_hash",
    "model_id",
    "prompt_version",
    "rules_key",
    "labels_digest",
)

def is_step_id(value: str) -> bool:
    return str(value or "") in STEP_IDS


def step_cache_key(step: str, inputs: Mapping[str, Any] | None) -> str:
    """Content-hash key for one step (or the internal patient-values cache).

    Ground-truth diagnoses are not an input except for the ``ground_truth``
    delineation strategy, which uses ``ground_truth_hash``.
    """
    name = str(step or "").strip()
    payload = dict(inputs or {})
    if name == "reasoning" and str(payload.get("mapped_context_only") or "").lower() == "true":
        return cache_key_hash({field: str(payload.get(field) or "") for field in V10_REASONING_KEY_FIELDS})
    if name == "delineation":
        strategy = str(payload.get("strategy") or "")
        gt_hash = str(payload.get("ground_truth_hash") or "") or None
        if strategy not in GROUND_TRUTH_DELINEATORS:
            gt_hash = None
        if "loading" not in payload:
            raise TypeError("step_cache_key('delineation') requires 'loading'")
        return delineation_key_hash(
            str(payload.get("signal_content") or ""),
            strategy,
            gt_hash,
            loading=str(payload["loading"] or ""),
        )
    fields = STEP_KEY_FIELDS.get(name)
    if not fields:
        raise ValueError(f"unknown step {step!r}")
    hashed = {field: str(payload.get(field) or "") for field in fields}
    if name == "rules":
        token = str(payload.get("ecg_scripts") or "")
        if token:
            hashed["ecg_scripts"] = token
    return cache_key_hash(hashed)


