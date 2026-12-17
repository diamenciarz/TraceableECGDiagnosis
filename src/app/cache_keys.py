"""Content-hash keys and complete ``inputs`` blocks for step caches (STA-277)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ecgpipeline.content_hash import (
    cache_key_hash,
    context_content_hash,
    documents_content_hash,
    prompt_version_token,
)
from symptom_detection.kleene_logic import RULE_LOGIC_VERSION
from evaluation.plan import (
    JUDGE_INPUT_FIELDS,
    PATIENT_VALUES_INPUT_FIELDS,
    REASONING_INPUT_FIELDS,
    RULE_INPUT_FIELDS,
    step_cache_key,
)

PAID_CACHES = frozenset({"patient_assignment", "reasoning_results", "context_tabs"})

CONTEXT_TABS_INPUT_FIELDS = (
    "kind",
    "kb_hash",
    "model_id",
    "prompt_version",
    "records_hash",
    "signal_content",
    "mapped_context_hash",
    "candidates",
)

# The app reasoning key adds the rendered annotations to the shared field list.
# Derived from ``REASONING_INPUT_FIELDS`` so a later field cannot drift between
# the reader, the writer, the completeness check and ``cache_cli``.
APP_REASONING_INPUT_FIELDS = REASONING_INPUT_FIELDS + ("annotations_hash",)

REQUIRED_INPUTS: dict[str, tuple[str, ...]] = {
    "patient_assignment": PATIENT_VALUES_INPUT_FIELDS,
    "rule_snapshots": RULE_INPUT_FIELDS,
    "reasoning_results": APP_REASONING_INPUT_FIELDS,
    "context_tabs": CONTEXT_TABS_INPUT_FIELDS,
    "judge": JUDGE_INPUT_FIELDS,
}


class IncompleteCacheInputs(ValueError):
    """A paid-cache writer omitted a required inputs field."""


def missing_input_fields(cache_name: str, inputs: Mapping[str, Any] | None) -> list[str]:
    required = REQUIRED_INPUTS.get(str(cache_name or ""), ())
    payload = dict(inputs or {})
    missing: list[str] = []
    for field in required:
        value = payload.get(field)
        if value is None or (isinstance(value, str) and not str(value).strip()):
            missing.append(field)
    return missing


def is_complete_inputs(cache_name: str, inputs: Mapping[str, Any] | None) -> bool:
    return not missing_input_fields(cache_name, inputs)


def is_legacy_entry(cache_name: str, payload: Mapping[str, Any] | None) -> bool:
    if not isinstance(payload, Mapping):
        return True
    inputs = payload.get("inputs")
    if not isinstance(inputs, Mapping):
        return True
    return not is_complete_inputs(cache_name, inputs)


def require_complete_inputs(cache_name: str, inputs: Mapping[str, Any]) -> dict[str, str]:
    missing = missing_input_fields(cache_name, inputs)
    if missing:
        raise IncompleteCacheInputs(
            f"{cache_name} cache write missing inputs: {', '.join(missing)}"
        )
    return {field: str(inputs[field]) for field in REQUIRED_INPUTS[cache_name]}


def patient_values_key_hash(inputs: Mapping[str, Any]) -> str:
    complete = require_complete_inputs("patient_assignment", inputs)
    return step_cache_key("patient_values", complete)


def rule_key_hash(inputs: Mapping[str, Any]) -> str:
    complete = {field: str(inputs.get(field) or "") for field in RULE_INPUT_FIELDS}
    # Hashed only when present. An empty token would move the on-state key.
    token = str(inputs.get("ecg_scripts") or "")
    if token:
        complete["ecg_scripts"] = token
    return step_cache_key("rules", complete)


def reasoning_key_hash(inputs: Mapping[str, Any]) -> str:
    if str(inputs.get("mapped_context_only") or "").lower() == "true":
        if not str(inputs.get("labels_digest") or "").strip():
            raise IncompleteCacheInputs("reasoning cache key missing inputs: labels_digest")
        return step_cache_key("reasoning", inputs)
    complete = require_complete_inputs("reasoning_results", inputs)
    # Hashed here, not through ``STEP_KEY_FIELDS["reasoning"]``: that list is the
    # evaluation key and does not carry ``annotations_hash``.
    return cache_key_hash({field: complete[field] for field in APP_REASONING_INPUT_FIELDS})


def context_tabs_key(inputs: Mapping[str, Any]) -> str:
    """Lookup key for context tabs. ``-`` counts as complete; ``""`` does not."""
    complete = require_complete_inputs("context_tabs", inputs)
    from evaluation.plan import step_cache_key

    return step_cache_key("context_tabs", complete)


def judge_key(
    reasoning_key: str,
    judge_model_id: str,
    judge_prompt_version: str,
    reasoning_result_hash: str = "",
) -> str:
    return step_cache_key(
        "judge",
        {
            "reasoning_key": str(reasoning_key or ""),
            "reasoning_result_hash": str(reasoning_result_hash or ""),
            "judge_model_id": str(judge_model_id or ""),
            "judge_prompt_version": str(judge_prompt_version or ""),
        },
    )


def build_patient_values_inputs(
    *,
    signal_content: str,
    documents: Sequence[Mapping[str, Any]] | None,
    metadata: Mapping[str, Any] | None = None,
    nodes: Sequence[Mapping[str, Any]] | None,
    model_id: str,
    prompt_version: str,
) -> dict[str, str]:
    from ecgpipeline.content_hash import patient_nodes_hash

    return {
        "signal_content": str(signal_content or ""),
        "context_hash": context_content_hash(documents, metadata),
        "patient_nodes_hash": patient_nodes_hash(nodes),
        "model_id": str(model_id or ""),
        "prompt_version": str(prompt_version or ""),
    }


def build_rule_inputs(
    *,
    values_key: str,
    kb_hash: str,
    scripts_hash: str,
    delineation_key: str,
    strategy: str,
    rule_logic_version: str | None = None,
) -> dict[str, str]:
    from symptom_detection.ecg_script_sandbox import ecg_scripts_rule_fields

    payload = {
        "values_key": str(values_key or ""),
        "kb_hash": str(kb_hash or ""),
        "scripts_hash": str(scripts_hash or ""),
        "delineation_key": str(delineation_key or ""),
        "strategy": str(strategy or ""),
        "rule_logic_version": str(rule_logic_version or RULE_LOGIC_VERSION),
    }
    payload.update(ecg_scripts_rule_fields(scripts_hash))
    return payload


def build_reasoning_inputs(
    *,
    signal_content: str,
    documents: Sequence[Mapping[str, Any]] | None,
    annotations: Sequence[Mapping[str, Any]] | None,
    kb_hash: str,
    model_id: str,
    prompt_version: str,
    delineation_key: str,
    values_key: str,
    rules_key: str = "",
    labels_digest: str,
) -> dict[str, str]:
    """``documents`` are the patient documents; ``annotations`` the rendered annotation documents.

    An empty annotation list still hashes to a non-blank digest.
    """
    return {
        "signal_content": str(signal_content or ""),
        "documents_hash": documents_content_hash(documents),
        "annotations_hash": documents_content_hash(annotations),
        "kb_hash": str(kb_hash or ""),
        "model_id": str(model_id or ""),
        "prompt_version": str(prompt_version or ""),
        "delineation_key": str(delineation_key or ""),
        "values_key": str(values_key or ""),
        "rules_key": str(rules_key or ""),
        "labels_digest": str(labels_digest or ""),
    }


def build_context_tabs_inputs(
    *,
    kind: str,
    kb_hash: str,
    model_id: str,
    prompt_version: str,
    records_hash: str,
    signal_content: str,
    mapped_context_hash: str,
    candidates: str,
) -> dict[str, str]:
    return {
        "kind": str(kind or ""),
        "kb_hash": str(kb_hash or ""),
        "model_id": str(model_id or ""),
        "prompt_version": str(prompt_version or ""),
        "records_hash": str(records_hash or ""),
        "signal_content": str(signal_content or ""),
        "mapped_context_hash": str(mapped_context_hash or ""),
        "candidates": str(candidates or ""),
    }


def agent_prompt_version(agent: str, version: str) -> str:
    """Paid-cache prompt_version: the version name. ``agent`` is unused."""
    return prompt_version_token(version)


def connection_model_id(use_case: str, fallback: str = "") -> str:
    try:
        from ecgpipeline.llm_settings import connection_for

        conn = connection_for(use_case)
        return str(getattr(conn, "model", None) or fallback or "")
    except Exception:
        return str(fallback or "")


from evaluation.plan import STEP_KEY_FIELDS as _STEP_KEY_FIELDS

_STEP_KEY_FIELDS["context_tabs"] = CONTEXT_TABS_INPUT_FIELDS

