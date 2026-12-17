"""Immutable experiment setup identity and dependency projections.

Setup identity is a canonical hash of the resolved scientific configuration.
Readable labels are not identity. Stage keys name only the dependencies that
stage consumes. Downstream keys bind the digest of the chosen upstream
*output*, which the caller supplies after that output exists.

Agent identity is the version name plus the selected model (ADR-0004). The git
commit is provenance, not identity. There is no agent-file hash.

This module does not import app, agents, or providers.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from delineation.delineator_identity import DELINEATION_ADAPTER_REVISION
from ecgpipeline.canonical_json import canonical_json
from ecgpipeline.content_hash import BEAT_POLICY, GROUND_TRUTH_DELINEATORS
from ecgpipeline.portable_paths import digests_match, full_digest
from symptom_detection.kleene_logic import RULE_LOGIC_VERSION

SCHEMA_VERSION = "es2"
SETUP_PREFIX = "es2-"
STAGE_KEY_PREFIX = "ck2:"

class _EngineRevisions(dict):
    """Stage-key revisions. delineation_adapter writes through to delineation.

    The identity digest lives in delineation and must not import this module.
    Every mutation of ``delineation_adapter`` updates that digest and this dict
    together, including ``update``, ``setdefault``, ``pop``, ``del``, ``clear``,
    and ``patch.dict`` (which clears and updates). Removing the key clears the
    digest's adapter string so the two cannot keep different revisions.
    """

    def _sync_delineation_adapter(self) -> None:
        from delineation.delineator_identity import set_delineation_adapter_revision

        if "delineation_adapter" in self:
            set_delineation_adapter_revision(str(self["delineation_adapter"]))
        else:
            set_delineation_adapter_revision("")

    def __setitem__(self, key: str, value: object) -> None:
        super().__setitem__(key, value)
        if key == "delineation_adapter":
            self._sync_delineation_adapter()

    def __delitem__(self, key: str) -> None:
        super().__delitem__(key)
        if key == "delineation_adapter":
            self._sync_delineation_adapter()

    def update(self, *args: object, **kwargs: object) -> None:
        super().update(*args, **kwargs)  # type: ignore[arg-type]
        self._sync_delineation_adapter()

    def setdefault(self, key: str, default: object = None) -> object:
        if key in self:
            return self[key]
        self[key] = default
        return default

    def pop(self, key: str, *args: object) -> object:
        present = key in self
        value = super().pop(key, *args)  # type: ignore[arg-type]
        if key == "delineation_adapter" and present:
            self._sync_delineation_adapter()
        return value

    def clear(self) -> None:
        super().clear()
        self._sync_delineation_adapter()


# Semantic revisions. These name engine contracts, not a hash of agent files.
ENGINE_REVISIONS = _EngineRevisions({
    "delineation_adapter": DELINEATION_ADAPTER_REVISION,
    "mapping_worker": "map-worker-4",
    "mapping_lead": "map-lead-ctx-2",
    "mapping_projection": "evaluation-lead-v1",
    "rules_engine": "kleene-unknown-2-no-app-cache",
    "reasoning_runtime": "v9-run-1",
    "judge_schema": "judge-1",
    "score_policy": "score-lineage-1",
})

ADR0004_LIMITATION = (
    "Agent identity is the version name plus the selected model. "
    "An edit that keeps the version name can still hit this cache. "
    "A human version bump or an explicit new attempt is required when the edit changes outputs. "
    "The git commit is provenance, not identity."
)

_AGENTS = ("patient_values", "reasoning", "judge")


class SetupError(ValueError):
    """The setup is incomplete, invalid, or not the one that was confirmed."""


def effective_config_digest(manifest: Mapping[str, Any]) -> str:
    """Reasoning and judge key material: active pre-close, behavior, and route.

    Inactive pre-close thresholds are omitted. Agent file bytes are not hashed.
    """
    from ecgpipeline.portable_paths import full_digest

    behavior = dict(manifest.get("captured_config") or {})
    behavior.pop("preclose", None)
    transport = manifest.get("transport") if isinstance(manifest.get("transport"), dict) else {}
    route = {
        str(name): {
            "provider": str((row or {}).get("provider") or ""),
            "base_url": str((row or {}).get("base_url") or ""),
            "model": str((row or {}).get("model") or ""),
        }
        for name, row in transport.items()
        if isinstance(row, Mapping)
    }
    return full_digest({
        "preclose": preclose_semantic(dict(manifest.get("preclose") or {})),
        "behavior": behavior,
        "transport": route,
    })


def preclose_semantic(block: Mapping[str, Any]) -> dict[str, Any]:
    """Active pre-close semantics. Inactive thresholds are not a reasoning key."""
    enabled = block.get("enabled")
    if enabled is not True:
        return {"enabled": False}
    return {
        "enabled": True,
        "min_beats": block.get("min_beats"),
        "margin_fraction": block.get("margin_fraction"),
        "margin_by_feature": dict(block.get("margin_by_feature") or {}),
    }


def _agent_choice(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    row = dict(raw or {})
    return {
        "version": str(row.get("version") or "").strip(),
        "model": str(row.get("model") or "").strip(),
        "provider_route": str(row.get("provider_route") or "").strip(),
        "sampling": row.get("sampling") if isinstance(row.get("sampling"), dict) else {},
        "thinking": row.get("thinking"),
    }


def _require_text(value: Any, label: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise SetupError(f"{label} is required")
    return text


def build_experiment_setup(
    *,
    kb_hash: str,
    kb_locator: str,
    kb_label: str = "",
    label_map_digest: str,
    dataset_namespace: str,
    import_fingerprint: str,
    split_id: str,
    split_fingerprint: str,
    cohort_record_ids: Sequence[str],
    delineator: Mapping[str, Any],
    agents: Mapping[str, Mapping[str, Any]],
    mode: str,
    preclose: Mapping[str, Any],
    git_commit: str | None = None,
    execution_profile: str = "standard",
    transport: Mapping[str, Any] | None = None,
    captured_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a validated manifest. ``setup_id`` is the full digest, not a 12-hex prefix."""
    choices = {name: _agent_choice(agents.get(name)) for name in _AGENTS}
    for name, choice in choices.items():
        if not choice["version"] or not choice["model"]:
            raise SetupError(f"{name} needs a version and a model")
    if choices["reasoning"]["version"] != "V9":
        raise SetupError("reasoning offers V9 only; rules_only is a mode, not a version")
    if choices["patient_values"]["version"] != "V2":
        raise SetupError("patient values role is mapping V2")
    mode_name = str(mode or "").strip()
    if mode_name not in {"rules_only", "reasoning"}:
        raise SetupError("mode must be rules_only or reasoning")
    profile = str(execution_profile or "standard").strip()
    if profile not in {"standard", "free"}:
        raise SetupError("execution_profile must be standard or free")
    records = [str(item).strip() for item in cohort_record_ids if str(item).strip()]
    if not records:
        raise SetupError("cohort record ids are required")
    delin = {
        "strategy": _require_text(delineator.get("strategy"), "delineator strategy"),
        "version": str(delineator.get("version") or "").strip(),
        "package_version": str(delineator.get("package_version") or "").strip(),
        "adapter_revision": str(delineator.get("adapter_revision") or ENGINE_REVISIONS["delineation_adapter"]),
        "model_checksum": str(delineator.get("model_checksum") or "").strip(),
        "model_sha256": str(delineator.get("model_sha256") or "").strip(),
        "pin_sha": str(delineator.get("pin_sha") or "").strip(),
        "cpu_class": str(delineator.get("cpu_class") or "").strip(),
        "cpu_class_scheme": str(delineator.get("cpu_class_scheme") or "").strip(),
        "onnxruntime_version": str(delineator.get("onnxruntime_version") or "").strip(),
        "graph_optimization_level": str(delineator.get("graph_optimization_level") or "").strip(),
        "thread_count": str(delineator.get("thread_count") or "").strip(),
        "neurokit2_version": str(delineator.get("neurokit2_version") or "").strip(),
        "scipy_version": str(delineator.get("scipy_version") or "").strip(),
    }
    numpy_version = str(delineator.get("numpy_version") or "").strip()
    if numpy_version:
        delin["numpy_version"] = numpy_version
    supplied_pin = delineator.get("provenance")
    if isinstance(supplied_pin, Mapping):
        delin["provenance"] = {
            "source": str(supplied_pin.get("source") or ""),
            "package": str(supplied_pin.get("package") or ""),
            "licence": str(supplied_pin.get("licence") or ""),
            "model_sha256": str(supplied_pin.get("model_sha256") or ""),
            "resource": str(supplied_pin.get("resource") or "models/codec_v6_int8.onnx"),
            "verified": supplied_pin.get("verified") is True,
        }
    identity_body = {
        "schema_version": SCHEMA_VERSION,
        "kb_hash": _require_text(kb_hash, "kb_hash"),
        "kb_locator": _require_text(kb_locator, "kb_locator"),
        "label_map_digest": str(label_map_digest or ""),
        "dataset_namespace": _require_text(dataset_namespace, "dataset_namespace"),
        "import_fingerprint": _require_text(import_fingerprint, "import_fingerprint"),
        "split_id": _require_text(split_id, "split_id"),
        "split_fingerprint": _require_text(split_fingerprint, "split_fingerprint"),
        "cohort_record_ids": sorted(records),
        "delineator": delin,
        "agents": choices,
        "mode": mode_name,
        "preclose": {
            "enabled": preclose.get("enabled"),
            "min_beats": preclose.get("min_beats"),
            "margin_fraction": preclose.get("margin_fraction"),
            "margin_by_feature": dict(preclose.get("margin_by_feature") or {}),
        },
        "stage_revisions": dict(ENGINE_REVISIONS),
    }
    if identity_body["preclose"]["enabled"] is not True and identity_body["preclose"]["enabled"] is not False:
        raise SetupError("preclose.enabled must be a boolean")
    digest = full_digest(identity_body)
    manifest = {
        **identity_body,
        "setup_id": f"{SETUP_PREFIX}{digest}",
        "setup_digest": digest,
        "kb_label": str(kb_label or ""),
        "git_commit": str(git_commit or "") or None,
        "execution_profile": profile,
        "transport": {
            name: {
                "provider": str((row or {}).get("provider") or ""),
                "base_url": str((row or {}).get("base_url") or ""),
                "model": str((row or {}).get("model") or ""),
            }
            for name, row in dict(transport or {}).items()
            if isinstance(row, Mapping)
        },
        "captured_config": dict(captured_config or {}),
        "adr0004_limitation": ADR0004_LIMITATION,
        "identity_note": "Labels, budget, clock, run id, and git commit are not setup identity.",
    }
    return manifest


def identity_digest(manifest: Mapping[str, Any]) -> str:
    body = {
        "schema_version": manifest.get("schema_version"),
        "kb_hash": manifest.get("kb_hash"),
        "kb_locator": manifest.get("kb_locator"),
        "label_map_digest": manifest.get("label_map_digest"),
        "dataset_namespace": manifest.get("dataset_namespace"),
        "import_fingerprint": manifest.get("import_fingerprint"),
        "split_id": manifest.get("split_id"),
        "split_fingerprint": manifest.get("split_fingerprint"),
        "cohort_record_ids": list(manifest.get("cohort_record_ids") or []),
        "delineator": dict(manifest.get("delineator") or {}),
        "agents": dict(manifest.get("agents") or {}),
        "mode": manifest.get("mode"),
        "preclose": dict(manifest.get("preclose") or {}),
        "stage_revisions": dict(manifest.get("stage_revisions") or {}),
    }
    return full_digest(body)


def assert_manifest(manifest: Mapping[str, Any], *, actual_kb_hash: str) -> None:
    """Reload only when the full digest matches and the KB is the selected one."""
    if str(manifest.get("schema_version") or "") != SCHEMA_VERSION:
        raise SetupError("unsupported setup schema; confirm the experiment again")
    digest = str(manifest.get("setup_digest") or "")
    if not digests_match(digest, identity_digest(manifest)):
        raise SetupError("setup digest does not match the manifest")
    setup_id = str(manifest.get("setup_id") or "")
    if setup_id != f"{SETUP_PREFIX}{digest}":
        raise SetupError("setup id is not the full digest")
    if len(digest) != 64:
        raise SetupError("shortened setup ids are not accepted")
    actual = str(actual_kb_hash or "").strip()
    if actual != str(manifest.get("kb_hash") or ""):
        raise SetupError("setup KB does not match the selected KB")


def artifact_digest(payload: Mapping[str, Any]) -> str:
    """Digest of a stage output.

    The delineator identity stamp stays on the delineation output for the
    identity check. It is not part of this digest. Rules, reasoning, and judge
    keys are built from it, and a change to the stamp's shape must not move
    those keys. The delineation stage key still carries the identity digest.
    """
    body = {key: value for key, value in dict(payload).items() if key != "delineator_identity"}
    return full_digest(body)


def stage_key(dependencies: Mapping[str, Any]) -> str:
    """New-namespace stage key. No legacy fallback is encoded here."""
    return f"{STAGE_KEY_PREFIX}{full_digest(dict(dependencies))}"


def delineation_dependencies(
    *,
    waveform_digest: str,
    fs: Any,
    lead_order: Sequence[str],
    units: str,
    window_policy: str,
    strategy: str,
    package_version: str,
    adapter_revision: str,
    model_checksum: str = "",
    expert_fiducial_hash: str | None = None,
    identity_digest: str = "",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "stage": "delineation",
        "waveform_digest": waveform_digest,
        "fs": fs,
        "lead_order": list(lead_order),
        "units": units,
        "window_policy": window_policy,
        "strategy": strategy,
        "package_version": package_version,
        "adapter_revision": adapter_revision,
        "model_checksum": model_checksum,
        "revision": ENGINE_REVISIONS["delineation_adapter"],
        "beat_policy": BEAT_POLICY,
    }
    if identity_digest:
        body["identity_digest"] = str(identity_digest)
    if strategy in GROUND_TRUTH_DELINEATORS:
        body["expert_fiducial_hash"] = expert_fiducial_hash or ""
    return body


def master_delineation_dependencies(
    *,
    waveform_digest: str,
    fs: Any,
    lead_order: Sequence[str],
    units: str,
    window_policy: str,
    strategy: str,
    package_version: str,
    adapter_revision: str,
    model_checksum: str = "",
    expert_fiducial_hash: str | None = None,
) -> dict[str, Any]:
    """Delineation dependencies as master hashes them, with no identity digest.

    A file written by master sits at ``stage_key`` of this body. The read path
    looks that file up and does not write it.
    """
    body = delineation_dependencies(
        waveform_digest=waveform_digest,
        fs=fs,
        lead_order=lead_order,
        units=units,
        window_policy=window_policy,
        strategy=strategy,
        package_version=package_version,
        adapter_revision=adapter_revision,
        model_checksum=model_checksum,
        expert_fiducial_hash=expert_fiducial_hash,
        identity_digest="",
    )
    body.pop("identity_digest", None)
    return body


class DelineationStageKeys(NamedTuple):
    """The es2 delineation stage: its dependencies, its key and the master-form key."""

    dependencies: dict[str, Any]
    key: str
    master_key: str


def delineation_stage_key(
    *,
    waveform_digest: str,
    fs: Any,
    lead_order: Sequence[str],
    units: str,
    window_policy: str,
    strategy: str,
    package_version: str,
    adapter_revision: str,
    model_checksum: str = "",
    identity_digest: str = "",
    expert_fiducial_hash: str | None = None,
) -> DelineationStageKeys:
    """One assembly of both delineation stage keys (STA-291).

    ``run_record`` stores under ``key`` and reads the STA-385 fallback at
    ``master_key``. Both carry the expert fiducial hash for an expert delineator,
    so the fallback can never serve a fiducial-blind delineation.
    """
    common = {
        "waveform_digest": waveform_digest,
        "fs": fs,
        "lead_order": lead_order,
        "units": units,
        "window_policy": window_policy,
        "strategy": strategy,
        "package_version": package_version,
        "adapter_revision": adapter_revision,
        # Ground truth reads annotations, so a model checksum is not part of its
        # identity (delineator_identity.GROUND_TRUTH_FIELDS) and not of its key.
        "model_checksum": "" if strategy in GROUND_TRUTH_DELINEATORS else model_checksum,
        "expert_fiducial_hash": expert_fiducial_hash,
    }
    deps = delineation_dependencies(**common, identity_digest=identity_digest)
    return DelineationStageKeys(
        dependencies=deps,
        key=stage_key(deps),
        master_key=stage_key(master_delineation_dependencies(**common)),
    )


def mapping_worker_dependencies(
    *,
    document_fingerprints: Sequence[Mapping[str, Any]],
    node_projection_digest: str,
    version: str,
    model: str,
    config_digest: str,
    graph_path: str = "",
) -> dict[str, Any]:
    body = {
        "stage": "mapping_worker",
        "documents": [dict(item) for item in document_fingerprints],
        "node_projection_digest": node_projection_digest,
        "version": version,
        "model": model,
        "config_digest": config_digest,
        "revision": ENGINE_REVISIONS["mapping_worker"],
    }
    # Absent when empty, so an older shared entry (no graph in the key) still loads.
    # A non-empty path is this graph's own identity, not another graph's.
    identity = str(graph_path or "").strip()
    if identity:
        body["graph_path"] = identity
    return body


def mapping_lead_dependencies(
    *,
    worker_output_digest: str,
    readable_context_digest: str,
    node_projection_digest: str,
    notes_digest: str,
    version: str,
    model: str,
    config_digest: str,
    policy: str,
) -> dict[str, Any]:
    return {
        "stage": "mapping_lead",
        "worker_output_digest": worker_output_digest,
        "readable_context_digest": readable_context_digest,
        "node_projection_digest": node_projection_digest,
        "notes_digest": notes_digest,
        "version": version,
        "model": model,
        "config_digest": config_digest,
        "policy": policy,
        "revision": ENGINE_REVISIONS["mapping_lead"],
    }


def rules_dependencies(
    *,
    delineation_output_digest: str,
    mapping_projection_digest: str,
    kb_hash: str,
    scripts_hash: str,
    rule_config_digest: str = "",
    rule_logic_version: str = "",
    answers_digest: str = "",
) -> dict[str, Any]:
    from symptom_detection.ecg_script_sandbox import ecg_scripts_rule_fields

    payload: dict[str, Any] = {
        "stage": "rules",
        "delineation_output_digest": delineation_output_digest,
        "mapping_projection_digest": mapping_projection_digest,
        "kb_hash": kb_hash,
        "scripts_hash": scripts_hash,
        "rule_config_digest": rule_config_digest,
        "rule_logic_version": str(rule_logic_version or RULE_LOGIC_VERSION),
        "revision": ENGINE_REVISIONS["rules_engine"],
    }
    payload.update(ecg_scripts_rule_fields(scripts_hash))
    if answers_digest:
        # STA-495: a doctor-answered rules cell is never the model's cell.
        payload["answers_digest"] = answers_digest
    return payload


def reasoning_dependencies(
    *,
    rules_output_digest: str,
    delineation_output_digest: str,
    mapping_context_digest: str,
    kb_hash: str,
    version: str,
    model: str,
    config_digest: str,
    preclose: Mapping[str, Any],
    document_bundle_digest: str,
    rules_key: str = "",
    labels_digest: str,
) -> dict[str, Any]:
    if not str(labels_digest or "").strip():
        raise ValueError("reasoning dependencies require a labels_digest")
    return {
        "stage": "reasoning",
        "rules_output_digest": rules_output_digest,
        "delineation_output_digest": delineation_output_digest,
        "mapping_context_digest": mapping_context_digest,
        "document_bundle_digest": document_bundle_digest,
        "kb_hash": kb_hash,
        "version": version,
        "model": model,
        "config_digest": config_digest,
        "preclose": preclose_semantic(preclose),
        "rules_key": str(rules_key or ""),
        "labels_digest": str(labels_digest),
        "revision": ENGINE_REVISIONS["reasoning_runtime"],
    }


def judge_dependencies(
    *,
    reasoning_output_digest: str,
    version: str,
    model: str,
    config_digest: str,
) -> dict[str, Any]:
    return {
        "stage": "judge",
        "reasoning_output_digest": reasoning_output_digest,
        "version": version,
        "model": model,
        "config_digest": config_digest,
        "revision": ENGINE_REVISIONS["judge_schema"],
    }


def score_dependencies(
    *,
    prediction_digests: Mapping[str, str],
    label_fingerprint: str,
    label_map_digest: str,
    cohort_fingerprint: str,
    split_fingerprint: str,
) -> dict[str, Any]:
    return {
        "stage": "scores",
        "prediction_digests": dict(prediction_digests),
        "label_fingerprint": label_fingerprint,
        "label_map_digest": label_map_digest,
        "cohort_fingerprint": cohort_fingerprint,
        "split_fingerprint": split_fingerprint,
        "revision": ENGINE_REVISIONS["score_policy"],
    }


def canonical_text(payload: Mapping[str, Any]) -> str:
    return canonical_json(dict(payload))


def finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))
