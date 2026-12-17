"""The one explicit bind of every app-layer resolver the engine layers call.

Engine packages (``symptom_detection``, ``reasoning``) must not import ``app``,
so they expose named resolver slots. ``bind_app_layer`` fills all of them. It is
called by app start-up (``app.main``), by the headless CLI before a job, and by
the test harness. Nothing binds as a side effect of importing an app module.

Last bind wins for a slot, and binding twice is fine: ``replace_run_graph``
rebinds two slots with fresh lambdas on every graph save.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable


def _late(module: Any, name: str) -> Callable[..., Any]:
    """Resolve ``module.name`` at call time so a patched target is honoured."""

    def call(*args: Any, **kwargs: Any) -> Any:
        return getattr(module, name)(*args, **kwargs)

    call.__name__ = f"late_{name}"
    return call


def bind_app_layer() -> None:
    cache_inputs = importlib.import_module("app.cache_inputs")
    cache_keys = importlib.import_module("app.cache_keys")
    cache_resolve = importlib.import_module("app.cache_resolve")
    kb_identity = importlib.import_module("app.kb_identity")
    reasoning_service = importlib.import_module("app.reasoning_service")
    signal_service = importlib.import_module("app.signal_service")
    signal_sources = importlib.import_module("app.signal_sources")
    app_config = importlib.import_module("app.config")
    graph_service = importlib.import_module("app.graph_service")
    patient_assignment_cache = importlib.import_module("app.patient_assignment_cache")
    mapped_context_bind = importlib.import_module("app.mapped_context_bind")
    analysis_job = importlib.import_module("app.analysis_job")
    from mapping.review import unresolved_conflicts_from_review
    from reasoning import seed
    from symptom_detection import cache_input_versions, delineation_cache, rule_cache, signal_eval

    source_for = signal_sources.source_for
    delineation_cache.set_source_for(source_for)
    rule_cache.set_source_for(source_for)
    signal_eval.set_source_for(source_for)

    signal_eval.bind_app_layer(
        load_companion_json=signal_service.load_companion_json,
        identities_for_signals=signal_service.identities_for_signals,
        cached_patient_values=signal_service.cached_patient_values,
        apply_patient_value_overrides=signal_service.apply_patient_value_overrides,
        documents_for_signal=signal_service.documents_for_signal,
        annotations_document_for_signal=signal_service.annotations_document_for_signal,
        attach_patient_value_quotes_to_rules=signal_service.attach_patient_value_quotes_to_rules,
    )
    rule_cache.bind_app_layer(
        rule_key_hash=_late(cache_keys, "rule_key_hash"),
        build_rule_inputs=_late(cache_keys, "build_rule_inputs"),
        delineation_key_for=_late(cache_resolve, "delineation_key_for"),
        kb_hash_for=_late(cache_resolve, "kb_hash_for"),
    )
    cache_input_versions.bind_app_layer(
        kb_hash_for=_late(cache_resolve, "kb_hash_for"),
        registered_caches=_late(cache_inputs, "registered_caches"),
        kb_hash_writable=_late(kb_identity, "kb_hash_writable"),
        mark_kb_deleted=_late(kb_identity, "mark_kb_deleted"),
        stop_reasoning_run=_late(reasoning_service, "stop_reasoning_run"),
        drop_job=analysis_job.drop_job,
    )
    seed.bind_app_layer(
        settings=app_config.settings,
        validate_graph_path=_late(graph_service, "validate_graph_path"),
        cached_patient_quote_lookup=_late(patient_assignment_cache, "cached_patient_quote_lookup"),
        unresolved_patient_conflicts=unresolved_conflicts_from_review,
    )
    mapped_context_bind.install()
