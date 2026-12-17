"""App wiring for the mapping agent. No mapping decisions live here.

Assignment, the normal case session, and evaluation call ``run_patient_mapping``.
The selected model is captured in the factory. The outer job budget is inherited.
Evaluation does not publish interactive review files.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from ecgpipeline.atomic_io import key_lock
from ecgpipeline.paths import GENERATED_ROOT
from ecgpipeline.portable_paths import full_digest
from ecgpipeline.source_ids import assign_document_ids
from evaluation.setup import mapping_worker_dependencies, stage_key
from mapping.orchestrate import run_mapping_agent
from mapping.paths import AGENT_NAME, package_dir
from mapping.projection import (
    ARTIFACT_SCHEMA,
    config_digest,
    missing_context_from_assignments,
    readable_context_digest,
)
from mapping.merge import MergeResult
from mapping.review import publish_review, review_scope_key

logger = logging.getLogger(__name__)

_ARTIFACT_ROOT: Path | None = None


def set_artifact_root(path: Path | None) -> None:
    global _ARTIFACT_ROOT
    _ARTIFACT_ROOT = Path(path) if path is not None else None


def artifact_root() -> Path:
    return _ARTIFACT_ROOT if _ARTIFACT_ROOT is not None else (GENERATED_ROOT / "mapping_artifacts")


class MappingVersionUnavailable(RuntimeError):
    """The pinned mapping version cannot be run. Nothing is substituted for it."""


def require_mapping_version(version: str) -> str:
    """Return the pinned mapping agent name and prompt version.

    A blank pin is unavailable. A name that is not a registered patient-values
    version, or whose registered files are not all on disk, is unavailable.
    The caller must not replace that pin with another version.
    """
    name = str(version or "").strip()
    if not name:
        raise MappingVersionUnavailable("the setup pins no mapping version")
    if not _mapping_package_ready(name):
        raise MappingVersionUnavailable(f"mapping version {name} is unavailable")
    return name


def _mapping_package_ready(name: str) -> bool:
    from app.evaluation_agents import load_agent_versions
    from ecgpipeline.paths import REPO_ROOT

    registry = load_agent_versions()
    block = registry.get("patient_values") if isinstance(registry.get("patient_values"), dict) else None
    if not isinstance(block, dict) or name not in block:
        return False
    row = block[name]
    files = row.get("files") if isinstance(row, dict) else None
    if not isinstance(files, list) or not files:
        return False
    package = package_dir(name)
    if package.name != name or not (package / "config.yaml").is_file():
        return False
    for rel in files:
        text = str(rel or "").strip()
        if not text or not (REPO_ROOT / text).is_file():
            return False
    return True


def merge_result_from_artifact(artifact: Mapping[str, Any]) -> MergeResult:
    """Rebuild the merge a saved artifact was published from.

    ``candidate_set_hashes`` are the hashes already stored on assignments
    (``merge.candidate_set_hash``). This does not hash the candidates again.
    """
    assignments = [dict(row) for row in artifact.get("assignments") or [] if isinstance(row, Mapping)]
    hashes: dict[str, str] = {}
    for row in assignments:
        name = str(row.get("subject_key") or row.get("node_name") or "").strip()
        digest = str(row.get("candidate_set_hash") or "").strip()
        if name and digest:
            hashes[name] = digest
    return MergeResult(
        assignments=assignments,
        conflicts=[dict(row) for row in artifact.get("conflicts") or [] if isinstance(row, Mapping)],
        notes=[dict(row) for row in artifact.get("notes") or [] if isinstance(row, Mapping)],
        resolutions=[dict(row) for row in artifact.get("resolutions") or [] if isinstance(row, Mapping)],
        note_verdicts=[dict(row) for row in artifact.get("note_verdicts") or [] if isinstance(row, Mapping)],
        candidate_set_hashes=hashes,
    )


_merged_for_review = merge_result_from_artifact


def mapping_request_key(
    documents: Sequence[dict[str, Any]],
    nodes: list[dict[str, Any]],
    *,
    model: str,
    graph: Any = None,
    config: Mapping[str, Any] | None = None,
    prompt_version: str = "",
    graph_path: str = "",
) -> str:
    """The mapping artifact key for these inputs. Pure: no store, no model call.

    ``graph_path`` is the caller's graph; the key carries it as a portable path.
    """
    return _request_identity(
        documents,
        nodes,
        model=model,
        graph=graph,
        config=config,
        prompt_version=prompt_version,
        graph_path=graph_path,
    )["key"]


def _request_identity(
    documents: Sequence[dict[str, Any]],
    nodes: list[dict[str, Any]],
    *,
    model: str,
    graph: Any = None,
    config: Mapping[str, Any] | None = None,
    prompt_version: str = "",
    graph_path: str = "",
) -> dict[str, Any]:
    from mapping.batch import resolve_mapping_config
    from mapping.kb import prepare_mapping_nodes

    stamped = assign_document_ids([dict(item) for item in documents])
    prepared = prepare_mapping_nodes(list(nodes), graph)
    requested = str(prompt_version or "").strip()
    if requested:
        version = require_mapping_version(requested)
    else:
        from app.evaluation_agents import default_version

        version = str(default_version("patient_values") or AGENT_NAME).strip() or AGENT_NAME
    resolved = resolve_mapping_config(config, prompt_version=version)
    cfg_digest = config_digest(resolved)
    node_digest = readable_context_digest([], prepared, "prepared-nodes")
    fingerprints = [
        {"document_id": row["document_id"], "sha256": full_digest({"text": row.get("text") or ""})}
        for row in stamped
    ]
    graph_identity = _graph_key_identity(graph_path)
    own_key = stage_key(
        mapping_worker_dependencies(
            document_fingerprints=fingerprints,
            node_projection_digest=node_digest,
            version=version,
            model=str(model or ""),
            config_digest=cfg_digest,
            graph_path=graph_identity,
        )
    )
    shared_key = own_key
    if graph_identity:
        shared_key = stage_key(
            mapping_worker_dependencies(
                document_fingerprints=fingerprints,
                node_projection_digest=node_digest,
                version=version,
                model=str(model or ""),
                config_digest=cfg_digest,
            )
        )
    return {
        "stamped": stamped,
        "prepared": prepared,
        "version": version,
        "resolved": resolved,
        "key": own_key,
        "shared_key": shared_key,
    }


def _captured_factory(
    model: str,
    llm_factory: Callable[[dict[str, Any]], Any] | None,
    *,
    provider: str = "",
    base_url: str = "",
) -> Callable[[dict[str, Any]], Any]:
    if llm_factory is not None:
        captured = llm_factory

        def _bound(spec: dict[str, Any]) -> Any:
            payload = dict(spec or {})
            payload["model"] = model
            payload["provider"] = provider
            payload["base_url"] = base_url
            return captured(payload)

        return _bound

    def _live(spec: dict[str, Any]) -> Any:
        del spec
        from agent_harness.prompt_cache import PROMPT_CACHE_MODE_EXPLICIT
        from app.evaluation_cost import bind_paid_llm
        from ecgpipeline.llm_settings import chat_openai

        # Explicit, isolated caching: the lead and the workers mark the rolling tail.
        # Each call builds its own client. The provider route is per run folder and role.
        return bind_paid_llm(chat_openai(
            "patient_assignment",
            model=model,
            provider=provider or None,
            base_url=base_url or None,
            timeout=120,
            max_retries=2,
            prompt_cache=PROMPT_CACHE_MODE_EXPLICIT,
            prompt_cache_key=f"patient-values-{model}",
        ))

    return _live


def _outer_budget_only(run_path: Path) -> Any:
    """Reuse the budget the caller installed. Never open a second one."""
    del run_path
    from contextlib import nullcontext

    return nullcontext()


def prune_idle_mapping_budgets(root: Path | None = None, *, keep: Path | None = None) -> list[str]:
    """Delete per-call budget folders whose sibling lock is free.

    ``app_mapping_budget`` names each folder with a fresh nonce and holds
    ``.<name>.lock`` beside it until the call returns. A later call removes
    every other folder it can lock. A folder whose lock is held, and the
    folder this call is about to use, stay. The lock is not inside the
    folder, so removing the folder does not touch a lock a call still holds.
    """
    import shutil

    from mapping.paths import RUNS_DIR

    base = Path(root) if root is not None else (RUNS_DIR / "budgets")
    if not base.is_dir():
        return []
    try:
        root_resolved = base.resolve()
    except OSError:
        return []
    kept = None
    if keep is not None:
        try:
            kept = Path(keep).resolve()
        except OSError:
            kept = None
    removed: list[str] = []
    for child in list(base.iterdir()):
        if not child.is_dir():
            continue
        try:
            resolved = child.resolve()
        except OSError:
            continue
        if root_resolved not in resolved.parents:
            continue
        if kept is not None and resolved == kept:
            continue
        lock_path = base / f".{child.name}.lock"
        held = _try_budget_lock(lock_path)
        if held is None:
            continue
        try:
            shutil.rmtree(resolved)
        except OSError:
            _release_budget_lock(held)
            continue
        _release_budget_lock(held)
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass
        removed.append(child.name)
    return removed


def _try_budget_lock(lock_path: Path):
    """Non-blocking sibling lock. None when another call already holds it.

    ``exclusive_store`` waits on its in-process guard, so a busy mapping call
    would stall the next one. This tries the same OS lock and skips the folder
    when that lock is taken.
    """
    import os

    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    except OSError:
        return None
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def _release_budget_lock(fd: int) -> None:
    import os

    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        os.close(fd)


@contextmanager
def app_mapping_budget(signal_id: str = "", *, limit_usd: float | None = None) -> Iterator[bool]:
    """Own a mapping budget for one user-facing call, or keep the outer job's.

    There is no dollar default. A missing limit refuses the first paid call.
    An evaluation job that already installed a budget keeps that limit.
    Each call gets its own folder under ``RUNS_DIR/budgets`` and drops idle
    folders left by earlier calls.
    """
    from uuid import uuid4

    from app.evaluation_cost import mapping_run_budget
    from ecgpipeline.portable_paths import full_digest
    from mapping.paths import RUNS_DIR

    name = full_digest({"signal_id": str(signal_id or ""), "nonce": uuid4().hex})[:16]
    root = RUNS_DIR / "budgets"
    target = root / name
    lock_path = root / f".{name}.lock"
    prune_idle_mapping_budgets(root, keep=target)
    held = _try_budget_lock(lock_path)
    if held is None:
        logger.warning(
            "mapping budget folder %s is already locked; this call is not protected",
            name,
        )
    try:
        with mapping_run_budget(target, limit_usd=limit_usd) as owned:
            yield owned
    finally:
        if held is not None:
            _release_budget_lock(held)
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def run_patient_mapping(
    documents: Sequence[dict[str, Any]],
    nodes: list[dict[str, Any]],
    *,
    model: str,
    graph_path: str = "",
    patient_id: str = "",
    signal_id: str = "",
    publish: bool = False,
    execution_profile: str = "standard",
    llm_factory: Callable[[dict[str, Any]], Any] | None = None,
    run_root: Path | None = None,
    page_chars: int = 6000,
    config: Mapping[str, Any] | None = None,
    graph: Any = None,
    force: bool = False,
    cache: Any = None,
    resolution_cache: Any = None,
    provider: str = "",
    base_url: str = "",
    cost_callback_factory: Callable[..., Any] | None = None,
    prompt_version: str = "",
    save_artifact: bool = True,
) -> dict[str, Any]:
    """Start or load one mapping artifact. A free-profile miss does not call a model.

    ``save_artifact=False`` leaves the shared artifact store untouched after a complete run.
    """
    identity = _request_identity(
        documents,
        nodes,
        model=model,
        graph=graph,
        config=config,
        prompt_version=prompt_version,
        graph_path=graph_path,
    )
    stamped = identity["stamped"]
    prepared = identity["prepared"]
    version = identity["version"]
    resolved = identity["resolved"]
    own_key = identity["key"]
    shared_key = identity["shared_key"]
    key = own_key
    context_fp = readable_context_digest(stamped, prepared, "evaluation-lead-v1")

    def _scope_for(merged: MergeResult) -> str:
        return review_scope_key(
            patient_id=patient_id,
            signal_id=signal_id,
            merged=merged,
        )

    def _publish_cached(merged: MergeResult, scope_id: str) -> None:
        publish_review(
            patient_id,
            merged,
            prepared,
            stamped,
            graph_path=graph_path,
            scope_id=scope_id,
        )

    @contextmanager
    def _artifact_locks() -> Iterator[None]:
        # Shared first, then this graph, so two graphs cannot deadlock.
        if shared_key == own_key:
            with key_lock(("mapping-artifact", own_key)):
                yield
            return
        with key_lock(("mapping-artifact", shared_key)):
            with key_lock(("mapping-artifact", own_key)):
                yield

    with _artifact_locks():
        if not force:
            cached = None
            from_shared = False
            own = _load_artifact(own_key)
            if own is not None and own.get("status") == "complete" and _stored_graph_accepts(own, graph_path):
                cached = own
            elif shared_key != own_key:
                shared = _load_artifact(shared_key)
                if (
                    shared is not None
                    and shared.get("status") == "complete"
                    and _stored_graph_accepts(shared, graph_path)
                ):
                    cached = shared
                    from_shared = True
            if cached is not None:
                changed = False
                if publish:
                    cached_merge = merge_result_from_artifact(cached)
                    scope = _scope_for(cached_merge)
                    _publish_cached(cached_merge, scope)
                    # The stored id is what reasoning reads. Publish and that id
                    # move together, so a pre-change artifact does not keep
                    # sending reasoning to the old folder.
                    if str(cached.get("scope_id") or "") != scope:
                        cached["scope_id"] = scope
                        changed = True
                # A shared entry has no graph in its key. Stamping the caller
                # would attach this graph's path to the other graph's artifact.
                # Only this graph's own entry records its own path.
                if not from_shared and _stamp_own_graph(cached, graph_path):
                    changed = True
                if str(patient_id or "").strip() and not str(cached.get("patient_id") or "").strip():
                    cached["patient_id"] = str(patient_id)
                    changed = True
                if changed:
                    _save_artifact(shared_key if from_shared else own_key, cached)
                returned = dict(cached)
                returned["cache_hit"] = True
                returned["new_spend"] = {"usd": 0.0, "calls": 0, "usd_known": True}
                return returned
        if execution_profile == "free" and stamped:
            return {
                "schema_version": ARTIFACT_SCHEMA,
                "status": "blocked",
                "reason": "mapping required",
                "cache_hit": False,
                "lead_invoked": False,
                "model": model,
                "new_spend": {"usd": 0.0, "calls": 0, "usd_known": True},
                "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
                "rules_projection": {"values": {}, "unknown": [], "policy": "evaluation-lead-v1"},
                "documents": stamped,
                "notes": [],
            }
        if stamped:
            from app.evaluation_cost import current_budget

            budget = current_budget()
            missing = budget is None or budget.limit_usd is None
            zero = budget is not None and budget.limit_usd is not None and float(budget.limit_usd) <= 0
            if missing or zero:
                return {
                    "schema_version": ARTIFACT_SCHEMA,
                    "status": "incomplete",
                    "incomplete": True,
                    "reason": "cost limit 0" if zero else "mapping needs a numeric cost limit",
                    "cache_hit": False,
                    "lead_invoked": False,
                    "model": model,
                    "new_spend": {"usd": 0.0, "calls": 0, "usd_known": True},
                    "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
                    "rules_projection": {
                        "values": {},
                        "unknown": [str(node.get("node_name") or "") for node in prepared],
                        "policy": "evaluation-lead-v1",
                    },
                    "documents": stamped,
                    "notes": [],
                }
            if budget.blocks():
                return {
                    "schema_version": "map-artifact-1",
                    "status": "incomplete",
                    "incomplete": True,
                    "reason": "cost limit",
                    "stopped_reason": "cost_limit",
                    "cache_hit": False,
                    "lead_invoked": False,
                    "model": model,
                    "new_spend": {"usd": 0.0, "calls": 0, "usd_known": True},
                    "rules_projection": {
                        "values": {},
                        "unknown": [str(node.get("node_name") or "") for node in prepared],
                        "policy": "evaluation-lead-v1",
                    },
                    "documents": stamped,
                    "notes": [],
                }
        from app.evaluation_cost import current_budget, load_rows

        sink = current_budget().run_path if current_budget() is not None else None
        before_rows = len(load_rows(sink)) if sink is not None else 0
        factory = _captured_factory(model, llm_factory, provider=provider, base_url=base_url)

        def _counting(spec: dict[str, Any]) -> Any:
            return factory(spec)

        scope_holder: dict[str, str] = {"id": ""}
        publisher = None
        if publish:

            def publisher(merged: Any) -> None:
                scope_id = _scope_for(merged)
                scope_holder["id"] = scope_id
                publish_review(
                    patient_id,
                    merged,
                    prepared,
                    stamped,
                    graph_path=graph_path,
                    scope_id=scope_id,
                )

        try:
            artifact = run_mapping_agent(
                stamped,
                prepared,
                llm_factory=_counting,
                page_chars=page_chars,
                model=model,
                prompt_version=version,
                patient_id=patient_id if publish else "",
                config=resolved,
                run_root=run_root,
                lead_run_root=(Path(run_root) / "lead") if run_root is not None else None,
                cache=cache,
                resolution_cache=resolution_cache,
                graph=graph,
                budget_factory=_outer_budget_only,
                publisher=publisher,
                publish_review_to_app=bool(publish),
                context_fingerprint=context_fp,
                cost_callback_factory=cost_callback_factory,
            )
        except Exception as exc:
            from graph_building.cost import CostLimitReached

            usage = _callback_usage(sink, before_rows)
            try:
                exc.usage = usage  # type: ignore[attr-defined]
            except Exception:
                pass
            if not isinstance(exc, CostLimitReached):
                raise
            from app.evaluation_cost import PriceUnknown

            message = str(exc) or "cost limit"
            priced = isinstance(exc, PriceUnknown) or message == "price unknown: cannot reserve"
            needs = message in {"needs a cost limit", "mapping needs a numeric cost limit", "cost limit 0"}
            body = {
                "schema_version": ARTIFACT_SCHEMA,
                "status": "incomplete",
                "incomplete": True,
                "reason": message,
                "cache_hit": False,
                "model": model,
                "new_spend": usage,
                "usage": usage,
                "rules_projection": {"values": {}, "unknown": [], "policy": "evaluation-lead-v1"},
                "documents": stamped,
                "notes": [],
            }
            if not priced and not needs:
                body["stopped_reason"] = "cost_limit"
            return body
        artifact["request_key"] = key
        artifact["signal_id"] = str(signal_id or "")
        artifact["patient_id"] = str(patient_id or "")
        artifact["graph_path"] = str(graph_path or "")
        artifact["model"] = model
        artifact["provider"] = provider
        artifact["base_url"] = base_url
        artifact["new_spend"] = _callback_usage(sink, before_rows)
        artifact["usage"] = artifact["new_spend"]
        artifact["scope_id"] = scope_holder["id"]
        if publish and not artifact["scope_id"]:
            artifact["scope_id"] = _scope_for(merge_result_from_artifact(artifact))
        if artifact.get("status") == "complete" and save_artifact:
            _save_artifact(key, artifact)
        else:
            artifact["cache_hit"] = False
        return artifact


def replace_mapping_owned_values(current: dict[str, Any] | None, assignments: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Replace mapping-owned scalars. Unknown subjects are removed, other fields stay."""
    from app.patient_assignment_cache import values_from_assignments

    values = dict(current or {})
    projected = values_from_assignments(assignments)
    owned: set[str] = set()
    for row in assignments or []:
        if not isinstance(row, dict):
            continue
        for key in ("subject_key", "node_name"):
            name = str(row.get(key) or "").strip()
            if name:
                owned.add(name)
    for name in owned:
        values.pop(name, None)
    values.update(projected)
    return values


def _resolved_rows(artifact: Mapping[str, Any]) -> dict[str, Any]:
    return {
        str(row.get("node")): {
            "status": row.get("status"),
            "confirmed_value": row.get("confirmed_value"),
            "superseded_values": [item.get("value") for item in row.get("superseded") or []],
            "resolved_by": row.get("resolved_by"),
            "resolved_at": row.get("resolved_at"),
            "comment": row.get("comment"),
        }
        for row in (artifact.get("conflict_resolutions") or [])
        if isinstance(row, Mapping) and row.get("node")
    }


def assignment_rows_from_artifact(nodes: Sequence[Mapping[str, Any]], artifact: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Derived rules rows. Unknown subjects are stored with a null value, not a stale scalar."""
    projection = artifact.get("rules_projection") if isinstance(artifact.get("rules_projection"), dict) else {}
    values = projection.get("values") if isinstance(projection.get("values"), dict) else {}
    unknown = set(projection.get("unknown") or [])
    by_subject = {
        str(row.get("subject_key") or row.get("node_name") or ""): row
        for row in (artifact.get("assignments") or [])
        if isinstance(row, dict)
    }
    rows: list[dict[str, Any]] = []
    for node in nodes:
        subject = str(node.get("subject_key") or node.get("node_name") or "")
        source = dict(by_subject.get(subject) or {})
        if subject in values:
            source.update(node)
            source["value"] = values[subject]
            source["status"] = source.get("status") or "found"
            resolved = _resolved_rows(artifact).get(subject)
            if resolved is not None:
                source["clinician_resolution"] = resolved
        else:
            source.update(node)
            source["value"] = None
            source["status"] = "not_found" if subject in unknown or artifact.get("status") == "complete" else "incomplete"
            source["quotes"] = list(source.get("quotes") or [])
        source["node_name"] = str(node.get("node_name") or subject)
        rows.append(source)
    return rows


def _path_for(key: str) -> Path:
    digest = full_digest({"key": key})
    return artifact_root() / digest[:2] / (digest + ".json")


def _callback_usage(sink: Path | None, before: int) -> dict[str, Any]:
    """Usage from cost rows written during this call. No factory-count substitute."""
    from app.evaluation_cost import load_rows, summarize_rows

    if sink is None:
        return {"usd": None, "calls": None, "usd_known": False}
    rows = load_rows(sink)[before:]
    if not rows:
        return {"usd": None, "calls": None, "usd_known": False}
    summary = summarize_rows(rows)
    return {
        "usd": summary.get("usd"),
        "calls": int(summary.get("calls") or 0),
        "usd_known": bool(summary.get("usd_known")),
    }


def _graph_key_identity(value: object) -> str:
    """Portable graph identity for the mapping cache key.

    Slashes are unified and ``.`` / ``..`` are collapsed. The path stays
    relative when the caller passed a relative path, so the key does not
    depend on the machine. Lookup still compares stored paths with
    ``resolve`` and ``normcase``.
    """
    text = str(value or "").strip().replace("\\", "/")
    if not text:
        return ""
    return os.path.normpath(text).replace("\\", "/")


def _stored_graph_accepts(payload: Mapping[str, Any], graph_path: str) -> bool:
    """True when the stored path is missing or is this call's own graph.

    A stored path for a different graph is that graph's artifact. The caller
    must not adopt it and must not overwrite it.
    """
    stored = str(payload.get("graph_path") or "").strip()
    own = str(graph_path or "").strip()
    if not stored or not own:
        return True
    return _normalized_graph(stored) == _normalized_graph(own)


def _stamp_own_graph(artifact: dict[str, Any], graph_path: str) -> bool:
    """Record this call's graph on its own artifact. Never another graph's path."""
    own = str(graph_path or "").strip()
    if not own or not _stored_graph_accepts(artifact, graph_path):
        return False
    if str(artifact.get("graph_path") or "").strip():
        return False
    artifact["graph_path"] = own
    return True


def _normalized_graph(value: object) -> str:
    """Absolute, case-normalized graph path. Empty stays empty.

    ``resolve`` collapses ``.`` and ``..`` and makes a relative path absolute.
    ``normcase`` folds case on Windows. Slashes are unified first so a
    backslash path compares with a POSIX one.
    """
    text = str(value or "").strip().replace("\\", "/")
    if not text:
        return ""
    try:
        resolved = str(Path(text).resolve())
    except (OSError, RuntimeError):
        resolved = os.path.normpath(text)
    return os.path.normcase(resolved).replace("\\", "/")


def _legacy_graph_matches(
    payload: Mapping[str, Any],
    *,
    signal_id: str,
    patient: str,
    fingerprint: str,
) -> bool:
    """A stored artifact with no graph matches only this exact identity.

    Patient comes from the caller, or from the patient encoded in the signal
    id when the caller omitted it. A passed fingerprint must equal
    ``document_digest`` or ``context_fingerprint``.
    """
    if str(payload.get("signal_id") or "") != signal_id:
        return False
    from symptom_detection.cache_input_versions import patient_id_from_signal

    expected_patient = patient or str(patient_id_from_signal(signal_id) or "").strip()
    if str(payload.get("patient_id") or "") != expected_patient:
        return False
    if fingerprint:
        stored = {
            str(payload.get("document_digest") or ""),
            str(payload.get("context_fingerprint") or ""),
        }
        if fingerprint not in stored:
            return False
    return True


def artifact_for_signal(
    signal_id: str,
    *,
    patient_id: str = "",
    graph_path: str = "",
    document_fingerprint: str = "",
    source_signal_id: str = "",
) -> dict[str, Any] | None:
    """Newest complete mapping artifact for this recording.

    Callers that pass ``patient_id`` skip an artifact that does not carry the
    same patient, including one that never stored the field. A stored
    ``graph_path`` is compared after ``resolve`` and ``normcase``. An artifact
    that never stored ``graph_path`` matches only when the signal, the patient,
    and a passed fingerprint are exact. A source-signal fallback still requires
    the graph. A stored graph that normalizes to a different path is skipped.
    ``document_fingerprint`` matches ``document_digest`` or
    ``context_fingerprint``. An exact ``signal_id`` hit wins over a newer
    source artifact. The scan stays, because saved artifacts are
    content-addressed and have no side index.
    """
    wanted = str(signal_id or "").strip()
    source = str(source_signal_id or "").strip()
    patient = str(patient_id or "").strip()
    graph = _normalized_graph(graph_path)
    fingerprint = str(document_fingerprint or "").strip()
    if not wanted and not (source and patient and graph):
        return None
    root = artifact_root()
    if not root.is_dir():
        return None
    from ecgpipeline.store_writer import read_json
    from mapping.projection import artifact_is_intact

    best: tuple[tuple[int, float], dict[str, Any]] | None = None
    for path in sorted(root.glob("*/*.json")):
        try:
            payload = read_json(path)
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        stored_signal = str(payload.get("signal_id") or "")
        exact = bool(wanted) and stored_signal == wanted
        fallback = bool(source) and stored_signal == source and bool(patient) and bool(graph)
        if not exact and not fallback:
            continue
        if patient and str(payload.get("patient_id") or "") != patient:
            continue
        if graph:
            stored_graph = _normalized_graph(payload.get("graph_path"))
            if stored_graph:
                if stored_graph != graph:
                    continue
            elif not _legacy_graph_matches(
                payload,
                signal_id=wanted,
                patient=patient,
                fingerprint=fingerprint,
            ):
                continue
        if fingerprint:
            stored_digest = str(payload.get("document_digest") or "")
            stored_context = str(payload.get("context_fingerprint") or "")
            if fingerprint not in {stored_digest, stored_context}:
                continue
        if payload.get("status") != "complete" or not artifact_is_intact(payload):
            continue
        try:
            stamp = path.stat().st_mtime
        except OSError:
            stamp = 0.0
        choice = (0 if exact else 1, -stamp)
        if best is None or choice < best[0]:
            best = (choice, payload)
    return None if best is None else best[1]


def load_saved_artifact(key: str) -> dict[str, Any] | None:
    """The mapping artifact stored for ``key``, or None when it is missing or stale."""
    return _load_artifact(str(key or ""))


def _load_artifact(key: str) -> dict[str, Any] | None:
    path = _path_for(key)
    if not path.is_file():
        return None
    from ecgpipeline.store_writer import read_json
    from mapping.projection import artifact_is_intact

    payload = read_json(path)
    if not isinstance(payload, dict) or payload.get("status") != "complete":
        return None
    if str(payload.get("request_key") or "") != key:
        return None
    if not artifact_is_intact(payload):
        return None
    return payload


def _save_artifact(key: str, artifact: Mapping[str, Any]) -> None:
    from ecgpipeline.store_writer import write_json

    path = _path_for(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = dict(artifact)
    body["request_key"] = key
    body["cache_hit"] = False
    write_json(path, body)


# Re-export the pure helper the case session already uses.
__all__ = [
    "MappingVersionUnavailable",
    "mapping_request_key",
    "merge_result_from_artifact",
    "app_mapping_budget",
    "assignment_rows_from_artifact",
    "missing_context_from_assignments",
    "require_mapping_version",
    "run_patient_mapping",
]
