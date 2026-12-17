"""Unified runner for self-contained agent packages under AGENTS_DIR/<name>."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import shutil
import traceback
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Mapping

import yaml

from ecgpipeline.atomic_io import replace_text
from graph_building.load_agents import AgentLoader
from graph_building.checkpointing import CheckpointManager, existing_checkpoint_counter
from graph_building.run_metadata import note_run_finished, note_run_started, write_manifest
from run_records import bound_agent, finalize_manifest, start_manifest
from graph_building.corpus import (
    SourceCatalog,
    check_selection_indices,
    classify_file_status,
    extract_file_names,
    load_latest_sections,
    load_parent_catalog,
    scan_corpus,
    snapshot_builder_selection,
)
from graph_building.paths import default_documents_root
from graph_building.section_ledger import LedgerError, load_ledger
from graph_building.source_selection import (
    SOURCE_SELECTION_ENV,
    SourceSelection,
    check_fork_selection,
    load_source_selection,
    selection_hash,
    write_source_selection_file,
)
from graph_building.continuation import (
    apply_operator_prompt,
    copy_continuation_artifacts,
    load_continuation,
    resolve_parent_run,
    seed_run_workspace,
    write_continuation,
)
from graph_building.run_state import RunState, persist_run, state_dir

__all__ = ["AgentRunner", "apply_fork", "fork_instructions", "resolve_parent_run"]
from graph_building.control import RunStopped, clear_stop
from ecgpipeline.paths import repo_relative
from graph_building.cost import RunCostCallback, resolve_context_length
from graph_building.paths import (
    RUN_DIR,
    MEMORY_FILENAME,
    SKILLS_DIR,
    AGENTS_DIR,
    GRAPH_NAME,
    SOURCE_CATALOG_FILENAME,
    SOURCE_SELECTION_FILENAME,
    MESSAGES_FILENAME,
)
from graph_building.progress import RunProgressLogger
from graph_building.GraphBuilder import GraphBuilder

logger = logging.getLogger(__name__)


class AgentCallbacks:
    """Callbacks passed to an agent package's run() function.

    The agent can call these at natural breakpoints. They are also available
    as LangChain tools through `get_checkpoint_tool` and similar helpers.
    """

    def __init__(self, checkpoint_manager: CheckpointManager):
        self.checkpoint_manager = checkpoint_manager
        self.checkpoint = checkpoint_manager.create_checkpoint


def _load_yaml_config(agent_path: Path) -> dict[str, Any]:
    config_path = agent_path / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Agent config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _load_agent_module(agent_name: str, agent_path: Path) -> ModuleType:
    """Dynamically import the agent package's run.py."""
    run_py = agent_path / "run.py"
    if not run_py.exists():
        raise FileNotFoundError(f"Agent run.py not found: {run_py}")

    spec = importlib.util.spec_from_file_location(
        f"{repo_relative(AGENTS_DIR).replace('/', '.')}.{agent_name}.run",
        run_py,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {run_py}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model_info_from_env() -> dict[str, str]:
    from ecgpipeline.llm_settings import connection_for

    conn = connection_for("kb_building")
    return {
        "model_name": conn.model or "unknown",
        "api_base": conn.base_url or "unknown",
    }


def _roles_for_manifest() -> dict[str, Any]:
    from ecgpipeline.llm_settings import connection_for
    from run_records.redact import redact

    conn = connection_for("kb_building")
    settings = redact(
        {
            "provider": conn.provider,
            "temperature": 0,
            "timeout_s": 180,
            "max_retries": 6,
            "base_url": conn.base_url or "",
        }
    )
    return {
        "builder": {
            "model": conn.model or "unknown",
            "settings": settings if isinstance(settings, dict) else {},
        }
    }


def _sources_for_manifest(catalog: dict[str, Any]) -> list[dict[str, str]]:
    """Source list for ``run_manifest.json``.

    When the package has ``source.json``, ``id`` and ``version`` are that file's
    stable source id and version string. ``extractor_version`` keeps the ``Vn``
    folder the run actually read. Without metadata, ``version`` stays the ``Vn``.
    """
    rows: list[dict[str, str]] = []
    files = catalog.get("files") if isinstance(catalog, dict) else None
    if not isinstance(files, list):
        return rows
    root_raw = catalog.get("documents_root") if isinstance(catalog, dict) else None
    root = Path(str(root_raw)) if root_raw else None
    for item in files:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        extractor_version = str(item.get("latest_version") or "").strip()
        source_id = name
        version = extractor_version
        meta = None
        if root is not None:
            from literature.source_metadata import load_source_metadata

            meta = load_source_metadata(root / name)
        if meta is not None:
            source_id = meta.source_id
            if meta.version:
                version = meta.version
        row = {"id": source_id, "version": version}
        if meta is not None and meta.version and extractor_version:
            row["extractor_version"] = extractor_version
        rows.append(row)
    return rows


def _cost_totals(run_path: Path) -> tuple[dict[str, int], float | None]:
    from graph_building.cost import cost_breakdowns, load_cost_series

    breakdown = cost_breakdowns(load_cost_series(run_path))
    prompt = int(breakdown.get("prompt_tokens") or 0)
    completion = int(breakdown.get("completion_tokens") or 0)
    tokens = {"prompt": prompt, "completion": completion, "total": prompt + completion}
    cost = breakdown.get("total_usd") if breakdown.get("cost_known") else None
    if isinstance(cost, bool) or cost is None:
        return tokens, None
    return tokens, float(cost)


def _finalize_run_record(run_path: Path, status: str) -> None:
    try:
        from graph_building.citation_audit import audit_add_citation_commits

        audit_add_citation_commits(run_path)
    except Exception:
        pass
    try:
        tokens, cost = _cost_totals(run_path)
        finalize_manifest(run_path, status=status, tokens=tokens, cost_usd=cost)
    except Exception:
        return


def _selection_path(run_path: Path, explicit: str | None) -> Path:
    """The job's own selection file. The process environment never chooses the input."""
    return Path(explicit) if explicit else Path(run_path) / SOURCE_SELECTION_FILENAME


def _bind_selection_env(run_path: Path, explicit: str | None) -> None:
    """Point the loaders at this job's file, or at none: a warm worker must not carry the last job's."""
    path = _selection_path(run_path, explicit)
    if path.is_file():
        os.environ[SOURCE_SELECTION_ENV] = str(path.resolve())
    else:
        os.environ.pop(SOURCE_SELECTION_ENV, None)


def _ensure_source_selection(run_path: Path, explicit: str | None = None) -> SourceSelection:
    """Load the run's selection, or raise SelectionError before any model call.

    The path is the job's (``explicit``) or ``run_path/source_selection.json``. With neither
    given, the explicit list of every section is written, so the hash still covers what the
    run reads. A selection that was given must be complete.
    """
    path = _selection_path(run_path, explicit)
    if not explicit and not path.is_file():
        write_source_selection_file(path, snapshot_builder_selection())
    selection = load_source_selection(path)
    check_selection_indices(selection, default_documents_root())
    os.environ[SOURCE_SELECTION_ENV] = str(path.resolve())
    return selection


class OpenSectionsError(RuntimeError):
    """The lead ended while allowed sections had no terminal ledger state."""

    def __init__(self, section_ids: list[str]) -> None:
        self.section_ids = list(section_ids)
        shown = ", ".join(self.section_ids[:20])
        super().__init__(f"{len(self.section_ids)} sections have no terminal state: {shown}")


def _write_source_catalog(run_path: Path) -> dict[str, Any]:
    catalog = scan_corpus()
    payload = catalog.to_json()
    path = run_path / SOURCE_CATALOG_FILENAME
    replace_text(path, json.dumps(payload, indent=2) + "\n")
    return payload


def _relpath(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def apply_fork(
    kg_builder: GraphBuilder,
    checkpoint_manager: CheckpointManager,
    fork_from: str,
    run_path: Path,
    *,
    catalog: SourceCatalog | None = None,
    runs_dir: Path | None = None,
) -> dict[str, Any]:
    """Copy one parent state manifest, classify corpus files, checkpoint the inherited graph."""
    parent_dir = resolve_parent_run(fork_from, runs_dir=runs_dir)
    dest = Path(run_path)
    dest.mkdir(parents=True, exist_ok=True)
    copy_continuation_artifacts(
        parent_dir,
        dest,
        skip=(str(MESSAGES_FILENAME),),
        status="forked",
    )
    state = RunState.load(dest)
    state.attach_graph(kg_builder)
    parent_skills = parent_dir / SKILLS_DIR
    dest_skills = dest / SKILLS_DIR
    if parent_skills.is_dir():
        dest_skills.mkdir(parents=True, exist_ok=True)
        for skill_file in parent_skills.glob("*.md"):
            shutil.copy2(skill_file, dest_skills / skill_file.name)

    parent_catalog = load_parent_catalog(parent_dir)
    catalog = catalog if catalog is not None else scan_corpus()
    file_status = classify_file_status(catalog, parent_catalog)

    checkpoint_manager.create_checkpoint(
        f"forked_from_{parent_dir.name}",
        note=f"Inherited graph from {parent_dir.name}",
    )

    extra = {
        "parent_run": parent_dir.name,
        "parent_graph": _relpath(state_dir(parent_dir)),
        "parent_catalog": _relpath(parent_dir / SOURCE_CATALOG_FILENAME),
        "file_status": {
            name: {
                "status": info.get("status"),
                "latest_version": info.get("latest_version"),
                "parent_version": info.get("parent_version"),
            }
            for name, info in file_status.items()
        },
        "parent_node_count": kg_builder.G.number_of_nodes(),
        "parent_edge_count": kg_builder.G.number_of_edges(),
    }
    return {"file_status": file_status, "extra": extra}


def fork_instructions(
    config: Mapping[str, Any],
    *,
    orchestrator: bool = False,
    single_agent: bool = False,
    get_sections: bool = True,
) -> str:
    """Human-task preamble: from-scratch vs fork, including new/updated/existing duties."""
    fork = config.get("fork") or {}
    file_status = config.get("file_status") or {}
    compare_tools = (
        "list_versions and get_sections"
        if get_sections
        else "list_files and list_sections"
    )
    if not fork:
        return (
            "This is a from-scratch run. Extract ECG knowledge from every literature file "
            "into a coherent knowledge graph (ECG, Patient, diagnoses, rules, qualifiers).\n"
            "current_version of each file is the operator-selected edition for this run. "
            f"Other stored editions remain listed via {compare_tools} "
            "if you need to compare.\n"
        )
    continuation = fork.get("continuation") or {}
    if continuation:
        hint = continuation.get("resume_hint") or ""
        last = continuation.get("last_progress") or {}
        lines = [
            f"This run CONTINUES `{fork.get('parent_run')}`. The graph, memory, tasks, "
            "node history, and section visits were copied from that run.",
        ]
        if single_agent:
            lines.append(
                "Finish remaining diagnosis trees. Delete inherited nodes the current "
                "editions contradict. Keep the ones that still hold. Then audit."
            )
        else:
            lines.append("Do not wipe inherited nodes. Finish remaining diagnosis trees, then audit.")
        lines.append(f"Last recorded progress: {last.get('percent', '?')}% — {last.get('note') or ''}")
        if hint:
            lines.append(f"Resume hint: {hint}")
        if orchestrator and not single_agent:
            lines.append("Ping report_progress often as you resume.")
        return "\n".join(lines) + "\n"

    parent = fork.get("parent_run")
    lines = [
        f"This run forks `{parent}`. The knowledge graph already contains the parent run's nodes.",
        "Treat files according to status:",
        "- new: extract fully, then align new claims with existing nodes "
        "(query_node_names) instead of duplicating.",
        "- updated: same file_name with a different current edition. Use "
        + (
            "list_versions, open both parent_version and current_version with get_sections, review how the file "
            if get_sections
            else "list_files, list both parent_version and current_version with list_sections, then ask_sections, review how the file "
        )
        + "changed, catch corrections, and apply them. Encode from the current (selected) edition; "
        "other editions are for comparison.",
        "- existing: already in the graph. Browse with "
        + (
            "get_sections, find_sections_about, find_sections_mentioning, or find_exact_text "
            if get_sections
            else "list_sections and find_sections "
        )
        + "if you need to double-check or link a new claim to an old citation.",
    ]
    if single_agent:
        lines.append(
            "The graph should match what is true in the selected editions. "
            "Delete inherited nodes those editions contradict. Keep the ones that still hold. "
            "Existing files stay browseable by default; an operator prompt may ask to "
            "re-read or re-encode them. Operator notes, when present, are job context — "
            "you decide what is true."
        )
    else:
        lines.append(
            "Do not wipe or rebuild nodes from existing files unless a citation is wrong."
        )
    lines.extend(
        [
            (
                "list_unprocessed_sections lists only new and updated files. Every file and every "
                "stored version remains readable via list_files, list_versions, list_sections, "
                "get_sections, find_sections_about, find_sections_mentioning, and find_exact_text."
                if get_sections
                else "Every file and every stored version remains readable via list_files, "
                "list_sections, and find_sections. Pass a section id to ask_sections."
            ),
            f"A checkpoint `forked_from_{parent}` is the inherited-graph baseline for audits.",
            f"File status:\n{json.dumps(file_status, ensure_ascii=False, indent=2)}",
        ]
    )
    if orchestrator and not single_agent:
        lines.append(
            "Spawn research sub-agents on new and updated files only. "
            "The graph writer may still query_node_names and inspect inherited nodes."
        )
    return "\n".join(lines) + "\n"


def _document_overview(
    file_status: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for doc in load_latest_sections():
        file_name = doc.metadata.get("file_name")
        row: dict[str, Any] = {
            "source_id": doc.metadata.get("source_id"),
            "file_name": file_name,
            "version": doc.metadata.get("version"),
            "virtual_path": doc.metadata.get("virtual_path"),
            "index": int(doc.metadata.get("index", 0)),
            "title": doc.metadata.get("title", ""),
            "has_content": bool(doc.page_content.strip()),
        }
        if file_status:
            info = file_status.get(str(file_name), {})
            row["status"] = info.get("status")
            row["parent_version"] = info.get("parent_version")
            row["available_versions"] = info.get("available_versions")
        rows.append(row)
    return rows


def _with_audit(extra: dict[str, Any], audit: dict[str, Any] | None) -> dict[str, Any]:
    """Merge an audit summary into an existing extra dict."""
    if audit:
        extra["audit"] = audit
    return extra


class AgentRunner:
    """Load and execute a self-contained agent package."""

    def __init__(
        self,
        agent_name: str,
        run_name: str | None = None,
        fork_from: str | None = None,
        continue_from: str | None = None,
        user_prompt: str | None = None,
        resume_thread: bool = False,
        source_selection: str | None = None,
    ):
        self.agent_name = agent_name
        self.agent_path = AGENTS_DIR / agent_name
        if not self.agent_path.exists():
            raise FileNotFoundError(f"Agent package not found: {self.agent_path}")

        self.config = _load_yaml_config(self.agent_path)
        self.agent_module = _load_agent_module(agent_name, self.agent_path)

        self.loader = AgentLoader(run_name=run_name)

        self.loader.run_path.mkdir(parents=True, exist_ok=True)
        self.source_selection = str(source_selection or "").strip() or None
        _bind_selection_env(self.loader.run_path, self.source_selection)

        self.memory_file = self.loader.run_path / MEMORY_FILENAME
        self.skills_path = self.loader.run_path / SKILLS_DIR
        self.checkpoint_manager = CheckpointManager(
            run_path=self.loader.run_path,
            kg_builder=self.loader.KG_builder,
            memory_file=self.memory_file,
            skills_dir=self.skills_path,
            agent_name=agent_name,
            counter_start=existing_checkpoint_counter(self.loader.run_path) if resume_thread else 0,
        )

        self.fork_from = (fork_from or continue_from or "").strip() or None
        self.continue_from = (continue_from or "").strip() or None
        self.resume_thread = bool(resume_thread)
        self.user_prompt = None if user_prompt is None else str(user_prompt).strip()
        self.file_status: dict[str, dict[str, Any]] | None = None
        if self.resume_thread:
            parent_catalog = load_parent_catalog(self.loader.run_path)
            self.file_status = classify_file_status(scan_corpus(), parent_catalog)
            self.config["file_status"] = self.file_status
            self.config["resume_thread"] = True
        else:
            if self.continue_from:
                parent = resolve_parent_run(self.continue_from)
                if parent.resolve() != self.loader.run_path.resolve():
                    copy_continuation_artifacts(
                        parent,
                        self.loader.run_path,
                        skip=(str(MESSAGES_FILENAME),),
                        status="forked",
                    )
            if self.fork_from:
                forked = apply_fork(
                    self.loader.KG_builder,
                    self.checkpoint_manager,
                    self.fork_from,
                    self.loader.run_path,
                )
                self.file_status = forked["file_status"]
                extra = forked["extra"]
                if self.continue_from:
                    extra["continuation"] = load_continuation(resolve_parent_run(self.continue_from)) or {}
                self.config["fork"] = extra
                self.config["file_status"] = self.file_status
                reset_gate = getattr(self.agent_module, "reset_fork_audit", None)
                if callable(reset_gate) and not self.continue_from:
                    reset_gate(self.loader.run_path)
        seed_run_workspace(
            self.loader.run_path,
            agent_name=agent_name,
            kg_builder=self.loader.KG_builder,
        )

    def run(
        self,
        documents: list[dict[str, Any]] | None = None,
        stream: bool = True,
    ) -> dict[str, Any]:
        """Execute the loaded agent and persist all artifacts."""
        model_info = _model_info_from_env()
        run_path = self.loader.run_path
        run_name = self.loader.run_name.name if isinstance(self.loader.run_name, Path) else str(self.loader.run_name)

        selection = _ensure_source_selection(run_path, self.source_selection)
        if self.fork_from:
            parent = resolve_parent_run(self.fork_from)
            if parent.resolve() != run_path.resolve():
                try:
                    inherited = load_ledger(run_path)
                except LedgerError:
                    inherited = {}
                check_fork_selection(selection, parent, inherited)
        from run_records.provenance import set_selection_hash

        set_selection_hash(run_path, selection_hash(selection))
        # Initial manifest: running
        source_catalog = _write_source_catalog(run_path)
        apply_operator_prompt(run_path, self.user_prompt)
        document_overview = (
            _document_overview(self.file_status) if documents is None else documents
        )
        extra: dict[str, Any] = {
            "source_catalog": source_catalog,
            "selection_hash": selection_hash(selection),
        }
        if self.config.get("fork"):
            extra["fork"] = self.config["fork"]
        write_manifest(
            run_path=run_path,
            agent_name=self.agent_name,
            model_info=model_info,
            status="running",
            document_overview=document_overview,
            extra=extra,
        )
        start_manifest(
            run_path,
            roles=_roles_for_manifest(),
            sources=_sources_for_manifest(source_catalog),
            metadata={"agent_name": self.agent_name},
            kind="kb_build",
            run_id=run_name,
            reset=not self.resume_thread,
        )
        extract = extract_file_names(self.file_status)
        if extract is None:
            total_documents = len(document_overview)
        else:
            total_documents = sum(
                1 for row in document_overview if row.get("file_name") in extract
            )
        clear_stop(run_path)
        write_continuation(
            run_path,
            status="running",
            agent_name=self.agent_name,
            note="Run in progress.",
        )
        note_run_started(run_path)
        state = RunState.load(run_path)
        state.attach_graph(self.loader.KG_builder)
        progress_logger = RunProgressLogger(
            run_path,
            print_to_stdout=stream,
            total_documents=total_documents,
            agent_id=self.agent_name,
            role="builder",
        )
        self.checkpoint_manager._progress_logger = progress_logger
        progress_logger._sync_from_logs()
        cost_cb = RunCostCallback(
            run_path,
            model_info["model_name"],
            progress_logger,
            context_length=resolve_context_length(model_info["model_name"]),
        )
        existing = list(getattr(self.loader.llm, "callbacks", None) or [])
        self.loader.llm.callbacks = existing + [cost_cb]

        callbacks = AgentCallbacks(checkpoint_manager=self.checkpoint_manager)

        result: dict[str, Any] = {}
        if cost_cb.context_length:
            self.config["context_length"] = cost_cb.context_length

        try:
            run_fn = getattr(self.agent_module, "run")
            from ecgpipeline.llm_settings import embedding_price_snapshot, resolve_embedding_model
            from ecgpipeline.paid_attempt import price_snapshot

            try:
                embedding_prices = embedding_price_snapshot(resolve_embedding_model())
            except Exception:
                embedding_prices = None
            with price_snapshot(embedding_prices):
                with bound_agent(run_path, agent_id=self.agent_name, role="builder"):
                    result = run_fn(
                        agent_loader=self.loader,
                        documents=document_overview,
                        config=self.config,
                        callbacks=callbacks,
                        progress_logger=progress_logger,
                    ) or {}

            open_sections = getattr(self.agent_module, "open_sections", None)
            if callable(open_sections):
                still_open = list(open_sections(run_path))
                if still_open:
                    raise OpenSectionsError(still_open)
            progress_logger.on_complete(result.get("summary", "Agent run completed."))

            # Ensure final graph is saved
            self.checkpoint_manager.save_final_graph()
            persist_run(run_path)

            from graph_building.evaluation import compute_graph_metrics

            metrics = compute_graph_metrics(self.loader.KG_builder.G)
            result.setdefault("metrics", metrics)
            note_run_finished(run_path)
            audit = self._audit_summary(run_path, "completed", progress_logger)

            write_manifest(
                run_path=run_path,
                agent_name=self.agent_name,
                model_info=model_info,
                status="completed",
                document_overview=document_overview,
                final_graph_path=str(GRAPH_NAME),
                checkpoint_history=self.checkpoint_manager.history,
                audit_history=result.get("audit_history", []),
                metrics=metrics,
                extra=_with_audit({"agent_output": result.get("summary")}, audit),
            )
            _finalize_run_record(run_path, "completed")
            write_continuation(
                run_path,
                status="completed",
                agent_name=self.agent_name,
                note=str(result.get("summary") or "completed"),
            )

        except RunStopped:
            try:
                self.checkpoint_manager.save_final_graph()
            except Exception:
                pass
            try:
                persist_run(run_path)
            except Exception:
                pass
            if self.agent_name not in {"V7", "V8"}:
                try:
                    self.checkpoint_manager.create_checkpoint("stopped", note="Operator stop")
                except Exception:
                    pass
            note_run_finished(run_path)
            audit = None
            try:
                audit = self._audit_summary(run_path, "stopped", progress_logger)
            except Exception:
                audit = None
            write_continuation(
                run_path,
                status="stopped",
                agent_name=self.agent_name,
                note="Stopped by operator. Graph, memory, tasks, and history were saved.",
            )
            write_manifest(
                run_path=run_path,
                agent_name=self.agent_name,
                model_info=model_info,
                status="stopped",
                document_overview=document_overview,
                final_graph_path=str(GRAPH_NAME),
                checkpoint_history=self.checkpoint_manager.history,
                extra=_with_audit({"stopped": True}, audit),
            )
            _finalize_run_record(run_path, "stopped")
            return {"summary": "Stopped by operator", "stopped": True}

        except Exception as exc:
            error_info = {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }

            progress_logger.on_error(error_info["type"], error_info["message"])
            note_run_finished(run_path)

            # Save whatever graph we have so far
            try:
                self.checkpoint_manager.save_final_graph()
            except Exception:
                pass
            audit = None
            try:
                audit = self._audit_summary(run_path, "failed", progress_logger)
            except Exception:
                audit = None

            write_manifest(
                run_path=run_path,
                agent_name=self.agent_name,
                model_info=model_info,
                status="failed",
                document_overview=document_overview,
                final_graph_path=str(GRAPH_NAME),
                checkpoint_history=self.checkpoint_manager.history,
                error_info=error_info,
                extra=_with_audit(
                    {"open_sections": exc.section_ids} if isinstance(exc, OpenSectionsError) else {},
                    audit,
                ),
            )
            _finalize_run_record(run_path, "failed")
            raise

        return result

    def _audit_summary(
        self,
        run_path: Path,
        terminal: str,
        progress_logger: Any,
    ) -> dict[str, Any] | None:
        """Call the agent package hook when this run opted into audit flags."""
        hook = getattr(self.agent_module, "audit_summary", None)
        if hook is None:
            return None
        from graph_building.run_state import get_run_state

        try:
            state = get_run_state(run_path)
        except Exception:
            return None
        if "audit_flags" not in state._store_specs:
            return None
        try:
            summary = hook(run_path, terminal=terminal, progress_logger=progress_logger)
        except Exception:
            logger.exception("audit hook failed; keeping status %s", terminal)
            return None
        return summary if isinstance(summary, dict) else None
