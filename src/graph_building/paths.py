from pathlib import Path

from ecgpipeline.paths import AGENTS_DIR, GRAPH_BUILDING_ROOT, LITERATURE_ROOT, RUNS_DIR

# Base directories (absolute, repo-rooted)
RUN_DIR = RUNS_DIR
SKILLS_DIR = Path("skills/")

# File names
MEMORY_FILENAME = Path("memory.json")
BOOK_DOCUMENTS_FILENAME = Path("book_documents.jsonl")
SOURCE_CATALOG_FILENAME = Path("source_catalog.json")
SOURCE_SELECTION_FILENAME = Path("source_selection.json")

GRAPH_NAME = Path("Graph.graphml")
RUN_MANIFEST_NAME = Path("run_manifest.json")
WORKERS_FILENAME = Path("workers.jsonl")
AGENT_LOG_NAME = Path("agent.log")
AUDIT_LOG_NAME = Path("audit.jsonl")
SECTION_REASONING_FILENAME = Path("section_reasoning.json")
NODE_HISTORY_FILENAME = Path("node_history.json")
TASKS_FILENAME = Path("tasks.json")
DIAGNOSIS_CONCEPTS_FILENAME = Path("diagnosis_concepts.json")
PENDING_TREE_FILENAME = Path("pending_tree.json")
PROGRESS_FILENAME = Path("progress.json")
COST_FILENAME = Path("cost.jsonl")  # the job ledger (runs/<job>/cost.jsonl); no builder run folder has one
CONTINUATION_FILENAME = Path("continuation.json")
OPERATOR_PROMPT_FILENAME = Path("operator_prompt.md")
CONTEXT_OFFLOAD_FILENAME = Path("context_offload.jsonl")
CONTEXT_REQUESTS_FILENAME = Path("context_requests.jsonl")
TOOL_ARGS_FILENAME = Path("tool_args.jsonl")
SECTION_LEDGER_FILENAME = Path("section_ledger.json")
FINDINGS_FILENAME = Path("findings.json")
GLOBAL_RULES_FILENAME = Path("global_rules.json")
PLAYBOOK_FILENAME = Path("playbook.json")
UNLOCKED_TOOLS_FILENAME = Path("unlocked_tools.json")
MESSAGES_FILENAME = Path("messages.json")
STOP_FILENAME = Path("stop.json")
BUILDER_PID_FILENAME = Path("builder.pid")

# Checkpoint sub-paths
CHECKPOINTS_DIR = Path("checkpoints")
CHECKPOINT_SKILLS_DIR_NAME = Path("skills")

BUILTIN_SOURCE_ID = "-1"


def default_documents_root() -> Path:
    """Literature JSONL root (``data/literature``), overridable via DOCUMENTS_ROOT."""
    return LITERATURE_ROOT


DOCUMENTS_ROOT = LITERATURE_ROOT


def generate_run_name() -> Path:
    """Generate a unique run name using timestamp."""
    from datetime import datetime

    return Path(datetime.now().strftime("run_%Y%m%d_%H%M%S"))


def materialize_agent_files(result: dict, workspace_root: Path = Path(".")) -> list[dict[str, str]]:
    """Persist Deep Agents virtual files (result['files']) to local disk."""
    persisted_files = []
    files = result.get("files", {}) or {}
    for virtual_path, payload in files.items():
        content = payload.get("content", "") if isinstance(payload, dict) else str(payload)
        relative_path = Path(str(virtual_path).lstrip("/\\"))
        target_path = workspace_root / relative_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(content, encoding="utf-8")
        persisted_files.append({"path": str(target_path), "content": content})

    return persisted_files
