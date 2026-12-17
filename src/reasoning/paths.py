"""Run directory layout for diagnosis reasoning (design §2.4)."""

from __future__ import annotations

from pathlib import Path

from ecgpipeline.paths import GENERATED_ROOT

REASONING_RUNS_ROOT = GENERATED_ROOT / "reasoning_runs"
REASONING_PID_FILENAME = "reasoning.pid"
REPORT_MD_FILENAME = "report.md"
REPORT_JSON_FILENAME = "report.json"
REPORT_SCAFFOLD_FILENAME = "report_scaffold.json"
DEFAULT_AGENT_VERSION = "V10"
REASONING_AGENT_VERSIONS = frozenset({"V8", "V9", "V10"})

_LEGACY_RUN_MARKERS = (
    Path("continuation.json"),
    Path("run_manifest.json"),
    REPORT_MD_FILENAME,
    REPORT_JSON_FILENAME,
    Path("diagnosis_ledger.json"),
    Path("steps") / "lead" / "record.jsonl",
    REASONING_PID_FILENAME,
)


def reasoning_run_dir(
    graph_run_key: str,
    kind: str,
    dataset: str,
    name: str,
    agent_version: str = DEFAULT_AGENT_VERSION,
) -> Path:
    """``data/generated/reasoning_runs/<kb>/<kind>/<dataset>/<name>/<agent>/``."""
    version = str(agent_version or DEFAULT_AGENT_VERSION).strip() or DEFAULT_AGENT_VERSION
    parts = (
        str(graph_run_key or "").strip(),
        str(kind or "").strip(),
        str(dataset or "").strip(),
        str(name or "").strip(),
        version,
    )
    if not all(parts):
        raise ValueError("graph_run_key, kind, dataset, name, and agent_version are required")
    return REASONING_RUNS_ROOT.joinpath(*parts)


def reasoning_run_base_dir(
    graph_run_key: str,
    kind: str,
    dataset: str,
    name: str,
) -> Path:
    """``.../<name>/`` without the agent-version suffix (legacy layout root)."""
    parts = (
        str(graph_run_key or "").strip(),
        str(kind or "").strip(),
        str(dataset or "").strip(),
        str(name or "").strip(),
    )
    if not all(parts):
        raise ValueError("graph_run_key, kind, dataset, and name are required")
    return REASONING_RUNS_ROOT.joinpath(*parts)


def reasoning_run_has_files(run_dir: Path) -> bool:
    """True when ``run_dir`` holds on-disk artifacts from a finished or in-flight run."""
    root = Path(run_dir)
    return any((root / marker).is_file() for marker in _LEGACY_RUN_MARKERS)


def resolve_run_folder(base: Path, agent_version: str = DEFAULT_AGENT_VERSION) -> Path:
    """Pick the versioned subfolder under ``base``."""
    version = str(agent_version or DEFAULT_AGENT_VERSION).strip() or DEFAULT_AGENT_VERSION
    return Path(base) / version


def resolve_reasoning_run_dir(
    graph_run_key: str,
    kind: str,
    dataset: str,
    name: str,
    agent_version: str = DEFAULT_AGENT_VERSION,
) -> Path:
    """Resolve the versioned folder to read for a reasoning run."""
    return resolve_run_folder(
        reasoning_run_base_dir(graph_run_key, kind, dataset, name),
        agent_version,
    )


def parse_reasoning_run_id(run_id: str) -> tuple[str, str, str, str, str]:
    """Split a run id or API path into layout parts and an agent version suffix."""
    parts = [item for item in str(run_id or "").replace("\\", "/").strip("/").split("/") if item]
    if len(parts) < 4:
        raise ValueError("run id must include graph_run_key, kind, dataset, and name")
    agent_version = DEFAULT_AGENT_VERSION
    name_parts = parts[3:]
    if len(parts) >= 5 and parts[-1] in REASONING_AGENT_VERSIONS:
        agent_version = parts[-1]
        name_parts = parts[3:-1]
    if not name_parts:
        raise ValueError("run name is required")
    return parts[0], parts[1], parts[2], "/".join(name_parts), agent_version
