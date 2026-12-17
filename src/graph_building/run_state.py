"""In-memory run state, versioned persistence, and worker-result apply.

Memory is the source of truth after ``RunState.load``. Writes go through one
transaction; readers take a snapshot of references. File I/O happens at commit
points, outside ``state.lock``, into never-reused ``state/`` files.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import threading
import uuid
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any

import psutil

from graph_building.paths import (
    BUILDER_PID_FILENAME,
    CONTEXT_OFFLOAD_FILENAME,
    DIAGNOSIS_CONCEPTS_FILENAME,
    FINDINGS_FILENAME,
    GLOBAL_RULES_FILENAME,
    GRAPH_NAME,
    MEMORY_FILENAME,
    NODE_HISTORY_FILENAME,
    PENDING_TREE_FILENAME,
    SECTION_LEDGER_FILENAME,
    TASKS_FILENAME,
    UNLOCKED_TOOLS_FILENAME,
    WORKERS_FILENAME,
)
from run_records.log_streams import (
    ExecutionLogCursor,
    LOG_STREAM_EXECUTION,
    LOG_STREAM_OFFLOAD,
    LOG_STREAM_RUN,
    LOG_STREAM_WORKERS,
    RunLogs,
    get_run_logs,
)

logger = logging.getLogger(__name__)

STATE_DIRNAME = "state"
MANIFEST_STEM = "manifest"
MANIFEST_FORMAT = 1
VERSION_WIDTH = 6
KEEP_RECENT_MANIFESTS = 3
CONSECUTIVE_SAVE_FAILURES_STOP = 3
REPLACE_BACKOFF_START_S = 0.05
REPLACE_BACKOFF_CAP_S = 1.0
REPLACE_BUDGET_S = 10.0
MANIFEST_NAME_RE = re.compile(r"^manifest\.v(\d+)\.json$")

FINDINGS_STORE = "findings"
LEDGER_STORE = "section_ledger"
RULES_STORE = "global_rules"
PLAYBOOK_STORE = "playbook"
GRAPH_STORE = "graph"
AUDIT_FLAGS_STORE = "audit_flags"
NODE_HISTORY_STORE = "node_history"
MEMORY_STORE = "memory"
TASKS_STORE = "tasks"
UNLOCKED_TOOLS_STORE = "unlocked_tools"
DIAGNOSIS_CONCEPTS_STORE = "diagnosis_concepts"
PENDING_TREE_STORE = "pending_tree"
PENDING_TREE_SCHEMA = 3

_REGISTRY_LOCK = threading.Lock()
_REGISTRY: dict[str, "RunState"] = {}


class RunStateError(Exception):
    """Load or persist failed for a named store or manifest."""


class StoreRegistryError(KeyError):
    """A store name is not in ``STORES``."""


@dataclass(frozen=True)
class StoreSpec:
    """How one store is named on disk and folded into a snapshot.

    ``rows_key`` is the dict inside the payload that ``Transaction.update``
    edits (``findings``, ``sections``, ``entries``). ``None`` means the payload
    itself is the row mapping, or the store is replaced as a whole.
    """

    name: str
    stem: str
    ext: str = ".json"
    kind: str = "json"
    rows_key: str | None = None
    blank: Callable[[], dict[str, Any]] = field(repr=False, default=dict)
    serializer: Callable[[Any], bytes] = field(repr=False, default=lambda value: b"")
    loader: Callable[[bytes], Any] = field(repr=False, default=lambda data: {})
    opt_in: bool = False

    @property
    def filename_stem(self) -> str:
        return self.stem


STORES: dict[str, StoreSpec] = {}


def register_store(spec: StoreSpec) -> StoreSpec:
    """Add or replace a store. Issue 2 registers graph and the small stores here."""
    STORES[spec.name] = spec
    return spec


def unfrozen_copy(graph: Any) -> Any:
    """Deep-copy a possibly frozen NetworkX graph into a mutable graph.

    ``G.copy()`` of a frozen graph stays frozen, so CoW has to rebuild.
    """
    import copy as copy_mod
    import networkx as nx

    if graph is None:
        return nx.DiGraph()
    cls = graph.__class__ if hasattr(graph, "add_node") else nx.DiGraph
    copied = cls()
    copied.graph.update(copy_mod.deepcopy(dict(graph.graph)))
    for node, data in graph.nodes(data=True):
        copied.add_node(node, **copy_mod.deepcopy(dict(data)))
    for src, dst, data in graph.edges(data=True):
        copied.add_edge(src, dst, **copy_mod.deepcopy(dict(data)))
    return copied


def dumps_graph_store(value: Any) -> bytes:
    from graph_building.graph_saving import dumps_graphml

    graph = getattr(value, "G", value)
    if graph is None:
        import networkx as nx

        graph = nx.DiGraph()
    return dumps_graphml(graph)


def loads_graph_store(data: bytes) -> Any:
    from graph_building.graph_saving import loads_graphml_bytes

    return loads_graphml_bytes(data)


def freeze(value: Any) -> Any:
    """Deep-freeze mappings and sequences so a committed value cannot be mutated."""
    if isinstance(value, MappingProxyType):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    if isinstance(value, set):
        return tuple(freeze(item) for item in value)
    return value


def thaw(value: Any) -> Any:
    """Deep-copy a frozen value into mutable dicts and lists."""
    if isinstance(value, Mapping):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw(item) for item in value]
    return value


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return dict(obj)
    if isinstance(obj, tuple):
        return list(obj)
    raise TypeError(f"{type(obj).__name__} is not JSON serializable")


def dumps_json(value: Any) -> bytes:
    text = json.dumps(
        thaw(value),
        ensure_ascii=False,
        indent=2,
        default=_json_default,
    )
    return (text + "\n").encode("utf-8")


def loads_json(data: bytes) -> Any:
    payload = json.loads(data.decode("utf-8"))
    if not isinstance(payload, dict):
        raise RunStateError("store JSON must be an object")
    return payload


def _blank_findings() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "next_worker": 1,
        "findings": {},
        "sections": {},
    }


def _blank_ledger() -> dict[str, Any]:
    return {"schema_version": 1, "sections": {}}


def _blank_rules() -> dict[str, Any]:
    return {"schema_version": 1, "rules": []}


def _blank_graph() -> Any:
    import networkx as nx

    return nx.DiGraph()


def _blank_node_history() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "run_id": "",
        "events": [],
        "entries": [],
        "extracted": {},
    }


def _blank_memory() -> dict[str, Any]:
    return {"memory": []}


def _blank_tasks() -> dict[str, Any]:
    return {"tasks": []}


def _blank_unlocked_tools() -> dict[str, Any]:
    return {"skills": [], "tools": []}


def _blank_diagnosis_concepts() -> dict[str, Any]:
    return {"schema_version": 1, "concepts": [], "reviewed": []}


def _blank_pending_tree() -> dict[str, Any]:
    return {"schema_version": PENDING_TREE_SCHEMA, "draft": {}, "problems": []}


def _blank_audit_flags() -> dict[str, Any]:
    return {"rows": {}, "reviews": {}, "refusals": 0, "status": ""}


def _stem(filename: str) -> str:
    path = Path(filename)
    return path.stem


register_store(
    StoreSpec(
        name=FINDINGS_STORE,
        stem=_stem(str(FINDINGS_FILENAME)),
        rows_key="findings",
        blank=_blank_findings,
        serializer=dumps_json,
        loader=loads_json,
    )
)
register_store(
    StoreSpec(
        name=LEDGER_STORE,
        stem=_stem(str(SECTION_LEDGER_FILENAME)),
        rows_key="sections",
        blank=_blank_ledger,
        serializer=dumps_json,
        loader=loads_json,
    )
)
register_store(
    StoreSpec(
        name=RULES_STORE,
        stem=_stem(str(GLOBAL_RULES_FILENAME)),
        blank=_blank_rules,
        serializer=dumps_json,
        loader=loads_json,
    )
)
register_store(
    StoreSpec(
        name=GRAPH_STORE,
        stem=_stem(str(GRAPH_NAME)),
        ext=".graphml",
        kind="graphml",
        blank=_blank_graph,
        serializer=dumps_graph_store,
        loader=loads_graph_store,
    )
)
register_store(
    StoreSpec(
        name=AUDIT_FLAGS_STORE,
        stem="audit_flags",
        blank=_blank_audit_flags,
        serializer=dumps_json,
        loader=loads_json,
        opt_in=True,
    )
)
register_store(
    StoreSpec(
        name=NODE_HISTORY_STORE,
        stem=_stem(str(NODE_HISTORY_FILENAME)),
        blank=_blank_node_history,
        serializer=dumps_json,
        loader=loads_json,
    )
)
register_store(
    StoreSpec(
        name=MEMORY_STORE,
        stem=_stem(str(MEMORY_FILENAME)),
        blank=_blank_memory,
        serializer=dumps_json,
        loader=loads_json,
    )
)
register_store(
    StoreSpec(
        name=TASKS_STORE,
        stem=_stem(str(TASKS_FILENAME)),
        blank=_blank_tasks,
        serializer=dumps_json,
        loader=loads_json,
    )
)
register_store(
    StoreSpec(
        name=UNLOCKED_TOOLS_STORE,
        stem=_stem(str(UNLOCKED_TOOLS_FILENAME)),
        blank=_blank_unlocked_tools,
        serializer=dumps_json,
        loader=loads_json,
    )
)
register_store(
    StoreSpec(
        name=DIAGNOSIS_CONCEPTS_STORE,
        stem=_stem(str(DIAGNOSIS_CONCEPTS_FILENAME)),
        blank=_blank_diagnosis_concepts,
        serializer=dumps_json,
        loader=loads_json,
    )
)
register_store(
    StoreSpec(
        name=PENDING_TREE_STORE,
        stem=_stem(str(PENDING_TREE_FILENAME)),
        blank=_blank_pending_tree,
        serializer=dumps_json,
        loader=loads_json,
    )
)


def state_dir(run_dir: Path) -> Path:
    return Path(run_dir) / STATE_DIRNAME


def versioned_filename(stem: str, version: int, ext: str = ".json") -> str:
    return f"{stem}.v{int(version):0{VERSION_WIDTH}d}{ext}"


def manifest_filename(version: int) -> str:
    return versioned_filename(MANIFEST_STEM, version, ".json")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_key(run_dir: Path) -> str:
    root = Path(run_dir)
    try:
        return str(root.resolve())
    except OSError:
        return str(root)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _spec(name: str) -> StoreSpec:
    spec = STORES.get(name)
    if spec is None:
        raise StoreRegistryError(name)
    return spec


@dataclass(frozen=True)
class SnapshotGraph:
    """Frozen NetworkX graph captured at snapshot time.

    ``G`` is the object readers iterate. A later commit swaps the live
    builder's ``G``; this reference stays on the frozen copy.
    """

    G: Any


@dataclass(frozen=True)
class Snapshot:
    """References to the committed stores and the frozen graph."""

    version: int
    stores: Mapping[str, Any]
    graph: Any | None = None
    in_flight: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    next_worker: int = 1
    store_specs: Mapping[str, StoreSpec] = field(default_factory=lambda: STORES)

    def store(self, name: str) -> Any:
        if name in self.stores:
            return self.stores[name]
        spec = self.store_specs.get(name)
        if spec is None:
            raise StoreRegistryError(name)
        return freeze(spec.blank())

    def payload(self, name: str) -> dict[str, Any]:
        return thaw(self.store(name))


class Transaction:
    """Copy-on-write draft owned by the thread that opened it.

    Commit installs frozen values; abort drops the draft. Mutators refuse every other thread.
    The graph draft lives here too and is published only at commit.
    """

    def __init__(self, state: "AgentRunState", label: str) -> None:
        self.state = state
        self.label = label
        self.owner = threading.get_ident()
        self._draft: dict[str, Any] = {}
        self._touched: set[str] = set()
        self._committed = False
        self._closed = False
        self._graph_draft: Any = None
        self.citations: list[tuple[str, str, str]] = []

    def _check_owner(self) -> None:
        if threading.get_ident() != self.owner:
            raise RuntimeError(
                f"transaction {self.label!r} belongs to another thread; it cannot be used here"
            )

    @property
    def graph_draft(self) -> Any:
        """The draft DiGraph, or None until the graph is first touched."""
        return self._graph_draft

    def touch_graph(self) -> Any:
        """Copy-on-write the committed graph on the first mutation. Returns the draft DiGraph."""
        self._check_owner()
        builder = self.state.graph
        if builder is None:
            return None
        if self._graph_draft is None:
            committed = getattr(builder, "_G", None)
            if committed is None:
                return None
            self._graph_draft = unfrozen_copy(committed)
            self._touched.add(GRAPH_STORE)
        return self._graph_draft

    def set_graph_draft(self, graph: Any) -> None:
        """Replace the draft graph (propose_tree swaps in a fresh copy). Not published yet."""
        self._check_owner()
        self._graph_draft = graph
        self._touched.add(GRAPH_STORE)

    def discard_draft(self, name: str) -> None:
        """Drop this transaction's draft of one store so it commits nothing for it."""
        self._check_owner()
        self._touched.discard(name)
        self._draft.pop(name, None)

    def current(self, name: str) -> Any:
        if name in self._draft:
            return self._draft[name]
        return self.state._store_value(name)

    def _mutable(self, name: str) -> dict[str, Any]:
        self._check_owner()
        spec = self.state.store_spec(name)
        if name not in self._draft:
            current = self.state._store_value(name)
            copied: dict[str, Any] = dict(current)
            if spec.rows_key:
                rows = copied.get(spec.rows_key)
                if isinstance(rows, Mapping):
                    copied[spec.rows_key] = dict(rows)
            extra = spec.rows_key
            if extra == "findings":
                sections = copied.get("sections")
                if isinstance(sections, Mapping):
                    copied["sections"] = dict(sections)
            self._draft[name] = copied
        self._touched.add(name)
        payload = self._draft[name]
        if not isinstance(payload, dict):
            payload = dict(payload)
            self._draft[name] = payload
        return payload

    def replace(self, name: str, value: Any) -> None:
        self._check_owner()
        self.state.store_spec(name)
        self._draft[name] = dict(thaw(value)) if isinstance(thaw(value), dict) else thaw(value)
        self._touched.add(name)

    def update(self, name: str, key: str, fn: Callable[[Any], Any]) -> Any:
        self._check_owner()
        spec = self.state.store_spec(name)
        payload = self._mutable(name)
        if spec.rows_key:
            rows = payload.get(spec.rows_key)
            if not isinstance(rows, dict):
                rows = {}
                payload[spec.rows_key] = rows
        else:
            rows = payload
        old = rows.get(key)
        new = fn(thaw(old) if old is not None else None)
        if new is None:
            rows.pop(key, None)
        else:
            rows[key] = freeze(new)
        return new

    def mutate(self, name: str, fn: Callable[[dict[str, Any]], Any]) -> Any:
        self._check_owner()
        payload = thaw(self.current(name))
        result = fn(payload)
        if result is not None and isinstance(result, dict):
            payload = result
        self.replace(name, payload)
        return result


@dataclass
class PersistOutcome:
    ok: bool
    version: int
    error: str | None = None
    skipped: bool = False
    fatal: bool = False
    saved_files: dict[str, str] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return not self.ok and not self.skipped


def save_error_text(version: int, exc: BaseException | str) -> str:
    """Tool text for a failed commit point. Tells the lead what to do next."""
    detail = str(exc).strip() or type(exc).__name__ if not isinstance(exc, str) else exc
    if isinstance(exc, BaseException) and not str(exc).strip():
        detail = type(exc).__name__
    return (
        f"Error: saved in memory, but writing state v{int(version)} failed ({detail}). "
        "Do not repeat this call. The next tool call retries the save."
    )


def append_save_error(result: Any, notice: str) -> Any:
    """Append persist-failure text to a tool result without raising."""
    if not notice:
        return result
    from langchain_core.messages import ToolMessage
    from langgraph.types import Command

    if isinstance(result, str):
        text = result.rstrip()
        return f"{text}\n{notice}" if text else notice
    if isinstance(result, ToolMessage):
        body = str(result.content or "").rstrip()
        result.content = f"{body}\n{notice}" if body else notice
        return result
    if isinstance(result, Command):
        update = dict(result.update or {})
        messages = list(update.get("messages") or [])
        for index in range(len(messages) - 1, -1, -1):
            item = messages[index]
            if isinstance(item, ToolMessage):
                body = str(item.content or "").rstrip()
                item.content = f"{body}\n{notice}" if body else notice
                update["messages"] = messages
                return Command(update=update, goto=getattr(result, "goto", None))
        return result
    return result


def _replace_with_backoff(tmp: Path, dest: Path) -> None:
    from ecgpipeline.atomic_io import path_lock, replace_file

    with path_lock(dest):
        replace_file(tmp, dest)


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` to a new name: tmp, fsync, replace. Never overwrites in place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_backoff(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _parse_manifest_version(path: Path) -> int | None:
    match = MANIFEST_NAME_RE.match(path.name)
    if not match:
        return None
    return int(match.group(1))


class Persister:
    """Versioned store files plus a state manifest under ``run_dir/state/``."""

    def __init__(
        self,
        run_dir: Path,
        store_specs: Mapping[str, StoreSpec] | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.state_dir = state_dir(self.run_dir)
        self.store_specs: Mapping[str, StoreSpec] = store_specs if store_specs is not None else STORES
        self.known: dict[int, dict[str, Any]] = {}

    def _spec(self, name: str) -> StoreSpec:
        spec = self.store_specs.get(name)
        if spec is None:
            raise StoreRegistryError(name)
        return spec

    def list_manifest_paths(self) -> list[tuple[int, Path]]:
        folder = self.state_dir
        if not folder.is_dir():
            return []
        found: list[tuple[int, Path]] = []
        for path in folder.glob("manifest.v*.json"):
            version = _parse_manifest_version(path)
            if version is None:
                continue
            found.append((version, path))
        found.sort(key=lambda item: item[0], reverse=True)
        return found

    def read_manifest(self, path: Path) -> dict[str, Any] | None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable state manifest %s: %s", path, exc)
            return None
        if not isinstance(payload, dict):
            logger.warning("Skipping non-object state manifest %s", path)
            return None
        return payload

    def manifest_complete(self, payload: dict[str, Any], *, check_hash: bool = True) -> str | None:
        """None when complete; otherwise a reason to skip."""
        files = payload.get("files")
        if not isinstance(files, dict):
            return "manifest has no files object"
        for name, meta in files.items():
            if name not in self.store_specs:
                continue
            if not isinstance(meta, dict):
                return f"{name} file entry is not an object"
            relative = str(meta.get("path") or "")
            if not relative:
                return f"{name} is missing path"
            path = self.state_dir / relative
            if not path.is_file():
                return f"{relative} is missing"
            try:
                data = path.read_bytes()
            except OSError as exc:
                return f"{relative} could not be read ({exc})"
            expected_bytes = meta.get("bytes")
            if expected_bytes is not None and int(expected_bytes) != len(data):
                return f"{relative} byte size does not match"
            if check_hash:
                expected_hash = str(meta.get("sha256") or "")
                if expected_hash and expected_hash != _sha256(data):
                    return f"{relative} sha256 does not match"
        return None

    def ingest_manifests(self) -> None:
        """Read every state manifest once (startup only) so prune needs no later reads."""
        for version, path in self.list_manifest_paths():
            if version in self.known:
                continue
            payload = self.read_manifest(path)
            if payload is not None:
                self.known[version] = payload

    def load_latest(self) -> tuple[int, dict[str, Any], dict[str, Any]] | None:
        """Newest complete manifest and its loaded stores, or None if none exist."""
        listed = self.list_manifest_paths()
        if not listed:
            return None
        self.ingest_manifests()
        last_error = "no complete state manifest"
        for version, path in listed:
            payload = self.known.get(version) or self.read_manifest(path)
            if payload is None:
                continue
            self.known[version] = payload
            reason = self.manifest_complete(payload, check_hash=True)
            if reason is not None:
                logger.warning("Skipping incomplete state manifest %s: %s", path.name, reason)
                last_error = reason
                continue
            stores = self._load_stores(payload)
            return version, stores, payload
        raise RunStateError(
            f"state: no complete manifest in {self.state_dir} ({last_error})"
        )

    def _load_stores(self, manifest: dict[str, Any]) -> dict[str, Any]:
        files = manifest.get("files") or {}
        loaded: dict[str, Any] = {}
        for name, spec in self.store_specs.items():
            meta = files.get(name)
            if not isinstance(meta, dict) or not meta.get("path"):
                loaded[name] = freeze(spec.blank())
                continue
            path = self.state_dir / str(meta["path"])
            try:
                data = path.read_bytes()
            except OSError as exc:
                raise RunStateError(f"{name}: could not read {path.name} ({exc})") from exc
            try:
                value = spec.loader(data)
            except Exception as exc:
                raise RunStateError(f"{name}: failed to parse {path.name} ({exc})") from exc
            loaded[name] = freeze(value)
        return loaded

    def write_version(
        self,
        version: int,
        serialized: dict[str, bytes],
        previous_files: Mapping[str, dict[str, Any]] | None,
        *,
        label: str | None = None,
        extra: Mapping[str, Any] | None = None,
        crash_after_files: int | None = None,
    ) -> dict[str, Any]:
        """Write dirty store files then the manifest. ``crash_after_files`` is for tests."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        files: dict[str, dict[str, Any]] = {}
        if previous_files:
            for name, meta in previous_files.items():
                spec = STORES.get(name)
                keep = name in self.store_specs or (spec is not None and spec.opt_in)
                if keep and isinstance(meta, dict) and name not in serialized:
                    files[name] = dict(meta)
        written = 0
        for name, data in serialized.items():
            spec = self._spec(name)
            relative = versioned_filename(spec.stem, version, spec.ext)
            dest = self.state_dir / relative
            write_bytes_atomic(dest, data)
            files[name] = {
                "path": relative,
                "sha256": _sha256(data),
                "bytes": len(data),
            }
            written += 1
            if crash_after_files is not None and written >= crash_after_files:
                raise SystemExit(f"test crash after store file {written} of {len(serialized)}")
        manifest: dict[str, Any] = {
            "format": MANIFEST_FORMAT,
            "version": int(version),
            "created_at": _utc_now(),
            "label": label,
            "files": files,
        }
        if extra:
            manifest.update(dict(extra))
        body = dumps_json(manifest)
        write_bytes_atomic(self.state_dir / manifest_filename(version), body)
        self.known[int(version)] = manifest
        return manifest

    def prune(self, *, kept_versions: set[int] | None = None) -> None:
        """Keep the newest 3 manifests plus labelled ones. Skip deletes that fail."""
        listed = self.list_manifest_paths()
        if not listed:
            return
        newest = listed[0][0]
        keep: set[int] = set()
        if kept_versions:
            keep.update(kept_versions)
        recent = [version for version, _path in listed[:KEEP_RECENT_MANIFESTS]]
        keep.update(recent)
        referenced: set[str] = set()
        drop_manifests: list[Path] = []
        for version, path in listed:
            payload = self.known.get(version)
            label = ""
            files: dict[str, Any] = {}
            if payload is None:
                # Load already recorded known manifests. An unknown file on disk
                # is kept: it may be a labelled checkpoint from before this process.
                keep.add(version)
                referenced.add(path.name)
                continue
            label = str(payload.get("label") or "")
            raw = payload.get("files")
            if isinstance(raw, dict):
                files = raw
            if label or version in keep:
                keep.add(version)
                referenced.add(path.name)
                for meta in files.values():
                    if isinstance(meta, dict) and meta.get("path"):
                        referenced.add(str(meta["path"]))
                continue
            drop_manifests.append(path)
        for path in drop_manifests:
            try:
                path.unlink()
                version = _parse_manifest_version(path)
                if version is not None:
                    self.known.pop(version, None)
            except OSError as exc:
                logger.info("Prune skipped manifest %s: %s", path.name, exc)
        if not self.state_dir.is_dir():
            return
        for child in list(self.state_dir.iterdir()):
            if not child.is_file():
                continue
            if child.name in referenced:
                continue
            if child.name.endswith(".tmp") or ".tmp." in child.name:
                try:
                    child.unlink()
                except OSError:
                    pass
                continue
            child_version = _file_version(child.name)
            if child_version is not None and child_version >= newest:
                continue
            try:
                child.unlink()
            except OSError as exc:
                logger.info("Prune skipped file %s: %s", child.name, exc)


def _file_version(name: str) -> int | None:
    match = re.search(r"\.v(\d+)\.", name)
    if not match:
        return None
    return int(match.group(1))


def _pid_holder(path: Path) -> int | None:
    """Pid recorded in a run lock file, or None when it is empty or unreadable."""
    try:
        raw = path.read_text(encoding="utf-8").strip()
        payload = json.loads(raw) if raw.startswith("{") else {"pid": int(raw)}
        pid = int(payload.get("pid"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return pid if pid > 0 else None


def _acquire_run_pid(
    run_dir: Path,
    lock_filename: str,
    *,
    occupant: str = "process",
) -> None:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / lock_filename
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(path), flags, 0o644)
    except FileExistsError as exc:
        holder = _pid_holder(path)
        if holder == os.getpid():
            return
        if holder is not None and psutil.pid_exists(holder):
            raise RunStateError(
                f"another {occupant} (pid {holder}) is already using {run_dir}"
            ) from exc
        logger.info("Removing stale %s in %s (pid %s)", lock_filename, run_dir, holder)
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        try:
            fd = os.open(str(path), flags, 0o644)
        except FileExistsError as again:
            raise RunStateError(
                f"another {occupant} is already using {run_dir} ({lock_filename} exists)"
            ) from again
    payload = json.dumps({"pid": os.getpid(), "at": _utc_now()}, ensure_ascii=False) + "\n"
    try:
        os.write(fd, payload.encode("utf-8"))
    finally:
        os.close(fd)


def _release_run_pid(run_dir: Path, lock_filename: str) -> None:
    path = Path(run_dir) / lock_filename
    if not path.is_file():
        return
    try:
        raw = path.read_text(encoding="utf-8").strip()
        payload = json.loads(raw) if raw.startswith("{") else {"pid": int(raw)}
        if int(payload.get("pid")) != os.getpid():
            return
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return
    try:
        path.unlink()
    except OSError:
        pass


def _builder_pid_holder(path: Path) -> int | None:
    return _pid_holder(path)


def _acquire_builder_pid(run_dir: Path) -> None:
    _acquire_run_pid(run_dir, BUILDER_PID_FILENAME, occupant="builder")


def _release_builder_pid(run_dir: Path) -> None:
    _release_run_pid(run_dir, BUILDER_PID_FILENAME)


class AgentRunState:
    """Versioned in-memory stores with atomic manifests (agent or builder base)."""

    def __init__(
        self,
        run_dir: Path,
        *,
        stores: Mapping[str, StoreSpec],
        lock_filename: str | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self._store_specs: dict[str, StoreSpec] = dict(stores)
        self._lock_filename = lock_filename
        self.lock = threading.RLock()
        self._persist_lock = threading.RLock()
        self.persister = Persister(self.run_dir, self._store_specs)
        self.stores: dict[str, Any] = {
            name: freeze(spec.blank()) for name, spec in self._store_specs.items()
        }
        self.version = 0
        self._changed_at: dict[str, int] = {}
        self._persisted_at: dict[str, int] = {}
        self._manifest_files: dict[str, dict[str, Any]] = {}
        self._tx_local = threading.local()
        self.failed_commits = 0
        self.last_persist_error: str | None = None
        self.logs = get_run_logs(self.run_dir)

    def store_spec(self, name: str) -> StoreSpec:
        spec = self._store_specs.get(name)
        if spec is None:
            raise StoreRegistryError(name)
        return spec

    @classmethod
    def load(
        cls,
        run_dir: Path,
        *,
        stores: Mapping[str, StoreSpec],
        lock_filename: str | None = None,
        acquire_lock: bool = True,
    ) -> "AgentRunState":
        """Read the newest complete manifest, or start empty."""
        if acquire_lock and lock_filename:
            _acquire_run_pid(run_dir, lock_filename)
        state = cls(run_dir, stores=stores, lock_filename=lock_filename)
        loaded = state.persister.load_latest()
        if loaded is not None:
            version, store_values, manifest = loaded
            state.version = int(version)
            state.stores.update(store_values)
            files = manifest.get("files")
            if isinstance(files, dict):
                state._manifest_files = {
                    name: dict(meta)
                    for name, meta in files.items()
                    if isinstance(meta, dict)
                }
            for name in store_values:
                state._persisted_at[name] = state.version
                state._changed_at[name] = state.version
        return state

    def release_lock(self) -> None:
        if self._lock_filename:
            _release_run_pid(self.run_dir, self._lock_filename)

    def _store_value(self, name: str) -> Any:
        spec = self.store_spec(name)
        value = self.stores.get(name)
        if value is None:
            value = freeze(spec.blank())
            self.stores[name] = value
        return value

    def _value_for_persist(self, name: str, spec: StoreSpec) -> Any:
        return self.stores[name]

    def _manifest_extra(self) -> dict[str, Any]:
        return {}

    def active_tx(self) -> Transaction | None:
        """The open transaction of the calling thread, or None. No other thread's is visible."""
        tx = getattr(self._tx_local, "tx", None)
        if tx is not None and tx._closed:
            return None
        return tx

    def read(self) -> Snapshot:
        with self.lock:
            return Snapshot(
                version=self.version,
                stores=MappingProxyType(dict(self.stores)),
                store_specs=MappingProxyType(dict(self._store_specs)),
            )

    @contextmanager
    def write(self, label: str = "") -> Iterator[Transaction]:
        """One transaction, owned by the calling thread, held under ``state.lock``.

        A nested ``write`` on the owner thread joins the open transaction and does not commit
        at inner exit. An exception that leaves the outer block aborts everything it touched.
        """
        self.lock.acquire()
        try:
            outer = self.active_tx()
            if outer is not None:
                yield outer
                return
            tx = Transaction(self, label)
            self._tx_local.tx = tx
            try:
                yield tx
            except Exception:
                tx._closed = True
                raise
            else:
                if not tx._closed:
                    self._commit(tx)
            finally:
                tx._closed = True
                self._tx_local.tx = None
        finally:
            self.lock.release()

    def _commit(self, tx: Transaction) -> None:
        if not tx._touched:
            tx._committed = True
            return
        self.version += 1
        for name in list(tx._touched):
            payload = tx._draft.get(name, self._store_value(name))
            self.stores[name] = freeze(payload)
            self._changed_at[name] = self.version
        tx._committed = True

    def dirty_stores(self) -> set[str]:
        dirty: set[str] = set()
        for name in self._store_specs:
            changed = self._changed_at.get(name, 0)
            persisted = self._persisted_at.get(name, 0)
            if changed > persisted:
                dirty.add(name)
        return dirty

    def persist(
        self,
        *,
        label: str | None = None,
        crash_after_files: int | None = None,
    ) -> PersistOutcome:
        with self._persist_lock:
            return self._persist(label=label, crash_after_files=crash_after_files)

    def _persist(
        self,
        *,
        label: str | None = None,
        crash_after_files: int | None = None,
    ) -> PersistOutcome:
        with self.lock:
            dirty = self.dirty_stores()
            if not dirty and not label:
                return PersistOutcome(ok=True, version=self.version, skipped=True)
            already_written = self.version > 0 and self.version in self.persister.known
            if already_written:
                self.version += 1
            if label:
                dirty = set(self._store_specs)
            if self.version == 0:
                self.version = 1
            for name in dirty:
                self._changed_at[name] = self.version
            version = self.version
            serialized: dict[str, bytes] = {}
            for name in dirty:
                spec = self.store_spec(name)
                value = self._value_for_persist(name, spec)
                serialized[name] = spec.serializer(value)
            previous = dict(self._manifest_files)
            extra = self._manifest_extra()
        try:
            manifest = self.persister.write_version(
                version,
                serialized,
                previous,
                label=label,
                extra=extra or None,
                crash_after_files=crash_after_files,
            )
        except SystemExit:
            raise
        except OSError as exc:
            with self.lock:
                if self.version == version:
                    self.version += 1
            self.failed_commits += 1
            self.last_persist_error = str(exc).strip() or type(exc).__name__
            logger.warning("Persisting state v%s failed: %s", version, exc)
            return PersistOutcome(
                ok=False,
                version=version,
                error=save_error_text(version, exc),
                fatal=bool(label) or self.failed_commits >= CONSECUTIVE_SAVE_FAILURES_STOP,
            )
        with self.lock:
            files = manifest.get("files")
            if isinstance(files, dict):
                self._manifest_files = {
                    name: dict(meta)
                    for name, meta in files.items()
                    if isinstance(meta, dict)
                }
            for name in serialized:
                changed = self._changed_at.get(name, 0)
                if changed <= version:
                    self._persisted_at[name] = version
            self.failed_commits = 0
            self.last_persist_error = None
        try:
            self.persister.prune()
        except OSError as exc:
            logger.info("Prune after persist v%s skipped: %s", version, exc)
        return PersistOutcome(
            ok=True,
            version=version,
            saved_files={
                name: str((manifest.get("files") or {}).get(name, {}).get("path") or "")
                for name in serialized
            },
        )


class RunState(AgentRunState):
    """One in-memory source of truth for a builder run."""

    def __init__(self, run_dir: Path) -> None:
        active = {name: spec for name, spec in STORES.items() if not spec.opt_in}
        super().__init__(run_dir, stores=active, lock_filename=BUILDER_PID_FILENAME)
        self.graph: Any | None = None
        self.next_worker = 1
        self._in_flight: dict[str, str] = {}

    def enable_store(self, name: str) -> None:
        """Turn on an opt-in store, loading the manifest copy when one exists."""
        if name in self._store_specs:
            return
        spec = STORES.get(name)
        if spec is None:
            raise StoreRegistryError(name)
        self._store_specs[name] = spec
        meta = self._manifest_files.get(name)
        if isinstance(meta, dict) and meta.get("path"):
            path = self.persister.state_dir / str(meta["path"])
            try:
                data = path.read_bytes()
            except OSError as exc:
                raise RunStateError(f"{name}: could not read {path.name} ({exc})") from exc
            try:
                value = spec.loader(data)
            except Exception as exc:
                raise RunStateError(f"{name}: failed to parse {path.name} ({exc})") from exc
            self.stores[name] = freeze(value)
            self._persisted_at[name] = self.version
            self._changed_at[name] = self.version
            return
        self.stores[name] = freeze(spec.blank())

    @classmethod
    def load(cls, run_dir: Path, *, register: bool = True) -> "RunState":
        """Read the newest complete manifest, or start empty. Strict on corrupt stores."""
        _acquire_builder_pid(run_dir)
        state = cls(run_dir)
        loaded = state.persister.load_latest()
        resumed_version: int | None = None
        if loaded is not None:
            version, stores, manifest = loaded
            state.version = int(version)
            resumed_version = int(version)
            state.stores.update(stores)
            files = manifest.get("files")
            if isinstance(files, dict):
                state._manifest_files = {
                    name: dict(meta)
                    for name, meta in files.items()
                    if isinstance(meta, dict)
                }
            findings = thaw(state.stores.get(FINDINGS_STORE) or {})
            try:
                state.next_worker = int(findings.get("next_worker") or 1)
            except (TypeError, ValueError):
                state.next_worker = 1
            for name in stores:
                state._persisted_at[name] = state.version
                state._changed_at[name] = state.version
            loaded_graph = stores.get(GRAPH_STORE)
            if loaded_graph is not None and getattr(loaded_graph, "number_of_nodes", lambda: 0)() > 0:
                state._install_graph(loaded_graph, freeze_graph=True)
        if resumed_version is not None:
            state.logs.append(
                LOG_STREAM_RUN,
                {
                    "event": "resumed_from",
                    "version": resumed_version,
                    "at": _utc_now(),
                },
            )
        if register:
            bind_run_state(state)
        return state

    @classmethod
    def for_run(cls, run_dir: Path) -> "RunState":
        key = _run_key(run_dir)
        with _REGISTRY_LOCK:
            existing = _REGISTRY.get(key)
            if existing is not None:
                return existing
        return cls.load(run_dir, register=True)

    def _store_value(self, name: str) -> Any:
        spec = self.store_spec(name)
        if name == GRAPH_STORE:
            live = self._graph_value()
            if live is not None:
                return live
        value = self.stores.get(name)
        if value is None:
            value = freeze(spec.blank())
            self.stores[name] = value
        return value

    def _manifest_extra(self) -> dict[str, Any]:
        return {"next_worker": self.next_worker}

    def _value_for_persist(self, name: str, spec: StoreSpec) -> Any:
        if spec.kind == "graphml":
            live = self._graph_value()
            if live is not None:
                return live
        return self.stores[name]

    def _graph_value(self) -> Any:
        """The committed graph, for every thread (a draft lives on its transaction)."""
        if self.graph is not None:
            committed = getattr(self.graph, "_G", None)
            if committed is not None:
                return committed
        return self.stores.get(GRAPH_STORE)

    def _install_graph(self, graph: Any, *, freeze_graph: bool = False) -> None:
        import networkx as nx

        g = getattr(graph, "G", graph)
        if g is None:
            return
        if freeze_graph and not getattr(g, "frozen", False):
            nx.freeze(g)
        if self.graph is None:
            from graph_building.GraphBuilder import GraphBuilder

            builder = GraphBuilder.__new__(GraphBuilder)
            GraphBuilder.__init__(builder)
            builder._lock = self.lock
            builder._run_state = self
            builder._publish_graph(g)
            if hasattr(builder, "_restore_structured_attrs"):
                builder._restore_structured_attrs()
            if freeze_graph and not getattr(builder.G, "frozen", False):
                nx.freeze(builder.G)
            self.graph = builder
        else:
            self.graph._lock = self.lock
            self.graph._run_state = self
            self.graph._publish_graph(g)
            if hasattr(self.graph, "_restore_structured_attrs"):
                self.graph._restore_structured_attrs()
            if freeze_graph and not getattr(self.graph.G, "frozen", False):
                nx.freeze(self.graph.G)
        self.stores[GRAPH_STORE] = self.graph.G

    def attach_graph(self, builder: Any) -> Any:
        """Inject ``state.lock`` and install a loaded graph, or keep ``builder.G``."""
        import networkx as nx

        builder._lock = self.lock
        builder._run_state = self
        loaded = self.stores.get(GRAPH_STORE)
        loaded_nodes = getattr(loaded, "number_of_nodes", lambda: 0)()
        if loaded is not None and loaded_nodes > 0:
            builder._publish_graph(loaded)
            if hasattr(builder, "_restore_structured_attrs"):
                builder._restore_structured_attrs()
            if not getattr(builder.G, "frozen", False):
                nx.freeze(builder.G)
            self.graph = builder
            self.stores[GRAPH_STORE] = builder.G
            return builder
        if not getattr(builder.G, "frozen", False):
            nx.freeze(builder.G)
        self.graph = builder
        self.stores[GRAPH_STORE] = builder.G
        if self._persisted_at.get(GRAPH_STORE, 0) == 0 and builder.G.number_of_nodes() > 0:
            self._changed_at[GRAPH_STORE] = max(self.version, 1)
        return builder

    def read(self) -> Snapshot:
        with self.lock:
            live = self._graph_value()
            return Snapshot(
                version=self.version,
                stores=MappingProxyType(dict(self.stores)),
                graph=SnapshotGraph(live) if live is not None else None,
                in_flight=MappingProxyType(dict(self._in_flight)),
                next_worker=self.next_worker,
                store_specs=MappingProxyType(dict(self._store_specs)),
            )

    def _commit(self, tx: Transaction) -> None:
        if not tx._touched:
            tx._committed = True
            return
        self.version += 1
        for name in list(tx._touched):
            if name == GRAPH_STORE:
                self._commit_graph(tx)
                continue
            payload = tx._draft.get(name, self._store_value(name))
            self.stores[name] = freeze(payload)
            self._changed_at[name] = self.version
            if name == FINDINGS_STORE:
                findings = thaw(self.stores[name])
                try:
                    self.next_worker = int(findings.get("next_worker") or self.next_worker)
                except (TypeError, ValueError):
                    pass
        tx._committed = True

    def _commit_graph(self, tx: Transaction) -> None:
        import networkx as nx

        g = tx.graph_draft
        if g is None:
            return
        if not getattr(g, "frozen", False):
            nx.freeze(g)
        self.stores[GRAPH_STORE] = g
        self._changed_at[GRAPH_STORE] = self.version
        if self.graph is not None:
            self.graph._publish_graph(g)

    def reserve_worker_ids(self, count: int, *, width: int = 3) -> list[str]:
        if count < 1:
            return []
        with self.write("reserve_workers") as tx:
            start = int(self.next_worker or 1)
            payload = tx._mutable(FINDINGS_STORE)
            payload["next_worker"] = start + count
            self.next_worker = start + count
            ids = [f"worker-{start + index:0{width}d}" for index in range(count)]
        return ids

    def section_in_flight(self, section_id: str) -> str | None:
        """Worker id that currently holds ``section_id``, or None."""
        wanted = str(section_id or "").strip()
        if not wanted:
            return None
        with self.lock:
            return self._in_flight.get(wanted)

    def mark_section(self, section_id: str, worker_id: str) -> None:
        """Record that ``worker_id`` holds ``section_id``. Always sets.

        Callers check ``section_in_flight`` first. Two ask_sections that both
        saw empty can both mark; ``apply_worker_result`` detects that race.
        """
        wanted = str(section_id or "").strip()
        holder = str(worker_id or "").strip()
        if not wanted or not holder:
            return
        with self.lock:
            self._in_flight[wanted] = holder

    def claim_section(self, section_id: str, worker_id: str) -> str | None:
        """Put ``section_id`` in flight. Error text if another worker already has it."""
        wanted = str(section_id or "").strip()
        holder = str(worker_id or "").strip()
        if not wanted or not holder:
            return None
        with self.lock:
            current = self._in_flight.get(wanted)
            if current and current != holder:
                return (
                    f"Error: section_id {wanted!r}: is already in flight with {current}. "
                    f"Allowed: wait for that worker, or ask a different section."
                )
            self._in_flight[wanted] = holder
            return None

    def release_section(self, section_id: str, worker_id: str | None = None) -> None:
        wanted = str(section_id or "").strip()
        holder = str(worker_id or "").strip()
        with self.lock:
            current = self._in_flight.get(wanted)
            if current is None:
                return
            if holder and current != holder:
                return
            self._in_flight.pop(wanted, None)

    def in_flight(self) -> dict[str, str]:
        with self.lock:
            return dict(self._in_flight)


def bind_run_state(state: RunState) -> RunState:
    with _REGISTRY_LOCK:
        _REGISTRY[_run_key(state.run_dir)] = state
    return state


def discard_run_state(run_dir: Path) -> None:
    _release_builder_pid(run_dir)
    with _REGISTRY_LOCK:
        _REGISTRY.pop(_run_key(run_dir), None)


def peek_run_state(run_dir: Path) -> RunState | None:
    """Return the in-process RunState if this run is already loaded."""
    with _REGISTRY_LOCK:
        return _REGISTRY.get(_run_key(run_dir))


def get_run_state(run_dir: Path) -> RunState:
    return RunState.for_run(run_dir)


def store_payload(run_dir: Path, name: str) -> dict[str, Any]:
    return RunState.for_run(run_dir).read().payload(name)


def replace_store(run_dir: Path, name: str, payload: Mapping[str, Any], *, label: str = "replace") -> None:
    state = RunState.for_run(run_dir)
    with state.write(label) as tx:
        tx.replace(name, dict(payload))


@contextmanager
def run_transaction(run_dir: Path, label: str = "") -> Iterator[Transaction]:
    """Join this thread's open transaction, or open one (which waits for other threads')."""
    state = RunState.for_run(run_dir)
    with state.write(label) as tx:
        yield tx


def mutate_store(run_dir: Path, name: str, fn: Callable[[dict[str, Any]], Any], *, label: str = "") -> Any:
    """Edit a store inside the active transaction, or one opened for this call."""
    with run_transaction(run_dir, label or name) as tx:
        payload = thaw(tx.current(name))
        result = fn(payload)
        if result is not None and isinstance(result, dict):
            payload = result
        tx.replace(name, payload)
        return result


def copy_manifest_to_run(
    src_run: Path,
    dest_run: Path,
    *,
    version: int | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    """Copy one complete manifest's files into ``dest_run/state/``.

    Writes ``manifest.v<same>.json``. Used by fork. ``label`` selects a labelled
    checkpoint; otherwise the newest complete manifest is copied.
    """
    src = Persister(Path(src_run))
    listed = src.list_manifest_paths()
    if not listed:
        raise RunStateError(f"state: no manifest in {src.state_dir}")
    src.ingest_manifests()
    chosen: tuple[int, Path] | None = None
    last_error = "no complete state manifest"
    for ver, path in listed:
        payload = src.known.get(ver) or src.read_manifest(path)
        if payload is None:
            continue
        if version is not None and ver != int(version):
            continue
        if label is not None and str(payload.get("label") or "") != str(label):
            continue
        reason = src.manifest_complete(payload, check_hash=True)
        if reason is not None:
            last_error = reason
            continue
        chosen = (ver, path)
        if version is not None or label is not None:
            break
        break
    if chosen is None:
        raise RunStateError(f"state: no complete manifest in {src.state_dir} ({last_error})")
    ver, path = chosen
    payload = src.known.get(ver) or src.read_manifest(path)
    if payload is None:
        raise RunStateError(f"state: could not read {path.name}")
    dest_root = Path(dest_run)
    dest_state = state_dir(dest_root)
    dest_state.mkdir(parents=True, exist_ok=True)
    files = payload.get("files") if isinstance(payload.get("files"), dict) else {}
    copied: dict[str, dict[str, Any]] = {}
    for name, meta in files.items():
        if name == PLAYBOOK_STORE:
            continue
        if not isinstance(meta, dict) or not meta.get("path"):
            continue
        relative = str(meta["path"])
        source = src.state_dir / relative
        target = dest_state / relative
        if not source.is_file():
            raise RunStateError(f"{name}: missing {source.name}")
        shutil.copy2(source, target)
        copied[name] = dict(meta)
    manifest = dict(payload)
    manifest["files"] = copied
    body = dumps_json(manifest)
    write_bytes_atomic(dest_state / manifest_filename(ver), body)
    dest = Persister(dest_root)
    dest.known[ver] = manifest
    return manifest


def labelled_manifests(run_dir: Path) -> list[tuple[int, str, dict[str, Any]]]:
    persister = Persister(Path(run_dir))
    persister.ingest_manifests()
    rows: list[tuple[int, str, dict[str, Any]]] = []
    for version, payload in sorted(persister.known.items()):
        label = str(payload.get("label") or "")
        if label:
            rows.append((version, label, payload))
    return rows


def existing_labelled_counter(run_dir: Path) -> int:
    highest = 0
    for _version, label, _payload in labelled_manifests(run_dir):
        prefix = label.split("_", 1)[0]
        try:
            highest = max(highest, int(prefix))
        except ValueError:
            continue
    return highest


def persist_run(
    run_dir: Path,
    *,
    label: str | None = None,
    crash_after_files: int | None = None,
) -> PersistOutcome:
    return RunState.for_run(run_dir).persist(label=label, crash_after_files=crash_after_files)


def commit_point(run_dir: Path, result: Any, *, label: str | None = None) -> Any:
    """Persist dirty stores and, on failure, append save-error text to ``result``."""
    state = RunState.for_run(run_dir)
    outcome = state.persist(label=label)
    if outcome.skipped or outcome.ok:
        return result
    updated = append_save_error(result, outcome.error or save_error_text(outcome.version, "save failed"))
    if outcome.fatal:
        from graph_building.control import request_stop

        reason = "labelled checkpoint save failed" if label else "state persist failed"
        request_stop(run_dir, reason=reason, mode="checkpoint")
    return updated


def maybe_stop_after_failed_commits(run_dir: Path) -> None:
    state = RunState.for_run(run_dir)
    if state.failed_commits >= CONSECUTIVE_SAVE_FAILURES_STOP:
        from graph_building.control import request_stop

        request_stop(run_dir, reason="state persist failed", mode="checkpoint")


def _norm_text(value: Any) -> str:
    return " ".join(str(value or "").split()).casefold()


def _span_key(span: Any) -> tuple[str, int, int]:
    if not isinstance(span, Mapping):
        return ("", 0, 0)
    start = span.get("start")
    end = span.get("end")
    try:
        start_i = int(start)
    except (TypeError, ValueError):
        start_i = 0
    try:
        end_i = int(end)
    except (TypeError, ValueError):
        end_i = 0
    return (str(span.get("section_id") or ""), start_i, end_i)


def finding_content_key(finding: Mapping[str, Any]) -> tuple[str, str, tuple[tuple[str, int, int], ...]]:
    spans = finding.get("spans") or ()
    if isinstance(spans, Mapping):
        span_list = [spans]
    else:
        span_list = list(spans)
    keys = tuple(sorted(_span_key(span) for span in span_list if isinstance(span, Mapping)))
    return (
        str(finding.get("section_id") or ""),
        _norm_text(finding.get("statement")),
        keys,
    )


def _finding_body(finding: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        _norm_text(finding.get("statement")),
        finding_content_key(finding)[2],
        str(finding.get("relation") or ""),
        str(finding.get("target") or ""),
    )


def _as_finding_row(finding: Mapping[str, Any], *, worker_id: str, section_id: str) -> dict[str, Any]:
    row = {
        "id": str(finding.get("id") or ""),
        "section_id": str(finding.get("section_id") or section_id),
        "statement": finding.get("statement") or "",
        "spans": thaw(finding.get("spans") or []),
        "relation": finding.get("relation") or "",
        "target": finding.get("target") or "",
        "worker_id": str(finding.get("worker_id") or worker_id),
        "decision": str(finding.get("decision") or ""),
        "decision_target": str(finding.get("decision_target") or ""),
        "context_sections": [
            str(item).strip()
            for item in (finding.get("context_sections") or [])
            if str(item).strip()
        ],
        "context_findings": [
            str(item).strip()
            for item in (finding.get("context_findings") or [])
            if str(item).strip()
        ],
    }
    if finding.get("overlap_flag"):
        row["overlap_flag"] = True
    name = str(finding.get("Name") or finding.get("label") or "").strip()
    if name:
        row["Name"] = name
    return row


def _graph_nodes(graph: Any) -> tuple[set[str], dict[str, str]]:
    ids: set[str] = set()
    names: dict[str, str] = {}
    if graph is None:
        return ids, names
    g = getattr(graph, "G", graph)
    if g is None or not hasattr(g, "nodes"):
        return ids, names
    try:
        nodes_iter = g.nodes(data=True)
    except TypeError:
        return ids, names
    for node_id, data in nodes_iter:
        text = str(node_id)
        ids.add(text)
        if isinstance(data, Mapping):
            label = str(data.get("Name") or "").strip()
            if label:
                names[_norm_text(label)] = text
    return ids, names


def _proposed_label(finding: Mapping[str, Any]) -> str:
    name = str(finding.get("Name") or finding.get("label") or "").strip()
    if name:
        return _norm_text(name)
    if str(finding.get("relation") or "").strip():
        return ""
    return _norm_text(finding.get("statement"))


def _question_key(text: Any) -> str:
    return " ".join(str(text or "").split()).casefold()


@dataclass(frozen=True)
class WorkerFinding:
    id: str
    section_id: str
    statement: str
    spans: tuple[Any, ...]
    relation: str = ""
    target: str = ""
    worker_id: str = ""
    Name: str = ""

    def as_row(self) -> dict[str, Any]:
        row = _as_finding_row(
            {
                "id": self.id,
                "section_id": self.section_id,
                "statement": self.statement,
                "spans": self.spans,
                "relation": self.relation,
                "target": self.target,
                "worker_id": self.worker_id,
                "Name": self.Name,
            },
            worker_id=self.worker_id,
            section_id=self.section_id,
        )
        return row


@dataclass(frozen=True)
class LedgerAnswer:
    question: str
    answer: str
    finding_ids: tuple[str, ...] = ()
    finding: str = ""


@dataclass(frozen=True)
class WorkerResult:
    worker_id: str
    section_id: str
    snapshot_version: int
    findings: tuple[Any, ...] = ()
    ledger_answers: tuple[Any, ...] = ()
    pointers: tuple[str, ...] = ()
    digest: str = ""
    cache_row: Any = None
    ok: bool = True
    error: str | None = None

    @classmethod
    def from_submission(
        cls,
        *,
        worker_id: str,
        section_id: str,
        snapshot_version: int,
        submission: Mapping[str, Any],
        cache_row: Any = None,
        ok: bool = True,
        error: str | None = None,
    ) -> "WorkerResult":
        findings = []
        for row in submission.get("findings") or ():
            if isinstance(row, Mapping):
                findings.append(dict(row))
        answers = []
        for row in submission.get("answers") or ():
            if isinstance(row, Mapping):
                answers.append(dict(row))
        pointers = tuple(str(item) for item in (submission.get("pointers") or ()))
        return cls(
            worker_id=worker_id,
            section_id=section_id,
            snapshot_version=int(snapshot_version or 0),
            findings=tuple(findings),
            ledger_answers=tuple(answers),
            pointers=pointers,
            digest=str(submission.get("digest") or ""),
            cache_row=cache_row,
            ok=ok,
            error=error,
        )


@dataclass
class ApplyOutcome:
    ok: bool
    partial: bool
    dropped: list[dict[str, Any]] = field(default_factory=list)
    note: str = ""
    applied_finding_ids: list[str] = field(default_factory=list)
    merged_ids: dict[str, str] = field(default_factory=dict)
    message: str = ""

    def public_dict(self) -> dict[str, Any]:
        payload = {
            "ok": self.ok,
            "partial": self.partial,
            "dropped": list(self.dropped),
        }
        if self.note:
            payload["note"] = self.note
        return payload


def _finding_items(result: WorkerResult) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in result.findings:
        if isinstance(item, WorkerFinding):
            rows.append(item.as_row())
        elif isinstance(item, Mapping):
            rows.append(
                _as_finding_row(item, worker_id=result.worker_id, section_id=result.section_id)
            )
    return rows


def _answer_items(result: WorkerResult) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in result.ledger_answers:
        if isinstance(item, LedgerAnswer):
            rows.append(
                {
                    "question": item.question,
                    "answer": item.answer,
                    "finding_ids": list(item.finding_ids),
                    "finding": item.finding,
                }
            )
        elif isinstance(item, Mapping):
            ids = item.get("finding_ids") or item.get("findings") or []
            rows.append(
                {
                    "question": str(item.get("question") or ""),
                    "answer": str(item.get("answer") or ""),
                    "finding_ids": [str(fid) for fid in ids if str(fid)],
                    "finding": str(item.get("finding") or ""),
                }
            )
    return rows


def _drop_entry(
    kind: str,
    *,
    finding: str = "",
    existing: str = "",
    dependents: list[str] | None = None,
    question: str = "",
    note: str = "",
) -> dict[str, Any]:
    row: dict[str, Any] = {"kind": kind}
    if finding:
        row["finding"] = finding
    if existing:
        row["existing"] = existing
    if dependents:
        row["dependents"] = list(dependents)
    if question:
        row["question"] = question
    if note:
        row["note"] = note
    return row


def _lead_note(dropped: list[dict[str, Any]]) -> str:
    if not dropped:
        return ""
    parts: list[str] = []
    for row in dropped:
        kind = str(row.get("kind") or "")
        finding = str(row.get("finding") or "")
        existing = str(row.get("existing") or "")
        if kind == "duplicate_finding" and finding:
            if existing:
                parts.append(
                    f"{finding} left out: same content as {existing} with different fields; "
                    "re-ask the section if this finding is still needed"
                )
            else:
                parts.append(f"{finding} left out: finding id already stored with different content")
        elif kind == "removed_target" and finding:
            parts.append(
                f"{finding} left out: node {row.get('existing') or 'target'} was removed after "
                f"the worker started; re-ask the section"
            )
        elif kind == "section_state":
            parts.append(
                f"{finding or 'result'} left out: section was finished or failed after dispatch; "
                "re-ask if the section is open again"
            )
        elif kind == "ledger_answer":
            question = str(row.get("question") or "question")
            parts.append(
                f"ledger answer for {question!r} left out: it was already answered after dispatch"
            )
        elif kind == "duplicate_node" and finding:
            parts.append(
                f"{finding} left out: a node with that label already exists "
                f"({row.get('existing') or 'existing node'}); cite the stored node instead"
            )
        elif finding:
            parts.append(f"{finding} left out")
    return "; ".join(parts)


def _attach_dependent(dropped: list[dict[str, Any]], finding_ids: set[str], label: str) -> None:
    for item in dropped:
        if item.get("finding") in finding_ids:
            deps = list(item.get("dependents") or [])
            if label not in deps:
                deps.append(label)
            item["dependents"] = deps


def apply_worker_result(
    state: RunState,
    result: WorkerResult,
    *,
    graph: Any | None = None,
) -> ApplyOutcome:
    """Apply one worker result to the current state with partial apply.

    Identical duplicates merge quietly onto the existing id. A real conflict is
    dropped with its dependents. Nothing raises; the accepted part is one
    transaction.
    """
    if not result.ok and not result.findings and not result.ledger_answers:
        return ApplyOutcome(ok=False, partial=False, note=str(result.error or ""))

    live_graph = graph if graph is not None else state.graph
    incoming = _finding_items(result)
    answers = _answer_items(result)
    dropped: list[dict[str, Any]] = []
    merged_ids: dict[str, str] = {}
    applied_ids: list[str] = []

    with state.write("apply_worker_result") as tx:
        findings_view = thaw(tx.current(FINDINGS_STORE))
        stored_findings = findings_view.get("findings")
        if not isinstance(stored_findings, dict):
            stored_findings = {}
        sections_view = findings_view.get("sections")
        if not isinstance(sections_view, dict):
            sections_view = {}
        ledger_view = thaw(tx.current(LEDGER_STORE))
        ledger_sections = ledger_view.get("sections")
        if not isinstance(ledger_sections, dict):
            ledger_sections = {}
        entry = ledger_sections.get(result.section_id)
        status = str((entry or {}).get("status") or "") if isinstance(entry, Mapping) else ""

        by_key: dict[tuple[Any, ...], str] = {}
        by_label: dict[str, str] = {}
        for fid, row in stored_findings.items():
            if not isinstance(row, Mapping):
                continue
            by_key[finding_content_key(row)] = str(row.get("id") or fid)
            label = _proposed_label(row)
            if label and not str(row.get("relation") or "").strip():
                by_label[label] = str(row.get("id") or fid)
        graph_ids, graph_names = _graph_nodes(live_graph)

        keep_findings: list[dict[str, Any]] = []
        drop_finding_ids: set[str] = set()
        identical_existing: dict[str, str] = {}

        if status in {"done", "failed"}:
            for row in incoming:
                fid = str(row.get("id") or "")
                drop_finding_ids.add(fid)
                dropped.append(
                    _drop_entry(
                        "section_state",
                        finding=fid,
                        note=f"section {result.section_id} is {status}",
                    )
                )
            incoming = []

        for row in incoming:
            fid = str(row.get("id") or "")
            key = finding_content_key(row)
            body = _finding_body(row)
            stored_row = stored_findings.get(fid) if fid else None
            if fid and isinstance(stored_row, Mapping):
                stored_body = _finding_body(stored_row)
                stored_worker = str(stored_row.get("worker_id") or "")
                if stored_body == body:
                    identical_existing[fid] = fid
                    if stored_worker != result.worker_id:
                        merged_ids[fid] = fid
                    continue
                drop_finding_ids.add(fid)
                dropped.append(
                    _drop_entry("duplicate_finding", finding=fid, existing=fid)
                )
                continue
            other_id = by_key.get(key)
            if other_id:
                other = stored_findings.get(other_id)
                if isinstance(other, Mapping) and _finding_body(other) == body:
                    identical_existing[fid] = str(other_id)
                    merged_ids[fid] = str(other_id)
                    continue
                drop_finding_ids.add(fid)
                dropped.append(
                    _drop_entry("duplicate_finding", finding=fid, existing=str(other_id))
                )
                continue
            target = str(row.get("target") or "").strip()
            if target and live_graph is not None and target not in graph_ids:
                drop_finding_ids.add(fid)
                dropped.append(_drop_entry("removed_target", finding=fid, existing=target))
                continue
            label = _proposed_label(row)
            if label and not str(row.get("relation") or "").strip():
                existing_label = by_label.get(label)
                graph_hit = graph_names.get(label)
                if existing_label or graph_hit:
                    drop_finding_ids.add(fid)
                    dropped.append(
                        _drop_entry(
                            "duplicate_node",
                            finding=fid,
                            existing=existing_label or graph_hit or "",
                        )
                    )
                    continue
            keep_findings.append(row)
            by_key[key] = fid
            if label and not str(row.get("relation") or "").strip():
                by_label[label] = fid

        id_map = dict(identical_existing)
        for row in keep_findings:
            id_map[str(row.get("id") or "")] = str(row.get("id") or "")

        current_questions = list((entry or {}).get("questions") or []) if isinstance(entry, Mapping) else []

        def answered_conflict(question: str) -> bool:
            key = _question_key(question)
            for item in current_questions:
                if not isinstance(item, Mapping):
                    continue
                if _question_key(item.get("question")) != key:
                    continue
                if not str(item.get("answer") or "").strip():
                    return False
                try:
                    answered_at = int(item.get("answered_version") or 0)
                except (TypeError, ValueError):
                    answered_at = 0
                other_worker = str(item.get("answered_by") or "")
                return answered_at > int(result.snapshot_version or 0) and other_worker != result.worker_id
            return False

        def already_answered(question: str) -> bool:
            key = _question_key(question)
            for item in current_questions:
                if not isinstance(item, Mapping):
                    continue
                if _question_key(item.get("question")) != key:
                    continue
                return bool(str(item.get("answer") or "").strip())
            return False

        keep_conflicts: list[dict[str, Any]] = [
            row
            for row in keep_findings
            if str(row.get("relation") or "") == "conflicts_with"
        ]
        keep_answers: list[dict[str, Any]] = []
        seen_questions: set[str] = set()
        for answer in answers:
            question = str(answer.get("question") or "")
            qkey = _question_key(question)
            cites = [str(fid) for fid in (answer.get("finding_ids") or []) if str(fid)]
            mapped = [id_map.get(fid, fid) for fid in cites]
            dropped_cites = [fid for fid in cites if fid in drop_finding_ids]
            if dropped_cites:
                dependents_note = f"answer {question}" if question else "answer"
                _attach_dependent(dropped, set(dropped_cites), dependents_note)
                dropped.append(
                    _drop_entry(
                        "ledger_answer",
                        finding=dropped_cites[0],
                        question=question,
                        dependents=[dependents_note],
                    )
                )
                continue
            if answered_conflict(question) or qkey in seen_questions:
                if cites and all(fid in identical_existing for fid in cites):
                    continue
                dropped.append(_drop_entry("ledger_answer", question=question))
                continue
            if already_answered(question):
                continue
            seen_questions.add(qkey)
            keep_answers.append(
                {
                    "question": question,
                    "answer": str(answer.get("answer") or ""),
                    "finding_ids": mapped,
                    "finding": str(answer.get("finding") or ""),
                }
            )

        keep_pointers: list[str] = []
        for pointer in result.pointers:
            text = str(pointer)
            if any(token and token in text for token in drop_finding_ids):
                _attach_dependent(dropped, drop_finding_ids, f"pointer {text}")
                continue
            if text:
                keep_pointers.append(text)

        write_findings = bool(keep_findings or keep_pointers or (result.digest and (keep_findings or keep_answers)))
        write_ledger = bool(keep_answers or keep_conflicts) and status == "in_progress"
        if keep_answers and status != "in_progress":
            for answer in keep_answers:
                dropped.append(
                    _drop_entry(
                        "section_state",
                        question=str(answer.get("question") or ""),
                        note=f"section {result.section_id} is {status or 'missing'}",
                    )
                )
            keep_answers = []
            write_ledger = False

        if not write_findings and not write_ledger:
            applied_ids.extend(str(fid) for fid in identical_existing.values())
        else:
            if write_findings or keep_findings or identical_existing:
                payload = tx._mutable(FINDINGS_STORE)
                stored = payload.setdefault("findings", {})
                if not isinstance(stored, dict):
                    stored = {}
                    payload["findings"] = stored
                slots = payload.setdefault("sections", {})
                if not isinstance(slots, dict):
                    slots = {}
                    payload["sections"] = slots
                for row in keep_findings:
                    fid = str(row.get("id") or "")
                    stored[fid] = freeze(row)
                    applied_ids.append(fid)
                slot = slots.get(result.section_id)
                if not isinstance(slot, dict):
                    slot = {"digest": "", "pointers": [], "finding_ids": []}
                else:
                    slot = {
                        "digest": str(slot.get("digest") or ""),
                        "pointers": list(slot.get("pointers") or []),
                        "finding_ids": list(slot.get("finding_ids") or []),
                    }
                if result.digest and (keep_findings or keep_answers):
                    slot["digest"] = result.digest
                pointers = list(slot.get("pointers") or [])
                for text in keep_pointers:
                    if text not in pointers:
                        pointers.append(text)
                slot["pointers"] = pointers
                finding_ids = list(slot.get("finding_ids") or [])
                for fid in applied_ids:
                    if fid not in finding_ids:
                        finding_ids.append(fid)
                for fid in identical_existing.values():
                    if fid not in finding_ids:
                        finding_ids.append(fid)
                slot["finding_ids"] = finding_ids
                slots[result.section_id] = slot

            if write_ledger and isinstance(entry, dict):
                ledger_payload = tx._mutable(LEDGER_STORE)
                sections = ledger_payload.setdefault("sections", {})
                if not isinstance(sections, dict):
                    sections = {}
                    ledger_payload["sections"] = sections
                questions = [
                    dict(item) if isinstance(item, Mapping) else item
                    for item in (entry.get("questions") or [])
                ]
                commit_version = state.version + 1
                for answer in keep_answers:
                    key = _question_key(answer["question"])
                    found = None
                    for item in questions:
                        if isinstance(item, dict) and _question_key(item.get("question")) == key:
                            found = item
                            break
                    recorded = {
                        "question": answer["question"],
                        "answer": answer["answer"],
                        "finding": answer.get("finding") or "",
                        "finding_ids": list(answer.get("finding_ids") or []),
                        "answered_version": commit_version,
                        "answered_by": result.worker_id,
                    }
                    if found is None:
                        questions.append(recorded)
                    else:
                        found.update(recorded)
                updated = dict(entry)
                updated["questions"] = questions
                if keep_conflicts:
                    conflicts = [
                        dict(item) if isinstance(item, Mapping) else item
                        for item in (updated.get("open_conflicts") or [])
                    ]
                    taken = {
                        str(item.get("id") or "")
                        for item in conflicts
                        if isinstance(item, Mapping)
                    }
                    highest = 0
                    for label in taken:
                        if label.startswith("c") and label[1:].isdigit():
                            highest = max(highest, int(label[1:]))
                    for row in keep_conflicts:
                        highest += 1
                        conflict_id = f"c{highest}"
                        while conflict_id in taken:
                            highest += 1
                            conflict_id = f"c{highest}"
                        taken.add(conflict_id)
                        summary = " ".join(str(row.get("statement") or "").split())
                        if len(summary) > 400:
                            summary = summary[:397].rstrip() + "..."
                        conflicts.append(
                            {
                                "id": conflict_id,
                                "summary": summary,
                                "node_id": str(row.get("target") or ""),
                            }
                        )
                    updated["open_conflicts"] = conflicts
                sections[result.section_id] = updated

    applied_anything = bool(applied_ids or keep_answers)
    quiet_merge = bool(identical_existing) and not keep_findings and not keep_answers and not dropped
    if quiet_merge:
        return ApplyOutcome(
            ok=True,
            partial=False,
            dropped=[],
            applied_finding_ids=list(dict.fromkeys(identical_existing.values())),
            merged_ids=merged_ids,
            message="ok",
        )
    note = _lead_note(dropped)
    if applied_anything and dropped:
        return ApplyOutcome(
            ok=True,
            partial=True,
            dropped=dropped,
            note=note,
            applied_finding_ids=applied_ids,
            merged_ids=merged_ids,
        )
    if applied_anything:
        return ApplyOutcome(
            ok=True,
            partial=False,
            dropped=dropped,
            note=note,
            applied_finding_ids=applied_ids,
            merged_ids=merged_ids,
        )
    if dropped:
        return ApplyOutcome(
            ok=False,
            partial=False,
            dropped=dropped,
            note=note,
            merged_ids=merged_ids,
        )
    return ApplyOutcome(ok=True, partial=False, applied_finding_ids=applied_ids, merged_ids=merged_ids)
