"""Which literature sources and editions a knowledge-base graph was built from.

The Source Viewer shows only these, so a graph is always read next to the
text it actually came from. Headless callers use :func:`graph_sources` or
:func:`sources_for_graph_file`.

**Fork ancestry.** A graph's chain is the loaded graph followed by its parent
graph, the parent's parent, and so on. The parent of a run (or of any of its
checkpoints) is read from the run folder, first match wins:

1. ``continuation.json`` ``inherited_from`` (top level or under ``extra``),
   written by Fork / Continue as the parent folder relative to the runs root;
2. ``run_manifest.json`` ``extra.fork.parent_graph``, then ``parent_run``
   (written when a forked run starts). A manifest copied in from the parent
   (forks copy it before their first start) is recognised by its ``run_path``
   and skipped;
3. a checkpoint named ``NNNN_forked_from_<parent>``.

References may be repo-relative, absolute (another machine), or name a run
folder that was later renamed with a suffix (``run_20261013_020041`` →
``run_20261013_020041_400k_short``); all three resolve under the runs root.

**Per graph in the chain** the sources are the run's frozen selection
(``source_selection.json``, else ``source_catalog.json``; checkpoint folder
first, then run folder) unioned with every ``file/version/index`` citation on
the graph's nodes and edges. Only when both are empty (graphs from before runs
recorded sources) are ``node_history.json`` citations used.

**Per version** the result gives the node and edge counts in the *current*
graph, counts in each ancestor, the run it first appeared in (``origin_run``),
whether it is on disk, and ``is_main``: the edition the latest run selected
(else the newest one the current graph cites, else the nearest ancestor's
selection, else the newest seen).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SOURCE_SELECTION_FILENAME = "source_selection.json"
SOURCE_CATALOG_FILENAME = "source_catalog.json"
NODE_HISTORY_FILENAME = "node_history.json"
CONTINUATION_FILENAME = "continuation.json"
RUN_MANIFEST_FILENAME = "run_manifest.json"
GRAPH_FILENAME = "Graph.graphml"
MAX_ANCESTRY_DEPTH = 64

_FORKED_CHECKPOINT_RE = re.compile(r"^\d+_forked_from_(.+)$")

# Version status, shown next to each edition in the Source Viewer dropdown.
STATUS_CITED = "cited"  # nodes/edges of the loaded graph cite it
STATUS_CITED_IN_ANCESTOR = "cited_in_ancestor"  # only ancestor graphs cite it
STATUS_READ_NOT_CITED = "read_not_cited"  # a run read it (per-source log), nobody cites it
STATUS_SELECTED_NOT_CITED = "selected_not_cited"  # a run selected it, nobody cites it

STATUS_LABELS = {
    STATUS_CITED: "cited",
    STATUS_CITED_IN_ANCESTOR: "cited only in ancestor runs",
    STATUS_READ_NOT_CITED: "read, not cited",
    STATUS_SELECTED_NOT_CITED: "selected, not cited",
}


# --------------------------------------------------------------------------- models


@dataclass(frozen=True)
class RunCount:
    run: str
    node_count: int
    edge_count: int

    def to_json(self) -> dict[str, Any]:
        return {"run": self.run, "node_count": self.node_count, "edge_count": self.edge_count}


@dataclass(frozen=True)
class VersionInfo:
    version: str
    node_count: int
    edge_count: int
    is_main: bool
    available: bool
    in_current_run: bool
    origin_run: str
    runs: tuple[str, ...]
    ancestor_counts: tuple[RunCount, ...] = ()
    status: str = STATUS_CITED

    @property
    def status_label(self) -> str:
        return STATUS_LABELS.get(self.status, self.status)

    def to_json(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "is_main": self.is_main,
            "available": self.available,
            "in_current_run": self.in_current_run,
            "origin_run": self.origin_run,
            "runs": list(self.runs),
            "ancestor_counts": [item.to_json() for item in self.ancestor_counts],
            "status": self.status,
            "status_label": self.status_label,
        }


@dataclass(frozen=True)
class GraphSource:
    name: str
    versions: tuple[str, ...]
    primary_version: str
    version_details: tuple[VersionInfo, ...] = ()

    @property
    def main_version(self) -> str:
        return self.primary_version

    def detail(self, version: str) -> VersionInfo | None:
        for item in self.version_details:
            if item.version == version:
                return item
        return None

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "versions": list(self.versions),
            "primary_version": self.primary_version,
            "main_version": self.primary_version,
            "version_details": [item.to_json() for item in self.version_details],
        }


@dataclass(frozen=True)
class ChainLink:
    """One graph in the fork ancestry (index 0 is the loaded graph)."""

    run: str
    graph_path: str
    found_via: str

    def to_json(self) -> dict[str, Any]:
        return {"run": self.run, "graph_path": self.graph_path, "found_via": self.found_via}


@dataclass
class GraphSources:
    """Sources (and editions) one graph and its fork ancestors were built from."""

    graph_path: str
    sources: list[GraphSource] = field(default_factory=list)
    basis: list[str] = field(default_factory=list)
    ancestry: list[ChainLink] = field(default_factory=list)

    def pairs(self) -> list[tuple[str, str]]:
        return [(item.name, version) for item in self.sources for version in item.versions]

    def by_name(self) -> dict[str, GraphSource]:
        return {item.name: item for item in self.sources}

    def to_json(self) -> dict[str, Any]:
        return {
            "graph_path": self.graph_path,
            "sources": [item.to_json() for item in self.sources],
            "basis": list(self.basis),
            "ancestry": [item.to_json() for item in self.ancestry],
        }


# --------------------------------------------------------------------------- reading


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def _rows(payload: Any, version_key: str) -> dict[str, str]:
    files = payload.get("files") if isinstance(payload, dict) else None
    out: dict[str, str] = {}
    if not isinstance(files, list):
        return out
    for row in files:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        version = str(row.get(version_key) or "").strip()
        if name and version:
            out[name] = version
    return out


def _run_dir(graph_file: Path, graph_root: Path) -> Path:
    from app.book_service import run_directory_for_graph

    return run_directory_for_graph(graph_file, graph_root)


def _metadata_folders(graph_file: Path, graph_root: Path) -> list[Path]:
    folders = [graph_file.parent]
    run_dir = _run_dir(graph_file, graph_root)
    if run_dir not in folders:
        folders.append(run_dir)
    return folders


def _selected_versions(folders: list[Path]) -> tuple[dict[str, str], str | None]:
    for folder in folders:
        selected = _rows(_read_json(folder / SOURCE_SELECTION_FILENAME), "version")
        if selected:
            return selected, "selection"
    for folder in folders:
        catalog = _rows(_read_json(folder / SOURCE_CATALOG_FILENAME), "latest_version")
        if catalog:
            return catalog, "catalog"
    return {}, None


Citations = dict[str, dict[str, set[str]]]


def _add_citations(found: Citations, owner: str, raw_sources: Any) -> None:
    from graph_building.sources import coerce_sources, parse_source_id

    for source_id in coerce_sources(raw_sources):
        parsed = parse_source_id(source_id)
        if parsed is None:
            continue
        name, version, _index = parsed
        found.setdefault(name, {}).setdefault(version, set()).add(owner)


def _graph_citations(graph_file: Path) -> tuple[Citations, Citations]:
    """``(nodes, edges)``: ``{source: {version: {node or edge ids}}}``."""
    import networkx as nx

    nodes: Citations = {}
    edges: Citations = {}
    try:
        graph = nx.read_graphml(graph_file)
    except Exception:
        return nodes, edges
    for node, data in graph.nodes(data=True):
        _add_citations(nodes, str(node), data.get("sources"))
    for index, (u, v, data) in enumerate(graph.edges(data=True)):
        _add_citations(edges, f"{u}->{v}#{index}", data.get("sources"))
    return nodes, edges


def cited_versions_in_graph(graph_file: Path) -> dict[str, set[str]]:
    """``{source name: {versions}}`` cited by nodes and edges of a GraphML file."""
    nodes, edges = _graph_citations(graph_file)
    out: dict[str, set[str]] = {}
    for found in (nodes, edges):
        for name, versions in found.items():
            out.setdefault(name, set()).update(versions)
    return out


def _history_citations(folders: list[Path]) -> Citations:
    found: Citations = {}
    for folder in folders:
        payload = _read_json(folder / NODE_HISTORY_FILENAME)
        events = payload.get("events") if isinstance(payload, dict) else None
        if not isinstance(events, list):
            continue
        for event in events:
            if isinstance(event, dict):
                _add_citations(found, str(event.get("node") or ""), event.get("sources") or [])
        if found:
            return found
    return found


def read_versions_of_run(folders: list[Path]) -> dict[str, set[str]]:
    """HOOK: ``{source: {versions}}`` the run *read*, from its per-source log.

    Current runs record only their selection, not which sections they read, so
    this returns nothing and an uncited edition is labelled "selected, not
    cited". When the new builder writes the per-source provenance log
    (``docs/specs/builder_multiagent_memory.md``, "Per-source provenance
    log"), parse it here: every source+version with at least one section read
    goes in the result. Those editions are then listed even if unselected and
    labelled "read, not cited" (``STATUS_READ_NOT_CITED``) when no node cites
    them.
    """
    return {}


# --------------------------------------------------------------------------- ancestry


def _run_label(folder: Path, graph_root: Path) -> str:
    try:
        return folder.resolve().relative_to(graph_root.resolve()).as_posix() or folder.name
    except ValueError:
        return folder.name


def _resolve_under_root(parts: list[str], root: Path) -> Path | None:
    if not parts:
        return None
    candidate = root.joinpath(*parts)
    if (candidate / GRAPH_FILENAME).is_file():
        return candidate / GRAPH_FILENAME
    # Run folders are sometimes renamed with a descriptive suffix after the run.
    head, rest = parts[0], parts[1:]
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir() and child.name.startswith(f"{head}_"):
                renamed = child.joinpath(*rest)
                if (renamed / GRAPH_FILENAME).is_file():
                    return renamed / GRAPH_FILENAME
    return None


def resolve_graph_ref(raw: Any, graph_root: Path) -> Path | None:
    """Turn a stored parent reference into a ``Graph.graphml`` path, or None."""
    text = str(raw or "").strip().replace("\\", "/").rstrip("/")
    if not text:
        return None
    if text.lower().endswith("/graph.graphml"):
        text = text[: -len("/Graph.graphml")]
    elif text.lower() == "graph.graphml":
        return None
    parts = [part for part in text.split("/") if part and part != "."]
    if not parts or ".." in parts:
        return None
    root = Path(graph_root)
    direct = _resolve_under_root(parts, root)
    if direct is not None:
        return direct
    marker = root.name
    if marker in parts:
        index = len(parts) - 1 - parts[::-1].index(marker)
        found = _resolve_under_root(parts[index + 1 :], root)
        if found is not None:
            return found
    absolute = Path(text)
    if absolute.is_absolute() and (absolute / GRAPH_FILENAME).is_file():
        return absolute / GRAPH_FILENAME
    return None


def _manifest_is_own(manifest: dict[str, Any], run_dir: Path) -> bool:
    recorded = str(manifest.get("run_path") or "").replace("\\", "/").rstrip("/")
    base = recorded.split("/")[-1] if recorded else ""
    if not base:
        return True
    return run_dir.name == base or run_dir.name.startswith(f"{base}_")


def _parent_refs(run_dir: Path) -> list[tuple[str, Any]]:
    refs: list[tuple[str, Any]] = []
    continuation = _read_json(run_dir / CONTINUATION_FILENAME)
    if isinstance(continuation, dict):
        extra = continuation.get("extra") if isinstance(continuation.get("extra"), dict) else {}
        for value in (continuation.get("inherited_from"), extra.get("inherited_from")):
            if value:
                refs.append(("continuation.inherited_from", value))
    manifest = _read_json(run_dir / RUN_MANIFEST_FILENAME)
    if isinstance(manifest, dict) and _manifest_is_own(manifest, run_dir):
        extra = manifest.get("extra") if isinstance(manifest.get("extra"), dict) else {}
        fork = extra.get("fork") if isinstance(extra.get("fork"), dict) else {}
        if fork.get("parent_graph"):
            refs.append(("run_manifest.fork.parent_graph", fork["parent_graph"]))
        if fork.get("parent_run"):
            refs.append(("run_manifest.fork.parent_run", fork["parent_run"]))
    checkpoints = run_dir / "checkpoints"
    if checkpoints.is_dir():
        for child in sorted(checkpoints.iterdir()):
            match = _FORKED_CHECKPOINT_RE.match(child.name)
            if child.is_dir() and match:
                refs.append(("checkpoint.forked_from", match.group(1)))
    return refs


def parent_graph_of(graph_file: Path, graph_root: Path) -> tuple[Path, str] | None:
    """Parent graph of a run or checkpoint graph, with the field that named it."""
    run_dir = _run_dir(graph_file, graph_root)
    own = {graph_file.resolve(), (run_dir / GRAPH_FILENAME).resolve()}
    for found_via, raw in _parent_refs(run_dir):
        parent = resolve_graph_ref(raw, graph_root)
        if parent is None or parent.resolve() in own:
            continue
        if _run_dir(parent, graph_root).resolve() == run_dir.resolve():
            continue
        return parent, found_via
    return None


def _ancestry(graph_file: Path, graph_root: Path) -> list[tuple[Path, ChainLink]]:
    chain: list[tuple[Path, ChainLink]] = []
    seen: set[Path] = set()
    current: Path | None = Path(graph_file)
    found_via = "loaded"
    while current is not None and len(chain) < MAX_ANCESTRY_DEPTH:
        resolved = current.resolve()
        if resolved in seen:
            break
        seen.add(resolved)
        try:
            graph_label = resolved.relative_to(graph_root.resolve()).as_posix()
        except ValueError:
            graph_label = current.as_posix()
        chain.append(
            (
                current,
                ChainLink(run=_run_label(current.parent, graph_root), graph_path=graph_label, found_via=found_via),
            )
        )
        nxt = parent_graph_of(current, graph_root)
        if nxt is None:
            break
        current, found_via = nxt
    return chain


def fork_ancestry(graph_file: Path, graph_root: Path) -> list[ChainLink]:
    """Loaded graph first, then each parent graph up the fork chain."""
    return [link for _path, link in _ancestry(Path(graph_file), Path(graph_root))]


# --------------------------------------------------------------------------- assembly


@dataclass
class _ChainSources:
    run: str
    selected: dict[str, str]
    nodes: Citations
    edges: Citations
    basis: list[str]
    reads: dict[str, set[str]] = field(default_factory=dict)


def _sources_of_link(graph_file: Path, graph_root: Path, run: str) -> _ChainSources:
    folders = _metadata_folders(graph_file, graph_root)
    selected, selection_basis = _selected_versions(folders)
    nodes, edges = _graph_citations(graph_file)
    basis: list[str] = []
    if selection_basis:
        basis.append(selection_basis)
    if nodes or edges:
        basis.append("graph_citations")
    if not selected and not nodes and not edges:
        nodes = _history_citations(folders)
        if nodes:
            basis.append("node_history")
    reads = read_versions_of_run(folders)
    if reads:
        basis.append("read_log")
    return _ChainSources(run=run, selected=selected, nodes=nodes, edges=edges, basis=basis, reads=reads)


def _versions_seen(link: _ChainSources, name: str) -> set[str]:
    versions = set(link.nodes.get(name, {})) | set(link.edges.get(name, {}))
    versions |= link.reads.get(name, set())
    if name in link.selected:
        versions.add(link.selected[name])
    return versions


def _count(found: Citations, name: str, version: str) -> int:
    return len(found.get(name, {}).get(version, set()))


def _on_disk(documents_root: Path | None, name: str, version: str) -> bool:
    if documents_root is None:
        return True
    from symptom_detection.paths import BOOK_DOCUMENTS_FILENAME

    return (Path(documents_root) / name / "generated_documents" / version / BOOK_DOCUMENTS_FILENAME).is_file()


def sources_for_graph_file(
    graph_file: Path,
    graph_root: Path,
    documents_root: Path | None = None,
    *,
    include_ancestors: bool = True,
) -> GraphSources:
    """Sources and editions used to build ``graph_file`` and its fork ancestors.

    ``documents_root`` sets the ``available`` flag per version (default: the
    literature root). ``include_ancestors=False`` limits it to the loaded graph.
    """
    from literature.packages import version_sort_key

    graph_file = Path(graph_file)
    graph_root = Path(graph_root)
    if documents_root is None:
        from ecgpipeline.paths import LITERATURE_ROOT

        documents_root = LITERATURE_ROOT

    chain = _ancestry(graph_file, graph_root)
    if not include_ancestors:
        chain = chain[:1]
    links = [_sources_of_link(path, graph_root, link.run) for path, link in chain]
    current = links[0]

    names: set[str] = set()
    for link in links:
        names |= set(link.selected) | set(link.nodes) | set(link.edges) | set(link.reads)

    sources: list[GraphSource] = []
    for name in sorted(names, key=str.lower):
        all_versions: set[str] = set()
        for link in links:
            all_versions |= _versions_seen(link, name)
        ordered = sorted(all_versions, key=version_sort_key)

        current_cited = set(current.nodes.get(name, {})) | set(current.edges.get(name, {}))
        main = current.selected.get(name)
        if not main and current_cited:
            main = sorted(current_cited, key=version_sort_key)[-1]
        if not main:
            for link in links[1:]:
                if name in link.selected:
                    main = link.selected[name]
                    break
        if not main:
            main = ordered[-1]

        details: list[VersionInfo] = []
        for version in ordered:
            runs = tuple(link.run for link in links if version in _versions_seen(link, name))
            ancestor_counts = tuple(
                RunCount(
                    run=link.run,
                    node_count=_count(link.nodes, name, version),
                    edge_count=_count(link.edges, name, version),
                )
                for link in links[1:]
                if version in _versions_seen(link, name)
            )
            node_count = _count(current.nodes, name, version)
            edge_count = _count(current.edges, name, version)
            if node_count or edge_count:
                status = STATUS_CITED
            elif any(item.node_count or item.edge_count for item in ancestor_counts):
                status = STATUS_CITED_IN_ANCESTOR
            elif any(version in link.reads.get(name, set()) for link in links):
                status = STATUS_READ_NOT_CITED
            else:
                status = STATUS_SELECTED_NOT_CITED
            details.append(
                VersionInfo(
                    version=version,
                    node_count=node_count,
                    edge_count=edge_count,
                    is_main=version == main,
                    available=_on_disk(documents_root, name, version),
                    in_current_run=version in _versions_seen(current, name),
                    origin_run=runs[-1] if runs else current.run,
                    runs=runs,
                    ancestor_counts=ancestor_counts,
                    status=status,
                )
            )
        sources.append(
            GraphSource(
                name=name,
                versions=tuple(ordered),
                primary_version=main,
                version_details=tuple(details),
            )
        )

    basis: list[str] = []
    for link in links:
        for item in link.basis:
            if item not in basis:
                basis.append(item)
    if len(links) > 1 and "fork_ancestry" not in basis:
        basis.append("fork_ancestry")
    try:
        relative = graph_file.resolve().relative_to(graph_root.resolve()).as_posix()
    except ValueError:
        relative = graph_file.as_posix()
    return GraphSources(
        graph_path=relative,
        sources=sources,
        basis=basis,
        ancestry=[link for _path, link in chain],
    )


def graph_sources(
    graph_relative_path: str,
    graph_root: Path,
    documents_root: Path | None = None,
) -> GraphSources:
    """Headless entry point: sources for a graph path relative to ``graph_root``.

    Raises the same ``HTTPException`` as the graph endpoint for invalid or
    missing paths.
    """
    from app.graph_service import validate_graph_path

    graph_file = validate_graph_path(graph_relative_path, graph_root)
    return sources_for_graph_file(graph_file, graph_root, documents_root)
