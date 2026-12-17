import io
import json
from pathlib import Path

import networkx as nx

from ecgpipeline.atomic_io import replace_file
from ecgpipeline.file_queue import file_access
from graph_building.retired_builtins import drop_retired_builtins
from ecgpipeline.atomic_io import write_path_atomic
from kb.patient_datatypes import (
    ALLOWED_VALUES_ATTR,
    decode_allowed_values,
    encode_allowed_values,
    restore_graph_patient_attrs,
)


def save_graphml(G, filename: Path):
    """Save the graph as .graphml using GraphML-safe attributes.

    Write a sibling temp file, then replace the destination so a reader never
    sees truncated XML while the Knowledge Base Builder overlay polls a live run.
    """
    filename = Path(filename)
    with file_access(filename):
        filename.parent.mkdir(parents=True, exist_ok=True)
        write_path_atomic(filename, lambda tmp: nx.write_graphml(_graphml_sanitized_copy(G), tmp))


def dumps_graphml(G) -> bytes:
    """Serialize ``G`` to GraphML bytes without touching the live graph object."""
    buf = io.BytesIO()
    nx.write_graphml(_graphml_sanitized_copy(G), buf)
    return buf.getvalue()


def loads_graphml_bytes(data: bytes) -> nx.DiGraph:
    """Parse GraphML bytes into a DiGraph, preserving node/edge attributes."""
    G = nx.read_graphml(io.BytesIO(data))
    if not isinstance(G, nx.DiGraph):
        G = nx.DiGraph(G)
    for key in ("node_default", "edge_default"):
        value = G.graph.get(key)
        if value is not None and not isinstance(value, dict):
            G.graph.pop(key, None)
    return restore_graph_patient_attrs(drop_retired_builtins(G))


def load_graphml(filename: Path) -> nx.DiGraph:
    """Load a graph from a GraphML file, preserving node/edge attributes."""
    filename = Path(filename)
    with file_access(filename):
        payload = filename.read_bytes()
    return loads_graphml_bytes(payload)


def _graphml_safe_value( value):
    """Convert Python objects into GraphML-serializable scalars."""
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, type):
        return value.__name__
    if hasattr(value, "item"):
        # Handles numpy scalar types.
        try:
            scalar = value.item()
            if isinstance(scalar, (str, int, float, bool)):
                return scalar
        except Exception:
            pass
    if isinstance(value, (list, tuple)):
        return json.dumps(list(value), ensure_ascii=False)
    if isinstance(value, set):
        return json.dumps(sorted(value), ensure_ascii=False)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _graphml_sanitized_copy(G):
    """Build a sanitized copy of the graph for GraphML export."""
    graph_cls = G.__class__
    sanitized = graph_cls()
    graph_attrs = {}
    for key, val in G.graph.items():
        if key in ("node_default", "edge_default"):
            if isinstance(val, dict):
                graph_attrs[key] = val
            continue
        graph_attrs[key] = _graphml_safe_value(val)
    sanitized.graph.update(graph_attrs)

    for node, attrs in G.nodes(data=True):
        sanitized.add_node(node, **_node_graphml_attrs(attrs))

    for source, target, attrs in G.edges(data=True):
        sanitized.add_edge(
            source,
            target,
            **{key:_graphml_safe_value(val) for key, val in attrs.items()},
        )

    return sanitized


def _node_graphml_attrs(attrs) -> dict:
    """GraphML node attributes. ``allowed_values`` goes through the one helper."""
    out = {}
    for key, val in attrs.items():
        if key == ALLOWED_VALUES_ATTR:
            values = decode_allowed_values(val)
            if values:
                out[key] = encode_allowed_values(values)
            continue
        out[key] = _graphml_safe_value(val)
    return out