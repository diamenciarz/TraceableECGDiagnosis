import ast
import io
from pathlib import Path

import networkx as nx

_TYPE_MAP = {
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "complex": complex,
    "bytes": bytes,
}

def load_graphml(filename):
    """Load a graph from .graphml and restore original attribute types."""
    from graph_building.retired_builtins import drop_retired_builtins

    payload = Path(filename).read_bytes()
    G = nx.read_graphml(io.BytesIO(payload))
    from kb.patient_datatypes import restore_graph_patient_attrs

    return restore_graph_patient_attrs(drop_retired_builtins(_graphml_desanitized_copy(G)))


def _graphml_restore_value(value):
    """Restore GraphML-serialized scalar strings back to Python objects."""
    if isinstance(value, str):
        if value in _TYPE_MAP:
            return _TYPE_MAP[value]
        val_strip = value.strip()
        if (val_strip.startswith("[") and val_strip.endswith("]")) or \
           (val_strip.startswith("{") and val_strip.endswith("}")) or \
           (val_strip.startswith("(") and val_strip.endswith(")")):
            try:
                res = ast.literal_eval(val_strip)
                if isinstance(res, (list, tuple, set, dict)):
                    return res
            except (ValueError, SyntaxError, MemoryError, TypeError):
                pass
    return value


def _graphml_desanitized_copy(G):
    """Build a copy of the graph with GraphML-serialized values restored to Python objects."""
    graph_cls = G.__class__
    desanitized = graph_cls()
    desanitized.graph.update({
        key: _graphml_restore_value(val) for key, val in G.graph.items()
    })

    for node, attrs in G.nodes(data=True):
        desanitized.add_node(
            node,
            **{key: _graphml_restore_value(val) for key, val in attrs.items()},
        )

    for source, target, attrs in G.edges(data=True):
        desanitized.add_edge(
            source,
            target,
            **{key: _graphml_restore_value(val) for key, val in attrs.items()},
        )

    return desanitized