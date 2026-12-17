"""Builtin ECG ids that were seeded and never computed.

A book that needs one of these defines a cited ECG node or script under the
same label. They are not source -1 leaves.
"""

from __future__ import annotations

import networkx as nx

from graph_building.sources import coerce_sources, is_builtin_source

RETIRED_BUILTIN_IDS = ("HRV_SDNN", "HRV_RMSSD", "Smith_3var")


def drop_retired_builtins(graph: nx.Graph) -> nx.Graph:
    """Remove retired builtin ids that nothing is linked to.

    A node with edges stays, so a formula that already names it keeps its target.
    A literature node that reused the label is not a builtin and stays.
    """
    for name in RETIRED_BUILTIN_IDS:
        if not graph.has_node(name):
            continue
        if graph.degree(name) != 0:
            continue
        sources = coerce_sources(graph.nodes[name].get("sources"))
        if sources and all(is_builtin_source(source_id) for source_id in sources):
            graph.remove_node(name)
    return graph
