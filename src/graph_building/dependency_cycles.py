"""Detect a diagnosis that would depend on itself.

Dependency edges are formula inputs (``triggers``) and ``results_in``.
``subtype_of`` is not a dependency edge. The graph is never modified.
A cycle is reported only when it contains a Diagnosis, as
``Loop: a -> b -> a`` (the start node is repeated).
"""

from __future__ import annotations

from typing import Any, Iterator

DEPENDENCY_RELS = frozenset({"triggers", "results_in"})

Edge = tuple[Any, ...]


def find_dependency_cycle(
    graph: Any,
    *,
    add: Edge | list[Edge] | None = None,
    remove: Edge | list[Edge] | None = None,
    merge: tuple[Any, Any, Any] | None = None,
) -> str | None:
    """Return ``Loop: a -> b -> a`` when a proposed change closes a diagnosis cycle.

    ``add`` is one ``(src, dst, relationship)`` or a list of them.
    ``remove`` is applied first. Each item is ``(src, dst)`` or
    ``(src, dst, relationship)``. A relationship outside ``triggers`` and
    ``results_in`` is ignored. ``merge`` is ``(node1, node2, new_name)`` and
    contracts both nodes into ``new_name``, dropping edges whose ends are both
    in that pair. Omit all three to test the graph as it stands.
    """
    dep: dict[tuple[str, str], str] = {}
    types: dict[str, str] = {}
    for node, data in graph.nodes(data=True):
        types[str(node)] = str((data or {}).get("type") or "")
    for src, dst, data in graph.edges(data=True):
        rel = str((data or {}).get("relationship") or (data or {}).get("relation") or "")
        if rel in DEPENDENCY_RELS:
            dep[(str(src), str(dst))] = rel

    for item in _edge_rows(remove):
        src, dst = str(item[0]), str(item[1])
        if len(item) >= 3:
            rel = str(item[2])
            if rel not in DEPENDENCY_RELS:
                continue
            if dep.get((src, dst)) != rel:
                continue
        dep.pop((src, dst), None)

    if merge is not None:
        node1, node2, new_name = (str(merge[0]), str(merge[1]), str(merge[2]))
        pair = {node1, node2}

        def canon(node: str) -> str:
            return new_name if node in pair else node

        contracted: dict[tuple[str, str], str] = {}
        for (src, dst), rel in dep.items():
            left, right = canon(src), canon(dst)
            if left == right:
                continue
            contracted[(left, right)] = rel
        dep = contracted
        types[new_name] = types.get(node1) or types.get(node2) or ""
        if new_name != node1:
            types.pop(node1, None)
        if new_name != node2:
            types.pop(node2, None)

    for item in _edge_rows(add):
        src, dst, rel = str(item[0]), str(item[1]), str(item[2])
        if rel not in DEPENDENCY_RELS:
            dep.pop((src, dst), None)
            continue
        dep[(src, dst)] = rel

    adj: dict[str, set[str]] = {}
    for src, dst in dep:
        adj.setdefault(src, set()).add(dst)
        adj.setdefault(dst, set())

    for name in sorted(node for node, kind in types.items() if kind == "Diagnosis"):
        cycle = _cycle_from(name, adj)
        if cycle:
            return "Loop: " + " -> ".join(cycle)
    return None


def _edge_rows(value: Edge | list[Edge] | None) -> list[Edge]:
    if not value:
        return []
    if isinstance(value, tuple) and value and isinstance(value[0], str):
        return [value]
    return [item for item in value if item]


def _cycle_from(start: str, adj: dict[str, set[str]]) -> list[str] | None:
    """First simple cycle back to ``start``. Neighbors are tried in sorted order."""
    path = [start]
    seen = {start}
    stack: list[tuple[str, Iterator[str]]] = [(start, iter(sorted(adj.get(start, ()))))]
    while stack:
        try:
            nxt = next(stack[-1][1])
        except StopIteration:
            stack.pop()
            seen.discard(path.pop())
            continue
        if nxt == start:
            return path + [start]
        if nxt in seen:
            continue
        seen.add(nxt)
        path.append(nxt)
        stack.append((nxt, iter(sorted(adj.get(nxt, ())))))
    return None
