"""Audit graph deltas by diffing against a checkpoint GraphML file."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import networkx as nx

from ecgpipeline.atomic_io import append_text
from graph_building.GraphBuilder import GraphBuilder
from graph_building.graph_saving import load_graphml
from graph_building.paths import AUDIT_LOG_NAME
from graph_building.run_state import GRAPH_STORE, labelled_manifests, state_dir


def _resolve_audit_prompt(custom_prompt: str | None, default_prompt: str) -> str:
    if custom_prompt is None:
        return default_prompt
    if not str(custom_prompt).strip():
        return default_prompt
    return str(custom_prompt)


def _quote_preview(quotes: Any, limit: int = 80) -> Any:
    from kb.quote_spans import (
        is_span_payload,
        spans_from,
    )

    if is_span_payload(quotes):
        preview: list[dict[str, Any]] = []
        for span in spans_from(quotes)[:6]:
            preview.append(
                {
                    "section_id": span.get("section_id"),
                    "span_kind": span.get("span_kind"),
                    "text": str(span.get("text") or "")[:limit],
                }
            )
        return preview
    return []


def _node_repr(name: str, data: dict[str, Any], *, compact: bool = False) -> dict[str, Any]:
    payload = {
        "name": name,
        "type": data.get("type", "Unknown"),
        "description": data.get("description", ""),
        "text": data.get("text", ""),
        "quote": data.get("quote", {}),
        "activation": data.get("activation", ""),
        "sources": data.get("sources", []),
    }
    if compact:
        payload["description"] = str(payload["description"] or "")[:200]
        payload["text"] = str(payload["text"] or "")[:200]
        payload["quote"] = _quote_preview(payload["quote"])
    return payload


def _edge_repr(u: str, v: str, data: dict[str, Any]) -> dict[str, Any]:
    return {
        "from": u,
        "to": v,
        "relationship": data.get("relationship") or data.get("relation") or "",
        "sources": data.get("sources", []),
    }


def _graph_from_manifest(run_path: Path, payload: dict[str, Any]) -> Path | None:
    files = payload.get("files")
    if not isinstance(files, dict):
        return None
    meta = files.get(GRAPH_STORE)
    if not isinstance(meta, dict):
        return None
    relative = str(meta.get("path") or "").strip()
    if not relative:
        return None
    path = state_dir(run_path) / relative
    return path if path.is_file() else None


def _find_checkpoint_graph(run_path: Path, label: str) -> Path | None:
    needle = str(label or "").strip()
    if not needle:
        return _latest_checkpoint_graph(run_path)
    matches: list[Path] = []
    for _version, name, payload in labelled_manifests(run_path):
        graph_path = _graph_from_manifest(run_path, payload)
        if graph_path is None:
            continue
        if name == needle or payload.get("checkpoint_name") == needle:
            return graph_path
        if name.endswith(f"_{needle}") or needle in name:
            matches.append(graph_path)
    return matches[-1] if matches else None


def _latest_checkpoint_graph(run_path: Path) -> Path | None:
    rows = labelled_manifests(run_path)
    for _version, _name, payload in reversed(rows):
        graph_path = _graph_from_manifest(run_path, payload)
        if graph_path is not None:
            return graph_path
    return None


def diff_graphs(
    current: nx.DiGraph,
    previous: nx.DiGraph | None,
    *,
    compact: bool = False,
) -> dict[str, Any]:
    """Return nodes/edges added or changed relative to `previous`."""
    if previous is None:
        added_nodes = list(current.nodes())
        added_edges = list(current.edges())
        return {
            "added_nodes": [_node_repr(n, current.nodes[n], compact=compact) for n in added_nodes],
            "removed_nodes": [],
            "changed_nodes": [],
            "added_edges": [_edge_repr(u, v, current.edges[u, v]) for u, v in added_edges],
            "removed_edges": [],
        }

    added_nodes = [n for n in current.nodes() if n not in previous]
    removed_nodes = [n for n in previous.nodes() if n not in current]
    changed_nodes = []
    for name in current.nodes():
        if name not in previous:
            continue
        if dict(current.nodes[name]) != dict(previous.nodes[name]):
            changed_nodes.append(_node_repr(name, current.nodes[name], compact=compact))

    current_edges = set(current.edges())
    previous_edges = set(previous.edges())
    added_edges = [e for e in current_edges if e not in previous_edges]
    removed_edges = [e for e in previous_edges if e not in current_edges]

    return {
        "added_nodes": [_node_repr(n, current.nodes[n]) for n in added_nodes],
        "removed_nodes": removed_nodes,
        "changed_nodes": changed_nodes,
        "added_edges": [_edge_repr(u, v, current.edges[u, v]) for u, v in added_edges],
        "removed_edges": [{"from": u, "to": v} for u, v in removed_edges],
    }


def _append_audit_log(run_path: Path | None, record: dict[str, Any]) -> None:
    if run_path is None:
        return
    append_text(
        Path(run_path) / AUDIT_LOG_NAME,
        json.dumps(record, ensure_ascii=False, default=str),
    )


def audit_graph_diff(
    kg_builder: GraphBuilder,
    llm_callable: Any,
    since_checkpoint: str = "",
    custom_prompt: str | None = None,
    default_prompt: str = "",
    run_path: Path | None = None,
    compact: bool = False,
) -> dict[str, Any]:
    """Audit the live graph against a named (or latest) checkpoint GraphML."""
    prompt = _resolve_audit_prompt(custom_prompt, default_prompt)
    if not prompt.strip():
        raise ValueError("Audit prompt is empty. Pass default_prompt from the agent package.")
    previous = None
    checkpoint_used = since_checkpoint or ""
    if run_path is not None:
        graph_path = (
            _find_checkpoint_graph(Path(run_path), since_checkpoint)
            if since_checkpoint
            else _latest_checkpoint_graph(Path(run_path))
        )
        if graph_path is not None:
            previous = load_graphml(graph_path)
            checkpoint_used = graph_path.parent.name

    delta = diff_graphs(kg_builder.G, previous, compact=compact)
    hygiene = kg_builder.validate_graph() if compact else []
    payload = {
        "checkpoint": checkpoint_used or None,
        "audited_nodes": len(delta["added_nodes"]) + len(delta["changed_nodes"]),
        "audited_edges": len(delta["added_edges"]),
        "hygiene_flags": hygiene,
        **delta,
    }
    full_prompt = f"{prompt}\n\n{json.dumps(payload, ensure_ascii=False, indent=2, default=str)}"
    response = llm_callable(full_prompt)

    try:
        text = str(response)
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]
        verdict = json.loads(text.strip())
    except Exception:
        verdict = {
            "verdict": "warn",
            "flagged_items": [
                {
                    "item": "audit_parsing",
                    "issue": f"Could not parse LLM audit response: {response!r}",
                    "severity": "medium",
                }
            ],
        }

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "since_checkpoint": checkpoint_used,
        "verdict": verdict.get("verdict", "warn"),
        "flagged_items": verdict.get("flagged_items", []),
        "audited_node_count": payload["audited_nodes"],
        "audited_edge_count": payload["audited_edges"],
        "delta_summary": {
            "added_nodes": [n["name"] for n in delta["added_nodes"]],
            "removed_nodes": delta["removed_nodes"],
            "added_edges": [f"{e['from']}->{e['to']}" for e in delta["added_edges"]],
        },
    }
    _append_audit_log(run_path, result)
    return result


def audit_tool(
    kg_builder: GraphBuilder,
    llm_callable: Any,
    run_path: Path | None = None,
    default_prompt: str = "",
    compact: bool = False,
):
    """Wrap audit_graph_diff as a LangChain tool."""
    from langchain.tools import tool

    @tool
    def audit_graph_changes(since_checkpoint: str = "", custom_prompt: str = "") -> str:
        """Audit graph nodes/edges added since a named checkpoint (GraphML diff).

        Empty since_checkpoint diffs against the latest checkpoint, or the
        whole graph if none exist. Leave custom_prompt empty to use this
        agent's audit prompt. Run validate_graph first; this LLM pass is
        for claim-vs-passage fit, not quote hygiene.
        """
        result = audit_graph_diff(
            kg_builder,
            llm_callable,
            since_checkpoint=since_checkpoint,
            custom_prompt=custom_prompt,
            default_prompt=default_prompt,
            run_path=run_path,
            compact=compact,
        )
        return json.dumps(result, ensure_ascii=False, indent=2)

    return audit_graph_changes
