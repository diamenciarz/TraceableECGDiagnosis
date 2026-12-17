"""Model-written wiki text checks and storage (STA-175 / AI1)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

import networkx as nx
from langchain_core.tools import tool

from graph_building.run_state import thaw
from reasoning.checks import (
    record_check_attempt,
    write_check_issues,
)
from reasoning.errors import tool_error
from reasoning.freeze import report_case_ledger
from reasoning.run_state import (
    EVIDENCE_STORE,
    ReasoningRunState,
    WIKI_GENERATED_STORE,
)

GENERATED_TEXT_KIND = "generated_text"
WRITE_GENERATED_TEXT_TOOL = "write_generated_text"
GENERATED_TEXT_WITHHELD_NOTE = (
    "This model-written summary did not pass its number and citation checks, so it is hidden here."
)

_BAD_INPUT = (TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError)


def _page_key(page_type: str, page_id: str) -> str:
    return f"{str(page_type or '').strip()}/{str(page_id or '').strip()}"


def check_generated_text(
    text: str,
    *,
    page: Mapping[str, Any] | None = None,
    graph: nx.DiGraph | None,
    case: Mapping[str, Any],
    evidence: Mapping[str, Any] | None = None,
    ledger: Mapping[str, Any] | None = None,
) -> list[str]:
    """Return recoverable ``Error: ...`` strings for invalid model-written wiki text."""
    del page
    issues, _by_evidence, _by_embed = write_check_issues(
        str(text or ""),
        case=case,
        evidence=evidence if isinstance(evidence, Mapping) else {},
        ledger=ledger if isinstance(ledger, Mapping) else {},
        graph=graph,
        strict_cited_numbers=True,
    )
    return [issue.error for issue in issues]


def present_wiki_page(page: Mapping[str, Any], *, audience: str) -> dict[str, Any]:
    """Hide failing ``generated_text`` blocks from clinicians; keep them for developers."""
    if str(audience or "").strip().lower() == "developer":
        return copy.deepcopy(dict(page))
    out = copy.deepcopy(dict(page))
    blocks = out.get("blocks")
    if not isinstance(blocks, list):
        return out
    cleaned: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        row = dict(block)
        if row.get("kind") != GENERATED_TEXT_KIND:
            cleaned.append(row)
            continue
        errors = row.get("check_errors") or []
        if errors or row.get("valid") is False:
            cleaned.append(
                {
                    "id": row.get("id") or "generated_text",
                    "kind": GENERATED_TEXT_KIND,
                    "withheld": True,
                    "note": GENERATED_TEXT_WITHHELD_NOTE,
                    "check_errors": list(errors),
                }
            )
            continue
        cleaned.append(row)
    out["blocks"] = cleaned
    return out


def merge_generated_blocks(
    page: Mapping[str, Any],
    *,
    page_type: str,
    page_id: str,
    run_dir: str | Path | None,
) -> dict[str, Any]:
    if run_dir is None:
        return dict(page)
    state = ReasoningRunState.for_run(Path(run_dir))
    store = state.read().payload(WIKI_GENERATED_STORE)
    blocks = store.get("blocks") if isinstance(store, dict) else {}
    if not isinstance(blocks, dict):
        return dict(page)
    key = _page_key(page_type, page_id)
    rows = blocks.get(key)
    if not isinstance(rows, list) or not rows:
        return dict(page)
    out = copy.deepcopy(dict(page))
    merged = list(out.get("blocks") or [])
    for row in rows:
        if isinstance(row, dict) and row.get("kind") == GENERATED_TEXT_KIND:
            merged.append(dict(row))
    out["blocks"] = merged
    return out


def write_generated_text(
    state: ReasoningRunState,
    page_type: Any,
    page_id: Any,
    block_id: Any,
    text: Any,
    *,
    graph: nx.DiGraph | None = None,
) -> str:
    """Store one ``generated_text`` block on a wiki page after code checks pass."""
    try:
        kind = str(page_type or "").strip()
        node = str(page_id or "").strip()
        block = str(block_id or "").strip() or "summary"
        body = str(text or "")
        if not kind or not node:
            return tool_error("page", "page_type and page_id are required", "feature/qrs_duration_lead_V1")
        snapshot = state.read()
        case, ledger = report_case_ledger(state)
        evidence = snapshot.payload(EVIDENCE_STORE)
        issues, by_evidence, by_embed = write_check_issues(
            body,
            case=case,
            evidence=evidence if isinstance(evidence, dict) else {},
            ledger=ledger if isinstance(ledger, dict) else {},
            graph=graph,
            strict_cited_numbers=True,
        )
        outcome = record_check_attempt(
            state,
            tool=WRITE_GENERATED_TEXT_TOOL,
            issues=issues,
            by_evidence_id=by_evidence,
            by_embed=by_embed,
        )
        if outcome.blocking:
            return outcome.blocking
        issue_messages = [issue.error for issue in issues]
        stored = {
            "id": block,
            "kind": GENERATED_TEXT_KIND,
            "text": body,
            "check_errors": issue_messages,
            "valid": not issue_messages,
        }
        with state.write("write_generated_text") as tx:
            payload = thaw(tx.current(WIKI_GENERATED_STORE))
            if not isinstance(payload, dict):
                payload = {"schema_version": 1, "blocks": {}}
            blocks = payload.get("blocks")
            if not isinstance(blocks, dict):
                blocks = {}
            key = _page_key(kind, node)
            rows = [dict(item) for item in (blocks.get(key) or []) if isinstance(item, dict)]
            rows = [item for item in rows if str(item.get("id") or "") != block]
            rows.append(stored)
            blocks[key] = rows
            payload["blocks"] = blocks
            tx.replace(WIKI_GENERATED_STORE, payload)
        return json.dumps(
            {
                "page_type": kind,
                "page_id": node,
                "block_id": block,
                "valid": stored["valid"],
                "check_errors": issue_messages,
                "warnings": outcome.warnings or None,
            },
            ensure_ascii=False,
        )
    except _BAD_INPUT as exc:
        return tool_error(
            "text",
            str(exc) or "invalid write_generated_text call",
            "[QRS](feature:qrs_duration_lead_V1) 140.",
        )


def make_write_generated_text_tool(state: ReasoningRunState, *, graph: nx.DiGraph | None = None) -> Any:
    @tool(WRITE_GENERATED_TEXT_TOOL)
    def write_generated_text_call(
        page_type: str,
        page_id: str,
        block_id: str = "summary",
        text: str = "",
    ) -> str:
        """Replace one model-written wiki summary block.

        Cite node ids with report link grammar, e.g.
        ``[QRS](feature:qrs_duration_lead_V1)``. Every number in a sentence must
        match a cited id at the precision you write it.

        Example: {"page_type": "feature", "page_id": "qrs_duration_lead_V1", "text": "[QRS](feature:qrs_duration_lead_V1) 140."}
        """
        return write_generated_text(
            state,
            page_type,
            page_id,
            block_id,
            text,
            graph=graph,
        )

    return write_generated_text_call


__all__ = [
    "GENERATED_TEXT_KIND",
    "GENERATED_TEXT_WITHHELD_NOTE",
    "WRITE_GENERATED_TEXT_TOOL",
    "check_generated_text",
    "make_write_generated_text_tool",
    "merge_generated_blocks",
    "present_wiki_page",
    "write_generated_text",
]
