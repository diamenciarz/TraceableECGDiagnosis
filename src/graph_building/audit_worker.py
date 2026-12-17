"""One audit worker per unreviewed inferred branch.

The worker uses the shared builder-worker function. ``find_sections`` accepts
``term`` and ``exact`` only. Verdicts from one call are one RunState transaction
and one ``inference_reviewed`` history entry.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from langchain.tools import tool

from graph_building.control import stop_mode
from graph_building.kb_checks import (
    AUDIT_STORE,
    flag_id,
)
from graph_building.lead_worker import (
    WorkerKind,
    _resolve_quotes,
    run_builder_worker,
)
from graph_building.run_state import (
    FINDINGS_STORE,
    WorkerResult,
    get_run_state,
)
from graph_building.workers import record_worker_event

AUDIT_WORKER = WorkerKind(role="audit_worker")
_VERDICTS = {"keep", "rewrite", "remove"}


def _cited_sections(graph: Any, rule_id: str) -> list[str]:
    from graph_building.sources import coerce_sources

    if not graph.G.has_node(rule_id):
        return []
    return [str(item) for item in coerce_sources(graph.G.nodes[rule_id].get("sources")) if str(item)]


def _section_text(lookup: Any, section_id: str) -> str:
    if lookup is None:
        return ""
    try:
        raw = lookup(section_id)
    except Exception:
        return ""
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, Mapping):
        return str(raw.get("text") or "")
    return str(getattr(raw, "text", "") or "")


def review_cache_key(formula: str, branch: str, cited: Sequence[tuple[str, str]]) -> str:
    from symptom_detection.formula_engine import parse_formula

    payload = {
        "formula": ast.dump(parse_formula(formula)),
        "branch": ast.dump(parse_formula(branch)),
        "sections": sorted((str(sid), str(digest)) for sid, digest in cited),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _reviews(state: Any) -> dict[str, Any]:
    from graph_building.run_state import thaw

    if AUDIT_STORE not in state._store_specs:
        return {}
    payload = thaw(state.stores.get(AUDIT_STORE) or {})
    reviews = payload.get("reviews")
    return dict(reviews) if isinstance(reviews, dict) else {}


def _audit_find_tool(documents: Sequence[Mapping[str, Any]], catalog: Any):
    from graph_building.tools import get_book_tools

    mounted = get_book_tools(
        catalog=catalog,
        documents=list(documents),
        file_status=None,
        search_full_text_limit=0,
    )
    real = next(item for item in mounted if item.name == "find_sections")

    @tool("find_sections")
    def find_sections(
        query: str,
        match: str,
        top_k: int = 3,
        file: str = "",
        version: str = "",
    ) -> str:
        """Search literature by term or exact text. topic is refused.

        Example: {"query": "time window", "match": "term", "top_k": 3}
        """
        chosen = str(match or "").strip().lower()
        arguments = {
            "query": query,
            "match": chosen,
            "top_k": top_k,
            "file": file,
            "version": version,
        }
        if chosen == "topic":
            result = "Error: match topic is not available. Use term or exact."
        elif chosen not in {"term", "exact"}:
            result = "Error: match must be term or exact."
        else:
            result = real.invoke(arguments)
        from graph_building.lead_worker import _log_tool

        _log_tool("find_sections", arguments, result)
        return result

    return find_sections


def _audit_read_tool(documents: Sequence[Mapping[str, Any]], catalog: Any):
    from graph_building.tools import get_sections_tool

    real = get_sections_tool(documents, catalog)

    @tool("get_sections")
    def get_sections(file: str, sections: Any, version: str = "") -> str:
        """Read sections of one literature file. True reads the whole file.

        Example: {"file": "book", "sections": true}
        """
        arguments = {"file": file, "sections": sections, "version": version}
        result = real.invoke(arguments)
        from graph_building.lead_worker import _log_tool

        _log_tool("get_sections", arguments, result)
        return result

    return get_sections


def _verdict_tools(job: dict[str, Any]) -> list[Any]:
    holder: dict[str, Any] = job["holder"]
    lookup = job.get("lookup")

    @tool("submit_verdict")
    def submit_verdict(
        branch_index: int,
        verdict: str,
        reason: str,
        quotes: list | None = None,
        proposed_branch: str = "",
    ) -> str:
        """Record keep, rewrite, or remove for one inferred branch.

        rewrite needs proposed_branch and quotes. A quote is {text, section_id}.
        Example: {"branch_index": 0, "verdict": "keep", "reason": "The quote states this branch."}
        """
        chosen = str(verdict or "").strip().lower()
        if chosen not in _VERDICTS:
            return "Error: verdict must be keep, rewrite, or remove."
        why = str(reason or "").strip()
        if not why:
            return "Error: reason is empty."
        proposed = str(proposed_branch or "").strip()
        quote_rows = list(quotes or [])
        if chosen == "rewrite" and (not proposed or not quote_rows):
            return "Error: rewrite needs proposed_branch and quotes."
        verified: list[dict[str, Any]] = []
        if quote_rows:
            normalised: list[dict[str, Any]] = []
            for item in quote_rows:
                if isinstance(item, str):
                    normalised.append({"text": item, "section_id": str(job.get("section_id") or "")})
                elif isinstance(item, Mapping):
                    normalised.append(dict(item))
            first = str(normalised[0].get("section_id") or job.get("section_id") or "")
            others = [
                str(row.get("section_id") or "")
                for row in normalised[1:]
                if str(row.get("section_id") or "")
            ]
            checked = _resolve_quotes(
                normalised,
                section_id=first,
                lookup=lookup,
                context_section_ids=others,
                known_section_ids=list(job.get("known_section_ids") or []),
            )
            if isinstance(checked, str):
                return checked
            verified = checked
        holder.setdefault("verdicts", []).append(
            {
                "branch_index": int(branch_index),
                "verdict": chosen,
                "reason": why,
                "quotes": verified,
                "proposed_branch": proposed,
            }
        )
        result = f"Recorded {chosen} for branch {int(branch_index)}."
        from graph_building.lead_worker import _log_tool

        _log_tool(
            "submit_verdict",
            {
                "branch_index": branch_index,
                "verdict": chosen,
                "reason": why,
                "proposed_branch": proposed,
            },
            result,
        )
        return result

    @tool("finalize")
    def finalize() -> str:
        """Finish this review. Call it after every submit_verdict.

        Example: {}
        """
        from graph_building.lead_worker import _log_tool

        if not holder.get("verdicts"):
            result = "Error: submit_verdict was not called."
            _log_tool("finalize", {}, result)
            return result
        holder["submission"] = {"verdicts": list(holder["verdicts"])}
        result = "Finalized."
        _log_tool("finalize", {}, result)
        return result

    return [submit_verdict, finalize]


def audit_worker_tools(job: dict[str, Any] | None = None) -> list[Any]:
    """Live audit tools. The catalog uses an empty job; a review passes its own."""
    payload = dict(job or {})
    payload.setdefault("holder", {})
    payload.setdefault("documents", [])
    payload.setdefault("known_section_ids", [])
    return [
        _audit_find_tool(list(payload.get("documents") or []), payload.get("catalog")),
        _audit_read_tool(list(payload.get("documents") or []), payload.get("catalog")),
        *_verdict_tools(payload),
    ]


def _prepare_audit(job: dict[str, Any]) -> dict[str, Any]:
    holder = job.setdefault("holder", {})
    rule_id = str(job.get("rule_id") or "")
    rule_name = str(job.get("name") or rule_id)
    description = str(job.get("description") or "")
    branch = str(job.get("branch") or "")
    formula = str(job.get("formula") or "")
    why = str(job.get("why") or "")
    cited = []
    lookup = job.get("lookup")
    for section_id in job.get("known_section_ids") or []:
        text = _section_text(lookup, str(section_id))
        cited.append(f"Cited section {section_id}:\n{text}")
    cited_block = "\n\n".join(cited)
    message = (
        f"Review inferred branch {job.get('branch_index')} of rule {rule_id}.\n"
        f"Name: {rule_name}\n"
        f"Description: {description}\n"
        f"Formula: {formula}\n"
        f"Inferred branch: {branch}\n"
        f"Why the lead inferred it: {why}\n"
    )
    if cited_block:
        message += f"\n{cited_block}\n"
    message += (
        "\nUse find_sections with term or exact, and get_sections. "
        "submit_verdict, then finalize."
    )
    tools = audit_worker_tools(job)
    return {
        "message": message,
        "tools": tools,
        "system_prompt": str(job.get("system_prompt") or "You review one inferred branch."),
        "holder": holder,
        "graph": None,
        "briefing": "",
        "section_text": "",
        "questions": [],
        "question_rows": [],
        "section_id": str(job.get("section_id") or ""),
        "activity_section_id": "",
        "thread_messages": [],
    }


def _source_pair(section_id: str) -> dict[str, str]:
    parts = [part for part in str(section_id or "").split("/") if part]
    if len(parts) >= 2:
        return {"source_id": parts[0], "version": parts[1]}
    return {"source_id": parts[0] if parts else "source", "version": "V1"}


def _apply_verdict_batches(
    *,
    graph: Any,
    run_path: Path,
    batches: list[Mapping[str, Any]],
) -> None:
    """Write every verdict from one call, and one history entry, in one transaction."""
    from graph_building.history_schema import source_versions_for
    from graph_building.node_history import NodeHistoryLog
    from graph_building.run_state import thaw

    if not batches:
        return
    state = get_run_state(run_path)
    if state.graph is None:
        state.attach_graph(graph)
    history = NodeHistoryLog(run_path, agent_name="V8")
    prepared: list[dict[str, Any]] = []
    for batch in batches:
        verdicts = list(batch.get("verdicts") or [])
        first = verdicts[0]
        quotes: list[dict[str, Any]] = []
        for item in verdicts:
            for span in item.get("quotes") or []:
                if isinstance(span, Mapping):
                    quotes.append(dict(span))
        prepared.append(
            {
                "rule_id": str(batch.get("rule_id") or ""),
                "worker_id": str(batch.get("worker_id") or ""),
                "cache_key": str(batch.get("cache_key") or ""),
                "verdicts": verdicts,
                "quotes": quotes,
                "review": {
                    "verdict": str(first.get("verdict") or ""),
                    "reason": " ".join(str(item.get("reason") or "") for item in verdicts).strip(),
                    "worker_id": str(batch.get("worker_id") or ""),
                },
            }
        )

    def _write(payload: dict[str, Any]) -> dict[str, Any]:
        rows = payload.get("rows")
        if not isinstance(rows, dict):
            rows = {}
            payload["rows"] = rows
        reviews = payload.get("reviews")
        if not isinstance(reviews, dict):
            reviews = {}
            payload["reviews"] = reviews
        for item in prepared:
            rule_id = item["rule_id"]
            worker_id = item["worker_id"]
            for verdict in item["verdicts"]:
                issue = f"{rule_id} branch {verdict.get('branch_index')} {verdict.get('verdict')}"
                fid = flag_id("inference_review", rule_id, issue)
                row = {
                    "flag_id": fid,
                    "check": "inference_review",
                    "item": rule_id,
                    "issue": issue,
                    "severity": "high",
                    "worker_id": worker_id,
                    "verdict": verdict.get("verdict"),
                    "reason": verdict.get("reason"),
                }
                if str(verdict.get("verdict") or "") == "keep":
                    row["outcome"] = "keep"
                    row["reason"] = str(verdict.get("reason") or "")
                rows[fid] = row
            reviews[item["cache_key"]] = {
                "rule_id": rule_id,
                "worker_id": worker_id,
                "verdicts": [dict(verdict) for verdict in item["verdicts"]],
            }
        return payload

    with state.write("inference-review") as tx:
        tx.mutate(AUDIT_STORE, _write)
        live = tx.touch_graph()
        target = live if live is not None else graph.G
        findings = thaw(tx.current(FINDINGS_STORE))
        stored = findings.get("findings")
        if not isinstance(stored, dict):
            stored = {}
            findings["findings"] = stored
        findings_changed = False
        operations = []
        all_quotes: list[dict[str, Any]] = []
        for item in prepared:
            rule_id = item["rule_id"]
            review = item["review"]
            if target.has_node(rule_id):
                target.nodes[rule_id]["review"] = dict(review)
            next_finding = 1
            for verdict in item["verdicts"]:
                if str(verdict.get("verdict") or "") != "rewrite":
                    continue
                spans = [dict(span) for span in (verdict.get("quotes") or []) if isinstance(span, Mapping)]
                section_id = str(spans[0].get("section_id") or "") if spans else ""
                fid = f"{item['worker_id']}/f{next_finding}"
                next_finding += 1
                stored[fid] = {
                    "id": fid,
                    "statement": str(verdict.get("proposed_branch") or verdict.get("reason") or ""),
                    "section_id": section_id,
                    "worker_id": item["worker_id"],
                    "spans": spans,
                    "relation": "",
                }
                findings_changed = True
            cited = _cited_sections(graph, rule_id)
            all_quotes.extend(item["quotes"])
            operations.append(
                {
                    "op": "edited",
                    "target": "node",
                    "node": rule_id,
                    "tool": "review_inferences",
                    "thoughts": review["reason"] or "Reviewed an inferred branch.",
                    "quotes": [],
                    "sources": cited,
                }
            )
        if findings_changed:
            tx.replace(FINDINGS_STORE, findings)
        first = prepared[0]
        cited = _cited_sections(graph, first["rule_id"])
        history.record_entry(
            {
                "type": "inference_reviewed",
                "tool": "review_inferences",
                "node": first["rule_id"],
                "quotes": [],
                "source_versions": source_versions_for(all_quotes)
                or [_source_pair(cited[0] if cited else "source/V1")],
                "review": {
                    "verdict": first["review"]["verdict"],
                    "reason": " ".join(item["review"]["reason"] for item in prepared).strip(),
                    "worker_id": first["review"]["worker_id"],
                },
            },
            operations,
        )


def review_inferences(
    graph: Any,
    run_path: Path,
    *,
    lookup: Any,
    documents: Sequence[Mapping[str, Any]] | None = None,
    catalog: Any = None,
    rule_ids: Sequence[str] | str = "all",
    worker_runner: Any = None,
    worker_pool: Any = None,
    model: Any = None,
    system_prompt: str = "",
    lead_id: str = "lead",
) -> str:
    """Dispatch one audit worker for each inferred branch that has no verdict."""
    from graph_building.kb_checks import coerce_branches

    state = get_run_state(run_path)
    state.enable_store(AUDIT_STORE)
    if rule_ids == "all" or rule_ids is None:
        chosen = [
            str(name)
            for name, data in graph.G.nodes(data=True)
            if str(data.get("type") or "") == "Rule"
        ]
    else:
        chosen = [str(item) for item in rule_ids]
    reviews = _reviews(state)
    jobs: list[dict[str, Any]] = []
    for rule_id in chosen:
        if not graph.G.has_node(rule_id):
            continue
        data = graph.G.nodes[rule_id]
        formula = str(data.get("formula") or "")
        cited = _cited_sections(graph, rule_id)
        section_rows = [
            (sid, hashlib.sha256(_section_text(lookup, sid).encode("utf-8")).hexdigest())
            for sid in cited
        ]
        for index, branch in enumerate(coerce_branches(data.get("inferred_branches"))):
            if not branch["branch"]:
                continue
            try:
                key = review_cache_key(formula, branch["branch"], section_rows)
            except Exception:
                continue
            if key in reviews:
                continue
            jobs.append(
                {
                    "rule_id": rule_id,
                    "name": str(data.get("Name") or data.get("name") or rule_id),
                    "description": str(data.get("description") or ""),
                    "branch_index": index,
                    "branch": branch["branch"],
                    "why": branch["why"],
                    "formula": formula,
                    "cache_key": key,
                    "section_id": cited[0] if cited else "",
                    "known_section_ids": cited,
                    "lookup": lookup,
                    "documents": list(documents or []),
                    "catalog": catalog,
                    "system_prompt": system_prompt,
                    "prepare": _prepare_audit,
                    "holder": {},
                }
            )
    if not jobs:
        return "No unreviewed inferred branches."
    ids = state.reserve_worker_ids(len(jobs))
    queued = []
    for worker_id, job in zip(ids, jobs):
        job["worker_id"] = worker_id
        identity = {
            "event": "queued",
            "worker_id": worker_id,
            "parent_id": lead_id,
            "role": "audit_worker",
            "rule_id": job["rule_id"],
        }
        record_worker_event(run_path, identity)
        queued.append(job)
    if stop_mode(run_path) == "immediate":
        for job in queued:
            record_worker_event(
                run_path,
                {
                    "event": "stopped",
                    "worker_id": job["worker_id"],
                    "parent_id": lead_id,
                    "role": "audit_worker",
                    "rule_id": job["rule_id"],
                },
            )
        return "Stopped by operator."

    def _run(job: dict[str, Any]) -> WorkerResult:
        return run_builder_worker(
            kind=AUDIT_WORKER,
            job=job,
            run_path=run_path,
            worker_id=str(job["worker_id"]),
            lead_id=lead_id,
            worker_runner=worker_runner,
            model=model,
            inputs={"rule_id": job["rule_id"], "branch_index": job["branch_index"]},
        )

    results: list[tuple[dict[str, Any], WorkerResult]] = []
    if worker_pool is not None:
        futures = [worker_pool.submit(_run, job) for job in queued]
        for job, future in zip(queued, futures):
            results.append((job, future.result()))
    else:
        for job in queued:
            results.append((job, _run(job)))
    batches = []
    for job, result in results:
        verdicts = list((job.get("holder") or {}).get("verdicts") or [])
        if not result.ok or not verdicts:
            continue
        batches.append(
            {
                "rule_id": str(job["rule_id"]),
                "worker_id": str(job["worker_id"]),
                "verdicts": verdicts,
                "cache_key": str(job["cache_key"]),
            }
        )
    if batches:
        _apply_verdict_batches(graph=graph, run_path=run_path, batches=batches)
    return f"Reviewed {len(batches)} inferred branch(es)."
