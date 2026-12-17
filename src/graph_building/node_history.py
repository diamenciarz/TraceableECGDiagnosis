"""Append-only node history. Quotes and thoughts live here, not on the graph.

Schema version 2 keeps low-level operations in ``events`` and typed content
changes in ``entries``. History never stores which agent or role wrote.
"""

from __future__ import annotations

import copy
import functools
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from graph_building.history_schema import (
    HistorySchemaError,
    provenance_deltas,
    source_versions_for,
    validate_entry,
)
from graph_building.paths import NODE_HISTORY_FILENAME
from graph_building.quote_spans import verify_quote_span
from graph_building.run_state import (
    NODE_HISTORY_STORE,
    RunStateError,
    dumps_json,
    get_run_state,
    loads_json,
    mutate_store,
    run_transaction,
    thaw,
)
from graph_building.sources import coerce_sources, is_builtin_source
from kb.node_history import ACTOR_KEYS
from kb.quote_spans import (
    LEGACY_MAP_ERROR,
    format_span_display,
    is_span_payload,
    spans_from,
)
from run_records.gitinfo import git_snapshot

SCHEMA_VERSION = 2

_OPS = {"created", "edited", "deleted"}
_CREATED_NODE_TOOLS = {"propose_tree", "remove_from_draft", "split_node"}
# Typed-entry creates. append() covers define_*, propose_tree, and remove_from_draft.
# merge_nodes counts only when the survivor is new (op created).
_ENTRY_CREATED_TOOLS = frozenset({"split_node", "merge_nodes"})

_ENTRY_SUMMARIES = {
    "citation_added": "Added a citation without changing the criterion.",
    "criterion_refined": "Refined the criterion.",
    "split": "Split this node.",
    "merged": "Merged nodes.",
    "edition_superseded": "Moved the quote to a newer source version.",
    "global_rule_applied": "Applied a global rule.",
    "edge_from_cross_reference": "Added an edge from a cross-reference.",
    "inference_reviewed": "Reviewed an inferred branch.",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _strip_actor(value: Any) -> Any:
    """Drop agent and role keys. String values are left as written."""
    if isinstance(value, dict):
        return {
            str(key): _strip_actor(item)
            for key, item in value.items()
            if key not in ACTOR_KEYS
        }
    if isinstance(value, list):
        return [_strip_actor(item) for item in value]
    return value


def _canonical_op(op: str) -> str:
    raw = str(op or "").strip().lower()
    if raw not in _OPS:
        raise ValueError(
            f"op must be created, edited, or deleted, got {op!r}. target is node or edge."
        )
    return raw


def _counts_created_node(tool: str) -> bool:
    name = str(tool or "")
    return name.startswith("define_") or name in _CREATED_NODE_TOOLS


def _credit_ids(credit_sources: Any) -> set[str] | None:
    """Literature source ids the caller asked to credit, or None if omitted."""
    if credit_sources is None:
        return None
    if isinstance(credit_sources, str):
        text = credit_sources.strip()
        return {text} if text else set()
    return {str(item).strip() for item in credit_sources if str(item).strip()}


def _stored_quotes(quotes: Any, lookup) -> list[dict[str, Any]]:
    if quotes in (None, "", {}, []):
        return []
    if not is_span_payload(quotes):
        raise ValueError(LEGACY_MAP_ERROR)
    verified: list[dict[str, Any]] = []
    for span in spans_from(quotes):
        result = verify_quote_span(lookup, span)
        if isinstance(result, str):
            raise ValueError(result if result.startswith("Error:") else f"Error: {result}")
        verified.append(result)
    return verified


def _infer_edge(node: str, details: dict[str, Any]) -> dict[str, str] | None:
    if details.get("source"):
        origin = str(details.get("source"))
        dest = str(details.get("to") or node)
    else:
        dest_raw = details.get("to") or details.get("target")
        if not dest_raw:
            return None
        origin = str(details.get("from") or node)
        dest = str(dest_raw)
    if not origin or not dest:
        return None
    return {
        "from": origin,
        "to": dest,
        "relationship": str(details.get("relationship") or ""),
    }


def _next_id(prefix: str, taken: list[str]) -> str:
    highest = 0
    used = set(taken)
    for item in used:
        match = re.fullmatch(rf"{prefix}([1-9][0-9]*)", item)
        if match:
            highest = max(highest, int(match.group(1)))
    number = highest + 1
    while f"{prefix}{number}" in used:
        number += 1
    return f"{prefix}{number}"


def _related_nodes(entry: dict[str, Any]) -> list[str]:
    nodes: list[str] = []

    def add(value: Any) -> None:
        text = str(value or "").strip()
        if text and text not in nodes:
            nodes.append(text)

    add(entry.get("node"))
    for key in ("new_nodes", "removed_nodes"):
        for item in entry.get(key) or []:
            add(item)
    edge = entry.get("edge") if isinstance(entry.get("edge"), dict) else {}
    add(edge.get("from"))
    add(edge.get("to"))
    return nodes


def _entry_summary(entry: dict[str, Any]) -> str:
    kind = str(entry.get("type") or "")
    if kind == "source_conflict_resolved":
        return str(entry.get("reason") or "")
    return _ENTRY_SUMMARIES.get(kind, kind)


def _entry_quotes(raw: Any) -> tuple[Any, list[str]]:
    """Span lists only. An excerpt map is not rendered."""
    if is_span_payload(raw):
        spans = spans_from(raw)
        sources = [str(span.get("section_id") or "") for span in spans if span.get("section_id")]
        return spans, sources
    return [], []


def _entry_views(entry: dict[str, Any]) -> list[dict[str, Any]]:
    nodes = _related_nodes(entry)
    primary = str(entry.get("node") or "")
    quotes, sources = _entry_quotes(entry.get("quotes"))
    edge = entry.get("edge") if isinstance(entry.get("edge"), dict) else None
    entry_id = str(entry.get("entry_id") or "")
    rows: list[dict[str, Any]] = []
    for node in nodes:
        details: dict[str, Any] = {"entry_id": entry_id}
        if entry.get("type") == "source_conflict_resolved" and isinstance(entry.get("outcome"), dict):
            # Viewer only: lets the card show which quotes the builder kept.
            details["outcome"] = dict(entry["outcome"])
        if edge:
            details["relationship"] = str(edge.get("relationship") or "")
            if node == str(edge.get("from") or ""):
                details["to"] = str(edge.get("to") or "")
            elif node == str(edge.get("to") or ""):
                details["to"] = str(edge.get("from") or "")
            else:
                details["to"] = str(edge.get("to") or "")
        rows.append(
            {
                "event_id": entry_id if node == primary else f"{entry_id}:{node}",
                "op": str(entry.get("type") or ""),
                "node": node,
                "tool": str(entry.get("tool") or ""),
                "at": str(entry.get("at") or ""),
                "thoughts": _entry_summary(entry),
                "quotes": quotes,
                "sources": sources,
                "details": details,
            }
        )
    return rows


def viewer_history_events(payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Events for the human viewer.

    Typed entries are shown. Low-level operations listed by an entry are
    hidden. A file with no entries returns its operations unchanged, aside
    from dropping agent and role keys.
    """
    if not isinstance(payload, dict):
        return []
    events = [event for event in payload.get("events") or [] if isinstance(event, dict)]
    entries = [entry for entry in payload.get("entries") or [] if isinstance(entry, dict)]
    if not entries:
        return [_strip_actor(event) for event in events]
    covered = {
        str(op_id)
        for entry in entries
        for op_id in (entry.get("operations") or [])
    }
    rows = [
        _strip_actor(event)
        for event in events
        if str(event.get("event_id") or "") not in covered
    ]
    for entry in entries:
        rows.extend(_entry_views(entry))
    rows.sort(key=lambda item: str(item.get("at") or ""))
    return rows


def _truthy_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value or "").strip().lower() in {"1", "true", "yes", "operations"}


def _entry_touches_node(entry: dict[str, Any], node: str) -> bool:
    if str(entry.get("node") or "") == node:
        return True
    for key in ("new_nodes", "removed_nodes"):
        if node in {str(item) for item in entry.get(key) or []}:
            return True
    edge = entry.get("edge") if isinstance(entry.get("edge"), dict) else {}
    return node in {str(edge.get("from") or ""), str(edge.get("to") or "")}


def _event_touches_node(event: dict[str, Any], node: str) -> bool:
    if str(event.get("node") or "") == node:
        return True
    edge = event.get("edge") if isinstance(event.get("edge"), dict) else {}
    if node in {str(edge.get("from") or ""), str(edge.get("to") or "")}:
        return True
    details = event.get("details") if isinstance(event.get("details"), dict) else {}
    return node in {
        str(details.get("to") or ""),
        str(details.get("target") or ""),
        str(details.get("from") or ""),
    }


def _event_touches_edge(event: dict[str, Any], origin: str, dest: str) -> bool:
    edge = event.get("edge") if isinstance(event.get("edge"), dict) else {}
    if str(edge.get("from") or "") == origin and str(edge.get("to") or "") == dest:
        return True
    details = event.get("details") if isinstance(event.get("details"), dict) else {}
    event_from = str(details.get("from") or event.get("node") or "")
    event_to = str(details.get("to") or details.get("target") or "")
    return event_from == origin and event_to == dest


def _entry_touches_edge(entry: dict[str, Any], origin: str, dest: str) -> bool:
    edge = entry.get("edge") if isinstance(entry.get("edge"), dict) else {}
    return str(edge.get("from") or "") == origin and str(edge.get("to") or "") == dest


def _in_transaction(method):
    """Read the history, change it and replace it in one transaction.

    The payload is read and the whole store replaced, so two parallel callers that each read
    first would drop the other's rows. ``run_transaction`` holds the state lock for the span.
    """

    @functools.wraps(method)
    def inner(self, *args, **kwargs):
        with run_transaction(self.run_path, "node_history"):
            return method(self, *args, **kwargs)

    return inner


class NodeHistoryLog:
    def __init__(self, run_path: Path, agent_name: str = ""):
        # agent_name is accepted so existing callers keep working. It is not stored.
        del agent_name
        self.run_path = Path(run_path)
        self.path = self.run_path / NODE_HISTORY_FILENAME
        self._section_lookup = None
        state = get_run_state(self.run_path)
        payload = thaw(state.read().store(NODE_HISTORY_STORE))
        if not str(payload.get("run_id") or "").strip():
            run_id = self.run_path.name

            def stamp(current: dict[str, Any]) -> dict[str, Any]:
                if not str(current.get("run_id") or "").strip():
                    current["run_id"] = run_id
                return current

            mutate_store(self.run_path, NODE_HISTORY_STORE, stamp, label="node_history")

    def _empty(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_path.name,
            "events": [],
            "entries": [],
            "extracted": {},
        }

    def _payload(self) -> dict[str, Any]:
        state = get_run_state(self.run_path)
        tx = state.active_tx()
        if tx is not None:
            payload = thaw(tx.current(NODE_HISTORY_STORE))
        else:
            payload = thaw(state.read().store(NODE_HISTORY_STORE))
        if not isinstance(payload, dict):
            payload = self._empty()
        payload = _strip_actor(payload)
        if not isinstance(payload.get("events"), list):
            payload["events"] = []
        if not isinstance(payload.get("entries"), list):
            payload["entries"] = []
        payload.setdefault("extracted", {})
        payload["schema_version"] = SCHEMA_VERSION
        if not str(payload.get("run_id") or "").strip():
            payload["run_id"] = self.run_path.name
        return payload

    @property
    def _data(self) -> dict[str, Any]:
        return self._payload()

    def _load(self) -> dict[str, Any]:
        return self._payload()

    def _reload(self) -> None:
        return None

    def _save_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        cleaned = _strip_actor(payload)
        if not isinstance(cleaned, dict):
            cleaned = self._empty()
        cleaned["schema_version"] = SCHEMA_VERSION
        if not isinstance(cleaned.get("entries"), list):
            cleaned["entries"] = []
        if not isinstance(cleaned.get("events"), list):
            cleaned["events"] = []
        cleaned.setdefault("extracted", {})
        tx = get_run_state(self.run_path).active_tx()
        if tx is None:
            raise RuntimeError("the node history is replaced inside the transaction that read it")
        tx.replace(NODE_HISTORY_STORE, cleaned)
        return cleaned

    @_in_transaction
    def save(self) -> None:
        self._save_payload(self._payload())

    def bind_sections(self, lookup) -> None:
        """Section lookup used to verify span quotes. Defaults to the corpus."""
        self._section_lookup = lookup

    def _quote_lookup(self):
        if self._section_lookup is not None:
            return self._section_lookup
        from graph_building.quote_spans import record_from_corpus

        return record_from_corpus

    def snapshot_to(self, dest: Path) -> None:
        """Write the in-memory history payload to ``dest`` (tests, not checkpoints)."""
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(dumps_json(_strip_actor(self._payload())))

    def _taken_ids(
        self,
        prefix: str,
        extra: list[str] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> list[str]:
        data = payload if payload is not None else self._payload()
        key = "event_id" if prefix == "e" else "entry_id"
        rows = data.get("events") if prefix == "e" else data.get("entries")
        taken = [
            str(row.get(key) or "")
            for row in (rows or [])
            if isinstance(row, dict)
        ]
        taken.extend(extra or [])
        return taken

    def _build_event(
        self,
        *,
        op: str,
        node: str,
        thoughts: str,
        quotes: Any,
        sources: Any,
        tool: str,
        details: dict[str, Any] | None,
        target: str | None,
        edge: dict[str, Any] | None,
        extra_ids: list[str] | None,
        entry_id: str | None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        op_name = _canonical_op(op)
        text = str(thoughts or "").strip()
        if not text:
            raise ValueError("thoughts must be non-empty")
        chosen = str(target or "").strip().lower()
        if chosen not in {"node", "edge"}:
            chosen = "node"
        source_ids = [sid for sid in coerce_sources(sources) if not is_builtin_source(sid)]
        quote_map = _stored_quotes(quotes, self._quote_lookup())
        cleaned_details = _strip_actor(details or {})
        if not isinstance(cleaned_details, dict):
            cleaned_details = {}
        event: dict[str, Any] = {
            "event_id": _next_id("e", self._taken_ids("e", extra_ids, payload=payload)),
            "op": op_name,
            "target": chosen,
            "node": node,
            "tool": tool,
            "at": _now(),
            "thoughts": text,
            "quotes": quote_map,
            "sources": source_ids,
            "details": cleaned_details,
        }
        if chosen == "edge":
            edge_payload = edge if isinstance(edge, dict) else _infer_edge(node, cleaned_details)
            if isinstance(edge_payload, dict):
                event["edge"] = {
                    "from": str(edge_payload.get("from") or ""),
                    "to": str(edge_payload.get("to") or ""),
                    "relationship": str(edge_payload.get("relationship") or ""),
                }
        if entry_id:
            event["entry_id"] = entry_id
        return _strip_actor(event)

    @_in_transaction
    def append(
        self,
        *,
        op: str,
        node: str,
        thoughts: str,
        quotes: Any,
        sources: Any,
        tool: str = "apply_findings",
        details: dict[str, Any] | None = None,
        target: str | None = None,
        edge: dict[str, Any] | None = None,
        entry_id: str | None = None,
    ) -> dict[str, Any]:
        payload = self._payload()
        event = self._build_event(
            op=op,
            node=node,
            thoughts=thoughts,
            quotes=quotes,
            sources=sources,
            tool=tool,
            details=details,
            target=target,
            edge=edge,
            extra_ids=None,
            entry_id=entry_id,
            payload=payload,
        )
        payload.setdefault("events", []).append(event)
        self._save_payload(payload)
        if event.get("op") == "created" and event.get("target") == "node":
            self._credit_created_node(str(event.get("tool") or ""), event.get("quotes"))
        return event

    @_in_transaction
    def record_entry(
        self,
        body: dict[str, Any],
        operations: list[dict[str, Any]],
        *,
        credit_sources: Any = None,
    ) -> dict[str, Any]:
        """Append low-level operations and the typed entry that lists them.

        Validates before the file is replaced. Provenance counts, including a
        run-manifest total for a conflict that credits no source, are updated
        after the history lock is released.
        """
        if not operations:
            raise HistorySchemaError("operations must list the low-level writes")
        payload = self._payload()
        staged: list[dict[str, Any]] = []
        extra_ids: list[str] = []
        try:
            for raw in operations:
                event = self._build_event(
                    op=str(raw.get("op") or ""),
                    node=str(raw.get("node") or ""),
                    thoughts=str(raw.get("thoughts") or ""),
                    quotes=raw.get("quotes"),
                    sources=raw.get("sources"),
                    tool=str(raw.get("tool") or body.get("tool") or ""),
                    details=raw.get("details") if isinstance(raw.get("details"), dict) else {},
                    target=raw.get("target"),
                    edge=raw.get("edge") if isinstance(raw.get("edge"), dict) else None,
                    extra_ids=extra_ids,
                    entry_id=None,
                    payload=payload,
                )
                staged.append(event)
                extra_ids.append(str(event["event_id"]))
        except ValueError as exc:
            raise HistorySchemaError(str(exc)) from exc
        version = git_snapshot()
        commit = version.get("commit") if isinstance(version, dict) else None
        dirty = version.get("dirty") if isinstance(version, dict) else None
        entry = {
            key: value
            for key, value in body.items()
            if key not in {"entry_id", "at", "run_id", "builder_version", "operations"}
        }
        entry.update(
            {
                "entry_id": _next_id("h", self._taken_ids("h", payload=payload)),
                "at": _now(),
                "run_id": self.run_path.name,
                "builder_version": {
                    "commit": commit if isinstance(commit, str) and commit else None,
                    "dirty": dirty if isinstance(dirty, bool) else None,
                },
                "operations": extra_ids,
            }
        )
        try:
            validate_entry(entry)
        except HistorySchemaError:
            raise
        created_quotes: list[Any] = []
        for event in staged:
            event["entry_id"] = entry["entry_id"]
            if (
                event.get("op") == "created"
                and event.get("target") == "node"
                and str(event.get("tool") or "") in _ENTRY_CREATED_TOOLS
            ):
                created_quotes.append(event.get("quotes"))
        payload.setdefault("events", []).extend(staged)
        payload.setdefault("entries", []).append(entry)
        self._save_payload(payload)
        self._apply_provenance(entry, credit_sources=credit_sources)
        for quotes in created_quotes:
            self._add_nodes_created(quotes)
        return entry

    def _apply_provenance(self, entry: dict[str, Any], *, credit_sources: Any = None) -> None:
        from run_records.manifest import add_conflict_without_new_source
        from run_records.provenance import add_provenance

        # None means the caller did not decide credit. An empty list means
        # every quoted section was already on the node.
        credited = _credit_ids(credit_sources)
        for source_id, version, counter in provenance_deltas(
            entry,
            credit_sources=None if credited is None else credited,
        ):
            add_provenance(
                self.run_path,
                source_id,
                version=version,
                **{counter: 1},
            )
        if str(entry.get("type") or "") == "source_conflict_resolved" and credited == set():
            add_conflict_without_new_source(self.run_path)

    def _credit_created_node(self, tool: str, quotes: Any) -> None:
        if not _counts_created_node(tool):
            return
        self._add_nodes_created(quotes)

    def _add_nodes_created(self, quotes: Any) -> None:
        from run_records.provenance import add_provenance

        latest: dict[str, str] = {}
        for row in source_versions_for(spans_from(quotes)):
            latest[row["source_id"]] = row["version"]
        for source_id, version in latest.items():
            add_provenance(self.run_path, source_id, version=version, nodes_created=1)

    def note_skipped(self, *, tool: str, target: str, reason: str, detail: str = "") -> None:
        """Record a failed edit, rejection, or no-op on the run log, not in history."""
        try:
            from run_records.log import log_history_skipped

            log_history_skipped(
                self.run_path,
                tool=tool,
                target=target,
                reason=reason,
                detail=detail,
            )
        except Exception:
            return None

    @_in_transaction
    def mark_extracted(self, source_id: str, phase: str) -> None:
        payload = self._payload()
        extracted: dict[str, list[str]] = payload.setdefault("extracted", {})
        phases = list(extracted.get(str(source_id)) or [])
        if phase not in phases:
            phases.append(phase)
        extracted[str(source_id)] = phases
        self._save_payload(payload)

    def extracted_ids(self, phase: str | None = None) -> set[str]:
        out: set[str] = set()
        for source_id, phases in (self._payload().get("extracted") or {}).items():
            if phase is None or phase in (phases or []):
                out.add(str(source_id))
        return out

    def events(self) -> list[dict[str, Any]]:
        return list(self._payload().get("events") or [])

    def entries(self) -> list[dict[str, Any]]:
        return list(self._payload().get("entries") or [])

    def events_for_node(self, node: str) -> list[dict[str, Any]]:
        return [event for event in self.events() if event.get("node") == node]

    def events_for_source(self, source_id: str) -> list[dict[str, Any]]:
        needle = str(source_id)
        return [event for event in self.events() if needle in coerce_sources(event.get("sources"))]

    def entries_for_node(self, node: str) -> list[dict[str, Any]]:
        return [entry for entry in self.entries() if _entry_touches_node(entry, node)]

    def used_source_ids(self) -> set[str]:
        used: set[str] = set()
        for event in self.events():
            used.update(coerce_sources(event.get("sources")))
        for entry in self.entries():
            for quote in entry.get("quotes") or []:
                if isinstance(quote, dict) and quote.get("section_id"):
                    used.add(str(quote["section_id"]))
        used.update(self.extracted_ids())
        return used

    def to_payload(self) -> dict[str, Any]:
        events = self.events()
        entries = self.entries()
        by_node: dict[str, list[dict[str, Any]]] = {}
        by_source: dict[str, list[dict[str, Any]]] = {}
        entries_by_node: dict[str, list[dict[str, Any]]] = {}
        for event in events:
            by_node.setdefault(str(event.get("node") or ""), []).append(event)
            for source_id in coerce_sources(event.get("sources")):
                by_source.setdefault(source_id, []).append(event)
        for entry in entries:
            for node in _related_nodes(entry):
                entries_by_node.setdefault(node, []).append(entry)
        return {
            "schema_version": self._data.get("schema_version") or SCHEMA_VERSION,
            "run_id": self._data.get("run_id"),
            "events": events,
            "entries": entries,
            "by_node": by_node,
            "by_source": by_source,
            "entries_by_node": entries_by_node,
            "extracted": self._data.get("extracted") or {},
        }

    def read_for_tool(
        self,
        target: str,
        *,
        edge_to: str = "",
        include_operations: Any = False,
    ) -> dict[str, Any]:
        """Typed entries for a node or edge, or low-level operations when requested.

        The two modes are exclusive. The default is typed entries.
        """
        raw = str(target or "").strip()
        other = str(edge_to or "").strip()
        origin = ""
        dest = ""
        if other:
            origin, dest = raw, other
        elif "->" in raw:
            origin, dest = [part.strip() for part in raw.split("->", 1)]
        node = "" if dest else raw
        if not node and not (origin and dest):
            raise ValueError("target is required")
        label = f"{origin}->{dest}" if dest else node
        matched_entries = [
            entry
            for entry in self.entries()
            if (_entry_touches_edge(entry, origin, dest) if dest else _entry_touches_node(entry, node))
        ]
        if _truthy_flag(include_operations):
            covered = {
                str(op_id)
                for entry in matched_entries
                for op_id in (entry.get("operations") or [])
            }
            operations = []
            for event in self.events():
                event_id = str(event.get("event_id") or "")
                touches = (
                    _event_touches_edge(event, origin, dest)
                    if dest
                    else _event_touches_node(event, node)
                )
                if touches or event_id in covered:
                    operations.append(copy.deepcopy(event))
            return {"target": label, "operations": operations}
        return {"target": label, "entries": copy.deepcopy(matched_entries)}


def load_node_history(path: Path) -> dict[str, Any]:
    path = Path(path)
    if path.is_file() and path.name != NODE_HISTORY_FILENAME.name:
        try:
            return loads_json(path.read_bytes())
        except (OSError, RunStateError):
            return {}
    log = NodeHistoryLog(path.parent if path.name == NODE_HISTORY_FILENAME.name else path)
    return log.to_payload()


def flatten_section_use_history(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Book-window messages: chronological graph writes that used this section."""
    messages: list[dict[str, Any]] = []
    for event in events:
        quotes = event.get("quotes") or []
        quote_items: list[str] = []
        if is_span_payload(quotes):
            quote_items = [format_span_display(span) for span in spans_from(quotes)]
        node = str(event.get("node") or "")
        messages.append(
            {
                "role": str(event.get("op") or "edit"),
                "content": "",
                "details": {
                    "kind": "node_history",
                    "event_id": event.get("event_id"),
                    "op": event.get("op"),
                    "node": node,
                    "tool": event.get("tool"),
                    "updated_at": event.get("at"),
                    "graph_writes": [node] if node else [],
                    "quotes": quotes,
                    "quote_spans": quote_items,
                    "sources": event.get("sources") or [],
                },
            }
        )
    return messages
