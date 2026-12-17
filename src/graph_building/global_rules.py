"""Builder-only global rules for one run.

``global_rules.json`` is semantic memory. A fork copies it. The reasoning
agent does not read it. Scope is required; there is no default.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain.tools import tool

from graph_building.tool_errors import tool_error as _error
from graph_building.paths import GLOBAL_RULES_FILENAME
from kb.quote_spans import coerce_section
from graph_building.quote_spans import (
    _resolve,
    verify_quote_span,
)
from graph_building.run_state import RULES_STORE, get_run_state, store_payload, thaw

SCHEMA_VERSION = 1
SCOPES = ("source", "corpus")
STATUSES = ("proposed", "applied")
# Own choice of wording. The behaviour is: one corpus rule, quote the list entry.
STANDARD_TERMS_SENTENCE = (
    "If a source defines a standard list of terms or statements, "
    'record a corpus-scoped global rule (record_global_rule, scope "corpus") '
    "to use those terms for node names, quoting the list entry."
)
# Own choice: one sentence, short enough to list.
STATEMENT_LIMIT = 400
# Own choice: slug shape. The spec example uses underscores.
ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
APPLIES_TO_LIMIT = 20
APPLIES_TO_ITEM_LIMIT = 200

Lookup = Callable[[str], Any]


class RulesError(ValueError):
    """The rules file cannot be read as the expected object."""


def rules_path(run_path: Path) -> Path:
    return Path(run_path) / GLOBAL_RULES_FILENAME




def _blank() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "rules": []}


def _normalize_rules(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise RulesError(
            _error("global_rules", "must be a JSON object", "an object with a rules list")
        )
    version = payload.get("schema_version", SCHEMA_VERSION)
    if version != SCHEMA_VERSION:
        raise RulesError(
            _error(
                "schema_version",
                f"{version!r} is not supported",
                "schema_version 1",
            )
        )
    rules = payload.get("rules", [])
    if not isinstance(rules, list):
        raise RulesError(_error("rules", "must be a list", "a list of rule objects"))
    payload["schema_version"] = SCHEMA_VERSION
    payload["rules"] = rules
    return payload


def load_rules(run_path: Path) -> dict[str, Any]:
    return _normalize_rules(store_payload(run_path, RULES_STORE))


def _read(path: Path) -> dict[str, Any]:
    return load_rules(Path(path).parent if Path(path).name.endswith(".json") else path)


def _rows(payload: dict[str, Any]) -> list[dict[str, Any]] | str:
    rows: list[dict[str, Any]] = []
    for index, rule in enumerate(payload.get("rules") or []):
        if not isinstance(rule, dict) or not str(rule.get("id") or "").strip():
            return _error(
                f"rules[{index}]",
                "needs an id",
                "an object with an id, or delete the file",
            )
        rows.append(rule)
    return rows


def _with_rules(run_path: Path, mutator: Callable[[dict[str, Any]], str]) -> str:
    state = get_run_state(run_path)
    try:
        with state.write("global_rules") as tx:
            try:
                payload = _normalize_rules(thaw(tx.current(RULES_STORE)))
            except RulesError as exc:
                return str(exc)
            message = mutator(payload)
            if str(message).startswith("Error:"):
                return message
            tx.replace(RULES_STORE, payload)
            return message
    except RulesError as exc:
        return str(exc)


def _as_obj(raw: Any) -> Any:
    if isinstance(raw, str):
        text = raw.strip()
        if text[:1] in "{[":
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return raw
    return raw


def _rule_id(value: Any) -> tuple[str, str | None]:
    text = str(value or "").strip()
    if not ID_RE.fullmatch(text):
        return "", _error(
            "rule_id",
            f"{text!r} is not a lowercase slug",
            "lowercase letters, digits, and underscores, starting with a letter",
        )
    return text, None


def _statement(value: Any) -> tuple[str, str | None]:
    cleaned = " ".join(str(value or "").split())
    if not cleaned:
        return "", _error(
            "statement",
            "is empty",
            f"one sentence of at most {STATEMENT_LIMIT} characters",
        )
    if len(cleaned) > STATEMENT_LIMIT:
        return "", _error(
            "statement",
            f"is {len(cleaned)} characters",
            f"one sentence of at most {STATEMENT_LIMIT} characters",
        )
    ends: list[int] = []
    for index, char in enumerate(cleaned):
        if char not in ".!?":
            continue
        prev = cleaned[index - 1] if index else ""
        nxt = cleaned[index + 1] if index + 1 < len(cleaned) else ""
        if char == "." and prev.isdigit() and nxt.isdigit():
            continue
        ends.append(index)
    if len(ends) != 1 or ends[0] != len(cleaned) - 1:
        return "", _error(
            "statement",
            "must be one sentence",
            "one sentence ending in '.', '!', or '?', with no second sentence",
        )
    return cleaned, None


def _scope(value: Any) -> tuple[str, str | None]:
    text = str(value or "").strip()
    if text not in SCOPES:
        why = "is required" if not text else f"{text!r} is not a rule scope"
        return "", _error("scope", why, "source or corpus")
    return text, None


def _string_list(value: Any, *, field: str, minimum: int, item_limit: int, count_limit: int) -> list[str] | str:
    parsed = _as_obj(value)
    if parsed is None or parsed == "":
        parsed = []
    if isinstance(parsed, str):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return _error(field, f"got {type(parsed).__name__}", "a list of strings")
    out: list[str] = []
    seen: set[str] = set()
    for item in parsed:
        if isinstance(item, dict):
            text = str(item.get("id") or item.get("text") or item.get("name") or "").strip()
        else:
            text = str(item or "").strip()
        if not text:
            return _error(field, "contains an empty string", "non-empty strings")
        if len(text) > item_limit:
            return _error(
                field,
                f"item {text[:40]!r} is {len(text)} characters",
                f"strings of at most {item_limit} characters",
            )
        if text in seen:
            continue
        seen.add(text)
        out.append(text)
    if len(out) < minimum:
        return _error(field, "is empty", "one or more short strings")
    if len(out) > count_limit:
        return _error(field, f"has {len(out)} items", f"at most {count_limit} strings")
    return out


def _quote_error(detail: str) -> str:
    text = str(detail or "").strip()
    if text.startswith("Error:"):
        text = text[len("Error:") :].strip()
    allowed = "a finding id from ask_sections for that section"
    marker = ". Allowed:"
    if marker in text:
        text, extra = text.split(marker, 1)
        extra = extra.strip().rstrip(".")
        if extra:
            allowed = extra
    return _error("quote", text.strip().rstrip("."), allowed)


def _optional_match(parsed: dict[str, Any], resolved: dict[str, Any]) -> str | None:
    for key in ("source_id", "source_version", "span_kind", "section"):
        if key not in parsed or parsed.get(key) in (None, ""):
            continue
        given = str(parsed.get(key))
        found = str(resolved.get(key) or "")
        if given != found:
            return _error(
                f"quote.{key}",
                f"{given!r} does not match the section ({found!r})",
                "the value from the cited finding, or omit the field",
            )
    return None


def _one_span(lookup: Lookup, parsed: dict[str, Any]) -> dict[str, Any] | str:
    section_id = str(parsed.get("section_id") or "").strip()
    if not section_id:
        return _error(
            "quote.section_id",
            "is empty",
            "a section_id from the section tools",
        )
    text = parsed.get("text")
    if isinstance(text, str) and text != "":
        result = verify_quote_span(lookup, parsed)
        if isinstance(result, str):
            return _quote_error(result)
        return result
    try:
        raw = lookup(section_id)
    except Exception:
        raw = None
    record = coerce_section(section_id, raw) if raw is not None else None
    if record is None:
        return _error(
            "quote.section_id",
            f"{section_id!r} is unknown",
            "a section_id from the section tools",
        )
    result = _resolve(
        record,
        parsed.get("start"),
        parsed.get("end"),
        stored=None,
        node="",
        proposal="",
    )
    if isinstance(result, str):
        return _quote_error(result)
    mismatch = _optional_match(parsed, result)
    if mismatch:
        return mismatch
    return result


def _verified_spans(lookup: Lookup | None, raw: Any) -> tuple[list[dict[str, Any]], bool] | str:
    """Return ``(spans, input_was_a_list)`` or an error."""
    if lookup is None:
        return _error(
            "quote",
            "no section lookup is configured",
            "cite a finding id from ask_sections during a run that has documents",
        )
    parsed = _as_obj(raw)
    if parsed is None or parsed == "" or parsed == {}:
        return _error(
            "quote",
            "is empty",
            "finding ids from ask_sections",
        )
    many = isinstance(parsed, list)
    items = parsed if many else [parsed]
    if not isinstance(items, list) or not items:
        return _error(
            "quote",
            "is not a span",
            "an object with section_id, start, and end, or a list of those",
        )
    spans: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            return _error(
                f"quote[{index}]" if many else "quote",
                f"got {type(item).__name__}",
                "an object with section_id, start, and end",
            )
        result = _one_span(lookup, item)
        if isinstance(result, str):
            if many and result.startswith("Error: quote"):
                result = result.replace("Error: quote", f"Error: quote[{index}]", 1)
            return result
        spans.append(dict(result))
    return spans, many


def _source_ids(value: Any, derived: list[str]) -> list[str] | str:
    if value is None or value == "" or value == []:
        if not derived:
            return _error(
                "source_ids",
                "could not be taken from the quote",
                "omit source_ids, or pass the source_id values on the verified spans",
            )
        return list(derived)
    parsed = _string_list(
        value,
        field="source_ids",
        minimum=1,
        item_limit=200,
        count_limit=50,
    )
    if isinstance(parsed, str):
        return parsed
    missing = [source_id for source_id in derived if source_id not in parsed]
    if missing:
        return _error(
            "source_ids",
            f"omits {missing}",
            "every source_id on the verified quote, or omit source_ids",
        )
    return parsed


def _derived_source_ids(spans: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for span in spans:
        source_id = str(span.get("source_id") or "").strip()
        if source_id and source_id not in out:
            out.append(source_id)
    return out


def _known_ids(rows: list[dict[str, Any]]) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for row in rows:
        rule_id = str(row.get("id") or "").strip()
        if not rule_id or rule_id in seen:
            continue
        seen.add(rule_id)
        ids.append(rule_id)
    return ids


def _unknown_rule(rule_id: str, ids: list[str]) -> str:
    shown = ", ".join(sorted(ids)) if ids else "none"
    return _error("rule_id", f"{rule_id!r} is not a global rule", f"known ids: {shown}")


def require_known_rule(run_path: Path, rule_id: str) -> str | None:
    """None when ``rule_id`` is in the store. Otherwise an actionable error."""
    try:
        payload = load_rules(run_path)
    except RulesError as exc:
        return str(exc)
    rows = _rows(payload)
    if isinstance(rows, str):
        return rows
    ids = _known_ids(rows)
    if rule_id not in ids:
        return _unknown_rule(rule_id, ids)
    return None


def mark_rule_applied(run_path: Path, rule_id: str) -> str | None:
    """Set one rule to applied. None on success, including when it already is."""

    def mutate(payload: dict[str, Any]) -> str:
        rows = _rows(payload)
        if isinstance(rows, str):
            return rows
        found = False
        for row in rows:
            if str(row.get("id") or "") != rule_id:
                continue
            row["status"] = "applied"
            found = True
        if not found:
            return _unknown_rule(rule_id, _known_ids(rows))
        payload["rules"] = rows
        return f"Marked {rule_id} applied."

    message = _with_rules(run_path, mutate)
    if str(message).startswith("Error:"):
        return message
    return None


def _compact(rule: dict[str, Any]) -> dict[str, Any]:
    applies = rule.get("applies_to")
    if not isinstance(applies, list):
        applies = []
    return {
        "id": str(rule.get("id") or ""),
        "scope": rule.get("scope"),
        "status": rule.get("status"),
        "statement": rule.get("statement"),
        "applies_to": [str(item) for item in applies],
    }


def list_rules_text(run_path: Path) -> str:
    try:
        payload = load_rules(run_path)
    except RulesError as exc:
        return str(exc)
    rows = _rows(payload)
    if isinstance(rows, str):
        return rows
    return json.dumps([_compact(row) for row in rows], ensure_ascii=False, indent=2)


def record_rule(
    run_path: Path,
    lookup: Lookup | None,
    *,
    rule_id: Any,
    statement: Any,
    scope: Any,
    applies_to: Any,
    quote: Any,
    source_ids: Any = None,
) -> str:
    """Add a rule, or replace a proposed rule with the same id."""
    chosen_id, id_error = _rule_id(rule_id)
    if id_error:
        return id_error
    chosen_statement, statement_error = _statement(statement)
    if statement_error:
        return statement_error
    chosen_scope, scope_error = _scope(scope)
    if scope_error:
        return scope_error
    chosen_applies = _string_list(
        applies_to,
        field="applies_to",
        minimum=1,
        item_limit=APPLIES_TO_ITEM_LIMIT,
        count_limit=APPLIES_TO_LIMIT,
    )
    if isinstance(chosen_applies, str):
        return chosen_applies
    verified = _verified_spans(lookup, quote)
    if isinstance(verified, str):
        return verified
    spans, many = verified
    derived = _derived_source_ids(spans)
    chosen_sources = _source_ids(source_ids, derived)
    if isinstance(chosen_sources, str):
        return chosen_sources
    stored_quote: Any = spans if many else spans[0]
    entry = {
        "id": chosen_id,
        "statement": chosen_statement,
        "scope": chosen_scope,
        "applies_to": chosen_applies,
        "source_ids": chosen_sources,
        "quote": stored_quote,
        "status": "proposed",
    }

    def mutate(payload: dict[str, Any]) -> str:
        rows = _rows(payload)
        if isinstance(rows, str):
            return rows
        for index, row in enumerate(rows):
            if str(row.get("id") or "") != chosen_id:
                continue
            status = str(row.get("status") or "proposed")
            if status == "applied":
                return _error(
                    "rule_id",
                    f"{chosen_id!r} is applied",
                    "a new id, or a rule whose status is proposed",
                )
            if status not in STATUSES:
                return _error(
                    f"rules[{index}].status",
                    f"{status!r} is not a rule status",
                    "proposed or applied",
                )
            rows[index] = entry
            payload["rules"] = rows
            return f"Updated rule {chosen_id}. Status is proposed."
        rows.append(entry)
        payload["rules"] = rows
        return f"Recorded rule {chosen_id}. Status is proposed."

    return _with_rules(run_path, mutate)


def get_global_rule_tools(run_path: Path, lookup: Lookup) -> list[Any]:
    """LangChain tools that record and list builder rules for one run."""
    root = Path(run_path)

    @tool("record_global_rule")
    def record_global_rule(
        rule_id: str,
        statement: str,
        scope: str,
        applies_to: list,
        quote: dict | list,
        source_ids: list | None = None,
    ) -> str:
        """Record one builder rule, or update a proposed rule with the same id.

        rule_id is a lowercase slug. statement is one sentence. scope is
        source or corpus and has no default. applies_to is a list of strings.
        quote is one span from quote(section_id, start, end), or a list of
        spans. source_ids is optional; when omitted it is taken from the
        verified spans. A new rule is proposed. An applied rule is left as it is.
        If a source defines a standard list of terms or statements, record a corpus-scoped global rule (record_global_rule, scope "corpus") to use those terms for node names, quoting the list entry.
        """
        return record_rule(
            root,
            lookup,
            rule_id=rule_id,
            statement=statement,
            scope=scope,
            applies_to=applies_to,
            quote=quote,
            source_ids=source_ids,
        )

    @tool("list_global_rules")
    def list_global_rules() -> str:
        """List builder rules.

        Each row has id, scope, status, statement, and applies_to.
        Quotes are not included.
        """
        return list_rules_text(root)

    return [record_global_rule, list_global_rules]
