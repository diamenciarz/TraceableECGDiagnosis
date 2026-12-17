"""Per-LLM-call token/USD logging for graph-builder runs."""

from __future__ import annotations

import contextvars
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

from langchain_core.callbacks import BaseCallbackHandler

from ecgpipeline.llm_cost import (
    EVALUATION_COST_HOOK,
    apply_cost_cumulatives,
    as_float,
    provider_usd,
    response_text,
    response_text_sha256,
    token_totals,
    usage_from_response,
    with_provider_usd,
)
from run_records.money import attach_row_usd_view, row_cost_usd, set_row_cost_usd

CATEGORIES = ("prompt", "reasoning", "tools", "completion")

_CACHE_TURN_LOG: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "builder_cache_turn_log",
    default=None,
)


@dataclass
class CallRecord:
    """Identity of one paid call, created at call start (uuid4 hex).

    ``claimed``: a cost row already took this ``call_id``. ``written``: a row
    for this call reached the job ledger (or the ledger file itself).
    """

    call_id: str
    claimed: bool = False
    written: bool = False


_CURRENT_CALL: contextvars.ContextVar[CallRecord | None] = contextvars.ContextVar(
    "graph_building_current_call",
    default=None,
)


def new_call_id() -> str:
    return uuid.uuid4().hex


def bind_call(record: CallRecord) -> contextvars.Token:
    """Make ``record`` the open paid call in this context. Undo with ``unbind_call``."""
    return _CURRENT_CALL.set(record)


def unbind_call(token: contextvars.Token | None) -> None:
    if token is None:
        return
    try:
        _CURRENT_CALL.reset(token)
    except ValueError:
        pass


def current_call() -> CallRecord | None:
    return _CURRENT_CALL.get()


def claim_call_id() -> str:
    """The open call's id, once; a second row in the same call, or none open, gets a new id."""
    record = _CURRENT_CALL.get()
    if record is not None and not record.claimed:
        record.claimed = True
        return record.call_id
    return new_call_id()


class CostLimitReached(Exception):
    """The shared cost budget is spent; this model call must not run."""


class EvaluationCostHook(NamedTuple):
    """Optional job-budget callbacks. Installed by evaluation and app reasoning."""

    begin: Callable[[], bool | None]
    end: Callable[[], None]
    mirror: Callable[[Mapping[str, Any], Path], None]
    retry: Callable[[Mapping[str, Any]], None] | None = None
    #: True for the folder that holds the job ledger: a callback bound to it writes the ledger file itself.
    is_ledger: Callable[[Path], bool] | None = None


@contextmanager
def evaluation_cost_hook(hook: EvaluationCostHook | None) -> Iterator[None]:
    token = EVALUATION_COST_HOOK.set(hook)
    try:
        yield
    finally:
        EVALUATION_COST_HOOK.reset(token)


def current_evaluation_cost_hook() -> EvaluationCostHook | None:
    return EVALUATION_COST_HOOK.get()


def set_cache_turn_log(info: dict[str, Any] | None) -> None:
    """Record this lead turn's cache-marker snapshot for the next model_call row."""
    _CACHE_TURN_LOG.set(None if not info else dict(info))


def merge_cache_turn_log(info: dict[str, Any]) -> None:
    """Add fields to the pending cost-row snapshot without dropping cache markers."""
    current = _CACHE_TURN_LOG.get()
    merged = {} if not current else dict(current)
    merged.update(info)
    _CACHE_TURN_LOG.set(merged)


def take_cache_turn_log() -> dict[str, Any] | None:
    """Return and clear the snapshot so a later worker call does not inherit it."""
    info = _CACHE_TURN_LOG.get()
    _CACHE_TURN_LOG.set(None)
    return info


def append_cost_row(run_path: Path, row: dict[str, Any], *, step_ledger: bool = False) -> dict[str, Any]:
    """Record one paid call.

    Every call is recorded once, as a ``model_call`` in ``work/steps/<step_id>/record.jsonl``,
    and mirrored to the job ledger (``runs/<job>/cost.jsonl``) when a job budget is open.
    A case B run (reasoning, mapping, judges; ``step_ledger`` or a registered reasoning run)
    keeps its steps beside its run folder's ``work/``; a standalone graph-builder run keeps
    them in ``<run_dir>/work/steps``. No run folder has a cost file of its own.
    """
    from datetime import datetime, timezone

    payload = {"at": datetime.now(timezone.utc).isoformat(), **row}
    hook = current_evaluation_cost_hook()
    if not step_ledger:
        try:
            from reasoning.run_state import peek_reasoning_run_state

            step_ledger = peek_reasoning_run_state(run_path) is not None
        except ImportError:
            step_ledger = False
    in_ledger_folder = hook is not None and hook.is_ledger is not None and hook.is_ledger(Path(run_path))
    # A job ledger is open and this folder is not the ledger: a case B call, recorded as a step.
    if hook is not None and not in_ledger_folder:
        step_ledger = True
    if not step_ledger:
        from ecgpipeline.step_records import standalone_work_dir

        base = standalone_work_dir(run_path)
    else:
        base = Path(run_path)
    # Before the mirror: the ledger-only writer must not record this call first without its row.
    _record_step_model_call(base, payload)
    # The ledger row is in no run folder's file (there is none), so the mirror always writes it.
    _mirror_evaluation_cost(row, source_run=base / "steps")
    return payload


def _embedding_run_path() -> Path | None:
    """Run directory whose step records the chat callback already writes."""
    try:
        from run_records.context import current_agent

        agent = current_agent()
        if agent is not None and agent.run_dir:
            return Path(agent.run_dir)
    except Exception:
        pass
    try:
        from run_records.spend_gate import cost_run_dirs

        for run in cost_run_dirs():
            if run is not None:
                return Path(run)
    except Exception:
        return None
    return None


def _embedder_usage(embedder: Any) -> Mapping[str, Any] | None:
    """Token usage the embedder set on the call that just returned."""
    value = getattr(embedder, "last_usage", None)
    if isinstance(value, Mapping):
        return value
    return None


def _prompt_tokens(usage: Mapping[str, Any] | None) -> int | None:
    if usage is None:
        return None
    for key in ("prompt_tokens", "prompt", "input_tokens", "total_tokens"):
        value = usage.get(key)
        if isinstance(value, bool) or value is None:
            continue
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number < 0:
            continue
        return number
    return None


def _table_price_per_token(model: str) -> float | None:
    """Frozen embedding rate, when the shared budget published one for ``model``."""
    snapshot: Any = None
    try:
        from ecgpipeline.paid_attempt import current_price_snapshot

        snapshot = current_price_snapshot()
    except Exception:
        snapshot = None
    if not isinstance(snapshot, dict):
        return None
    row = snapshot.get(str(model or "").strip())
    if not isinstance(row, Mapping):
        return None
    price = as_float(row.get("p_in"))
    if price is None or price < 0:
        return None
    return float(price)


def _stamp_bound_actor(row: dict[str, Any]) -> None:
    try:
        from run_records.context import current_agent

        bound = current_agent()
    except Exception:
        return
    if bound is None or not str(bound.agent_id or "").strip():
        return
    row["agent_id"] = str(bound.agent_id).strip()
    if bound.parent_id:
        row["parent_id"] = bound.parent_id
    from run_records.money import write_cost_actor_fields

    write_cost_actor_fields(
        row,
        role=bound.role,
        worker_kind=getattr(bound, "worker_kind", None),
    )
    if bound.checkpoint_index is not None:
        row["checkpoint_index"] = bound.checkpoint_index
    if bound.turn is not None and bound.turn >= 0:
        row["turn"] = bound.turn


def record_embedding_cost(embedder: Any, usage: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    """Record one ``model_call`` for an embedding send the chat callback did not see.

    An embedder reports usage by setting ``last_usage`` during that call
    (``prompt_tokens``, and ``cost`` when the provider priced it). A provider
    cost is stored as ``usd_source`` ``provider``. Otherwise the charge is
    ``prompt_tokens`` times the frozen table rate (``usd_source`` ``table``).
    Missing usage or a missing price is an unknown charge. The shared budget
    then refuses the next paid call, the same way a chat row with no
    ``usage.cost`` does.
    """
    run_path = _embedding_run_path()
    if run_path is None:
        return None
    if usage is None:
        usage = _embedder_usage(embedder)
    prompt = _prompt_tokens(usage)
    model = str(getattr(embedder, "model", "") or "").strip()
    reported = as_float(usage.get("cost")) if usage is not None else None
    cached = 0
    if usage is not None:
        cached_value = usage.get("cached_tokens")
        if cached_value is None:
            cached_value = usage.get("cached")
        try:
            cached = 0 if isinstance(cached_value, bool) or cached_value is None else int(cached_value)
        except (TypeError, ValueError):
            cached = 0
        if cached < 0:
            cached = 0
    row: dict[str, Any] = {
        "model": model,
        "category": "embedding",
        "kind": "embedding",
        "prompt_tokens": 0 if prompt is None else prompt,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "cached_tokens": cached,
        "cache_write_tokens": 0,
        "tool_names": [],
        "file_name": "",
    }
    row["call_id"] = new_call_id()
    _stamp_bound_actor(row)
    if reported is not None:
        with_provider_usd(row, reported)
        row["usd_known"] = True
    else:
        price = _table_price_per_token(model)
        if prompt is not None and price is not None:
            set_row_cost_usd(row, prompt * price)
            row["usd_known"] = True
            row["usd_source"] = "table"
        else:
            row["usd_known"] = False
            row["usd_source"] = "unknown"
            row.pop("usd", None)
            row.pop("cost_usd", None)
    return append_cost_row(run_path, row)


def _record_step_model_call(run_path: Path, row: Mapping[str, Any]) -> None:
    """One ``model_call`` in ``work/steps/<step_id>/record.jsonl`` per paid row (item 8)."""
    from ecgpipeline import step_records as steps

    step_id = steps.step_id_for(
        row.get("agent_id"),
        role=row.get("role"),
        worker_kind=row.get("worker_kind"),
        run_dir=run_path,
    )
    steps.mark_started(run_path, step_id)
    steps.record_model_call(run_path, step_id, row)


def _mirror_evaluation_cost(row: Mapping[str, Any], *, source_run: Path) -> None:
    hook = current_evaluation_cost_hook()
    if hook is None:
        return
    hook.mirror(row, source_run)


def load_cost_series(run_path: Path) -> list[dict[str, Any]]:
    """A standalone graph-builder run's ``model_call`` rows (``<run>/work/steps``) with running totals per category."""
    from ecgpipeline.step_records import cost_rows, standalone_work_dir

    return cumulative_cost_series(cost_rows(standalone_work_dir(run_path)))


def load_step_cost_series(run_dir: Path) -> list[dict[str, Any]]:
    """A case B run's ``model_call`` rows (``work/steps``) with running totals per category."""
    from ecgpipeline.step_records import cost_rows

    return cumulative_cost_series(cost_rows(run_dir))


def cumulative_cost_series(source: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = apply_cost_cumulatives(source)
    totals = {key: 0.0 for key in CATEGORIES}
    for row in rows:
        charge = row_cost_usd(row)
        category = str(row.get("category") or "completion")
        if category not in totals:
            category = "completion"
        if charge is not None:
            totals[category] += float(charge)
        for key in CATEGORIES:
            row[f"{key}_cumulative"] = round(totals[key], 8)
        attach_row_usd_view(row)
    return rows


def _clamped_cache_totals(rows: list[dict[str, Any]]) -> tuple[int, int]:
    """Cache reads and cache writes, each clamped so they stay inside that call's prompt."""
    cached_total = 0
    write_total = 0
    for row in rows:
        prompt = max(0, int(row.get("prompt_tokens") or 0))
        cached = min(max(0, int(row.get("cached_tokens") or 0)), prompt)
        written = min(max(0, int(row.get("cache_write_tokens") or 0)), prompt - cached)
        cached_total += cached
        write_total += written
    return cached_total, write_total


def _agent_cost_split(rows: list[dict[str, Any]], *, include_usd: bool) -> dict[str, Any]:
    """Partition cost rows into lead vs subagents. Every row is in exactly one side."""
    from graph_building.workers import is_subagent_row

    from run_records.money import cost_row_role

    lead_prompt = 0
    # The cache figures count only the lead agent's own model calls (role
    # "lead"). ``lead_prompt_tokens`` above them is wider: every row that is
    # not a subagent's, so it also holds the signal-check and qualifier phases.
    lead_calls_prompt = 0
    lead_cached = 0
    lead_cache_write = 0
    lead_completion = 0
    sub_prompt = 0
    sub_completion = 0
    lead_usd = 0.0
    sub_usd = 0.0
    by_turn: dict[tuple[int, int], dict[str, float]] = {}
    for row in rows:
        prompt = max(0, int(row.get("prompt_tokens") or 0))
        completion = max(0, int(row.get("completion_tokens") or 0))
        charge = provider_usd(row) if include_usd else None
        if is_subagent_row(row):
            sub_prompt += prompt
            sub_completion += completion
            if charge is not None:
                sub_usd += float(charge)
            if _has_turn_fields(row):
                key = (int(row["checkpoint_index"]), int(row["turn"]))
                bucket = by_turn.setdefault(
                    key,
                    {"prompt_tokens": 0, "completion_tokens": 0, "usd": 0.0},
                )
                bucket["prompt_tokens"] += prompt
                bucket["completion_tokens"] += completion
                if charge is not None:
                    bucket["usd"] += float(charge)
        else:
            lead_prompt += prompt
            lead_completion += completion
            if cost_row_role(row).strip().lower() == "lead":
                cached, written = _clamped_cache_totals([row])
                lead_calls_prompt += prompt
                lead_cached += cached
                lead_cache_write += written
            if charge is not None:
                lead_usd += float(charge)
    turn_rows = []
    for (checkpoint, turn), bucket in sorted(by_turn.items()):
        item: dict[str, Any] = {
            "checkpoint_index": checkpoint,
            "turn": turn,
            "prompt_tokens": int(bucket["prompt_tokens"]),
            "completion_tokens": int(bucket["completion_tokens"]),
            "usd": round(bucket["usd"], 8) if include_usd else None,
        }
        turn_rows.append(item)
    return {
        "lead_usd": round(lead_usd, 8) if include_usd else None,
        "subagents_usd": round(sub_usd, 8) if include_usd else None,
        "lead_prompt_tokens": lead_prompt,
        "lead_cached_tokens": lead_cached,
        "lead_cache_write_tokens": lead_cache_write,
        "lead_cache_hit_rate": (
            round(lead_cached / lead_calls_prompt, 4) if lead_calls_prompt else None
        ),
        "lead_completion_tokens": lead_completion,
        "subagents_prompt_tokens": sub_prompt,
        "subagents_completion_tokens": sub_completion,
        "by_turn_subagents": turn_rows,
    }


def cost_breakdowns(rows: list[dict[str, Any]]) -> dict[str, Any]:
    prompt_tokens, completion_tokens = token_totals(rows)
    cached_tokens, cache_write_tokens = _clamped_cache_totals(rows)
    charges = [provider_usd(row) for row in rows]
    cost_known = bool(rows) and all(item is not None for item in charges)
    split = _agent_cost_split(rows, include_usd=cost_known)
    empty_money = {
        "cost_known": False,
        "total_usd": None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "cache_write_tokens": cache_write_tokens,
        "by_category": {},
        "tools": [],
        "files": [],
        **split,
    }
    if not cost_known:
        return empty_money
    by_category: dict[str, float] = {key: 0.0 for key in CATEGORIES}
    by_tool: dict[str, float] = {}
    by_file: dict[str, float] = {}
    total = 0.0
    for row, usd in zip(rows, charges, strict=True):
        charge = float(usd or 0)
        total += charge
        category = str(row.get("category") or "completion")
        by_category[category] = by_category.get(category, 0.0) + charge
        tools = row.get("tool_names") or []
        if isinstance(tools, str):
            tools = [tools]
        if tools:
            share = charge / len(tools)
            for name in tools:
                key = str(name or "tool")
                by_tool[key] = by_tool.get(key, 0.0) + share
        file_name = str(row.get("file_name") or "")
        if file_name:
            by_file[file_name] = by_file.get(file_name, 0.0) + charge
    tool_total = sum(by_tool.values()) or 1.0
    file_total = sum(by_file.values()) or 1.0
    return {
        "cost_known": True,
        "total_usd": round(total, 8),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "cache_write_tokens": cache_write_tokens,
        "by_category": {key: round(value, 8) for key, value in by_category.items()},
        "tools": [
            {
                "name": name,
                "usd": round(value, 8),
                "percent": round(100.0 * value / tool_total, 2),
            }
            for name, value in sorted(by_tool.items(), key=lambda item: -item[1])
        ],
        "files": [
            {
                "file_name": name,
                "usd": round(value, 8),
                "percent": round(100.0 * value / file_total, 2),
            }
            for name, value in sorted(by_file.items(), key=lambda item: -item[1])
        ],
        **split,
    }


def _has_turn_fields(row: dict[str, Any]) -> bool:
    try:
        int(row.get("checkpoint_index"))
        int(row.get("turn"))
    except (TypeError, ValueError):
        return False
    return True


def align_cost_turns(points: list[dict[str, Any]], outline: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Fill checkpoint_index/turn on older cost rows by zipping onto the history outline."""
    slots: list[tuple[int, int]] = []
    for checkpoint in (outline or {}).get("checkpoints") or []:
        if not isinstance(checkpoint, dict):
            continue
        try:
            index = int(checkpoint.get("index"))
            count = int(checkpoint.get("turn_count") or 0)
        except (TypeError, ValueError):
            continue
        for turn in range(max(0, count)):
            slots.append((index, turn))
    used: set[tuple[int, int]] = set()
    for row in points:
        if _has_turn_fields(row):
            used.add((int(row["checkpoint_index"]), int(row["turn"])))
    unused = (slot for slot in slots if slot not in used)
    out: list[dict[str, Any]] = []
    for row in points:
        item = dict(row)
        if not _has_turn_fields(item):
            from graph_building.workers import is_subagent_row

            if is_subagent_row(item):
                out.append(item)
                continue
            try:
                item["checkpoint_index"], item["turn"] = next(unused)
            except StopIteration:
                pass
        out.append(item)
    return out


def resolve_context_length(model: str) -> int | None:
    """Best-effort catalog lookup. Missing or unreachable catalogs leave occupancy without a percent."""
    needle = str(model or "").strip().lower()
    if not needle:
        return None
    try:
        from ecgpipeline.llm_settings import fetch_model_catalog

        catalog = fetch_model_catalog()
    except Exception:
        return None
    for row in catalog.get("models") or []:
        if not isinstance(row, dict):
            continue
        if str(row.get("id") or "").strip().lower() != needle:
            continue
        try:
            value = int(row.get("context_length") or 0)
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None
    return None


def cost_row_for_turn(
    points: list[dict[str, Any]],
    checkpoint: int,
    turn: int,
) -> dict[str, Any] | None:
    for row in points:
        if not _has_turn_fields(row):
            continue
        if int(row["checkpoint_index"]) == int(checkpoint) and int(row["turn"]) == int(turn):
            return row
    return None


def _tool_names_from_response(response: Any) -> list[str]:
    names: list[str] = []
    generations = getattr(response, "generations", None) or []
    for gen_list in generations:
        for gen in gen_list:
            message = getattr(gen, "message", None)
            calls = getattr(message, "tool_calls", None) or []
            for call in calls:
                if isinstance(call, dict):
                    name = str(call.get("name") or "")
                else:
                    name = str(getattr(call, "name", "") or "")
                if name:
                    names.append(name)
    return names


class RunCostCallback(BaseCallbackHandler):
    """LangChain callback that records one ``model_call`` step record per LLM completion."""

    def __init__(
        self,
        run_path: Path,
        model: str,
        progress_logger: Any | None = None,
        context_length: int | None = None,
        step_ledger: bool = False,
    ):
        self.run_path = Path(run_path)
        self.step_ledger = bool(step_ledger)
        self.model = model
        self.progress_logger = progress_logger
        self.context_length = int(context_length) if context_length else None
        self._turn_armed = False
        self._request_texts: set[str] = set()
        self._budget_begun = False
        self._budget_hook: EvaluationCostHook | None = None
        self._call_started: dict[str, str] = {}

    def _record_call_error(self, error: Any, kwargs: Mapping[str, Any]) -> None:
        from ecgpipeline import step_records as steps

        self._call_started.pop(str(kwargs.get("run_id") or ""), None)
        if not self.step_ledger:
            return
        agent = self._current_subagent()
        if agent is None:
            try:
                from run_records.context import current_agent

                agent = current_agent()
            except Exception:
                agent = None
        step_id = steps.step_id_for(
            getattr(agent, "agent_id", None),
            role=getattr(agent, "role", None),
            worker_kind=getattr(agent, "worker_kind", None),
            run_dir=self.run_path,
        )
        steps.write_record(
            self.run_path, step_id, "error", error=f"{type(error).__name__}: {error}", where="model_call"
        )

    def _open_turn(self) -> None:
        if self._turn_armed:
            return
        if self._current_subagent() is not None:
            self._turn_armed = True
            return
        if self.progress_logger is not None:
            opener = getattr(self.progress_logger, "begin_llm_turn", None)
            if callable(opener):
                opener()
            else:
                self.progress_logger.begin_turn()
        self._turn_armed = True

    def _current_subagent(self) -> Any | None:
        try:
            from graph_building.workers import is_subagent_role
            from run_records.context import current_agent
        except Exception:
            return None
        agent = current_agent()
        if agent is None:
            return None
        from run_records.money import cost_row_role

        if is_subagent_role(
            cost_row_role({"role": agent.role, "worker_kind": agent.worker_kind}),
            agent.parent_id,
        ):
            return agent
        return None

    def _begin_budget(self) -> None:
        if self._budget_begun:
            return
        hook = current_evaluation_cost_hook()
        if hook is None:
            return
        self.raise_error = True
        if hook.begin() is False:
            return
        self._budget_hook = hook
        self._budget_begun = True

    def _end_budget(self) -> None:
        if not self._budget_begun:
            return
        hook = self._budget_hook
        self._budget_begun = False
        self._budget_hook = None
        if hook is not None:
            hook.end()

    def on_chat_model_start(self, serialized: Any, messages: Any, **kwargs: Any) -> None:
        self._note_call_start(kwargs)
        self._open_turn()
        self._record_request(messages)
        self._begin_budget()

    def _record_request(self, messages: Any) -> None:
        """Keep what the lead was sent, for the viewer's Turn Context."""
        logger = self.progress_logger
        if logger is None or self._current_subagent() is not None:
            return
        try:
            batch = list(messages[0]) if messages else []
            turn = int(logger.turn)
            if turn < 0 or not batch:
                return
            from graph_building.context_requests import record_request

            record_request(
                self.run_path,
                checkpoint=int(logger.checkpoint_index),
                turn=turn,
                messages=batch,
                seen=self._request_texts,
            )
        except Exception:
            return

    def on_llm_start(self, serialized: Any, prompts: Any, **kwargs: Any) -> None:
        self._note_call_start(kwargs)
        self._open_turn()
        self._begin_budget()

    def _note_call_start(self, kwargs: Mapping[str, Any]) -> None:
        from ecgpipeline.step_records import now_iso

        self._call_started[str(kwargs.get("run_id") or "")] = now_iso()

    def on_llm_error(self, error: Any, **kwargs: Any) -> None:
        self._record_call_error(error, kwargs)
        self._end_budget()
        self._turn_armed = False

    def on_chat_model_error(self, error: Any, **kwargs: Any) -> None:
        self._record_call_error(error, kwargs)
        self._end_budget()
        self._turn_armed = False

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        usage = usage_from_response(response)
        tool_names = _tool_names_from_response(response)
        prompt = usage["prompt"]
        completion = usage["completion"]
        reasoning = usage["reasoning"]
        if tool_names:
            category = "tools"
        elif reasoning and reasoning >= completion * 0.5:
            category = "reasoning"
        else:
            category = "completion"
        file_name = ""
        checkpoint_index = None
        turn = None
        agent = self._current_subagent()
        if agent is not None:
            checkpoint_index = agent.checkpoint_index
            turn = agent.turn
            if turn is not None and turn < 0:
                turn = None
        elif self.progress_logger is not None:
            file_name = str(getattr(self.progress_logger, "last_file_name", "") or "")
            try:
                checkpoint_index = int(getattr(self.progress_logger, "checkpoint_index"))
            except (TypeError, ValueError):
                checkpoint_index = None
            try:
                turn = int(getattr(self.progress_logger, "turn"))
            except (TypeError, ValueError):
                turn = None
            if turn is not None and turn < 0:
                turn = None
        row: dict[str, Any] = {
            "model": self.model,
            "category": category,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "reasoning_tokens": reasoning,
            "cached_tokens": int(usage.get("cached") or 0),
            "cache_write_tokens": int(usage.get("cache_write") or 0),
            "tool_names": tool_names,
            "file_name": file_name,
            "response_sha256": response_text_sha256(response_text(response)),
        }
        if checkpoint_index is not None:
            row["checkpoint_index"] = checkpoint_index
        if turn is not None:
            row["turn"] = turn
        bound = agent
        if bound is None:
            try:
                from run_records.context import current_agent

                bound = current_agent()
            except Exception:
                bound = None
        if bound is not None and str(bound.agent_id or "").strip():
            row["agent_id"] = str(bound.agent_id).strip()
            if bound.parent_id:
                row["parent_id"] = bound.parent_id
            from run_records.money import write_cost_actor_fields

            write_cost_actor_fields(
                row,
                role=bound.role,
                worker_kind=getattr(bound, "worker_kind", None),
            )
        if self.context_length:
            row["context_length"] = self.context_length
        if agent is None:
            cache_log = take_cache_turn_log()
            if cache_log:
                row.update(cache_log)
        row["call_id"] = claim_call_id()
        started = self._call_started.pop(str(kwargs.get("run_id") or ""), None)
        if started:
            row["ts_start"] = started
        if usage["cost"] is None:
            row["usd_known"] = False
            row["usd_source"] = "unknown"
            row.pop("usd", None)
            row.pop("cost_usd", None)
        else:
            with_provider_usd(row, usage["cost"])
        append_cost_row(self.run_path, row, step_ledger=self.step_ledger)
        self._end_budget()
        self._turn_armed = False
