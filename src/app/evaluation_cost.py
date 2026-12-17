"""Per-phase evaluation cost rows and the one-budget paid-cell guard.

The limit in the request is the limit that is used. A missing limit and 0
both mean no paid calls. There is no hidden dollar default.

One ledger: ``runs/<job>/cost.jsonl`` is the job ledger. It is the file
``--cost-limit`` / ``JobBudget`` enforce and the one reports and the viewer sum;
the ``model_call`` rows of the step records (``work/steps/*/record.jsonl``) are the
detail and reconcile to it by ``call_id`` (``tests/helpers/ledger_reconcile.py``). Every paid call gets a
``call_id`` (uuid4 hex) when it starts. The single writer of a call's row is
``RunCostCallback.on_llm_end``: it appends the per-agent row and mirrors it
here under ``JobBudget.lock``, idempotent per ``call_id`` (a second write for the
same id is dropped and counted in ``JobBudget.duplicates_dropped``). A model with
no callback gets its row from the paid-call wrapper, only when no row carries
that ``call_id``. Retries are rows too: ``{"kind": "retry", "call_id", "attempt",
"reason", "status_code", "retry_after_s", "agent_id", "ts"}`` with cost 0.
"""

from __future__ import annotations

import contextvars
import inspect
import logging
import math
import threading
import time

logger = logging.getLogger(__name__)
from contextlib import contextmanager
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from ecgpipeline.llm_cost import (
    append_jsonl_row,
    as_float,
    provider_total,
    provider_usd,
    response_text,
    response_text_sha256,
    token_totals,
    usage_from_response,
    with_provider_usd,
)
from graph_building.cost import (
    CallRecord,
    CostLimitReached,
    bind_call,
    current_call,
    new_call_id,
    unbind_call,
)
from graph_building.paths import COST_FILENAME, RUN_MANIFEST_NAME
from run_records.money import attach_row_usd_view, row_cost_usd, set_row_cost_usd

# Per-input token margin so a SentencePiece or instruction-prefixed embedding
# model cannot under-reserve. OpenAI byte-level BPE needs none of it.
EMBEDDING_INPUT_MARGIN_TOKENS = 16
_PRICE_TTL_SECONDS = 600
_PRICE_CACHE: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
_PRICE_LOCK = threading.Lock()
RETRY_KIND = "retry"


class CostLimitInvalid(ValueError):
    """A cost limit that is not a finite USD amount of 0 or more."""

    def __init__(self) -> None:
        super().__init__("cost limit must be a USD amount of 0 or more")


class PriceUnknown(CostLimitReached):
    """The catalogue has no price, so the attempt cannot be reserved."""

    def __init__(self, message: str = "price unknown: cannot reserve") -> None:
        super().__init__(message)


class UnscopedPaidCall(CostLimitReached):
    """A paid attempt under a budget with no invoke scope."""

    def __init__(self) -> None:
        super().__init__("unscoped paid call")


@dataclass(frozen=True)
class CostLimit:
    limit_usd: float | None
    source: Literal["job", "recorded", "request", "none"]


@dataclass(frozen=True)
class ModelPrice:
    p_in: float
    p_out: float
    max_completion_tokens: int | None
    fetched_at: str
    reasoning: dict[str, Any] | None = None


def validate_cost_limit(value: object) -> float | None:
    """Accept a finite number >= 0. Empty means no paid calls. Rejects bools."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError as exc:
            raise CostLimitInvalid() from exc
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CostLimitInvalid()
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise CostLimitInvalid()
    return number


def resolve_cost_limit(*, requested: object = None, recorded: object = None) -> CostLimit:
    """Precedence for a budget owner: recorded, then requested, else none.

    An outer job is applied by ``phase_run_budget`` before this runs.
    """
    if recorded is not None and not (isinstance(recorded, str) and not str(recorded).strip()):
        return CostLimit(validate_cost_limit(recorded), "recorded")
    if requested is not None and not (isinstance(requested, str) and not str(requested).strip()):
        return CostLimit(validate_cost_limit(requested), "request")
    return CostLimit(None, "none")


def _positive_price(value: object) -> float | None:
    number = as_float(value)
    if number is None or number < 0:
        return None
    return float(number)


def _tier_prices(row: Mapping[str, Any]) -> tuple[float, float]:
    """Highest prompt/cache-write and completion prices, base plus override tiers."""
    prompt_values = [
        _positive_price(row.get("pricing_prompt")),
        _positive_price(row.get("input_cache_write")),
    ]
    completion_values = [_positive_price(row.get("pricing_completion"))]
    for tier in row.get("pricing_overrides") or []:
        if not isinstance(tier, Mapping):
            continue
        prompt_values.append(_positive_price(tier.get("prompt")))
        prompt_values.append(_positive_price(tier.get("input_cache_write")))
        completion_values.append(_positive_price(tier.get("completion")))
    prompts = [item for item in prompt_values if item is not None]
    completions = [item for item in completion_values if item is not None]
    return (max(prompts) if prompts else 0.0, max(completions) if completions else 0.0)


def max_tokens_affects_reasoning(model_id: str, row: Mapping[str, Any] | str | None) -> bool:
    """True when an explicit max_tokens changes the thinking budget.

    Catalogue ``reasoning.supports_max_tokens``, plus the Anthropic, Qwen,
    and Gemini-thinking families.
    """
    if not isinstance(row, Mapping):
        return False
    reasoning = row.get("reasoning")
    if not isinstance(reasoning, Mapping):
        reasoning = row.get("reasoning_config")
    if isinstance(reasoning, Mapping) and reasoning.get("supports_max_tokens") is True:
        return True
    name = str(model_id or "").strip().lower()
    if name.startswith("anthropic/") or name.startswith("qwen/"):
        return True
    if name.startswith("google/gemini") and isinstance(reasoning, Mapping) and bool(reasoning):
        return True
    return False


def attempt_ceiling_usd(info: Any, price: ModelPrice) -> float:
    """Worst-case dollars one attempt can cost. A sanity ceiling for a reported charge, never spend."""
    if getattr(info, "kind", "chat") == "embedding":
        texts = info.payload.get("input") if isinstance(getattr(info, "payload", None), dict) else None
        count = len(texts) if isinstance(texts, list) else 1
        tokens = int(getattr(info, "payload_bytes", 0) or 0) + EMBEDDING_INPUT_MARGIN_TOKENS * max(count, 1)
        return round(tokens * float(price.p_in), 8)
    output = int(getattr(info, "max_tokens", 0) or 0)
    return round(int(getattr(info, "payload_bytes", 0) or 0) * float(price.p_in) + output * float(price.p_out), 8)


# STA-503: an in-flight attempt holds a realistic cost, not the catalogue ceiling. Holding the
# ceiling (128000 completion tokens on the V9 judge model, STA-490) let a wide pool fill the cap before any
# call had spent a cent (STA-490, scenario a). A hold is capped at this many output tokens. It is
# only a bound on how far a wide pool can overshoot the cap, and it is never logged as spend.
HOLD_OUTPUT_TOKENS = 8192


def hold_usd(info: Any, price: ModelPrice) -> float:
    """Dollars one in-flight attempt holds against the cap until it ends. Never more than its ceiling."""
    worst = attempt_ceiling_usd(info, price)
    if getattr(info, "kind", "chat") == "embedding":
        return worst
    output = min(int(getattr(info, "max_tokens", 0) or 0), HOLD_OUTPUT_TOKENS)
    realistic = round(int(getattr(info, "payload_bytes", 0) or 0) * float(price.p_in) + output * float(price.p_out), 8)
    return min(worst, realistic)


def _snapshot_from_rows(
    rows: list[dict[str, Any]],
    models: Iterable[str],
    *,
    fetched_at: str,
) -> dict[str, Any]:
    by_id = {str(row.get("id") or ""): row for row in rows if isinstance(row, dict)}
    snapshot: dict[str, Any] = {"fetched_at": fetched_at}
    for model in models:
        name = str(model or "").strip()
        if not name:
            continue
        row = by_id.get(name)
        if row is None:
            snapshot[name] = "unavailable"
            continue
        p_in, p_out = _tier_prices(row)
        if row.get("pricing_prompt") is None and row.get("pricing_completion") is None:
            snapshot[name] = "unavailable"
            continue
        reasoning = row.get("reasoning_config") if isinstance(row.get("reasoning_config"), dict) else None
        if reasoning is None and isinstance(row.get("reasoning"), dict):
            reasoning = dict(row["reasoning"])
        entry = {
            "p_in": p_in,
            "p_out": p_out,
            "max_completion_tokens": row.get("max_completion_tokens"),
            "fetched_at": fetched_at,
            "reasoning": reasoning,
            "max_tokens_affects_reasoning": max_tokens_affects_reasoning(name, {"reasoning": reasoning}),
        }
        snapshot[name] = entry
    return snapshot


def freeze_prices(
    models: Iterable[str],
    *,
    embedding_model: str | None = None,
    fetch: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Catalogue prices for the models a budget may call. Failures are ``unavailable``.

    The result is cached for 10 minutes. ``fetched_at`` is the time the
    catalogue was read, and each click's manifest records that same value.
    """
    from ecgpipeline.llm_settings import catalog_get_json, load_llm_settings, normalize_model_row, openrouter_base, openrouter_key

    wanted = [str(item).strip() for item in models if str(item or "").strip()]
    embed = str(embedding_model or "").strip()
    if embed:
        wanted.append(embed)
    wanted = list(dict.fromkeys(wanted))
    settings = load_llm_settings()
    base = str(openrouter_base() or "").rstrip("/")
    key = str(openrouter_key() or "")
    cache_key = (tuple(wanted), embed, base)
    now = time.time()
    with _PRICE_LOCK:
        cached = _PRICE_CACHE.get(cache_key)
        if cached is not None and now - cached[0] < _PRICE_TTL_SECONDS:
            return dict(cached[1])
    fetched_at = datetime.now(timezone.utc).isoformat()
    if not key or not base:
        snapshot = {model: "unavailable" for model in wanted}
        snapshot["fetched_at"] = fetched_at
        return snapshot
    loader = fetch or (lambda url: catalog_get_json(url, key, timeout=20))
    chat_rows: list[dict[str, Any]] = []
    embed_rows: list[dict[str, Any]] = []
    try:
        payload = loader(base + "/models")
        raw_rows = payload.get("data") if isinstance(payload, dict) else None
        for row in raw_rows or []:
            if isinstance(row, dict):
                normalized = normalize_model_row(row)
                if normalized is not None:
                    chat_rows.append(normalized)
    except Exception:
        chat_rows = []
    if embed:
        try:
            payload = loader(base + "/embeddings/models")
            raw_rows = payload.get("data") if isinstance(payload, dict) else None
            for row in raw_rows or []:
                if isinstance(row, dict):
                    normalized = normalize_model_row(row)
                    if normalized is not None:
                        embed_rows.append(normalized)
        except Exception:
            embed_rows = []
    chat_models = [model for model in wanted if model != embed]
    snapshot = _snapshot_from_rows(chat_rows, chat_models, fetched_at=fetched_at)
    if embed:
        embed_snap = _snapshot_from_rows(embed_rows, [embed], fetched_at=fetched_at)
        snapshot[embed] = embed_snap.get(embed, "unavailable")
    if not chat_rows and not embed_rows:
        for model in wanted:
            snapshot[model] = "unavailable"
    snapshot["fetched_at"] = fetched_at
    del settings
    with _PRICE_LOCK:
        _PRICE_CACHE[cache_key] = (now, dict(snapshot))
    return snapshot


def use_case_reasoning_flags(snapshot: Mapping[str, Any], models_by_use_case: Mapping[str, str]) -> dict[str, bool]:
    flags: dict[str, bool] = {}
    for use_case, model in models_by_use_case.items():
        row = snapshot.get(str(model or ""))
        if isinstance(row, Mapping) and "max_tokens_affects_reasoning" in row:
            flags[str(use_case)] = bool(row.get("max_tokens_affects_reasoning"))
        else:
            flags[str(use_case)] = max_tokens_affects_reasoning(str(model or ""), row if isinstance(row, Mapping) else None)
    return flags


def record_budget_manifest(
    run_path: Path,
    *,
    limit: CostLimit,
    snapshot: Mapping[str, Any] | None = None,
    reasoning_flags: Mapping[str, bool] | None = None,
) -> None:
    """Persist the cap, its source, and the frozen price snapshot."""
    import json

    from ecgpipeline.atomic_io import replace_text
    from ecgpipeline.file_queue import file_access

    path = Path(run_path) / RUN_MANIFEST_NAME
    with file_access(path):
        if path.is_file():
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                manifest = {}
        else:
            manifest = {}
        if not isinstance(manifest, dict):
            manifest = {}
        meta = manifest.get("metadata") if isinstance(manifest.get("metadata"), dict) else {}
        meta = {
            **meta,
            "cost_limit_usd": None if limit.limit_usd is None else round(float(limit.limit_usd), 8),
            "cost_limit_source": limit.source,
        }
        if snapshot is not None:
            meta["price_snapshot"] = dict(snapshot)
        if reasoning_flags is not None:
            meta["max_tokens_affects_reasoning"] = dict(reasoning_flags)
        manifest["metadata"] = meta
        reasoning = _reasoning_sink(run_path)
        try:
            replace_text(
                path,
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                create_parent=not reasoning,
            )
        except FileNotFoundError:
            if not reasoning:
                raise
            logger.warning("budget manifest skipped; reasoning run is gone: %s", path)


def note_open_budget(
    run_path: Path,
    budget: JobBudget,
    *,
    source: Literal["job", "recorded", "request", "none"],
    phase: str,
) -> None:
    """Write the cap, its source, the frozen prices, and the reasoning flags.

    Called after ``job_budget`` has opened, so the snapshot is the one the gate uses.
    """
    prices = dict(budget.prices or {})
    record_budget_manifest(
        run_path,
        limit=CostLimit(budget.limit_usd, source),
        snapshot=prices,
        reasoning_flags=use_case_reasoning_flags(prices, _models_by_use_case(phase)),
    )


def _reasoning_sink(path: Path) -> bool:
    """True when ``path`` is inside the reasoning-runs root."""
    try:
        from reasoning.paths import REASONING_RUNS_ROOT

        Path(path).resolve().relative_to(Path(REASONING_RUNS_ROOT).resolve())
    except (ValueError, OSError):
        return False
    return True


_EXTRAS: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "evaluation_cost_extras",
    default=None,
)
_SINK: contextvars.ContextVar[Path | None] = contextvars.ContextVar(
    "evaluation_cost_sink",
    default=None,
)
_BUDGET: contextvars.ContextVar["JobBudget | None"] = contextvars.ContextVar(
    "evaluation_job_budget",
    default=None,
)
_PAID_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar(
    "evaluation_paid_depth",
    default=0,
)


_LLM_METHODS = (
    "invoke",
    "ainvoke",
    "generate",
    "agenerate",
    "stream",
    "astream",
    "batch",
    "abatch",
    "_generate",
    "_agenerate",
)


def cost_path(run_path: Path) -> Path:
    return Path(run_path) / COST_FILENAME


@contextmanager
def cost_context(
    run_path: Path | None = None,
    *,
    phase: str = "",
    signal_id: str = "",
    cell_key: str = "",
    kind: str = "",
    role: str = "",
) -> Iterator[None]:
    extras = {
        "phase": str(phase or ""),
        "signal_id": str(signal_id or ""),
        "cell_key": str(cell_key or ""),
        "kind": str(kind or ""),
        "role": str(role or ""),
    }
    from run_records.spend_gate import bound_cost_runs

    extra_token = _EXTRAS.set({key: value for key, value in extras.items() if value})
    sink_token = _SINK.set(Path(run_path) if run_path is not None else None)
    owned = () if run_path is None else (Path(run_path),)
    try:
        with bound_cost_runs(owned):
            yield
    finally:
        _EXTRAS.reset(extra_token)
        _SINK.reset(sink_token)


def current_extras() -> dict[str, str]:
    return dict(_EXTRAS.get() or {})


def current_sink() -> Path | None:
    sink = _SINK.get()
    if sink is not None:
        return sink
    budget = _BUDGET.get()
    if budget is not None and getattr(budget, "run_path", None) is not None:
        return budget.run_path
    return None


def tag_row(row: dict[str, Any]) -> dict[str, Any]:
    extras = current_extras()
    for key, value in extras.items():
        if value and not row.get(key):
            row[key] = value
    return row


def emit_usage(
    *,
    usd: float | None,
    model: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    usd_known: bool | None = None,
    run_path: Path | None = None,
    call_id: str | None = None,
    budget: "JobBudget | None" = None,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Write the one evaluation cost row of a call. Used by fakes and by paid-call wrappers.

    With ``call_id`` the write is idempotent per id under the budget lock.
    ``context`` is what the per-call writer adds to the money fields: the lead callback's
    turn, checkpoint, tool names and cache log, or the response hash.
    """
    budget = current_budget() or budget
    fields = dict(
        usd=usd,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        usd_known=usd_known,
        run_path=run_path,
        call_id=call_id,
        cached_tokens=cached_tokens,
        cache_write_tokens=cache_write_tokens,
        context=context,
    )
    if budget is None:
        return _write_usage(**fields)
    with budget.lock:
        return _write_usage(budget=budget, **fields)


def note_call_written(call_id: str | None, budget: "JobBudget | None" = None) -> None:
    """Mark ``call_id`` as having its row in the job ledger."""
    if not call_id:
        return
    active = budget if budget is not None else current_budget()
    if active is not None:
        with active.lock:
            active.call_ids.add(call_id)
    record = current_call()
    if record is not None and record.call_id == call_id:
        record.written = True


#: Callback-row keys the ledger row does not copy: it computes its own money fields.
_LEDGER_CONTEXT_SKIP = frozenset({"at", "usd", "cost_usd", "usd_source", "usd_known", "category", "call_id"})


def _tag_agent(row: dict[str, Any]) -> None:
    """Every ledger row names the agent that made the call (the bound agent, when there is one)."""
    from run_records.context import current_agent

    agent = current_agent()
    agent_id = str(getattr(agent, "agent_id", "") or "").strip()
    if agent_id and not row.get("agent_id"):
        row["agent_id"] = agent_id


def _write_usage(
    *,
    usd: float | None,
    model: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    usd_known: bool | None = None,
    run_path: Path | None = None,
    budget: "JobBudget | None" = None,
    call_id: str | None = None,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    sink = Path(run_path) if run_path is not None else current_sink()
    if sink is None and budget is not None:
        sink = budget.run_path
    if sink is None:
        return None
    if call_id and budget is not None and call_id in budget.call_ids:
        budget.duplicates_dropped += 1
        return None
    known = usd_known if usd_known is not None else usd is not None
    row: dict[str, Any] = {
        "model": model,
        "category": "completion",
        "prompt_tokens": int(prompt_tokens or 0),
        "completion_tokens": int(completion_tokens or 0),
        "cached_tokens": int(cached_tokens or 0),
        "cache_write_tokens": int(cache_write_tokens or 0),
        "usd_known": known,
    }
    if call_id:
        row["call_id"] = call_id
    for key, value in (context or {}).items():
        if value is not None and key not in row and key not in _LEDGER_CONTEXT_SKIP:
            row[key] = value
    _tag_agent(row)
    tag_row(row)
    if usd is not None:
        with_provider_usd(row, float(usd))
    else:
        row.pop("cost_usd", None)
        row.pop("usd", None)
        row["usd_source"] = "unknown"
    path = cost_path(sink)
    reasoning = _reasoning_sink(sink)
    try:
        written = append_jsonl_row(path, row, create_parent=not reasoning)
        note_call_written(call_id, budget)
        _record_agent_step(written, retry=False)
        return written
    except FileNotFoundError:
        if not reasoning:
            raise
        logger.warning("cost row skipped; reasoning run is gone: %s", path)
        return None


def _record_agent_step(row: Mapping[str, Any], *, retry: bool) -> None:
    """Mirror a ledger-only row into the bound agent's ``work/steps/<id>/record.jsonl`` (item 8)."""
    from ecgpipeline import step_records as steps
    from run_records.context import current_agent

    agent = current_agent()
    if agent is None or not steps.in_job_work(agent.run_dir):
        return
    step_id = steps.step_id_for(
        agent.agent_id, role=agent.role, worker_kind=agent.worker_kind, run_dir=agent.run_dir
    )
    steps.mark_started(agent.run_dir, step_id)
    if retry:
        steps.record_retry(
            agent.run_dir,
            step_id,
            str(row.get("call_id") or "") or None,
            attempt=row.get("attempt"),
            reason=row.get("reason"),
            status_code=row.get("status_code"),
        )
    else:
        steps.record_model_call(agent.run_dir, step_id, row)


def emit_from_response(
    response: Any,
    *,
    model: str = "",
    run_path: Path | None = None,
    call_id: str | None = None,
    budget: "JobBudget | None" = None,
) -> dict[str, Any] | None:
    usage = usage_from_response(response)
    return emit_usage(
        usd=usage.get("cost"),
        model=model,
        prompt_tokens=int(usage.get("prompt") or 0),
        completion_tokens=int(usage.get("completion") or 0),
        cached_tokens=int(usage.get("cached") or 0),
        cache_write_tokens=int(usage.get("cache_write") or 0),
        context={
            "reasoning_tokens": int(usage.get("reasoning") or 0),
            "response_sha256": response_text_sha256(response_text(response)),
        },
        run_path=run_path,
        call_id=call_id,
        budget=budget,
    )


def mirror_run_cost_row(row: Mapping[str, Any], *, source_run: Path | None = None) -> dict[str, Any] | None:
    """Add one reasoning-run cost row to the job log as soon as that call returns.

    Used by ``RunCostCallback``. No-op outside a job
    budget or cost sink, and when ``source_run`` is already the evaluation log.
    """
    sink = current_sink()
    budget = current_budget()
    target = sink or (budget.run_path if budget is not None else None)
    if target is None:
        return None
    call_id = str(row.get("call_id") or "") or None
    if source_run is not None and Path(source_run).resolve() == Path(target).resolve():
        # The callback already wrote this row into the ledger file itself.
        note_call_written(call_id, budget)
        return None
    usd = row_cost_usd(row)
    known = False if row.get("usd_known") is False else usd is not None
    extras = current_extras()
    phase = extras.get("phase") or str(row.get("phase") or "")
    signal_id = extras.get("signal_id") or str(row.get("signal_id") or "")
    cell_key = extras.get("cell_key") or str(row.get("cell_key") or "")

    def _write() -> dict[str, Any] | None:
        return emit_usage(
            usd=usd,
            model=str(row.get("model") or ""),
            prompt_tokens=int(row.get("prompt_tokens") or 0),
            completion_tokens=int(row.get("completion_tokens") or 0),
            cached_tokens=int(row.get("cached_tokens") or 0),
            cache_write_tokens=int(row.get("cache_write_tokens") or 0),
            usd_known=known,
            run_path=target,
            call_id=call_id,
            context=row,
        )

    if extras.get("cell_key") or extras.get("phase") or not (phase or signal_id or cell_key):
        written = _write()
    else:
        with cost_context(target, phase=phase, signal_id=signal_id, cell_key=cell_key):
            written = _write()
    return written


def emit_retry_row(fields: Mapping[str, Any]) -> dict[str, Any] | None:
    """Append one ``kind: retry`` row (cost 0) to the job ledger. Used by the retry hook."""
    budget = current_budget()
    sink = current_sink()
    if sink is None and budget is not None:
        sink = budget.run_path
    if sink is None:
        return None
    call = current_call()
    row: dict[str, Any] = {
        "kind": RETRY_KIND,
        "category": "retry",
        "call_id": str(fields.get("call_id") or (call.call_id if call is not None else "") or new_call_id()),
        "attempt": int(fields.get("attempt") or 0),
        "reason": str(fields.get("reason") or ""),
        "status_code": fields.get("status_code"),
        "retry_after_s": fields.get("retry_after_s"),
        "agent_id": fields.get("agent_id"),
        "ts": datetime.now(timezone.utc).isoformat(),
        "model": str(fields.get("model") or ""),
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "usd_known": True,
    }
    tag_row(row)
    with_provider_usd(row, 0.0)
    reasoning = _reasoning_sink(sink)

    def _write() -> dict[str, Any] | None:
        try:
            written = append_jsonl_row(cost_path(sink), row, create_parent=not reasoning)
            _record_agent_step(written, retry=True)
            return written
        except FileNotFoundError:
            if not reasoning:
                raise
            logger.warning("retry row skipped; reasoning run is gone: %s", cost_path(sink))
            return None

    if budget is None:
        return _write()
    with budget.lock:
        return _write()


def load_rows(run_path: Path) -> list[dict[str, Any]]:
    path = cost_path(run_path)
    if not path.is_file():
        return []
    from ecgpipeline.jsonl import read_jsonl_dicts

    return [attach_row_usd_view(dict(row)) for row in read_jsonl_dicts(path)]


def usage_since(sink: Path | None, before: int) -> dict[str, Any]:
    """Callback rows written after ``before``. Missing rows stay unknown, not zero."""
    if sink is None:
        return {"usd": None, "calls": None, "usd_known": False}
    rows = load_rows(sink)[before:]
    if not rows:
        return {"usd": None, "calls": None, "usd_known": False}
    summary = summarize_rows(rows)
    return {
        "usd": summary.get("usd"),
        "calls": summary.get("calls"),
        "usd_known": bool(summary.get("usd_known")),
    }


#: ``usd_source`` of a ledger row the provider reported no charge for (a failed or transport-error
#: attempt, an embedding without usage cost). It is logged at $0 and is never an estimate or a hold.
NO_CHARGE = "none"


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [row for row in rows if row.get("kind") != RETRY_KIND]
    usd = provider_total(rows)
    prompt, completion = token_totals(rows)
    known = True
    if not rows:
        return {
            "usd": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "calls": 0,
            "usd_known": True,
        }
    for row in rows:
        if row.get("usd_known") is False:
            known = False
            break
        if "usd_source" in row and row.get("usd_source") not in {"provider", NO_CHARGE} and provider_usd(row) is None:
            known = False
            break
        if row_cost_usd(row) is None and row.get("usd_known") is not True:
            known = False
            break
    if usd is None and any(row_cost_usd(row) is not None for row in rows):
        usd = round(sum(row_cost_usd(row) or 0.0 for row in rows), 8)
        known = all(row_cost_usd(row) is not None or row.get("usd_known") is False for row in rows)
        if any(row.get("usd_known") is False for row in rows):
            known = False
    return {
        "usd": None if not known else round(float(usd or 0.0), 8),
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "calls": len(rows),
        "usd_known": known,
    }


def by_phase(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        phase = str(row.get("phase") or "")
        if not phase:
            continue
        grouped.setdefault(phase, []).append(row)
    return {phase: summarize_rows(items) for phase, items in grouped.items()}


def empty_by_phase() -> dict[str, dict[str, Any]]:
    blank = summarize_rows([])
    return {"rules": dict(blank), "reasoning": dict(blank), "judge": dict(blank)}


def budget_blocks(spent: dict[str, Any], limit: float | None) -> bool:
    """True when a new paid call must not start.

    ``None`` and ``0`` are closed: a missing limit is not an open budget.
    """
    if limit is None:
        return True
    if float(limit) <= 0:
        return True
    if not spent.get("usd_known", True):
        return True
    usd = spent.get("usd")
    if usd is None:
        return True
    return float(usd) >= float(limit)


class JobBudget:
    """One spend limit for every paid phase and cell in an evaluation job.

    Spend is the existing evaluation cost log (``emit_usage`` / LLM accounting),
    not a second estimator. In-flight is a count of started calls. The cap is real provider
    spend; admission also adds the bounded live holds of calls in flight (see ``AttemptCostGate``).
    """

    def __init__(
        self,
        limit_usd: float | None,
        *,
        run_path: Path | None = None,
        configured_max_concurrency: int | None = None,
        unlimited: bool = False,
    ) -> None:
        self.limit_usd = None if limit_usd is None else float(limit_usd)
        # STA-427 D14. Only the report-update path asks for this, explicitly, and only without a
        # number. Every other budget keeps the rule that a missing limit is closed.
        self.unlimited = bool(unlimited) and limit_usd is None
        self.run_path = Path(run_path) if run_path is not None else None
        self.configured_max_concurrency = configured_max_concurrency
        self.stopped = False
        self.stop_reason: str | None = None
        self.over_cap_usd: float | None = None
        self.prices: dict[str, Any] | None = None
        self.unmetered_usd = 0.0
        self.in_flight = 0
        self.peak_in_flight = 0
        self.lock = threading.RLock()
        self.call_ids: set[str] = set()
        self.duplicates_dropped = 0

    def spent(self) -> dict[str, Any]:
        with self.lock:
            return self._spent_unlocked()

    def _spent_unlocked(self) -> dict[str, Any]:
        path = current_sink() or self.run_path
        blob = summarize_rows([] if path is None else load_rows(path))
        extra = float(self.unmetered_usd or 0.0)
        if extra:
            blob = add_costs(blob, unmetered_spend(extra))
        return blob

    def remaining(self) -> float | None:
        if self.limit_usd is None:
            return None
        blob = self.spent()
        if budget_blocks(blob, self.limit_usd):
            return 0.0
        usd = as_float(blob.get("usd"))
        if usd is None:
            return 0.0
        return round(max(0.0, float(self.limit_usd) - usd), 8)

    def blocks(self) -> bool:
        with self.lock:
            if self.stopped:
                return True
            if self.unlimited:
                return False
            return budget_blocks(self._spent_unlocked(), self.limit_usd)

    def charge_unmetered(self, usd: float, *, reason: str) -> dict[str, Any]:
        """Add spend that never got a per-call row, then refuse further paid calls."""
        blob = unmetered_spend(usd)
        text = str(reason or "").strip()
        if not text:
            raise ValueError("unmetered charge needs a stop reason")
        with self.lock:
            self.unmetered_usd = round(float(self.unmetered_usd) + float(blob["usd"]), 8)
            self.stopped = True
            self.stop_reason = text
        return blob

    def begin_call(self) -> None:
        """Refuse when the cap is closed. Admission itself is the per-attempt gate."""
        with self.lock:
            if self.unlimited:
                if self.stopped:
                    raise CostLimitReached(str(self.stop_reason or "cost limit reached"))
                return
            if self.limit_usd is None:
                raise CostLimitReached("needs a cost limit")
            if float(self.limit_usd) <= 0:
                raise CostLimitReached("cost limit 0")
            if self.stopped or budget_blocks(self._spent_unlocked(), self.limit_usd):
                self.stopped = True
                self.stop_reason = self.stop_reason or "cost_limit"
                raise CostLimitReached(f"cost limit ${self.limit_usd:g} reached")

    def finish_call(self, after_cost: Callable[[], Any] | None = None) -> None:
        """Add real reported cost (if any) and drop this call from in flight."""
        with self.lock:
            try:
                if after_cost is not None:
                    after_cost()
            finally:
                if self.in_flight > 0:
                    self.in_flight -= 1
            if self.limit_usd is not None and budget_blocks(self._spent_unlocked(), self.limit_usd):
                self.stopped = True

    def public(self) -> dict[str, Any]:
        blob = self.spent()
        return {
            "limit_usd": self.limit_usd,
            "spent_usd": blob.get("usd"),
            "usd_known": blob.get("usd_known", True),
            "peak_in_flight": self.peak_in_flight,
            "configured_max_concurrency": self.configured_max_concurrency,
        }


class AttemptCostGate:
    """Admit each attempt on real spend plus bounded live holds, and log what the provider charged.

    STA-503: spend is real provider charges only. Admission refuses when ``spent + live holds +
    this hold`` is over the cap, so a wide pool cannot overshoot it by more than the realistic
    holds. A hold is released in ``_release`` on every exit (success, failure, transport error,
    cancel) and is never logged as spend. A failed or transport-error attempt with no provider
    charge is logged at $0 (``usd_source`` ``none``), never at an estimate.
    """

    def __init__(self, budget: JobBudget) -> None:
        self.budget = budget
        # Realistic dollars each live attempt holds against the cap. Not spend, never written to a row.
        self.holds: dict[str, float] = {}
        # Worst case one open attempt can cost. Only a sanity ceiling for the reported charge.
        self.ceilings: dict[str, float] = {}
        self.invoke_of: dict[str, str | None] = {}
        self.dispatched: set[str] = set()
        self.finished: set[str] = set()
        self.gate_counted: set[str] = set()
        self.attempt_info: dict[str, Any] = {}
        self.chat_cost: dict[str, float | None] = {}
        self.row_written: set[str] = set()

    def _price_for(self, model: str) -> ModelPrice | None:
        snapshot = self.budget.prices or {}
        row = snapshot.get(model)
        if not isinstance(row, dict):
            return None
        if row.get("p_in") is None and row.get("p_out") is None:
            return None
        return ModelPrice(
            p_in=float(row.get("p_in") or 0.0),
            p_out=float(row.get("p_out") or 0.0),
            max_completion_tokens=row.get("max_completion_tokens"),
            fetched_at=str(row.get("fetched_at") or snapshot.get("fetched_at") or ""),
            reasoning=row.get("reasoning") if isinstance(row.get("reasoning"), dict) else None,
        )

    def _spent(self) -> float:
        blob = self.budget._spent_unlocked()
        usd = as_float(blob.get("usd"))
        return 0.0 if usd is None else float(usd)

    def _held(self) -> float:
        return round(float(sum(self.holds.values())), 8)

    def refuse(self, message: str) -> None:
        raise PriceUnknown(message)

    def on_request(self, info: Any) -> None:
        from ecgpipeline.paid_attempt import current_invoke_id

        if current_invoke_id() is None:
            raise UnscopedPaidCall()
        price = self._price_for(str(info.model or ""))
        unlimited = bool(self.budget.unlimited)
        if price is None and not unlimited:
            raise PriceUnknown("price unknown: cannot reserve")
        ceiling = 0.0 if price is None else attempt_ceiling_usd(info, price)
        hold = 0.0 if price is None else hold_usd(info, price)
        limit = self.budget.limit_usd
        with self.budget.lock:
            if unlimited:
                if self.budget.stopped:
                    raise CostLimitReached(str(self.budget.stop_reason or "cost limit reached"))
                self._open_attempt(info, ceiling, hold)
                return
            if limit is None:
                raise CostLimitReached("needs a cost limit")
            if float(limit) <= 0:
                raise CostLimitReached("cost limit 0")
            if self.budget.stopped:
                if self.budget.stop_reason == "cost_limit":
                    raise CostLimitReached(f"cost limit ${limit:g} reached")
                raise CostLimitReached(str(self.budget.stop_reason or "cost limit reached"))
            spent = self.budget._spent_unlocked()
            if spent.get("usd_known") is False or self._spent() >= float(limit) - 1e-9:
                self.budget.stopped = True
                self.budget.stop_reason = "cost_limit"
                raise CostLimitReached(f"cost limit ${limit:g} reached")
            if self._spent() + self._held() + hold > float(limit) + 1e-9:
                self.budget.stopped = True
                self.budget.stop_reason = "cost_limit"
                raise CostLimitReached(f"cost limit ${limit:g} reached")
            self._open_attempt(info, ceiling, hold)

    def _open_attempt(self, info: Any, ceiling: float, hold: float) -> None:
        from ecgpipeline.paid_attempt import callback_holds_flight

        self.holds[info.attempt_id] = hold
        self.ceilings[info.attempt_id] = ceiling
        self.invoke_of[info.attempt_id] = info.invoke_id
        self.attempt_info[info.attempt_id] = info
        if not callback_holds_flight():
            self.gate_counted.add(info.attempt_id)
            self.budget.in_flight += 1
            if self.budget.in_flight > self.budget.peak_in_flight:
                self.budget.peak_in_flight = self.budget.in_flight

    def _release(self, attempt_id: str) -> None:
        """End one attempt's in-flight state. Called on completion, failure and transport error."""
        self.holds.pop(attempt_id, None)
        self.ceilings.pop(attempt_id, None)
        self._drop_flight(attempt_id)

    def on_sent(self, info: Any) -> None:
        self.dispatched.add(info.attempt_id)

    def on_result(self, info: Any, response: Any, usage: dict[str, Any]) -> None:
        cost = as_float((usage or {}).get("cost"))
        ceiling = self.ceilings.get(info.attempt_id)
        with self.budget.lock:
            if cost is not None and ceiling is not None and cost > ceiling + 1e-9:
                self.budget.stopped = True
                self.budget.stop_reason = self.budget.stop_reason or "cost_above_reservation"
                limit = self.budget.limit_usd
                spent = self._spent() + cost
                if limit is not None and spent > float(limit):
                    self.budget.over_cap_usd = round(spent - float(limit), 8)
            if getattr(info, "kind", "chat") != "embedding":
                self.chat_cost[info.attempt_id] = cost
            if getattr(info, "kind", "chat") == "embedding":
                self._write_row(info, usd=cost, category="embedding", error_class="")
                self._release(info.attempt_id)
            self.finished.add(info.attempt_id)

    def on_error(self, info: Any, exc: BaseException) -> None:
        from ecgpipeline.paid_attempt import attempt_not_sent

        sent = info.attempt_id in self.dispatched and not attempt_not_sent(exc)
        with self.budget.lock:
            if not sent:
                self._release(info.attempt_id)
                self.finished.add(info.attempt_id)
                return
            usage_cost = _usage_cost_from_exc(exc)
            # A later retry in this invoke is charged by charge_scoped_call.
            # Remember this attempt so the row_written guard can skip it.
            if getattr(info, "kind", "chat") != "embedding":
                self.chat_cost[info.attempt_id] = usage_cost
            self._write_row(info, usd=usage_cost, category="failed_attempt", error_class=type(exc).__name__)
            self._release(info.attempt_id)
            self.finished.add(info.attempt_id)

    def on_invoke_closed(self, invoke_id: str) -> None:
        with self.budget.lock:
            for attempt_id, owner in list(self.invoke_of.items()):
                if owner != invoke_id or attempt_id not in self.finished:
                    continue
                if attempt_id in self.ceilings:
                    self._release(attempt_id)

    def _drop_flight(self, attempt_id: str | None = None) -> None:
        if attempt_id is not None and attempt_id not in self.gate_counted:
            return
        if attempt_id is not None:
            self.gate_counted.discard(attempt_id)
        if self.budget.in_flight > 0:
            self.budget.in_flight -= 1

    def _write_row(self, info: Any, *, usd: float | None, category: str, error_class: str) -> None:
        """Append one ledger row. ``usd`` is the provider's charge, or None for no charge (logged $0)."""
        sink = current_sink() or self.budget.run_path
        if sink is None:
            return
        row: dict[str, Any] = {
            "model": str(getattr(info, "model", "") or ""),
            "category": category,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "usd_known": True,
            "attempt_index": int(getattr(info, "attempt_index", 0) or 0),
            "attempt_id": str(getattr(info, "attempt_id", "") or ""),
            "use_case": str(getattr(info, "use_case", "") or ""),
        }
        if error_class:
            row["error_class"] = error_class
        tag_row(row)
        if usd is None:
            set_row_cost_usd(row, 0.0)
            row["usd_source"] = NO_CHARGE
        else:
            with_provider_usd(row, float(usd))
        written = cost_path(sink)
        append_jsonl_row(written, row)
        from ecgpipeline.paid_attempt import note_attempt_metered

        note_attempt_metered(str(getattr(info, "attempt_id", "") or ""), written)
        self.row_written.add(str(getattr(info, "attempt_id", "") or ""))

    def charge_scoped_call(self, _response: Any = None) -> None:
        """Log chat attempts that opened under ``scope_each_call`` and have no row yet.

        ``bind_paid_llm`` writes its own row before the scope closes, so those
        attempts are already in ``row_written`` only when this gate wrote them.
        A scoped call does not, and the attempt stays open until the row is appended.
        """
        from ecgpipeline.paid_attempt import current_invoke_id

        invoke_id = current_invoke_id()
        if not invoke_id:
            return
        with self.budget.lock:
            for attempt_id, owner in list(self.invoke_of.items()):
                if owner != invoke_id or attempt_id in self.row_written:
                    continue
                if attempt_id not in self.chat_cost:
                    continue
                info = self.attempt_info.get(attempt_id)
                if info is None or getattr(info, "kind", "chat") == "embedding":
                    continue
                self._write_row(info, usd=self.chat_cost.get(attempt_id), category="completion", error_class="")


def _usage_cost_from_exc(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    if response is None:
        return None
    usage = usage_from_response(response)
    return as_float(usage.get("cost"))


def _budget_models(phase: str) -> tuple[list[str], str | None]:
    from ecgpipeline.llm_settings import connection_for, resolve_embedding_model

    chat_cases = {
        "mapping": ("patient_assignment",),
        "reasoning": ("diagnosis_reasoning", "reasoning_claim_check"),
        "judge": ("reasoning_judge",),
        "kb_compare": ("diagnosis_matching",),
        "signal": ("diagnosis_reasoning", "reasoning_claim_check"),
        "case": ("patient_assignment", "diagnosis_reasoning", "reasoning_claim_check"),
        "job": (
            "patient_assignment",
            "diagnosis_reasoning",
            "reasoning_claim_check",
            "reasoning_judge",
        ),
    }.get(phase, ("patient_assignment", "diagnosis_reasoning", "reasoning_claim_check", "reasoning_judge", "diagnosis_matching"))
    models: list[str] = []
    for use_case in chat_cases:
        try:
            models.append(str(connection_for(use_case).model or ""))
        except Exception:
            continue
    embed = None
    if phase in {"reasoning", "signal", "case", "job"}:
        try:
            embed = str(resolve_embedding_model() or "") or None
        except Exception:
            embed = None
    return models, embed


def _models_by_use_case(phase: str) -> dict[str, str]:
    from ecgpipeline.llm_settings import connection_for

    cases = {
        "mapping": ("patient_assignment",),
        "reasoning": ("diagnosis_reasoning", "reasoning_claim_check"),
        "judge": ("reasoning_judge",),
        "kb_compare": ("diagnosis_matching",),
        "signal": ("diagnosis_reasoning",),
        "case": ("patient_assignment", "diagnosis_reasoning"),
        "job": (
            "patient_assignment",
            "diagnosis_reasoning",
            "reasoning_claim_check",
            "reasoning_judge",
            "diagnosis_matching",
        ),
    }.get(phase, ())
    found: dict[str, str] = {}
    for use_case in cases:
        try:
            found[use_case] = str(connection_for(use_case).model or "")
        except Exception:
            found[use_case] = ""
    return found


@contextmanager
def job_budget(
    limit_usd: float | None,
    *,
    run_path: Path | None = None,
    configured_max_concurrency: int | None = None,
    prices: dict[str, Any] | None = None,
    phase: str = "job",
    unlimited: bool = False,
) -> Iterator[JobBudget]:
    from ecgpipeline.paid_attempt import (
        hold_callback_flight,
        isolate_invoke_stack,
        observe_attempts,
        paid_gate,
        pop_invoke_scope,
        push_invoke_scope,
        release_callback_flight,
    )
    from graph_building.cost import EvaluationCostHook, evaluation_cost_hook

    budget = JobBudget(
        limit_usd,
        run_path=run_path,
        configured_max_concurrency=configured_max_concurrency,
        unlimited=unlimited,
    )
    if prices is None and run_path is not None:
        models, embed = _budget_models(phase)
        prices = freeze_prices(models, embedding_model=embed)
    budget.prices = prices
    gate = AttemptCostGate(budget)
    token = _BUDGET.set(budget)

    flight_tokens: list[Any] = []

    def begin() -> bool:
        if paid_call_open():
            return False
        budget.begin_call()
        with budget.lock:
            budget.in_flight += 1
            if budget.in_flight > budget.peak_in_flight:
                budget.peak_in_flight = budget.in_flight
        flight_tokens.append(hold_callback_flight())
        push_invoke_scope()
        return True

    def end() -> None:
        pop_invoke_scope()
        if flight_tokens:
            release_callback_flight(flight_tokens.pop())
        with budget.lock:
            if budget.in_flight > 0:
                budget.in_flight -= 1

    def mirror(row: Mapping[str, Any], source_run: Path) -> None:
        mirror_run_cost_row(row, source_run=source_run)

    def retry(fields: Mapping[str, Any]) -> None:
        emit_retry_row(fields)

    def is_ledger(folder: Path) -> bool:
        target = current_sink() or budget.run_path
        return target is not None and Path(folder).resolve() == Path(target).resolve()

    from run_records.spend_gate import bound_cost_runs, bound_spend_gate

    owned = () if budget.run_path is None else (budget.run_path,)
    try:
        with isolate_invoke_stack():
            with paid_gate(gate.refuse, prices):
                with observe_attempts(gate):
                    with evaluation_cost_hook(EvaluationCostHook(begin=begin, end=end, mirror=mirror, retry=retry, is_ledger=is_ledger)):
                        with bound_spend_gate(raise_if_spent):
                            with bound_cost_runs(owned):
                                yield budget
    finally:
        _BUDGET.reset(token)


def current_budget() -> JobBudget | None:
    return _BUDGET.get()


@contextmanager
def reasoning_run_budget(
    run_path: Path,
    *,
    limit_usd: float | None = None,
) -> Iterator[bool]:
    """Own a reasoning budget, or keep an outer job's limit.

    Yields True when this call created the budget. There is no dollar default:
    a missing limit refuses the first paid call.
    """
    if current_budget() is not None:
        yield False
        return
    with phase_run_budget("reasoning", run_path, requested=limit_usd):
        yield True


@contextmanager
def mapping_run_budget(
    run_path: Path,
    *,
    limit_usd: float | None = None,
    configured_max_concurrency: int | None = None,
) -> Iterator[bool]:
    """Own a mapping budget, or keep an outer job's limit. No dollar default."""
    if current_budget() is not None:
        yield False
        return
    with phase_run_budget(
        "mapping",
        run_path,
        requested=limit_usd,
        configured_max_concurrency=configured_max_concurrency,
    ):
        yield True


@contextmanager
def phase_run_budget(
    phase: str,
    run_path: Path,
    *,
    requested: object = None,
    recorded: object = None,
    configured_max_concurrency: int | None = None,
) -> Iterator[CostLimit]:
    """One cap for this phase. An outer job wins and nothing nests inside it."""
    outer = current_budget()
    if outer is not None:
        yield CostLimit(outer.limit_usd, "job")
        return
    from run_records.spend_gate import bound_spend_gate

    limit = resolve_cost_limit(requested=requested, recorded=recorded)
    models, embed = _budget_models(phase)
    prices = freeze_prices(models, embedding_model=embed)
    flags = use_case_reasoning_flags(prices, _models_by_use_case(phase))
    record_budget_manifest(run_path, limit=limit, snapshot=prices, reasoning_flags=flags)
    with job_budget(
        limit.limit_usd,
        run_path=run_path,
        configured_max_concurrency=configured_max_concurrency,
        prices=prices,
        phase=phase,
    ):
        with bound_spend_gate(raise_if_spent):
            yield limit


def _resolve_budget(captured: JobBudget | None = None) -> JobBudget | None:
    return current_budget() or captured


def raise_if_spent(budget: JobBudget | None = None) -> None:
    """Reject a new paid call when the real spent total has reached the limit."""
    active = _resolve_budget(budget)
    if active is None:
        return
    if active.unlimited:
        if active.blocks():
            raise CostLimitReached(str(active.stop_reason or "cost limit reached"))
        return
    if active.limit_usd is None:
        raise CostLimitReached("needs a cost limit")
    if float(active.limit_usd) <= 0:
        raise CostLimitReached("cost limit 0")
    if active.blocks():
        active.stopped = True
        active.stop_reason = active.stop_reason or "cost_limit"
        raise CostLimitReached(f"cost limit ${active.limit_usd:g} reached")


def paid_call_open() -> bool:
    """True while a bound wrapper or an invoke scope already owns this call."""
    from ecgpipeline.paid_attempt import invoke_open

    return _PAID_DEPTH.get() > 0 or invoke_open()


def begin_paid_call(budget: JobBudget | None = None) -> None:
    active = _resolve_budget(budget)
    if active is None:
        return
    active.begin_call()


def end_paid_call(
    budget: JobBudget | None = None,
    after_cost: Callable[[], Any] | None = None,
) -> None:
    active = _resolve_budget(budget)
    if active is None:
        if after_cost is not None:
            after_cost()
        return
    active.finish_call(after_cost)


def bind_paid_llm(llm: Any) -> Any:
    """Guard each model call when a job budget (or cost sink) is active.

    Patches the instance so LangChain still sees the original chat-model type.
    """
    if llm is None or getattr(llm, "_evaluation_paid_bound", False):
        return llm
    captured = current_budget()
    patched = False
    for name in _LLM_METHODS:
        orig = getattr(llm, name, None)
        if not callable(orig):
            continue
        wrapped = _wrap_llm_method(orig, llm, captured)
        try:
            object.__setattr__(llm, name, wrapped)
            patched = True
        except Exception:
            continue
    if patched:
        try:
            object.__setattr__(llm, "_evaluation_paid_bound", True)
        except Exception:
            pass
        return llm
    proxy = _PaidLlm(llm, captured)
    object.__setattr__(proxy, "_evaluation_paid_bound", True)
    return proxy


def bind_paid_client(client: Callable[..., Any]) -> Callable[..., Any]:
    """Guard a judge-style callable and record its cost when the log did not."""
    if client is None or isinstance(client, _PaidClient):
        return client
    return _PaidClient(client)


def _callable_is_async(fn: Callable[..., Any]) -> bool:
    if inspect.iscoroutinefunction(fn) or inspect.isasyncgenfunction(fn):
        return True
    wrapped = getattr(fn, "__wrapped__", None)
    if wrapped is not None and wrapped is not fn:
        return _callable_is_async(wrapped)
    func = getattr(fn, "__func__", None)
    if func is not None and func is not fn:
        return inspect.iscoroutinefunction(func) or inspect.isasyncgenfunction(func)
    return False


def _wrap_llm_method(
    orig: Callable[..., Any],
    llm: Any,
    captured: JobBudget | None = None,
) -> Callable[..., Any]:
    if _callable_is_async(orig):
        async def wrapped_async(*args: Any, **kwargs: Any) -> Any:
            return await _run_paid_async(orig, args, kwargs, llm, captured)

        return wrapped_async

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        return _run_paid_sync(orig, args, kwargs, llm, captured)

    return wrapped


def _close_paid_result(
    result: Any,
    *,
    llm: Any,
    captured: JobBudget | None,
    record: CallRecord,
) -> None:
    """Add the row for this call only when no row carries its ``call_id`` yet."""
    after = None
    if not record.written:
        after = lambda: _emit_model_result(
            result, model=_model_name(llm), budget=captured, call_id=record.call_id
        )
    end_paid_call(captured, after)


def _admit_call(budget: JobBudget | None) -> Any:
    """Refuse a closed cap and count one in-flight call. Returns the flight token."""
    from ecgpipeline.paid_attempt import hold_callback_flight

    active = budget if budget is not None else current_budget()
    if active is None:
        return None
    active.begin_call()
    with active.lock:
        active.in_flight += 1
        if active.in_flight > active.peak_in_flight:
            active.peak_in_flight = active.in_flight
    return hold_callback_flight()


def _release_admit(budget: JobBudget | None, token: Any) -> None:
    from ecgpipeline.paid_attempt import release_callback_flight

    if token is not None:
        release_callback_flight(token)
    active = budget if budget is not None else current_budget()
    if active is None:
        return
    with active.lock:
        if active.in_flight > 0:
            active.in_flight -= 1


def _open_call() -> tuple[CallRecord, Any]:
    record = CallRecord(new_call_id())
    return record, bind_call(record)


def _run_paid_sync(
    orig: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    llm: Any,
    captured: JobBudget | None,
) -> Any:
    from ecgpipeline.paid_attempt import pop_invoke_scope, push_invoke_scope

    depth = _PAID_DEPTH.get()
    top = depth == 0
    token = _PAID_DEPTH.set(depth + 1)
    opened = False
    flight = None
    record: CallRecord | None = None
    call_token: Any = None
    try:
        if top:
            flight = _admit_call(captured)
            push_invoke_scope()
            opened = True
            record, call_token = _open_call()
        result = orig(*args, **kwargs)
    except BaseException:
        if opened:
            pop_invoke_scope()
            _release_admit(captured, flight)
            opened = False
        unbind_call(call_token)
        _PAID_DEPTH.reset(token)
        raise
    if inspect.iscoroutine(result):
        unbind_call(call_token)
        return _finish_coroutine(
            result,
            begun=opened,
            llm=llm,
            captured=captured,
            token=token,
            record=record,
            flight=flight,
        )
    try:
        if opened and record is not None:
            _close_paid_result(result, llm=llm, captured=captured, record=record)
        return result
    finally:
        unbind_call(call_token)
        if opened:
            pop_invoke_scope()
            _release_admit(captured, flight)
        _PAID_DEPTH.reset(token)


async def _run_paid_async(
    orig: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    llm: Any,
    captured: JobBudget | None,
) -> Any:
    from ecgpipeline.paid_attempt import pop_invoke_scope, push_invoke_scope

    depth = _PAID_DEPTH.get()
    top = depth == 0
    token = _PAID_DEPTH.set(depth + 1)
    opened = False
    flight = None
    record: CallRecord | None = None
    call_token: Any = None
    try:
        if top:
            flight = _admit_call(captured)
            push_invoke_scope()
            opened = True
            record, call_token = _open_call()
        result = await orig(*args, **kwargs)
        if opened and record is not None:
            _close_paid_result(result, llm=llm, captured=captured, record=record)
        return result
    finally:
        unbind_call(call_token)
        if opened:
            pop_invoke_scope()
            _release_admit(captured, flight)
        _PAID_DEPTH.reset(token)


async def _finish_coroutine(
    coro: Any,
    *,
    begun: bool,
    llm: Any,
    captured: JobBudget | None,
    token: Any,
    record: CallRecord | None = None,
    flight: Any = None,
) -> Any:
    from ecgpipeline.paid_attempt import pop_invoke_scope

    still = begun
    call_token = bind_call(record) if record is not None else None
    try:
        result = await coro
        if still and record is not None:
            _close_paid_result(result, llm=llm, captured=captured, record=record)
        return result
    finally:
        unbind_call(call_token)
        if still:
            pop_invoke_scope()
            _release_admit(captured, flight)
        _PAID_DEPTH.reset(token)


class _PaidLlm:
    """Fallback proxy when the chat model instance cannot be patched."""

    def __init__(self, inner: Any, captured: JobBudget | None = None) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_captured", captured if captured is not None else current_budget())

    def __getattr__(self, name: str) -> Any:
        if name in _LLM_METHODS:
            orig = getattr(self._inner, name)
            return _wrap_llm_method(orig, self._inner, self._captured)
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"_inner", "_captured"}:
            object.__setattr__(self, name, value)
            return
        setattr(self._inner, name, value)

    def bind_tools(self, *args: Any, **kwargs: Any) -> Any:
        return bind_paid_llm(self._inner.bind_tools(*args, **kwargs))

    def with_config(self, *args: Any, **kwargs: Any) -> Any:
        bound = getattr(self._inner, "with_config", None)
        if bound is None:
            return self
        return bind_paid_llm(bound(*args, **kwargs))

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        return _wrap_llm_method(self._inner.invoke, self._inner, self._captured)(*args, **kwargs)


class _PaidClient:
    def __init__(self, inner: Callable[..., Any]) -> None:
        self._inner = inner
        self._captured = current_budget()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        from ecgpipeline.paid_attempt import pop_invoke_scope, push_invoke_scope

        depth = _PAID_DEPTH.get()
        token = _PAID_DEPTH.set(depth + 1)
        flight = None
        opened = False
        call_token: Any = None
        try:
            flight = _admit_call(self._captured)
            push_invoke_scope()
            opened = True
            record, call_token = _open_call()
            result = self._inner(*args, **kwargs)
            if not record.written:
                _emit_client_result(result, budget=self._captured, call_id=record.call_id)
            return result
        finally:
            unbind_call(call_token)
            if opened:
                pop_invoke_scope()
                _release_admit(self._captured, flight)
            _PAID_DEPTH.reset(token)


def _model_name(llm: Any) -> str:
    return str(
        getattr(llm, "model_name", None)
        or getattr(llm, "model", None)
        or getattr(llm, "_llm_type", None)
        or ""
    )


def _emit_sink(budget: JobBudget | None = None) -> Path | None:
    sink = current_sink()
    if sink is not None:
        return sink
    active = _resolve_budget(budget)
    return active.run_path if active is not None else None


def _emit_model_result(
    result: Any,
    *,
    model: str = "",
    budget: JobBudget | None = None,
    call_id: str | None = None,
) -> None:
    sink = _emit_sink(budget)
    if sink is None:
        return
    emit_from_response(result, model=model, run_path=sink, call_id=call_id, budget=budget)


def _emit_client_result(
    result: Any,
    *,
    budget: JobBudget | None = None,
    call_id: str | None = None,
) -> None:
    sink = _emit_sink(budget)
    if sink is None:
        return
    usd = getattr(result, "cost_usd", None)
    prompt = getattr(result, "prompt_tokens", 0)
    completion = getattr(result, "completion_tokens", 0)
    if usd is None and isinstance(result, dict):
        usd = result.get("cost_usd")
        prompt = result.get("prompt_tokens") or 0
        completion = result.get("completion_tokens") or 0
    if usd is None and not isinstance(result, dict) and not hasattr(result, "cost_usd"):
        emit_from_response(result, run_path=sink, call_id=call_id, budget=budget)
        return
    emit_usage(
        usd=None if usd is None else float(usd),
        prompt_tokens=int(prompt or 0),
        completion_tokens=int(completion or 0),
        usd_known=usd is not None,
        run_path=sink,
        call_id=call_id,
        budget=budget,
    )


def unmetered_spend(usd: float) -> dict[str, Any]:
    """Spend blob for a reported cost that has no per-call rows."""
    amount = float(usd)
    if amount <= 0:
        raise ValueError(f"unmetered charge must be positive, got {amount}")
    return {
        "usd": round(amount, 8),
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "calls": 0,
        "usd_known": True,
    }


def add_costs(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    known = bool(left.get("usd_known", True)) and bool(right.get("usd_known", True))
    usd_left = as_float(left.get("usd"))
    usd_right = as_float(right.get("usd"))
    if usd_left is None or usd_right is None:
        known = False
        usd = None if not known else 0.0
    else:
        usd = round(usd_left + usd_right, 8)
    return {
        "usd": usd,
        "prompt_tokens": int(left.get("prompt_tokens") or 0) + int(right.get("prompt_tokens") or 0),
        "completion_tokens": int(left.get("completion_tokens") or 0)
        + int(right.get("completion_tokens") or 0),
        "calls": int(left.get("calls") or 0) + int(right.get("calls") or 0),
        "usd_known": known,
    }
