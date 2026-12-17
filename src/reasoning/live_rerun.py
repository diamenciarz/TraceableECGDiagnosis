"""Seed a live rerun from the previous frozen decisions (STA-182 / U7).

The new run keeps the previous ledger rows and reasons. Code computes the math
change set, lists it for the lead, and reopens only the diagnoses the change
touches. Message history is not copied.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

from graph_building.run_state import thaw
from reasoning.freeze import load_frozen
from reasoning.preclose import STATUS_OPEN
from reasoning.rerun import diff_math_nodes, math_snapshot
from reasoning.run_scope import (
    beat_alignment,
    diagnoses_touched_by_math_diff,
    save_changes_since_last_run,
)
from reasoning.run_state import (
    EVIDENCE_STORE,
    LEDGER_ROWS_KEY,
    LEDGER_STORE,
    OVERRIDES_STORE,
    QUALIFIER_FACTS_STORE,
    ReasoningRunState,
)
from reasoning.workers import run_worker

_CLOSED = {"present", "absent", "undetermined"}
logger = logging.getLogger(__name__)


def _populated(case: Any) -> bool:
    """A case that carries math nodes. An empty first freeze (``case`` None) is not one."""
    return isinstance(case, dict) and bool(math_snapshot(case))


def usable_previous(
    previous: ReasoningRunState,
) -> tuple[ReasoningRunState, dict[str, Any], dict[str, Any] | None]:
    """The previous run's last COMPLETED state, never an empty freeze.

    Returns ``(state, frozen, case)``. The case is the completed freeze's case, else the live
    ``case`` payload. A registry peek can be stale or blank (an early freeze has ``case`` None and
    no math nodes); then the same run is read from disk and, if that is populated, used for the
    case, frozen facts and ledger alike. ``case`` is None when no copy carries math nodes: the
    caller then diffs nothing instead of treating every node as new.
    """
    frozen = load_frozen(previous)
    found = _baseline_case(previous, frozen)
    if found is not None:
        return previous, frozen, found
    try:
        stored = ReasoningRunState.load(previous.run_dir, register=False, acquire_lock=False)
    except Exception:  # noqa: BLE001 - a missing or unreadable folder just means no second copy
        logger.warning("live rerun: could not read previous run from %s", previous.run_dir, exc_info=True)
        return previous, frozen, None
    stored_frozen = load_frozen(stored)
    found = _baseline_case(stored, stored_frozen)
    if found is not None:
        return stored, stored_frozen, found
    return previous, frozen, None


def _baseline_case(candidate: ReasoningRunState, frozen: Mapping[str, Any]) -> dict[str, Any] | None:
    if _populated(frozen.get("case")):
        return frozen["case"]
    live = candidate.read().payload("case")
    return live if _populated(live) else None


def apply_live_rerun(
    state: ReasoningRunState,
    previous: ReasoningRunState,
    *,
    llm: Any,
    graph: Any = None,
    model_name: str = "",
    agent_name: str = "V8",
    recording_id: str = "",
    graph_label: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    config: Mapping[str, Any] | None = None,
    previous_run_id: str = "",
) -> dict[str, Any]:
    """Copy frozen decisions, reopen only trees touched by the math diff."""
    previous, frozen, prev_case = usable_previous(previous)
    new_case = state.read().payload("case")
    if prev_case is None:
        # No populated baseline: an empty comparison must not read as "everything is new".
        logger.warning(
            "live rerun: previous run %s has no populated case; nothing is reopened on a diff",
            previous.run_dir,
        )
        changed = []
    else:
        changed = diff_math_nodes(math_snapshot(prev_case), math_snapshot(new_case))
    if graph is None:
        # The live caller passes no graph. Without it the touches cannot walk rule to rule
        # edges, so a flip several hops under a diagnosis would be restored over by the frozen ledger.
        from reasoning.seed import load_graph_from_case

        graph, graph_err = load_graph_from_case(new_case if isinstance(new_case, dict) else {})
        if graph_err:
            logger.warning("live rerun: graph load failed, touches skip rule-to-rule edges: %s", graph_err)
    # Reopen on outcomes only; ``changed`` keeps the raw-value display diff for the changes panel.
    # Per-beat booleans compare on beats aligned by R-peak sample, not by window ordinal.
    diagnoses = list(
        diagnoses_touched_by_math_diff(
            changed,
            case=new_case,
            graph=graph,
            outcomes_only=True,
            alignment=beat_alignment(prev_case, new_case),
        )
    )
    from reasoning.mapped_context import assign_routing, mapped_context_only, rerun_extra

    extra = {"diagnoses": [], "qualifiers": [], "reasons": []}
    if mapped_context_only(new_case) or mapped_context_only(config):
        if graph is None:
            from reasoning.seed import load_graph_from_case

            graph, _err = load_graph_from_case(new_case if isinstance(new_case, dict) else {})
        evidence = frozen.get("evidence") if isinstance(frozen.get("evidence"), dict) else previous.read().payload(EVIDENCE_STORE)
        ledger = previous.read().payload(LEDGER_STORE)
        extra = rerun_extra(
            prev_case if isinstance(prev_case, dict) else {},
            new_case if isinstance(new_case, dict) else {},
            evidence=evidence if isinstance(evidence, dict) else {},
            ledger=ledger if isinstance(ledger, dict) else {},
            graph=graph,
        )
        # A changed qualifier input also reopens the Diagnosis trees that host it, not only its
        # target nodes (a Rule/Patient/ECG target is no tree), so a closed host is not skipped stale.
        from reasoning.tree_overrides import diagnoses_hosting_qualifiers

        hosts = diagnoses_hosting_qualifiers(graph, extra.get("qualifiers") or [], case=new_case)
        for name in [*(extra.get("diagnoses") or []), *hosts]:
            if name not in diagnoses:
                diagnoses.append(name)
    _restore_frozen_decisions(state, previous, frozen, skip_qualifiers=list(extra.get("qualifiers") or []))
    _open_rows(state, diagnoses)
    _close_untouched_rows(state, previous, diagnoses)
    if mapped_context_only(new_case) or mapped_context_only(config):
        current = state.read().payload("case")
        if isinstance(current, dict):
            assign_routing(current, graph, state.read().payload(LEDGER_STORE))
            from reasoning.run_state import CASE_STORE

            with state.write("reroute_items") as tx:
                tx.replace(CASE_STORE, current)
    changes = {
        "previous_run_id": str(previous_run_id or previous.run_dir.name),
        "nodes": [dict(item) for item in changed],
        "diagnoses": list(diagnoses),
    }
    if extra.get("reasons"):
        changes["reasons"] = list(extra["reasons"])
    save_changes_since_last_run(state.run_dir, changes)
    if llm is not None:
        # Qualifier facts are inputs to the trees they feed. Recompute those
        # facts before any reopened tree decides.
        for qid in extra.get("qualifiers") or []:
            from reasoning.qualifier_eval import facts_lock, load_facts, save_facts
            from reasoning.qualifier_judge import judge_qualifier

            fact = judge_qualifier(state, str(qid), llm=llm, graph=graph, agent_name=agent_name)
            with facts_lock(state):
                facts = dict(load_facts(state))
                facts[str(qid)] = fact
                save_facts(state, facts, case=state.read().payload("case"))
        _run_reopened_trees(
            state,
            diagnoses,
            llm=llm,
            graph=graph,
            model_name=model_name,
            recording_id=recording_id,
            graph_label=graph_label,
            slot_range=slot_range,
            operator_goal=operator_goal,
            agent_name=agent_name,
            config=config,
        )
    return changes


def _tree_parallelism(agent_name: str, config: Mapping[str, Any] | None, n_trees: int) -> int:
    """Concurrent reopened trees: the package's worker-pool start width, never above the tree count."""
    width = 4
    try:
        cfg = config
        if not isinstance(cfg, Mapping):
            from reasoning.turn_loop import load_package_config

            cfg = load_package_config(agent_name)
        raw = cfg.get("worker_pool") if isinstance(cfg, Mapping) else None
        if isinstance(raw, Mapping) and "start_width" in raw:
            width = int(raw["start_width"])
    except Exception:
        width = 4
    return max(1, min(width, n_trees))


def _with_tree_timeout(agent_name: str, config: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """The live caller passes no config; reopened trees still get the package's tree wall clock."""
    from reasoning.worker_lifecycle import WORKER_WALL_CLOCK_TIMEOUT_S, worker_wall_clock_timeout_s

    if worker_wall_clock_timeout_s(config) is not None:
        return config
    try:
        from reasoning.turn_loop import load_package_config

        package = load_package_config(agent_name)
        limit = worker_wall_clock_timeout_s(package if isinstance(package, Mapping) else None)
    except Exception:
        return config
    if limit is None:
        return config
    return {**dict(config or {}), WORKER_WALL_CLOCK_TIMEOUT_S: limit}


def _run_reopened_trees(state: ReasoningRunState, diagnoses: Sequence[str], **kwargs: Any) -> None:
    """Re-run the reopened trees side by side (they were one after another before).

    Trees are independent: each reads the shared case and writes only its own ledger row and
    step. The initial run also fans them out concurrently. ``run_worker`` never raises.
    """
    import contextvars
    from concurrent.futures import ThreadPoolExecutor

    wanted = [str(item) for item in diagnoses if str(item).strip()]
    if not wanted:
        return
    kwargs["config"] = _with_tree_timeout(str(kwargs.get("agent_name") or "V8"), kwargs.get("config"))
    width = _tree_parallelism(str(kwargs.get("agent_name") or "V8"), kwargs.get("config"), len(wanted))
    if width <= 1:
        for dx_id in wanted:
            run_worker(state, dx_id, **kwargs)
        return
    with ThreadPoolExecutor(max_workers=width, thread_name_prefix="live-rerun-tree") as pool:
        futures = [
            pool.submit(contextvars.copy_context().run, run_worker, state, dx_id, **kwargs)
            for dx_id in wanted
        ]
        for future in futures:
            future.result()


def _restore_frozen_decisions(
    state: ReasoningRunState,
    previous: ReasoningRunState,
    frozen: Mapping[str, Any],
    *,
    skip_qualifiers: Sequence[str] = (),
) -> None:
    ledger = previous.read().payload(LEDGER_STORE)
    facts = frozen.get("facts")
    overrides = frozen.get("overrides")
    evidence = previous.read().payload(EVIDENCE_STORE)
    with state.write("rerun_from_frozen") as tx:
        if isinstance(ledger, dict):
            tx.replace(LEDGER_STORE, thaw(ledger))
        if isinstance(facts, dict):
            current_facts = thaw(tx.current(QUALIFIER_FACTS_STORE))
            if not isinstance(current_facts, dict):
                current_facts = {"schema_version": 1, "facts": {}}
            copied = dict(facts)
            skipped = {str(item) for item in skip_qualifiers if str(item).strip()}
            if skipped:
                copied = {key: value for key, value in copied.items() if str(key) not in skipped}
            current_facts["facts"] = copied
            tx.replace(QUALIFIER_FACTS_STORE, current_facts)
        if isinstance(overrides, dict):
            tx.replace(OVERRIDES_STORE, thaw(overrides))
        if isinstance(evidence, dict):
            tx.replace(EVIDENCE_STORE, thaw(evidence))


def store_next_steps(state: ReasoningRunState, steps: Mapping[str, Any]) -> None:
    """Write agent next-step text onto the named ledger rows."""
    with state.write("patch_next_step") as tx:
        ledger = thaw(tx.current(LEDGER_STORE))
        if not isinstance(ledger, dict):
            return
        rows = ledger.get(LEDGER_ROWS_KEY)
        if not isinstance(rows, dict):
            return
        for dx_id, text in steps.items():
            name = str(dx_id or "").strip()
            row = rows.get(name)
            if not isinstance(row, dict):
                continue
            copied = dict(row)
            copied["next_step"] = str(text or "").strip()
            rows[name] = copied
        tx.replace(LEDGER_STORE, ledger)


VALUES_CHANGED_REASON = "values changed; start a new run to re-decide"


def close_touched_undetermined(
    state: ReasoningRunState,
    diagnoses: Sequence[str],
) -> list[str]:
    """Close touched rows as undetermined. They stay out of the overlay."""
    wanted = [str(name).strip() for name in diagnoses if str(name).strip()]
    if not wanted:
        return []
    with state.write("update_close_touched") as tx:
        ledger = thaw(tx.current(LEDGER_STORE))
        if not isinstance(ledger, dict):
            ledger = {"schema_version": 1, LEDGER_ROWS_KEY: {}}
        rows = ledger.get(LEDGER_ROWS_KEY)
        if not isinstance(rows, dict):
            rows = {}
            ledger[LEDGER_ROWS_KEY] = rows
        for dx_id in wanted:
            previous = rows.get(dx_id) if isinstance(rows.get(dx_id), dict) else {}
            rows[dx_id] = {
                "status": "undetermined",
                "decided_by": None,
                "evidence_ids": list((previous or {}).get("evidence_ids") or []),
                "missing_fields": list((previous or {}).get("missing_fields") or []),
                "note": VALUES_CHANGED_REASON,
                "reason": VALUES_CHANGED_REASON,
                "previous": dict(previous) if previous else None,
            }
        tx.replace(LEDGER_STORE, ledger)
    return wanted


def reopen_touched_diagnoses(
    state: ReasoningRunState,
    changed: Sequence[Mapping[str, Any]],
    *,
    graph: Any = None,
) -> list[str]:
    """Reopen only the diagnoses the math diff touches. No model call."""
    case = state.read().payload("case")
    diagnoses = diagnoses_touched_by_math_diff(list(changed), case=case, graph=graph)
    _open_rows(state, diagnoses)
    return list(diagnoses)


def _close_untouched_rows(state: ReasoningRunState, previous: ReasoningRunState, touched: Sequence[str]) -> None:
    """Give every row the final diff does not touch its previous decided row back.

    A touched diagnosis (outcome diff or ``rerun_extra``) stays open. An untouched row that is open
    here is restored from the previous ledger when that row was decided, so a 0-diff update
    reopens nothing. A previous row that was itself open stays open.
    """
    prior = previous.read().payload(LEDGER_STORE)
    prior_rows = prior.get(LEDGER_ROWS_KEY) if isinstance(prior, dict) else None
    if not isinstance(prior_rows, dict):
        return
    keep_open = {str(name).strip() for name in touched if str(name).strip()}
    with state.write("rerun_close_untouched") as tx:
        ledger = thaw(tx.current(LEDGER_STORE))
        rows = ledger.get(LEDGER_ROWS_KEY) if isinstance(ledger, dict) else None
        if not isinstance(rows, dict):
            return
        changed = False
        for dx_id, row in list(rows.items()):
            if dx_id in keep_open or not isinstance(row, dict) or str(row.get("status") or STATUS_OPEN) != STATUS_OPEN:
                continue
            old = prior_rows.get(dx_id)
            if isinstance(old, dict) and str(old.get("status") or STATUS_OPEN) in _CLOSED:
                rows[dx_id] = thaw(old)
                changed = True
        if changed:
            tx.replace(LEDGER_STORE, ledger)


def _open_rows(state: ReasoningRunState, diagnoses: Sequence[str]) -> None:
    wanted = {str(name).strip() for name in diagnoses if str(name).strip()}
    if not wanted:
        return
    with state.write("rerun_open_touched") as tx:
        ledger = thaw(tx.current(LEDGER_STORE))
        if not isinstance(ledger, dict):
            ledger = {"schema_version": 1, LEDGER_ROWS_KEY: {}}
        rows = ledger.get(LEDGER_ROWS_KEY)
        if not isinstance(rows, dict):
            rows = {}
            ledger[LEDGER_ROWS_KEY] = rows
        for dx_id in wanted:
            previous = rows.get(dx_id) if isinstance(rows.get(dx_id), dict) else {}
            rows[dx_id] = {
                "status": STATUS_OPEN,
                "decided_by": None,
                "evidence_ids": [],
                "missing_fields": list((previous or {}).get("missing_fields") or []),
                "note": "",
                "previous": dict(previous) if previous else None,
            }
        tx.replace(LEDGER_STORE, ledger)


__all__ = [
    "VALUES_CHANGED_REASON",
    "apply_live_rerun",
    "close_touched_undetermined",
    "reopen_touched_diagnoses",
    "store_next_steps",
]
