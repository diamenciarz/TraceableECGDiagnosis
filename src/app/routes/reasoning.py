from fastapi import APIRouter, Body

router = APIRouter()


@router.get("/api/reasoning/agents")
def reasoning_agents(
    recording_id: str = "",
    graph: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    preview: bool = True,
) -> dict:
    from app.reasoning_service import list_reasoning_agents as list_reasoning_run_agents

    return list_reasoning_run_agents(
        recording_id=recording_id,
        graph=graph,
        slot_range=slot_range,
        operator_goal=operator_goal,
        preview=preview,
    )


@router.get("/api/reasoning/runs")
def reasoning_runs() -> dict:
    from app.reasoning_service import list_reasoning_runs

    return list_reasoning_runs()


@router.get("/api/reasoning/runs/latest")
def reasoning_run_latest(graph_path: str = "", recording_id: str = "") -> dict | None:
    from app.reasoning_service import latest_reasoning_run

    return latest_reasoning_run(graph_path=graph_path, recording_id=recording_id)


@router.post("/api/reasoning/runs")
def reasoning_start(payload: dict = Body(...)) -> dict:
    from app.reasoning_service import start_reasoning_run
    from app.mapping_service import artifact_for_signal
    from symptom_detection.cache_input_versions import patient_id_from_signal

    recording_id = str(payload.get("recording_id") or "")
    patient_id = str(
        payload.get("patient_id") or payload.get("dataset") or patient_id_from_signal(recording_id) or ""
    )
    return start_reasoning_run(
        agent=str(payload.get("agent") or ""),
        graph_run_key=str(payload.get("graph_run_key") or ""),
        kind=str(payload.get("kind") or ""),
        dataset=str(payload.get("dataset") or ""),
        name=str(payload.get("name") or ""),
        recording_id=recording_id,
        graph_path=str(payload.get("graph_path") or ""),
        slot_range=str(payload.get("slot_range") or ""),
        operator_goal=str(payload.get("operator_goal") or payload.get("prompt") or ""),
        mapping_bundle=artifact_for_signal(
            recording_id,
            patient_id=patient_id,
            graph_path=str(payload.get("graph_path") or ""),
        ),
        cost_limit_usd=payload.get("cost_limit_usd"),
    )


@router.post("/api/reasoning/runs/{run_id:path}/continue")
def reasoning_continue(run_id: str, payload: dict | None = Body(default=None)) -> dict:
    from app.reasoning_service import continue_reasoning_run

    body = payload or {}
    return continue_reasoning_run(
        run_id,
        agent=str(body.get("agent") or ""),
        operator_goal=str(body.get("operator_goal") or body.get("prompt") or ""),
    )


@router.get("/api/reasoning/runs/{run_id:path}/agent")
def reasoning_run_agent(run_id: str) -> dict:
    from app.reasoning_service import reasoning_agent_docs_for_run

    return reasoning_agent_docs_for_run(run_id)


@router.get("/api/reasoning/runs/{run_id:path}")
def reasoning_run(run_id: str) -> dict:
    from app.reasoning_service import reasoning_run_status

    return reasoning_run_status(run_id)


@router.post("/api/reasoning/runs/{run_id:path}/stop")
def reasoning_stop(run_id: str, payload: dict | None = Body(default=None)) -> dict:
    from app.reasoning_service import stop_reasoning_run

    body = payload or {}
    return stop_reasoning_run(run_id, str(body.get("mode") or "end_of_turn"))


@router.get("/api/reasoning/history")
def reasoning_history_window(
    path: str,
    checkpoint: int = 0,
    from_turn: int = 0,
    to_turn: int = 100,
) -> dict:
    from app.reasoning_service import reasoning_history

    return reasoning_history(path, checkpoint, from_turn, to_turn)


@router.get("/api/reasoning/turn-context")
def reasoning_turn_context_view(path: str, checkpoint: int = 0, turn: int = 0) -> dict:
    from app.reasoning_service import reasoning_turn_context

    return reasoning_turn_context(path, checkpoint, turn)


@router.get("/api/reasoning/memory")
def reasoning_memory_view(path: str) -> dict:
    from app.reasoning_service import reasoning_memory

    return reasoning_memory(path)


@router.get("/api/reasoning/coverage")
def reasoning_coverage_view(path: str) -> dict:
    from app.reasoning_service import reasoning_coverage

    return reasoning_coverage(path)


@router.get("/api/reasoning/decision-changes")
def reasoning_decision_changes_view(path: str) -> dict:
    from app.reasoning_service import reasoning_decision_changes

    return reasoning_decision_changes(path)


@router.get("/api/reasoning/case")
def reasoning_case_view(path: str) -> dict:
    from app.reasoning_service import reasoning_case

    return reasoning_case(path)


@router.get("/api/reasoning/report")
def reasoning_report_view(path: str) -> dict:
    from app.reasoning_service import reasoning_report

    return reasoning_report(path)


@router.get("/api/reasoning/workers")
def reasoning_workers_view(path: str) -> dict:
    from app.reasoning_service import reasoning_workers

    return reasoning_workers(path)
