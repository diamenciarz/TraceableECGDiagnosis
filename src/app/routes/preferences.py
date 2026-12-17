from fastapi import APIRouter, Body, status

from app.exceptions import log_and_raise_http
from app.models import UiPreferencesUpdate
from app.ui_preferences import (
    load_ui_preferences,
    save_ui_preferences,
)

router = APIRouter()


@router.get("/api/ui-preferences")
@router.get("/api/ui-preferences/")
def get_ui_preferences() -> dict:
    try:
        return load_ui_preferences()
    except Exception as exc:
        log_and_raise_http(
            exc=exc,
            endpoint="/api/ui-preferences",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load UI preferences: {exc}",
        )


@router.put("/api/ui-preferences")
@router.put("/api/ui-preferences/")
def put_ui_preferences(
    payload: UiPreferencesUpdate = Body(default_factory=UiPreferencesUpdate),
) -> dict:
    try:
        updates = payload.model_dump(exclude_none=True)
        updates.pop("diagnose_ontology_ratio", None)
        if "case_session_reasoning_agent" in updates:
            from app.reasoning_service import normalize_case_session_reasoning_agent

            updates["case_session_reasoning_agent"] = normalize_case_session_reasoning_agent(
                updates.get("case_session_reasoning_agent")
            )
        if "builder_context_tokens" in payload.model_fields_set:
            updates["builder_context_tokens"] = payload.builder_context_tokens
        if "reasoning_context_tokens" in payload.model_fields_set:
            updates["reasoning_context_tokens"] = payload.reasoning_context_tokens
        return save_ui_preferences(updates)
    except Exception as exc:
        log_and_raise_http(
            exc=exc,
            endpoint="/api/ui-preferences",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save UI preferences: {exc}",
        )
