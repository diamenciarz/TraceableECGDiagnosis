"""STA-250: OpenAPI schema and route count stay identical after the router split."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.routing import APIRoute

from app.main import app

SNAPSHOT_PATH = Path(__file__).with_name("openapi_snapshot.json")
EXPECTED_ROUTE_COUNT = 164
_HTTP_METHODS = frozenset({"get", "post", "put", "patch", "delete"})


def _dump_openapi() -> str:
    return json.dumps(app.openapi(), sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def _api_route_count() -> int:
    return sum(
        1
        for route in app.routes
        if isinstance(route, APIRoute) and route.path.startswith("/api/")
    )


def _operation_count(schema: dict) -> int:
    return sum(
        1
        for item in schema["paths"].values()
        for method in item
        if method in _HTTP_METHODS
    )


def test_openapi_snapshot_is_byte_identical() -> None:
    assert _dump_openapi() == SNAPSHOT_PATH.read_text(encoding="utf-8")


def test_api_route_count_unchanged() -> None:
    schema = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    assert _api_route_count() == EXPECTED_ROUTE_COUNT
    assert _operation_count(app.openapi()) == EXPECTED_ROUTE_COUNT
    assert _operation_count(schema) == EXPECTED_ROUTE_COUNT
