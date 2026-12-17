"""Unit tests for the shared kernel tool-contract wrapper (STA-313)."""

from __future__ import annotations

from langchain_core.tools import tool

from agent_harness.tool_contracts import (
    ToolContract,
    ToolContractSpec,
    ToolOverride,
    tool_json_schema,
)


def _echo_tool():
    @tool("echo")
    def echo(text: str) -> str:
        """Echo one string."""
        return f"got {text}"

    return echo


def test_unknown_argument_returns_error_and_does_not_run() -> None:
    ran: list[str] = []

    @tool("echo")
    def echo(text: str) -> str:
        """Echo one string."""
        ran.append(text)
        return f"got {text}"

    ToolContract.apply([echo], ToolContractSpec())
    result = echo.invoke({"text": "hi", "bogus": 1})
    assert isinstance(result, str)
    assert result.startswith("Error:")
    assert "bogus" in result
    assert "text" in result
    assert ran == []


def test_known_arguments_still_run() -> None:
    echo = _echo_tool()
    ToolContract.apply([echo], ToolContractSpec())
    assert echo.invoke({"text": "hi"}) == "got hi"


def test_schema_override_and_strict_additional_properties() -> None:
    echo = _echo_tool()
    schema = {
        "type": "object",
        "properties": {"text": {"type": "string", "description": "The text."}},
        "required": ["text"],
        "additionalProperties": False,
    }
    ToolContract.apply(
        [echo],
        ToolContractSpec(
            tools={"echo": ToolOverride(schema=schema, description="Echo one string.")}
        ),
    )
    assert echo.description == "Echo one string."
    assert echo.args_schema is schema
    dumped = tool_json_schema(echo)
    assert dumped.get("additionalProperties") is False
    assert dumped is schema


def test_empty_spec_makes_existing_schema_strict() -> None:
    echo = _echo_tool()
    ToolContract.apply([echo], ToolContractSpec())
    schema = tool_json_schema(echo)
    assert isinstance(schema, dict)
    assert schema.get("additionalProperties") is False


def test_deferred_extras_are_not_refused_immediately() -> None:
    ran: list[object] = []

    @tool("propose_tree")
    def propose_tree(label: str, findings: list | None = None) -> str:
        """Write a tree."""
        ran.append(findings)
        return "ok"

    schema = {
        "type": "object",
        "properties": {"label": {"type": "string"}},
        "additionalProperties": False,
    }
    ToolContract.apply(
        [propose_tree],
        ToolContractSpec(
            tools={
                "propose_tree": ToolOverride(
                    schema=schema,
                    deferred_extras=frozenset({"findings"}),
                )
            }
        ),
    )
    assert propose_tree.invoke({"label": "n1", "findings": ["f1"]}) == "ok"
    assert ran == [["f1"]]
    refused = propose_tree.invoke({"label": "n1", "bogus": True})
    assert isinstance(refused, str)
    assert refused.startswith("Error:")
    assert "bogus" in refused


def test_argument_type_error_becomes_error_string() -> None:
    @tool("echo")
    def echo(text: str) -> str:
        """Echo one string."""
        return text

    schema = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "count": {"type": "integer"},
        },
        "additionalProperties": False,
    }
    ToolContract.apply(
        [echo],
        ToolContractSpec(tools={"echo": ToolOverride(schema=schema)}),
    )
    result = echo.invoke({"text": "hi", "count": 2})
    assert isinstance(result, str)
    assert result.startswith("Error:")
    assert "Accepted:" in result


def test_non_argument_type_error_is_reraised() -> None:
    @tool("echo")
    def echo(text: str) -> str:
        """Echo one string."""
        raise TypeError("not a duck")

    ToolContract.apply([echo], ToolContractSpec())
    try:
        echo.invoke({"text": "hi"})
    except TypeError as exc:
        assert "not a duck" in str(exc)
    else:
        raise AssertionError("expected TypeError")


def test_apply_is_idempotent() -> None:
    echo = _echo_tool()
    spec = ToolContractSpec()
    ToolContract.apply([echo], spec)
    first = echo.func
    ToolContract.apply([echo], spec)
    assert echo.func is first
    assert echo.invoke({"text": "hi"}) == "got hi"


def test_owner_hints_come_from_spec() -> None:
    @tool("alpha")
    def alpha(x: str) -> str:
        """Alpha."""
        return x

    spec = ToolContractSpec(
        tools={
            "alpha": ToolOverride(
                schema={
                    "type": "object",
                    "properties": {"x": {"type": "string"}},
                    "additionalProperties": False,
                }
            ),
            "beta": ToolOverride(
                schema={
                    "type": "object",
                    "properties": {"y": {"type": "string"}},
                    "additionalProperties": False,
                }
            ),
        }
    )
    ToolContract.apply([alpha], spec)
    result = alpha.invoke({"x": "ok", "y": "nope"})
    assert isinstance(result, str)
    assert result.startswith("Error:")
    assert "y belongs to beta" in result
