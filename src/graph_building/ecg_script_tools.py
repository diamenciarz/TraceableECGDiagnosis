"""Knowledge Base Builder tools that save an ECG script and check it on an example recording."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain.tools import tool

from ecgpipeline.file_queue import file_access
from graph_building.GraphBuilder import GraphBuilder
from graph_building.history_wrap import (
    _failed,
    _log,
    _prepare_citations,
    _require_display_name,
    _require_name,
    _require_thoughts,
)
from symptom_detection.ecg_scripts import TOOL_DOC


_REVISE_DOC = (
    "Replace the code of an existing ECG script leaf. "
    "Same compute(ecg) contract as define_ecg_script: read the ecg_scripts skill. "
    "feature_scope is beat (one value per heartbeat) or recording (one value for the window). "
    "The tool runs the new code on the first 10 seconds of the default patient recording. "
    "A failed revision keeps the previous script and the previous node. "
    "thoughts and quote are required."
)


def make_ecg_script_tools(
    kg: GraphBuilder,
    run_path: Path | str | None,
    history: Any = None,
) -> list[Any]:
    """define_ecg_script and revise_ecg_script. history=None still requires thoughts."""

    def _restore(path: Path, previous: str | None) -> None:
        from ecgpipeline.atomic_io import replace_text

        if previous is None:
            if path.is_file():
                path.unlink()
            return
        replace_text(path, previous)

    def _commit(
        *,
        revise: bool,
        node_name: str,
        Name: str,
        feature_scope: str,
        code: str,
        description: str,
        thoughts: str,
        quote: dict | list | str,
        sources: list[str] | None,
        public_tool: str | None = None,
    ) -> str:
        from ecgpipeline.atomic_io import replace_text
        from symptom_detection import ecg_scripts
        from symptom_detection.ecg_script_sandbox import SCRIPTS_DISABLED_ERROR, scripts_enabled

        if not scripts_enabled():
            return f"Error: {SCRIPTS_DISABLED_ERROR}"
        if run_path is None:
            return "Error: this run has no folder for ECG scripts."
        err = _require_name(node_name) or _require_display_name(Name) or _require_thoughts(thoughts)
        if err:
            return err
        scope = str(feature_scope or "").strip().lower()
        if scope not in {"beat", "recording"}:
            return "Error: feature_scope must be 'beat' or 'recording'."
        code_text = str(code or "")
        if "def compute" not in code_text:
            return "Error: code must define compute(ecg)."
        try:
            ecg_scripts.validate_script_source(code_text)
        except ecg_scripts.ScriptError as exc:
            return f"Error: {exc}"
        cited, quotes, cite_err = _prepare_citations(kg, quote, sources)
        if cite_err:
            return cite_err

        path = ecg_scripts.script_path(Path(run_path), node_name)
        watched = [
            path,
            ecg_scripts.EXAMPLE_CACHE / "stamp.txt",
            ecg_scripts.EXAMPLE_CACHE / "example.pkl",
        ]
        with kg._lock:
            if kg.is_builtin_node(node_name):
                return (
                    f"Error: '{node_name}' is a builtin ECG feature. "
                    "Choose a new derived name."
                )
            add_hint = (
                "write_ecg_script with action add"
                if public_tool == "write_ecg_script"
                else "define_ecg_script"
            )
            modify_hint = (
                "write_ecg_script with action modify"
                if public_tool == "write_ecg_script"
                else "revise_ecg_script"
            )
            if revise:
                if not kg.G.has_node(node_name):
                    return f"Error: '{node_name}' does not exist. Use {add_hint}."
                kind = str(kg.G.nodes[node_name].get("type") or "")
                if kind != "ECG":
                    if public_tool == "write_ecg_script":
                        return (
                            f"Error: '{node_name}' is {kind!r}. "
                            "write_ecg_script only writes ECG script leaves."
                        )
                    return f"Error: '{node_name}' is {kind!r}. Use modify_{kind.lower()}_node."
                if not str(kg.G.nodes[node_name].get("feature_script") or "").strip():
                    return (
                        f"Error: '{node_name}' is not an ECG script. "
                        "Use modify_ecg_node for a formula."
                    )
            elif kg.G.has_node(node_name):
                if str(kg.G.nodes[node_name].get("feature_script") or "").strip():
                    return f"Error: '{node_name}' already exists. Use {modify_hint}."
                return f"Error: '{node_name}' already exists."
            with file_access(*watched):
                previous = path.read_text(encoding="utf-8") if path.is_file() else None
                path.parent.mkdir(parents=True, exist_ok=True)
                body = code_text if code_text.endswith("\n") else code_text + "\n"
                replace_text(path, body)
                try:
                    example = ecg_scripts.load_example_ecg()
                except ecg_scripts.ScriptError as exc:
                    _restore(path, previous)
                    return f"Error: {exc}"
                checked = ecg_scripts.check_script(path, example, scope)
                if not checked.ok:
                    _restore(path, previous)
                    return f"Error: example check failed.\n{checked.error}"
                if revise:
                    message = kg.revise_ecg_script_node(
                        node_name,
                        checked.datatype,
                        scope,
                        description,
                        cited,
                        quote=quotes,
                        Name=Name,
                    )
                    tool_name = public_tool or "revise_ecg_script"
                    op = "edited"
                else:
                    message = kg.define_ecg_script_node(
                        node_name,
                        checked.datatype,
                        scope,
                        description,
                        cited,
                        quote=quotes,
                        Name=Name,
                    )
                    tool_name = public_tool or "define_ecg_script"
                    op = "created"
                if _failed(message):
                    _restore(path, previous)
                    return message
                if history is not None:
                    _log(
                        history,
                        op=op,
                        node=node_name,
                        thoughts=thoughts,
                        quotes=quotes,
                        sources=cited,
                        tool=tool_name,
                        details={"kind": "ECG", "feature_scope": scope},
                    )
                return f"{message}\n{checked.summary}"

    @tool(description=TOOL_DOC)
    def define_ecg_script(
        node_id: str,
        Name: str,
        feature_scope: str,
        code: str,
        description: str,
        thoughts: str,
        quote: dict | list | str,
        sources: list[str] | None = None,
    ) -> str:
        """Define an ECG script leaf. Requires unique Name, thoughts, and a quote span."""
        return _commit(
            revise=False,
            node_name=node_id,
            Name=Name,
            feature_scope=feature_scope,
            code=code,
            description=description,
            thoughts=thoughts,
            quote=quote,
            sources=sources,
        )

    @tool(description=_REVISE_DOC)
    def revise_ecg_script(
        node_id: str,
        Name: str,
        feature_scope: str,
        code: str,
        description: str,
        thoughts: str,
        quote: dict | list | str,
        sources: list[str] | None = None,
    ) -> str:
        """Revise an ECG script leaf. A failed check keeps the previous script."""
        return _commit(
            revise=True,
            node_name=node_id,
            Name=Name,
            feature_scope=feature_scope,
            code=code,
            description=description,
            thoughts=thoughts,
            quote=quote,
            sources=sources,
        )

    @tool
    def write_ecg_script(
        action: str,
        node_id: str,
        Name: str,
        feature_scope: str,
        code: str,
        description: str,
        thoughts: str,
        quote: dict | list | str,
        sources: list[str] | None = None,
    ) -> str:
        """Write an ECG script leaf. action add defines; action modify replaces code."""
        from symptom_detection.ecg_script_sandbox import SCRIPTS_DISABLED_ERROR, scripts_enabled

        if not scripts_enabled():
            return f"Error: {SCRIPTS_DISABLED_ERROR}"
        chosen = str(action or "").strip().lower()
        if chosen not in {"add", "modify"}:
            return "Error: action must be 'add' or 'modify'."
        return _commit(
            revise=chosen == "modify",
            node_name=node_id,
            Name=Name,
            feature_scope=feature_scope,
            code=code,
            description=description,
            thoughts=thoughts,
            quote=quote,
            sources=sources,
            public_tool="write_ecg_script",
        )

    return [define_ecg_script, revise_ecg_script, write_ecg_script]
