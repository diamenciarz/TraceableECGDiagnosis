"""Opaque case ids for model-visible V6 text (STA-280).

Signal ids look like ``kind:group/name``. Dataset and record names can name the
diagnosis, so V6 shows a stable ``case-<hash>`` instead. The real id stays on
the case store and in ``case_id.json`` for the UI and logs.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

NEUTRAL_CASE_ID_FLAG = "neutral_case_id"
CASE_ID_FILENAME = "case_id.json"
_MIN_TOKEN = 4


def flag_on(config: Mapping[str, Any] | None) -> bool:
    return bool(isinstance(config, dict) and config.get(NEUTRAL_CASE_ID_FLAG))


def opaque_case_id(run_dir: Path | str, signal_id: str) -> str:
    """Stable within one run directory; different for two signal ids."""
    payload = f"{Path(run_dir).resolve()}\0{signal_id}".encode("utf-8")
    return "case-" + hashlib.sha256(payload).hexdigest()[:12]


def identity_tokens(signal_id: str) -> list[str]:
    """Longest-first group/name pieces that would leak a diagnosis from a signal id."""
    text = str(signal_id or "").strip()
    if not text:
        return []
    seen: set[str] = set()
    tokens: list[str] = []

    def add(raw: str) -> None:
        token = str(raw or "").strip()
        if len(token) < _MIN_TOKEN or token in seen:
            return
        seen.add(token)
        tokens.append(token)

    add(text)
    rest = text.split(":", 1)[1] if ":" in text else text
    rest = rest.replace("\\", "/")
    add(rest)
    parts = [item for item in rest.split("/") if item]
    if len(parts) >= 2:
        add("/".join(parts[:2]))
        add(parts[0])
        add(parts[-1])
        stem = Path(parts[-1]).stem
        if stem != parts[-1]:
            add(stem)
    else:
        for item in parts:
            add(item)
    tokens.sort(key=len, reverse=True)
    return tokens


def recording_block(case: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(case, Mapping):
        return {}
    block = case.get("recording")
    return dict(block) if isinstance(block, Mapping) else {}


def case_id_of(case: Mapping[str, Any] | None) -> str:
    return str(recording_block(case).get("case_id") or "").strip()


def signal_id_of(case: Mapping[str, Any] | None, recording_id: str = "") -> str:
    recording = recording_block(case)
    return str(
        recording.get("signal_id")
        or (case or {}).get("signal_id")
        or recording_id
        or ""
    ).strip()


def redact_identity(text: str, signal_id: str, case_id: str) -> str:
    if not text or not case_id or not signal_id:
        return text
    out = str(text)
    for token in identity_tokens(signal_id):
        if not token or token not in out:
            continue
        out = re.sub(
            rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])",
            case_id,
            out,
        )
    return out


def redact_model_text(text: str, case: Mapping[str, Any] | None) -> str:
    case_id = case_id_of(case)
    if not case_id:
        return text
    return redact_identity(text, signal_id_of(case), case_id)


def model_visible_recording_id(case: Mapping[str, Any] | None, recording_id: str = "") -> str:
    case_id = case_id_of(case)
    if case_id:
        return case_id
    return str(recording_id or signal_id_of(case) or "").strip()


def model_visible_graph_label(case: Mapping[str, Any] | None, graph_label: str = "") -> str:
    graph_meta = (case or {}).get("graph") if isinstance(case, Mapping) else {}
    path = ""
    if isinstance(graph_meta, Mapping):
        path = str(graph_meta.get("path") or "")
    text = str(graph_label or path or "")
    case_id = case_id_of(case)
    if not case_id:
        return text
    return redact_identity(text, signal_id_of(case), case_id)


def persist_case_id_map(run_dir: Path | str, signal_id: str, case_id: str) -> Path:
    path = Path(run_dir) / CASE_ID_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"signal_id": signal_id, "case_id": case_id}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def load_case_id_map(run_dir: Path | str) -> dict[str, str] | None:
    path = Path(run_dir) / CASE_ID_FILENAME
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    case_id = str(payload.get("case_id") or "").strip()
    signal_id = str(payload.get("signal_id") or "").strip()
    if not case_id:
        return None
    return {"signal_id": signal_id, "case_id": case_id}


def assign_neutral_case_id(run_dir: Path | str, signal_id: str) -> str:
    """Hash, persist the mapping, and return the opaque id. Empty if no signal id."""
    sid = str(signal_id or "").strip()
    if not sid:
        return ""
    existing = load_case_id_map(run_dir)
    if existing and existing.get("signal_id") == sid and existing.get("case_id"):
        return existing["case_id"]
    case_id = opaque_case_id(run_dir, sid)
    persist_case_id_map(run_dir, sid, case_id)
    return case_id


def attach_case_id(case: Mapping[str, Any] | dict[str, Any], case_id: str) -> dict[str, Any]:
    """Copy ``case`` with ``recording.case_id`` set. Real ``signal_id`` is unchanged."""
    ident = str(case_id or "").strip()
    out = dict(case) if isinstance(case, Mapping) else {}
    if not ident:
        return out
    raw = out.get("recording")
    recording = dict(raw) if isinstance(raw, Mapping) else {}
    recording["case_id"] = ident
    out["recording"] = recording
    return out


def ensure_neutral_case_id(
    state: Any,
    config: Mapping[str, Any] | None,
    recording_id: str = "",
) -> str:
    """Write ``recording.case_id`` when the V6 flag is on. Idempotent. No-op for V5."""
    from reasoning.run_state import CASE_STORE

    case = state.read().payload(CASE_STORE)
    current = case_id_of(case)
    if current:
        persist_case_id_map(state.run_dir, signal_id_of(case, recording_id), current)
        return current
    if not flag_on(config):
        return ""
    sid = signal_id_of(case, recording_id)
    case_id = assign_neutral_case_id(state.run_dir, sid)
    if not case_id:
        return ""
    with state.write("case_id") as tx:
        stored = tx.current(CASE_STORE)
        # Committed stores are MappingProxyType, not dict. Treating them as
        # empty wiped graph_path and candidates on V6/V7 (STA-344).
        body = stored if isinstance(stored, Mapping) else {}
        tx.replace(CASE_STORE, attach_case_id(body, case_id))
    return case_id


def wrap_tools_redact_identity(
    tools: Sequence[Any],
    case_of: Callable[[], Mapping[str, Any] | None],
) -> list[Any]:
    """Redact identity tokens in every tool string the model sees."""
    wrapped: list[Any] = []
    for item in tools:
        wrapped.append(_wrap_one_tool(item, case_of))
    return wrapped


def _wrap_one_tool(tool: Any, case_of: Callable[[], Mapping[str, Any] | None]) -> Any:
    func = getattr(tool, "func", None)
    if not callable(func) or getattr(func, "_sta280_wrapped", False):
        return tool

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        result = func(*args, **kwargs)
        if not isinstance(result, str):
            return result
        try:
            case = case_of()
        except Exception:
            return result
        return redact_model_text(result, case)

    wrapped._sta280_wrapped = True  # type: ignore[attr-defined]
    try:
        tool.func = wrapped
    except Exception:
        pass
    return tool
