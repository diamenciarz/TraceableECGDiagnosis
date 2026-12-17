"""STA-311 StatePanel for a mapping worker: pinned submissions, never offloaded."""

from __future__ import annotations

from typing import Any, Sequence

from langchain_core.messages import BaseMessage

from mapping.store import ExtractionStore


class MappingStatePanel:
    """Compact submissions list in the injected StatePanel slot."""

    def __init__(
        self,
        store: ExtractionStore,
        *,
        context_length: int | None = None,
    ) -> None:
        self.store = store
        self.context_length = int(context_length) if context_length else None
        self._last_prompt_tokens: int | None = None
        self._turn_hint = 0
        self.request_sizes: list[int] = []
        self.cache_logs: list[dict[str, Any]] = []

    def parts(self, messages: Sequence[BaseMessage] | None = None) -> list[str]:
        del messages
        return [self.store.pinned_text()]

    def window_numbers(self) -> tuple[int | None, int | None, bool]:
        return self._last_prompt_tokens, self.context_length, False

    def place_prefix(
        self, messages: list[BaseMessage]
    ) -> tuple[list[BaseMessage], bool]:
        return messages, False

    def reset_prefix(self, messages: Sequence[BaseMessage]) -> list[BaseMessage]:
        del messages
        return []

    def model_facing_tools(self, tools: Sequence[Any] | None) -> list[Any]:
        return list(tools or [])

    def publish_cache_log(self, payload: dict[str, Any]) -> None:
        self.cache_logs.append(dict(payload))

    def merge_request_size(self, estimates: dict[str, int]) -> None:
        total = int(estimates.get("total") or 0)
        self.request_sizes.append(total)
        self._last_prompt_tokens = total

    def set_turn_hint(self, turn: int, *, prompt_tokens: int | None = None) -> None:
        self._turn_hint = int(turn)
        if prompt_tokens is not None:
            self._last_prompt_tokens = int(prompt_tokens)


class MappingLeadStatePanel:
    """Open conflict and note counts for the lead StatePanel slot."""

    def __init__(self, session: Any, *, context_length: int | None = None) -> None:
        self.session = session
        self.context_length = int(context_length) if context_length else None
        self._last_prompt_tokens: int | None = None
        self._turn_hint = 0
        self.request_sizes: list[int] = []
        self.cache_logs: list[dict[str, Any]] = []

    def parts(self, messages: Sequence[BaseMessage] | None = None) -> list[str]:
        del messages
        return [self.session.status_text()]

    def window_numbers(self) -> tuple[int | None, int | None, bool]:
        return self._last_prompt_tokens, self.context_length, False

    def place_prefix(
        self, messages: list[BaseMessage]
    ) -> tuple[list[BaseMessage], bool]:
        return messages, False

    def reset_prefix(self, messages: Sequence[BaseMessage]) -> list[BaseMessage]:
        del messages
        return []

    def model_facing_tools(self, tools: Sequence[Any] | None) -> list[Any]:
        return list(tools or [])

    def publish_cache_log(self, payload: dict[str, Any]) -> None:
        self.cache_logs.append(dict(payload))

    def merge_request_size(self, estimates: dict[str, int]) -> None:
        total = int(estimates.get("total") or 0)
        self.request_sizes.append(total)
        self._last_prompt_tokens = total

    def set_turn_hint(self, turn: int, *, prompt_tokens: int | None = None) -> None:
        self._turn_hint = int(turn)
        if prompt_tokens is not None:
            self._last_prompt_tokens = int(prompt_tokens)


class MappingHandoff:
    def write(self) -> None:
        return


class MappingCommittedWrites:
    names: frozenset[str] = frozenset()
    stubs_in_any_clear_batch = False

    def wrap(self, request: Any, handler: Any) -> Any:
        return handler(request)

    async def awrap(self, request: Any, handler: Any) -> Any:
        return await handler(request)

    def at_clear(
        self, messages: list[BaseMessage], *, keep_pairs: int
    ) -> tuple[list[BaseMessage], list[str]]:
        del keep_pairs
        return messages, []
