"""Typed delineator refusals. Callers re-raise these; they are not per-span misses."""

from __future__ import annotations

from typing import Any


class DelineatorRefusal(Exception):
    """The requested delineator cannot run. ``status`` is ``unavailable`` or ``unverified``."""

    status = "unavailable"

    def __init__(self, reason: str, *, strategy: str = "", status: str | None = None) -> None:
        self.reason = str(reason or "").strip() or "delineator refused"
        self.strategy = str(strategy or "")
        self.status = str(status or self.status)
        super().__init__(self.reason)

    def as_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "status": self.status,
            "reason": self.reason,
        }


class DelineatorUnavailable(DelineatorRefusal):
    """Import, session, or model bytes are missing. There is no fallback delineator."""

    status = "unavailable"


class DelineatorUnverified(DelineatorRefusal):
    """The committed pin is empty or the loaded bytes do not match it."""

    status = "unverified"


class DelineatorInferenceError(Exception):
    """One span failed. The strategy is unchanged and nothing is cached for that span."""

    def __init__(self, reason: str) -> None:
        self.reason = str(reason or "").strip() or "delineation inference failed"
        super().__init__(self.reason)
