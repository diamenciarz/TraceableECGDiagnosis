"""SignalSource protocol and the loaded-signal / context types (kernel)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from ecgpipeline.signal_ids import SignalId

if TYPE_CHECKING:
    import numpy as np


class Unknown:
    """Sentinel for a missing metadata cell. Never replaced by a default."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "UNKNOWN"

    def __bool__(self) -> bool:
        return False


UNKNOWN = Unknown()


@dataclass(frozen=True)
class LoadedSignal:
    samples: np.ndarray
    fs: float
    channels: tuple[str, ...]
    n_samples: int
    content_hash: str


@dataclass(frozen=True)
class SignalContext:
    text: str | Unknown
    editable: bool


class SignalSource(Protocol):
    kind: str

    def load(self, sid: SignalId) -> LoadedSignal: ...

    def context(self, sid: SignalId) -> SignalContext: ...

    def content_hash(self, sid: SignalId) -> str: ...


def reasoning_context_text(context: SignalContext) -> str:
    """Text given to reasoning: the context file as written, or nothing."""
    if context.text is UNKNOWN:
        return ""
    return str(context.text)
