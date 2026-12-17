"""Signal id parse and format (kernel). Kinds: uploaded, builtin, dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

KINDS = ("uploaded", "builtin", "dataset")
SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9._-]+$")
_RESERVED_COMPONENTS = {".", ".."}


@dataclass(frozen=True)
class SignalId:
    kind: str
    group: str
    name: str

    def __str__(self) -> str:
        return f"{self.kind}:{self.group}/{self.name}"


def is_safe_component(value: str) -> bool:
    """Same safe-name rule the catalog uses: ``[A-Za-z0-9._-]+``, not ``.`` or ``..``."""
    return bool(SAFE_COMPONENT.fullmatch(value)) and value not in _RESERVED_COMPONENTS


def parse_signal_id(raw: str) -> SignalId:
    """Parse ``<kind>:<group>/<name>``. Raises ``ValueError`` on bad input."""
    text = str(raw)
    if ":" not in text:
        raise ValueError(f"Invalid signal_id '{raw}'")
    kind, rest = text.split(":", 1)
    if kind not in KINDS:
        raise ValueError(f"Unsupported signal source '{kind}'")
    parts = rest.replace("\\", "/").strip("/").split("/")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Invalid signal_id '{raw}'")
    group, name = parts
    name = Path(name).stem
    if not is_safe_component(group):
        raise ValueError(f"Invalid dataset '{group}'")
    if not is_safe_component(name):
        raise ValueError(f"Invalid name '{name}'")
    return SignalId(kind=kind, group=group, name=name)
