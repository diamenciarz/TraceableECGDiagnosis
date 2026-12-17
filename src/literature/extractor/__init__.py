"""Literature source extractor package."""

from __future__ import annotations

from typing import Any

__all__ = ["start_extraction_run"]


def __getattr__(name: str) -> Any:
    if name == "start_extraction_run":
        from literature.extractor.runs import start_extraction_run

        return start_extraction_run
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

