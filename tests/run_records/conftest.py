"""Keep UI hooks from leaking between run-record tests."""

from __future__ import annotations

import pytest

from run_records import set_progress_hooks


@pytest.fixture(autouse=True)
def _reset_progress_hooks():
    set_progress_hooks(None)
    yield
    set_progress_hooks(None)
