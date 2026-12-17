"""Ledger of REASONING_CACHE_VERSION bumps (STA-395, shared with STA-422/423/424)."""

from __future__ import annotations

from app.reasoning_cache import REASONING_CACHE_BUMPS, REASONING_CACHE_VERSION


def test_version_is_the_highest_ledger_entry() -> None:
    assert REASONING_CACHE_VERSION == max(REASONING_CACHE_BUMPS)
    assert REASONING_CACHE_VERSION == 3


def test_each_batch_issue_is_in_exactly_one_entry_at_or_below_the_version() -> None:
    for issue in ("STA-395", "STA-422", "STA-423", "STA-424"):
        owners = [version for version, issues in REASONING_CACHE_BUMPS.items() if issue in issues]
        assert len(owners) == 1, (issue, owners)
        assert REASONING_CACHE_VERSION >= owners[0]


def test_the_batch_is_one_two_to_three_entry_and_no_lower_entry_exists_yet() -> None:
    assert sorted(REASONING_CACHE_BUMPS) == [3]
    assert REASONING_CACHE_BUMPS[3] == ("STA-395", "STA-422", "STA-423", "STA-424")
