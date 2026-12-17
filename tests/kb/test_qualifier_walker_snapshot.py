"""STA-257: walker output over all Qualifiers of one committed KB matches master."""

from __future__ import annotations

import json

from tests.kb.walker_snapshot import SNAPSHOT_PATH, load_committed_kb, walker_output


def test_qualifier_walker_matches_master_snapshot():
    expected = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    actual = walker_output(load_committed_kb())
    assert actual == expected
    assert expected["qualifier_ids"], "committed KB must contain Qualifier nodes"
