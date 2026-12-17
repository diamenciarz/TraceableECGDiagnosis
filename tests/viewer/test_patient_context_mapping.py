"""The one-shot mapper is gone. The pure missing-context helper remains."""

from app.patient_context_mapping import missing_context_from_assignments


def test_map_patient_context_is_not_exported() -> None:
    import app.patient_context_mapping as mapping

    assert not hasattr(mapping, "map_patient_context")


def test_missing_context_is_true_only_when_every_named_row_is_empty() -> None:
    assert missing_context_from_assignments(None) is False
    assert missing_context_from_assignments([{"node_name": "age", "status": "not_found"}]) is True
    assert missing_context_from_assignments([{"node_name": "age", "value": 70, "status": "found"}]) is False
