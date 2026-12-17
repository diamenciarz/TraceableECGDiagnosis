from app.signal_service import evaluation_stale_fields


def test_evaluate_payload_keeps_ontology_stale_wire_name():
    assert evaluation_stale_fields(True) == {"kb_stale": True, "ontology_stale": True}
    assert evaluation_stale_fields(False) == {"kb_stale": False, "ontology_stale": False}
