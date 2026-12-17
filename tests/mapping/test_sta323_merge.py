"""STA-323: code merge with span dedupe, clears, conflicts, and candidate-set hash."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.patient_assignment_cache import quote_lookup_from_assignments, values_from_assignments
from mapping.cache import document_sha256
from mapping.merge import (
    MergeResult,
    STATUS_CLEAR,
    STATUS_CONFLICT,
    STATUS_NO_VALUE,
    assignment_cache_payload,
    candidate_set_hash,
    merge_worker_results,
    needs_lead,
)
from mapping.pipeline import run_mapping
from mapping.types import DocumentResult, STATUS_READ
from reasoning.harness import ScriptedChatModel, ai_stop

TROPONIN_NODE_ID = "stable_or_falling_troponin_after_prior_mi"
TROPONIN_SUBJECT_KEY = "troponin_elevated_stable_or_falling_after_prior_mi"
TROPONIN_QUOTE = "Troponin is stable after the prior infarct."


def _bool_node(**overrides: Any) -> dict[str, Any]:
    row = {
        "node_name": "has_diabetes",
        "label": "Diabetes",
        "datatype": "bool",
        "subject_key": "has_diabetes",
        "description": "",
        "unit": "",
    }
    row.update(overrides)
    return row


def _troponin_node() -> dict[str, Any]:
    return {
        "node_name": TROPONIN_NODE_ID,
        "label": "Stable or falling troponin after prior MI",
        "datatype": "bool",
        "subject_key": TROPONIN_SUBJECT_KEY,
        "description": "",
        "unit": "",
    }


def _doc(name: str, text: str, link: str | None = None) -> dict[str, Any]:
    return {"name": name, "link": link or name, "text": text}


def _span(doc_id: str, start: int, end: int) -> dict[str, Any]:
    return {"doc_id": doc_id, "start": start, "end": end}


def _candidate(
    *,
    subject_key: str,
    node_name: str,
    value: Any,
    polarity: str,
    quotes: list[str],
    spans: list[dict[str, Any]],
    measured_date: str = "",
    unit: str = "",
) -> dict[str, Any]:
    row = {
        "subject_key": subject_key,
        "node_name": node_name,
        "label": node_name,
        "value": value,
        "polarity": polarity,
        "quotes": quotes,
        "spans": spans,
    }
    if measured_date:
        row["measured_date"] = measured_date
    if unit:
        row["unit"] = unit
    return row


def _result(
    document: dict[str, Any],
    *,
    candidates: list[dict[str, Any]] | None = None,
    notes: list[dict[str, Any]] | None = None,
) -> DocumentResult:
    return DocumentResult(
        document_id=document["link"],
        document_name=document["name"],
        status=STATUS_READ,
        candidates=list(candidates or []),
        notes=list(notes or []),
    )


def _span_key(span: dict[str, Any]) -> tuple[str, int, int]:
    return (str(span["doc_id"]), int(span["start"]), int(span["end"]))


def test_duplicate_spans_across_documents_merge_into_one_candidate() -> None:
    quote = "Age 64 years."
    doc_a = _doc("a", f"{quote} rest")
    doc_b = _doc("b", f"prefix {quote}")
    span_a = _span("a", 0, len(quote))
    span_b = _span("b", 7, 7 + len(quote))
    merged = merge_worker_results(
        [
            _result(
                doc_a,
                candidates=[
                    _candidate(
                        subject_key="age",
                        node_name="age",
                        value=64,
                        polarity="asserted",
                        quotes=[quote],
                        spans=[span_a],
                    )
                ],
            ),
            _result(
                doc_b,
                candidates=[
                    _candidate(
                        subject_key="age",
                        node_name="age",
                        value=64,
                        polarity="asserted",
                        quotes=[quote],
                        spans=[span_b],
                    )
                ],
            ),
        ],
        [_bool_node(node_name="age", subject_key="age", label="Age", datatype="number")],
        documents=[doc_a, doc_b],
    )
    age_row = next(row for row in merged.assignments if row["subject_key"] == "age")
    assert age_row["status"] == STATUS_CLEAR
    assert age_row["value"] == 64
    assert len(age_row["spans"]) == 2
    assert {_span_key(s) for s in age_row["spans"]} == {("a", 0, len(quote)), ("b", 7, 7 + len(quote))}


def test_same_document_disagreement_reaches_lead_as_conflict() -> None:
    doc = _doc("note", "two readings")
    merged = merge_worker_results(
        [
            _result(
                doc,
                candidates=[
                    _candidate(
                        subject_key=TROPONIN_SUBJECT_KEY,
                        node_name=TROPONIN_NODE_ID,
                        value=True,
                        polarity="asserted",
                        quotes=["first"],
                        spans=[_span("note", 0, 5)],
                    ),
                    _candidate(
                        subject_key=TROPONIN_SUBJECT_KEY,
                        node_name=TROPONIN_NODE_ID,
                        value=False,
                        polarity="asserted",
                        quotes=["second"],
                        spans=[_span("note", 6, 12)],
                    ),
                ],
            )
        ],
        [_troponin_node()],
        documents=[doc],
    )
    assert needs_lead(merged)
    assert merged.conflicts[0]["subject_key"] == TROPONIN_SUBJECT_KEY
    assert merged.conflicts[0]["node_name"] == TROPONIN_NODE_ID
    assert len(merged.conflicts[0]["candidates"]) == 2
    row = next(item for item in merged.assignments if item["subject_key"] == TROPONIN_SUBJECT_KEY)
    assert row["status"] == STATUS_CONFLICT


def test_agreeing_sources_clear_and_polarity_rules() -> None:
    doc = _doc("note", "text")
    nodes = [
        _bool_node(),
        _bool_node(node_name="smokes", subject_key="smokes", label="Smoking"),
        _bool_node(node_name="hypertension", subject_key="hypertension", label="HTN"),
    ]
    merged = merge_worker_results(
        [
            _result(
                doc,
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        node_name="has_diabetes",
                        value=True,
                        polarity="asserted",
                        quotes=["has diabetes"],
                        spans=[_span("note", 0, 12)],
                    ),
                    _candidate(
                        subject_key="smokes",
                        node_name="smokes",
                        value=True,
                        polarity="not_mentioned",
                        quotes=["silent on smoking"],
                        spans=[_span("note", 13, 30)],
                    ),
                    _candidate(
                        subject_key="hypertension",
                        node_name="hypertension",
                        value=True,
                        polarity="explicitly_negative",
                        quotes=["denies HTN"],
                        spans=[_span("note", 31, 40)],
                    ),
                    _candidate(
                        subject_key="hypertension",
                        node_name="hypertension",
                        value=True,
                        polarity="asserted",
                        quotes=["has HTN"],
                        spans=[_span("note", 41, 47)],
                    ),
                ],
            ),
        ],
        nodes,
        documents=[doc],
    )
    by_key = {row["subject_key"]: row for row in merged.assignments}
    assert by_key["has_diabetes"]["status"] == STATUS_CLEAR
    assert by_key["smokes"]["status"] == STATUS_NO_VALUE
    assert by_key["smokes"]["value"] is None
    assert by_key["hypertension"]["status"] == STATUS_CONFLICT
    assert merged.conflicts[0]["subject_key"] == "hypertension"


def test_clear_uses_asserted_not_not_mentioned_when_fold_order_puts_silent_first() -> None:
    doc = _doc("note", "silent on smoking. Patient has diabetes.")
    merged = merge_worker_results(
        [
            _result(
                doc,
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        node_name="has_diabetes",
                        value=True,
                        polarity="not_mentioned",
                        quotes=["silent on smoking"],
                        spans=[_span("note", 0, 18)],
                    ),
                    _candidate(
                        subject_key="has_diabetes",
                        node_name="has_diabetes",
                        value=True,
                        polarity="asserted",
                        quotes=["Patient has diabetes."],
                        spans=[_span("note", 20, 42)],
                    ),
                ],
            )
        ],
        [_bool_node()],
        documents=[doc],
    )
    row = next(item for item in merged.assignments if item["subject_key"] == "has_diabetes")
    assert row["status"] == STATUS_CLEAR
    assert row["value"] is True
    assert row["quotes"] == ["Patient has diabetes."]


def test_only_not_mentioned_candidates_leave_node_without_value() -> None:
    doc = _doc("note", "No mention of diabetes here.")
    merged = merge_worker_results(
        [
            _result(
                doc,
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        node_name="has_diabetes",
                        value=True,
                        polarity="not_mentioned",
                        quotes=["No mention of diabetes here."],
                        spans=[_span("note", 0, 28)],
                    )
                ],
            )
        ],
        [_bool_node()],
        documents=[doc],
    )
    row = next(item for item in merged.assignments if item["subject_key"] == "has_diabetes")
    assert row["status"] == STATUS_NO_VALUE
    assert row["value"] is None


def test_same_value_on_two_dates_stays_two_candidates_clear_and_hash_tracks_dates() -> None:
    doc = _doc("note", "troponin high on two dates")
    quote_a = "troponin elevated 2020-01-01"
    quote_b = "troponin elevated 2020-02-01"
    candidates = [
        _candidate(
            subject_key=TROPONIN_SUBJECT_KEY,
            node_name=TROPONIN_NODE_ID,
            value=True,
            polarity="asserted",
            quotes=[quote_a],
            spans=[_span("note", 0, len(quote_a))],
            measured_date="2020-01-01",
        ),
        _candidate(
            subject_key=TROPONIN_SUBJECT_KEY,
            node_name=TROPONIN_NODE_ID,
            value=True,
            polarity="asserted",
            quotes=[quote_b],
            spans=[_span("note", len(quote_a) + 1, len(quote_a) + 1 + len(quote_b))],
            measured_date="2020-02-01",
        ),
    ]
    merged = merge_worker_results(
        [_result(doc, candidates=candidates)],
        [_troponin_node()],
        documents=[doc],
    )
    row = next(item for item in merged.assignments if item["subject_key"] == TROPONIN_SUBJECT_KEY)
    assert row["status"] == STATUS_CLEAR
    assert row["value"] is True
    assert merged.conflicts == []
    assert sorted(row["quotes"]) == sorted([quote_a, quote_b])
    doc_hashes = {"note": document_sha256(doc["text"])}
    one_date_hash = candidate_set_hash(TROPONIN_SUBJECT_KEY, [candidates[0]], doc_hashes)
    both_dates_hash = merged.candidate_set_hashes[TROPONIN_SUBJECT_KEY]
    assert one_date_hash != both_dates_hash
    shifted = [
        {**candidates[0], "measured_date": "2020-03-01"},
        candidates[1],
    ]
    assert candidate_set_hash(TROPONIN_SUBJECT_KEY, shifted, doc_hashes) != both_dates_hash


def test_candidate_set_hash_is_order_independent() -> None:
    doc_a = _doc("a", "alpha")
    doc_b = _doc("b", "beta")
    nodes = [_bool_node()]
    cand = _candidate(
        subject_key="has_diabetes",
        node_name="has_diabetes",
        value=True,
        polarity="asserted",
        quotes=["alpha"],
        spans=[_span("a", 0, 5)],
    )
    cand_b = _candidate(
        subject_key="has_diabetes",
        node_name="has_diabetes",
        value=True,
        polarity="asserted",
        quotes=["beta"],
        spans=[_span("b", 0, 4)],
    )
    first = merge_worker_results(
        [_result(doc_a, candidates=[cand]), _result(doc_b, candidates=[cand_b])],
        nodes,
        documents=[doc_a, doc_b],
    )
    second = merge_worker_results(
        [_result(doc_b, candidates=[cand_b]), _result(doc_a, candidates=[cand])],
        nodes,
        documents=[doc_b, doc_a],
    )
    assert first.candidate_set_hashes["has_diabetes"] == second.candidate_set_hashes["has_diabetes"]


def test_candidate_set_hash_ignores_prompt_and_model_metadata() -> None:
    doc = _doc("note", TROPONIN_QUOTE)
    nodes = [_troponin_node()]
    spans = [_span("note", 0, len(TROPONIN_QUOTE))]
    base = _result(
        doc,
        candidates=[
            _candidate(
                subject_key=TROPONIN_SUBJECT_KEY,
                node_name=TROPONIN_NODE_ID,
                value=True,
                polarity="asserted",
                quotes=[TROPONIN_QUOTE],
                spans=spans,
            )
        ],
    )
    tagged = DocumentResult(
        document_id=base.document_id,
        document_name=base.document_name,
        status=STATUS_READ,
        candidates=base.candidates,
        cache_key="other-model",
        pinned_text="prompt-version-should-not-matter",
    )
    hashes = merge_worker_results([base], nodes, documents=[doc]).candidate_set_hashes
    tagged_hashes = merge_worker_results([tagged], nodes, documents=[doc]).candidate_set_hashes
    assert hashes[TROPONIN_SUBJECT_KEY] == tagged_hashes[TROPONIN_SUBJECT_KEY]


def test_candidate_set_hash_changes_when_contents_change() -> None:
    doc = _doc("note", TROPONIN_QUOTE)
    doc_hashes = {"note": document_sha256(doc["text"])}
    base = [
        _candidate(
            subject_key=TROPONIN_SUBJECT_KEY,
            node_name=TROPONIN_NODE_ID,
            value=True,
            polarity="asserted",
            quotes=[TROPONIN_QUOTE],
            spans=[_span("note", 0, len(TROPONIN_QUOTE))],
        )
    ]
    h0 = candidate_set_hash(TROPONIN_SUBJECT_KEY, base, doc_hashes)
    changed_value = [{**base[0], "value": False}]
    changed_polarity = [{**base[0], "polarity": "explicitly_negative"}]
    changed_span = [{**base[0], "spans": [_span("note", 1, len(TROPONIN_QUOTE))]}]
    other_doc = _doc("other", "other text")
    other_hashes = {"other": document_sha256(other_doc["text"])}
    changed_doc = [{**base[0], "spans": [_span("other", 0, 5)]}]
    assert candidate_set_hash(TROPONIN_SUBJECT_KEY, changed_value, doc_hashes) != h0
    assert candidate_set_hash(TROPONIN_SUBJECT_KEY, changed_polarity, doc_hashes) != h0
    assert candidate_set_hash(TROPONIN_SUBJECT_KEY, changed_span, doc_hashes) != h0
    assert candidate_set_hash(TROPONIN_SUBJECT_KEY, changed_doc, other_hashes) != h0
    changed_date = [{**base[0], "measured_date": "2020-02-01"}]
    assert candidate_set_hash(TROPONIN_SUBJECT_KEY, changed_date, doc_hashes) != h0


def test_no_conflicts_or_notes_skips_lead_runner(tmp_path: Path) -> None:
    doc = _doc("note", TROPONIN_QUOTE)
    model = ScriptedChatModel(responses=[ai_stop("ok")])

    def factory(_doc: dict[str, Any]) -> Any:
        return model

    lead_calls: list[MergeResult] = []

    def lead_runner(_merged: MergeResult) -> None:
        lead_calls.append(_merged)
        raise AssertionError("lead should not run")

    merged = run_mapping(
        [doc],
        [_troponin_node()],
        llm_factory=factory,
        page_chars=200,
        model="scripted",
        patient_id="p1",
        cache=None,
        run_root=tmp_path / "runs",
        lead_runner=lead_runner,
    )
    assert lead_calls == []
    assert not needs_lead(merged)


def test_subject_key_assignment_round_trip_and_anomaly_detector_lookup() -> None:
    doc = _doc("note", TROPONIN_QUOTE)
    merged = merge_worker_results(
        [
            _result(
                doc,
                candidates=[
                    _candidate(
                        subject_key=TROPONIN_SUBJECT_KEY,
                        node_name=TROPONIN_NODE_ID,
                        value=True,
                        polarity="asserted",
                        quotes=[TROPONIN_QUOTE],
                        spans=[_span("note", 0, len(TROPONIN_QUOTE))],
                    )
                ],
            )
        ],
        [_troponin_node()],
        documents=[doc],
    )
    payload = assignment_cache_payload(merged)
    values = values_from_assignments(payload["assignments"])
    assert TROPONIN_SUBJECT_KEY in values
    assert values[TROPONIN_SUBJECT_KEY] is True
    assert TROPONIN_NODE_ID not in values
    lookup = quote_lookup_from_assignments(payload["assignments"])
    assert lookup[TROPONIN_SUBJECT_KEY] == TROPONIN_QUOTE
    assert lookup[TROPONIN_NODE_ID] == TROPONIN_QUOTE

    from symptom_detection.AnomalyDetector import AnomalyDetector

    detector = AnomalyDetector(graph=None)  # type: ignore[arg-type]
    rows = [
        {
            "id": TROPONIN_NODE_ID,
            "node_name": TROPONIN_NODE_ID,
            "subject_key": TROPONIN_SUBJECT_KEY,
            "datatype": "bool",
            "formulas": [],
        }
    ]
    assignment, err = detector._assignments_for(rows, {TROPONIN_SUBJECT_KEY: True})
    assert err is None
    assert assignment == [{TROPONIN_SUBJECT_KEY: True}]
