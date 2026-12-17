"""STA-337: Patient Context evidence cards grouped per document."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.patient_assignment import apply_patient_value_overrides
from app.patient_context_evidence import load_patient_context_evidence
from mapping.cache import MappingExtractionCache
from mapping.evidence import (
    EMPTY_DOCUMENT_LINE,
    USAGE_OVERRIDDEN,
    USAGE_USED,
    documents_with_evidence,
    evidence_documents_block,
)
from app.patient_context_evidence import attach_patient_evidence
from mapping.types import STATUS_FAILED, STATUS_READ, DocumentResult
from reasoning.context_tabs import build_context_tab_page


REPEAT_TOKEN = "token"
NOTE_WHY = "why this note belongs"


def _doc(name: str, text: str, *, source: str = "patient", link: str | None = None) -> dict[str, Any]:
    return {"name": name, "link": link or name, "text": text, "source": source}


def _span(doc_id: str, text: str, quote: str, *, occurrence: int = 0) -> dict[str, Any]:
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(quote, start + 1)
    return {"doc_id": doc_id, "start": start, "end": start + len(quote)}


def _candidate(
    *,
    subject_key: str,
    value: Any,
    polarity: str,
    quotes: list[str],
    spans: list[dict[str, Any]],
    node_name: str | None = None,
    unit: str = "",
    measured_date: str = "",
    motivation: str = "",
) -> dict[str, Any]:
    row = {
        "subject_key": subject_key,
        "node_name": node_name or subject_key,
        "label": node_name or subject_key,
        "value": value,
        "polarity": polarity,
        "quotes": quotes,
        "spans": spans,
        "unit": unit,
        "measured_date": measured_date,
    }
    if motivation:
        row["motivation"] = motivation
    return row


def _result(
    document: dict[str, Any],
    *,
    status: str = STATUS_READ,
    candidates: list[dict[str, Any]] | None = None,
    notes: list[dict[str, Any]] | None = None,
) -> DocumentResult:
    return DocumentResult(
        document_id=document["link"],
        document_name=document["name"],
        status="failed" if status == STATUS_FAILED else STATUS_READ,
        candidates=list(candidates or []),
        notes=list(notes or []),
    )


def test_each_document_lists_only_its_values_and_notes() -> None:
    quote_a = "Age is 64 years."
    quote_b = "Diabetes is present."
    note_quote = "Family history of sudden death."
    doc_a = _doc("admission.txt", quote_a)
    doc_b = _doc("clinic.txt", f"{quote_b} {note_quote}")
    grouped = documents_with_evidence(
        [doc_a, doc_b],
        [
            _result(
                doc_a,
                candidates=[
                    _candidate(
                        subject_key="age",
                        value=64,
                        polarity="asserted",
                        quotes=[quote_a],
                        spans=[_span("admission.txt", quote_a, quote_a)],
                        unit="years",
                    )
                ],
            ),
            _result(
                doc_b,
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        value=True,
                        polarity="asserted",
                        quotes=[quote_b],
                        spans=[_span("clinic.txt", f"{quote_b} {note_quote}", quote_b)],
                    )
                ],
                notes=[
                    {
                        "text": "Brother died suddenly.",
                        "quotes": [note_quote],
                        "spans": [_span("clinic.txt", f"{quote_b} {note_quote}", note_quote)],
                        "why_relevant": NOTE_WHY,
                    }
                ],
            ),
        ],
    )
    assert [row["document_id"] for row in grouped] == ["admission.txt", "clinic.txt"]
    age_cards = grouped[0]["cards"]
    clinic_cards = grouped[1]["cards"]
    assert [card["subject_key"] for card in age_cards] == ["age"]
    assert clinic_cards[0]["subject_key"] == "has_diabetes"
    assert clinic_cards[1]["kind"] == "note"
    assert clinic_cards[1]["text"] == "Brother died suddenly."
    assert clinic_cards[1]["why_relevant"] == NOTE_WHY


def test_not_mentioned_is_not_shown_as_evidence() -> None:
    text = "No mention of smoking here."
    doc = _doc("note.txt", text)
    grouped = documents_with_evidence(
        [doc],
        [
            _result(
                doc,
                candidates=[
                    _candidate(
                        subject_key="smoker",
                        value=None,
                        polarity="not_mentioned",
                        quotes=[],
                        spans=[],
                    )
                ],
            )
        ],
    )
    assert grouped[0]["cards"] == []


def test_empty_document_has_empty_state() -> None:
    doc = _doc("empty.txt", "Nothing assigned.")
    grouped = documents_with_evidence([doc], [_result(doc)])
    assert grouped[0]["cards"] == []
    block = evidence_documents_block(grouped)
    assert block is not None
    assert block["kind"] == "patient_evidence"
    assert grouped[0]["status"] == STATUS_READ
    assert EMPTY_DOCUMENT_LINE


def test_failed_document_shows_status_on_document_and_values() -> None:
    quote = "Potassium 3.1."
    doc = _doc("labs.txt", quote)
    grouped = documents_with_evidence(
        [doc],
        [
            _result(
                doc,
                status=STATUS_FAILED,
                candidates=[
                    _candidate(
                        subject_key="potassium",
                        value=3.1,
                        polarity="asserted",
                        quotes=[quote],
                        spans=[_span("labs.txt", quote, quote)],
                        unit="mmol/L",
                    )
                ],
            )
        ],
    )
    assert grouped[0]["status"] == STATUS_FAILED
    assert grouped[0]["cards"][0]["document_status"] == STATUS_FAILED
    assert grouped[0]["cards"][0]["value"] == 3.1


def test_used_and_overridden_badges_when_several_documents_contribute() -> None:
    quote_true = "Hypertension is present."
    quote_false = "No hypertension."
    patient = _doc("history.txt", quote_true)
    signal = _doc("context", quote_false, source="signal")
    grouped = documents_with_evidence(
        [signal, patient],
        [
            _result(
                signal,
                candidates=[
                    _candidate(
                        subject_key="hypertension",
                        value=False,
                        polarity="explicitly_negative",
                        quotes=[quote_false],
                        spans=[_span("context", quote_false, quote_false)],
                    )
                ],
            ),
            _result(
                patient,
                candidates=[
                    _candidate(
                        subject_key="hypertension",
                        value=True,
                        polarity="asserted",
                        quotes=[quote_true],
                        spans=[_span("history.txt", quote_true, quote_true)],
                    )
                ],
            ),
        ],
        applied_values=apply_patient_value_overrides({}, {"hypertension": True}),
    )
    assert [row["source"] for row in grouped] == ["patient", "signal"]
    by_source = {row["source"]: row["cards"][0] for row in grouped}
    assert by_source["patient"]["usage"] == USAGE_USED
    assert by_source["signal"]["usage"] == USAGE_OVERRIDDEN


def test_single_document_candidate_has_no_usage_badge() -> None:
    quote = "Sex is female."
    doc = _doc("note.txt", quote)
    grouped = documents_with_evidence(
        [doc],
        [
            _result(
                doc,
                candidates=[
                    _candidate(
                        subject_key="sex",
                        value="female",
                        polarity="asserted",
                        quotes=[quote],
                        spans=[_span("note.txt", quote, quote)],
                    )
                ],
            )
        ],
        applied_values={"sex": "female"},
    )
    assert "usage" not in grouped[0]["cards"][0]


def test_stored_span_keeps_the_second_occurrence() -> None:
    text = f"{REPEAT_TOKEN} then later {REPEAT_TOKEN} again."
    first = _span("dup.txt", text, REPEAT_TOKEN, occurrence=0)
    second = _span("dup.txt", text, REPEAT_TOKEN, occurrence=1)
    assert first["start"] < second["start"]
    doc = _doc("dup.txt", text)
    grouped = documents_with_evidence(
        [doc],
        [
            _result(
                doc,
                candidates=[
                    _candidate(
                        subject_key="marker",
                        value=True,
                        polarity="asserted",
                        quotes=[REPEAT_TOKEN],
                        spans=[second],
                    )
                ],
            )
        ],
    )
    span = grouped[0]["cards"][0]["spans"][0]
    assert span == second
    assert text[span["start"]:span["end"]] == REPEAT_TOKEN
    assert span["start"] != first["start"]


def test_patient_context_index_puts_evidence_first() -> None:
    quote = "Age 40 years."
    doc = _doc("a.txt", quote)
    grouped = documents_with_evidence(
        [doc],
        [
            _result(
                doc,
                candidates=[
                    _candidate(
                        subject_key="age",
                        value=40,
                        polarity="asserted",
                        quotes=[quote],
                        spans=[_span("a.txt", quote, quote)],
                    )
                ],
            )
        ],
    )
    page = attach_patient_evidence(
        build_context_tab_page(
            "index",
            mapping=[{"node_name": "age", "label": "age", "value": 40, "quotes": [quote]}],
        ),
        grouped,
    )
    assert page["blocks"][0]["kind"] == "patient_evidence"
    assert page["blocks"][0]["documents"][0]["cards"][0]["value"] == 40
    assert page["blocks"][1]["kind"] == "table"


def test_loader_reads_a2_cache_and_applied_overrides(tmp_path: Path, monkeypatch: Any) -> None:
    quote = "Age 51 years."
    document = _doc("note.txt", quote)
    result = _result(
        document,
        candidates=[
            _candidate(
                subject_key="age",
                value=51,
                polarity="asserted",
                quotes=[quote],
                spans=[_span("note.txt", quote, quote)],
                unit="years",
            )
        ],
    )
    result.patient_id = "p1"
    cache = MappingExtractionCache(tmp_path / "mapping-cache")
    cache.put("k1", result)

    monkeypatch.setattr(
        "app.patient_context_evidence.documents_for_signal",
        lambda *_args, **_kwargs: [document],
    )
    monkeypatch.setattr(
        "app.patient_context_evidence.load_assignment_cache",
        lambda *_args, **_kwargs: {"assignments": [{"subject_key": "age", "node_name": "age", "value": 51, "datatype": "number"}]},
    )
    loaded = load_patient_context_evidence(
        graph_path="tiny.graphml",
        patient_id="p1",
        signal_id="uploaded:demo/case",
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        cache=cache,
    )
    assert loaded[0]["cards"][0]["value"] == 51
    assert loaded[0]["text"] == quote
