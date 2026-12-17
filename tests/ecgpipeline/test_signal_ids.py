from __future__ import annotations

import pytest

from ecgpipeline.signal_ids import SignalId, parse_signal_id


@pytest.mark.parametrize(
    "raw",
    [
        "uploaded:ptb_xl/00001_hr",
        "builtin:demo/rec1",
        "dataset:ludb/10",
        "dataset:staff_iii/039c",
    ],
)
def test_parse_signal_id_round_trips(raw: str):
    sid = parse_signal_id(raw)
    assert str(sid) == raw
    assert parse_signal_id(str(sid)) == sid


def test_parse_signal_id_fields():
    sid = parse_signal_id("dataset:ptb_xl/00400_hr")
    assert sid == SignalId(kind="dataset", group="ptb_xl", name="00400_hr")


@pytest.mark.parametrize(
    "raw",
    [
        "uploaded:ptb xl/a",
        "uploaded:a/b c",
        "uploaded:hello/world!",
        "dataset:foo/bar+baz",
    ],
)
def test_parse_signal_id_rejects_unsafe_names(raw: str):
    with pytest.raises(ValueError, match="Invalid"):
        parse_signal_id(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "uploaded:../x",
        "uploaded:a/..",
        "dataset:../10",
        "builtin:./rec",
    ],
)
def test_parse_signal_id_rejects_dot_dot(raw: str):
    with pytest.raises(ValueError):
        parse_signal_id(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "uploaded:a/b/c",
        "dataset:x/y/z",
        "uploaded:a//b",
        "dataset:ludb/10/extra",
    ],
)
def test_parse_signal_id_rejects_extra_slashes(raw: str):
    with pytest.raises(ValueError, match="Invalid signal_id"):
        parse_signal_id(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "fallback:x/y",
        "patient:ward/ecg1",
        "file:a/b",
    ],
)
def test_parse_signal_id_rejects_unknown_kinds(raw: str):
    with pytest.raises(ValueError, match="Unsupported signal source"):
        parse_signal_id(raw)
