"""STA-479: committed per-record STAFF III channel remap, gate semantics, 089d exclusion.

Real committed recordings are used throughout. The raw PhysioNet ``.dat`` files
are not in the repo, so pre-remap WFDB input is rebuilt from the committed npy
(see ``staff_remap_support``) and run through the production converter.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation import common as C
from evaluation import staff_eval as E
from evaluation import staff_lead_identity as SLI
from tests.evaluation import staff_remap_support as S

TOL = 0.00005 + 1e-9  # table values are rounded half-up to 4-6 decimals
ANALYZE = S.REPO / "docs" / "specs" / "STA-479" / "analyze_lead_identity.py"
BURST_ONLY = {"001b", "001c", "096c", "096d"}
TABLE = S.table()
TABLE_IDS = sorted(TABLE["records"])
LIMB_FIRST_UNVERIFIED = {"004a", "004b", "004c", "004d"}


def _committed_ids() -> list[str]:
    ids = {p.name for p in S.DATASET_RECORDS.iterdir() if (p / "signal.npy").is_file()}
    ids |= {p.name for p in S.UPLOADED_ROOT.iterdir() if (p / "signal.npy").is_file()}
    return sorted(ids)


def _limbs(leads):
    return leads["I"], leads["II"], leads["III"]


def _analyze_module():
    spec = importlib.util.spec_from_file_location("sta479_analyze_lead_identity", ANALYZE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def wfdb_dir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("sta479_wfdb")


@pytest.fixture(scope="module")
def stems(wfdb_dir):
    """Lazily written pre-remap WFDB pairs, one per record id."""
    cache: dict[str, Path] = {}

    def get(record_id: str) -> Path:
        if record_id not in cache:
            if record_id == "089e":
                cache[record_id] = S.write_089e_11ch(wfdb_dir / record_id)
            else:
                cache[record_id] = S.write_staff_wfdb(
                    wfdb_dir / record_id, S.pre_remap_header_channels(record_id)
                )
        return cache[record_id]

    return get


def _redirect_datasets(monkeypatch: pytest.MonkeyPatch, root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", root)
    monkeypatch.setattr("evaluation.record_storage.DATASETS_ROOT", root)
    return root / "staff_iii"


def _convert(stem: Path, record_id: str, proc: Path):
    C.convert_staff_record(stem, proc, record_id, S.annotations_for(record_id))
    return C.load_processed_record(proc, record_id)


@pytest.fixture(scope="module")
def converted_089e(stems, tmp_path_factory):
    mp = pytest.MonkeyPatch()
    try:
        proc = _redirect_datasets(mp, tmp_path_factory.mktemp("sta479_089e"))
        # The 9-channel path must never be taken for 089e.
        mp.setattr("evaluation.common.wfdb.rdrecord", _forbidden_rdrecord)
        signal, meta, labels = _convert(stems("089e"), "089e", proc)
        return signal, meta, labels
    finally:
        mp.undo()


def _forbidden_rdrecord(*_a, **_k):
    raise AssertionError("089e must not use wfdb.rdrecord / the 9-channel read")


# ---------------------------------------------------------------------------
# AC1: every committed record
# ---------------------------------------------------------------------------


def test_ac1_every_committed_record_matches_table_or_passes() -> None:
    ids = _committed_ids()
    assert len(ids) >= 30
    excluded = SLI.excluded_record_ids()
    assert excluded == {"089d"}
    seen_table: set[str] = set()
    for record_id in ids:
        if record_id in excluded:
            continue
        leads, label = S.load_committed(record_id)
        summary = SLI.identity_summary(*_limbs(leads), fs=label["fs"])
        entry = TABLE["records"].get(record_id)
        if entry is not None:
            seen_table.add(record_id)
            after = entry["after"]
            assert summary["max_mV"] == pytest.approx(after["max_mV"], abs=TOL), record_id
            assert summary["p95_mV"] == pytest.approx(after["p95_mV"], abs=TOL), record_id
            assert summary["fail_windows"] == after["fail_windows"], record_id
            assert summary["counted_windows"] == after["counted_windows"], record_id
        elif record_id in BURST_ONLY:
            assert 0 < summary["fail_windows"] < summary["counted_windows"], record_id
            assert "recording_level" not in (label["ground_truth"].get("lead_warning") or {}), record_id
        else:
            assert summary["fail_windows"] == 0, record_id
    assert seen_table == set(TABLE_IDS) and len(TABLE_IDS) == 13


def test_ac1_089d_raises_and_default_list_drops_it_without_raising() -> None:
    with pytest.raises(SLI.StaffIIIExcludedRecordError):
        E.load_record("089d")
    with pytest.raises(E.StaffIIIExcludedRecordError):
        E.load_record("089d", C.PROCESSED_ROOT / "staff_iii")
    proc = C.PROCESSED_ROOT / "staff_iii"
    indexed = set(C.load_index(proc)["record_id"].astype(str))
    assert "089d" in indexed  # index.csv still lists it
    listed = set(E.list_processed_records()["record_id"].astype(str))
    assert "089d" not in listed
    assert listed == indexed - {"089d"}
    assert {"089e", "089b", "089a", "004a", "039c"} <= listed


def test_ac1_default_list_drops_089d_from_tmp_index_and_keeps_the_rest(tmp_path) -> None:
    proc = tmp_path / "staff_iii"
    proc.mkdir()
    pd.DataFrame({"record_id": ["089d", "089e", "039c"], "patient_id": [89, 89, 39]}).to_csv(
        proc / "index.csv", index=False
    )
    assert set(E.list_processed_records(proc)["record_id"]) == {"089e", "039c"}
    assert set(E.list_processed_records(proc, exclude_flagged=True)["record_id"]) == {"039c"}


def test_not_remapped_same_patients_are_unremapped_and_identity_passes() -> None:
    for record_id in TABLE["not_remapped_same_patients"]["record_ids"]:
        leads, label = S.load_committed(record_id)
        assert SLI.identity_summary(*_limbs(leads), fs=label["fs"])["fail_windows"] == 0
        warning = label["ground_truth"].get("lead_warning") or {}
        assert "recording_level" not in warning
        assert record_id not in TABLE["records"]


def test_committed_labels_carry_recording_level_warning() -> None:
    for record_id in TABLE_IDS:
        _, label = S.load_committed(record_id)
        warning = label["ground_truth"][C.STAFF_LEAD_WARNING_KEY]
        block = warning["recording_level"]
        assert block["remapped"] is True
        assert block["permutation"] == "limb_first_under_staff_names"
        assert block["header_name_to_true_lead"] == S.header_to_true()
        assert ("limb_orientation_not_independently_verified" in warning) == (
            record_id in LIMB_FIRST_UNVERIFIED
        ), record_id
        assert "limb_orientation_not_independently_verified" in TABLE["records"][record_id] or (
            record_id not in LIMB_FIRST_UNVERIFIED
        )
        # Measured at convert time; counts equal the table after counts.
        measured = block["identity_after_remap"]
        assert measured["fail_windows"] == TABLE["records"][record_id]["after"]["fail_windows"]
        assert measured["counted_windows"] == TABLE["records"][record_id]["after"]["counted_windows"]
        assert (record_id == "089e") == ("precordials_verified_through_089d" in block)
        assert (record_id == "089e") == ("source_read" in block)


# ---------------------------------------------------------------------------
# AC2 / AC3: mutant 006b, unlisted failure
# ---------------------------------------------------------------------------


def test_ac2_real_006b_converts_with_table_and_is_red_without_its_entry(
    stems, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc = _redirect_datasets(monkeypatch, tmp_path / "datasets")
    signal, _, labels = _convert(stems("006b"), "006b", proc)
    summary = SLI.identity_summary(signal[0], signal[1], signal[2], labels["fs"])
    after = TABLE["records"]["006b"]["after"]
    assert (summary["fail_windows"], summary["counted_windows"]) == (0, 30)
    assert summary["max_mV"] == pytest.approx(after["max_mV"], abs=TOL)
    assert summary["p95_mV"] == pytest.approx(after["p95_mV"], abs=TOL)

    mutant = json.loads(json.dumps(TABLE))
    del mutant["records"]["006b"]
    monkeypatch.setattr(SLI, "load_remap_table", lambda: mutant)
    proc2 = _redirect_datasets(monkeypatch, tmp_path / "datasets_mutant")
    with pytest.raises(SLI.StaffIIILimbIdentityError):
        _convert(stems("006b"), "006b", proc2)
    assert not (proc2 / "records").exists()


def test_ac3_unlisted_copy_of_a_rotation_raises_and_writes_nothing(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc = _redirect_datasets(monkeypatch, tmp_path / "datasets")
    raw = {k: v[:30000] for k, v in S.pre_remap_header_channels("004a").items()}  # 3 windows
    stem = S.write_staff_wfdb(tmp_path / "wfdb" / "004z", raw)
    with pytest.raises(SLI.StaffIIILimbIdentityError, match="not in the remap table"):
        C.convert_staff_record(stem, proc, "004z", pd.DataFrame())
    assert not C.committed_recording_dir(proc, "004z").exists()


def test_ac3_fake_unlisted_record_with_one_counted_window_raises(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc = _redirect_datasets(monkeypatch, tmp_path / "datasets")
    raw = S.pre_remap_header_channels("004a")
    n = 10_000

    class _Fake:
        p_signal = np.stack([raw[h][:n] for h in S.HEADER_ORDER], axis=1)
        sig_name = list(S.HEADER_ORDER)
        fs = 1000
        sig_len = n
        comments: list[str] = []

    monkeypatch.setattr("evaluation.common.wfdb.rdrecord", lambda _p: _Fake())
    with pytest.raises(SLI.StaffIIILimbIdentityError):
        C.convert_staff_record(tmp_path / "004y", proc, "004y", pd.DataFrame())
    assert not C.committed_recording_dir(proc, "004y").exists()


# ---------------------------------------------------------------------------
# AC4 / AC5 / AC9: 089e
# ---------------------------------------------------------------------------


def test_ac4_089e_einthoven_after_11_channel_fix(converted_089e) -> None:
    signal, meta, labels = converted_089e
    summary = SLI.identity_summary(signal[0], signal[1], signal[2], meta["fs"])
    assert summary["max_mV"] == pytest.approx(0.20375, abs=TOL)
    assert summary["p95_mV"] == pytest.approx(0.003125, abs=TOL)
    assert (summary["fail_windows"], summary["counted_windows"]) == (1, 30)
    assert labels["ground_truth"]["phase"] == "post_cathlab"
    block = labels["ground_truth"]["lead_warning"]["recording_level"]
    verified = block["precordials_verified_through_089d"]
    assert verified["same_signal_as_excluded_089d"] is True
    assert verified["references"] == ["089a", "089f"]
    assert verified["hungarian_assignment"] == "identity"
    assert block["source_read"] == {"dat_channels": 11, "byte_offset": 512, "drop_columns": [0, 1]}
    assert "limb_orientation_not_independently_verified" not in labels["ground_truth"]["lead_warning"]


def test_ac4_committed_089e_equals_converter_output(converted_089e) -> None:
    signal, _, _ = converted_089e
    committed = np.load(S.committed_dir("089e") / "signal.npy")
    assert np.array_equal(signal, committed)


def test_ac5_089e_is_not_the_9_channel_misread(converted_089e) -> None:
    signal, meta, _ = converted_089e
    stuck = 21845 / 1600
    for index, name in enumerate(meta["channels"]):
        fraction = float(np.mean(np.isclose(signal[index], stuck)))
        assert fraction < 0.001, (name, fraction)
    # Conversion above ran with wfdb.rdrecord forbidden: no 9-channel path.


def test_089e_signal_equals_excluded_089d_copy_under_the_map(converted_089e) -> None:
    signal, meta, _ = converted_089e
    leads = {name: signal[i] for i, name in enumerate(meta["channels"])}
    raw_089d, _ = S.load_committed("089d")  # header-named
    for header_name, true_lead in S.header_to_true().items():
        assert np.array_equal(leads[true_lead], raw_089d[header_name]), header_name


def test_ac9_dropping_089e_read_block_turns_convert_red(
    stems, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mutant = json.loads(json.dumps(TABLE))
    del mutant["records"]["089e"]["read"]
    monkeypatch.setattr(SLI, "load_remap_table", lambda: mutant)
    proc = _redirect_datasets(monkeypatch, tmp_path / "datasets")
    with pytest.raises(SLI.StaffIIIDatSizeError):
        C.convert_staff_record(stems("089e"), proc, "089e", S.annotations_for("089e"))
    assert not C.committed_recording_dir(proc, "089e").exists()


def test_ac9_read_block_not_file_size_selects_the_11_channel_path(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unlisted id whose .dat happens to be 11 channels is not read as 11 channels."""
    proc = _redirect_datasets(monkeypatch, tmp_path / "datasets")
    channels = S.pre_remap_header_channels("089e")
    n = 12_000
    stem = S.write_staff_wfdb(
        tmp_path / "wfdb" / "089x",
        {k: v[:n] for k, v in channels.items()},
        extra_columns=S.dummy_columns_089e(n),
    )
    with pytest.raises(SLI.StaffIIIDatSizeError):
        C.convert_staff_record(stem, proc, "089x", pd.DataFrame())


def test_size_check_on_every_convert_with_a_dat(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    proc = _redirect_datasets(monkeypatch, tmp_path / "datasets")
    raw = {k: v[:20_000] for k, v in S.pre_remap_header_channels("006b").items()}
    stem = S.write_staff_wfdb(tmp_path / "wfdb" / "006b", raw)
    dat = stem.with_suffix(".dat")
    dat.write_bytes(dat.read_bytes() + b"\0\0")  # one stray int16
    with pytest.raises(SLI.StaffIIIDatSizeError):
        C.convert_staff_record(stem, proc, "006b", S.annotations_for("006b"))
    # Header declares more samples than the file holds (the 089d shape).
    stem2 = S.write_staff_wfdb(tmp_path / "wfdb2" / "006b", raw)
    hea = stem2.with_suffix(".hea")
    hea.write_text(hea.read_text().replace(" 20000\n", " 468554\n", 1), encoding="utf-8")
    with pytest.raises(SLI.StaffIIIDatSizeError):
        C.convert_staff_record(stem2, proc, "006b", S.annotations_for("006b"))


def test_expected_dat_size_formula() -> None:
    assert SLI.expected_dat_size(300_000, 11) == 6_600_512
    assert SLI.expected_dat_size(300_000, 9) == 5_400_512


def test_089d_is_excluded_at_convert_too(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    proc = _redirect_datasets(monkeypatch, tmp_path / "datasets")
    with pytest.raises(SLI.StaffIIIExcludedRecordError):
        C.convert_staff_record(tmp_path / "089d", proc, "089d", pd.DataFrame())
    assert not C.committed_recording_dir(proc, "089d").exists()


def test_089d_label_has_no_upstream_truncation_note() -> None:
    text = (S.UPLOADED_ROOT / "089d" / "label.json").read_text(encoding="utf-8").lower()
    assert "truncat" not in text


# ---------------------------------------------------------------------------
# AC6: helpers reproduce before/after; windows come from fs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("record_id", [r for r in TABLE_IDS if r != "089e"])
def test_ac6_before_columns_reproduced_from_inverted_permutation(record_id: str) -> None:
    analyze = _analyze_module()
    before = TABLE["records"][record_id]["before"]
    raw = S.pre_remap_header_channels(record_id)  # header-named, pre-remap
    peak, p95, _, _ = analyze.residual_max_p95(raw["I"], raw["II"], raw["III"])
    fails, counted = analyze.window_fails(raw["I"], raw["II"], raw["III"], fs=1000)
    assert peak == pytest.approx(before["max_mV"], abs=TOL)
    assert p95 == pytest.approx(before["p95_mV"], abs=TOL)
    assert (fails, counted) == (before["fail_windows"], before["counted_windows"])


@pytest.mark.parametrize("record_id", TABLE_IDS)
def test_ac6_after_columns_reproduced_from_committed_files(record_id: str) -> None:
    analyze = _analyze_module()
    after = TABLE["records"][record_id]["after"]
    leads, label = S.load_committed(record_id)
    peak, p95, _, _ = analyze.residual_max_p95(*_limbs(leads))
    fails, counted = analyze.window_fails(*_limbs(leads), fs=label["fs"])
    assert peak == pytest.approx(after["max_mV"], abs=TOL)
    assert p95 == pytest.approx(after["p95_mV"], abs=TOL)
    assert (fails, counted) == (after["fail_windows"], after["counted_windows"])


def test_ac6_089e_before_is_the_9_channel_misread(stems) -> None:
    import wfdb

    before = TABLE["records"]["089e"]["before"]
    stem = stems("089e")
    record = wfdb.rdrecord(str(stem))  # what wfdb / the old loader does with n_sig=9
    by_name = {name: record.p_signal[:, i] for i, name in enumerate(record.sig_name)}
    peak, p95, _, _ = SLI.residual_max_p95(by_name["I"], by_name["II"], by_name["III"])
    fails, counted = SLI.window_counts(by_name["I"], by_name["II"], by_name["III"], 1000)
    assert peak == pytest.approx(before["max_mV"], abs=TOL)
    assert p95 == pytest.approx(before["p95_mV"], abs=TOL)
    assert (fails, counted) == (before["fail_windows"], before["counted_windows"])
    stuck = np.zeros(record.p_signal.shape[0], dtype=bool)
    for i in range(record.p_signal.shape[1]):
        stuck |= np.isclose(record.p_signal[:, i], 21845 / 1600)
    assert float(stuck.mean()) == pytest.approx(before["fraction_samples_with_21845_on_any_misread_lead"], abs=0.001)


def test_ac6_089e_after_from_the_11_channel_array_then_map(stems) -> None:
    after = TABLE["records"]["089e"]["after"]
    stem = stems("089e")
    raw = np.fromfile(stem.with_suffix(".dat"), dtype="<i2", offset=512).reshape(-1, 11)
    nine = raw[:, 2:].astype(np.float64) / 1600.0
    mapping = S.header_to_true()
    leads = {mapping[h]: nine[:, i] for i, h in enumerate(S.HEADER_ORDER)}
    summary = SLI.identity_summary(*_limbs(leads), fs=1000)
    assert summary["max_mV"] == pytest.approx(after["max_mV"], abs=TOL)
    assert summary["p95_mV"] == pytest.approx(after["p95_mV"], abs=TOL)
    assert (summary["fail_windows"], summary["counted_windows"]) == (after["fail_windows"], after["counted_windows"])


def test_ac6_script_and_converter_share_helpers_and_script_runs(capsys) -> None:
    analyze = _analyze_module()
    assert analyze.residual_max_p95 is SLI.residual_max_p95
    assert analyze.TOL_MV == SLI.IDENTITY_TOLERANCE_MV == 0.075
    import sys

    argv = sys.argv
    sys.argv = [
        "analyze",
        "--data-root", str(S.DATASET_RECORDS),
        "--uploaded-root", str(S.UPLOADED_ROOT),
    ]
    try:
        assert analyze.main() == 0
    finally:
        sys.argv = argv
    rows = [line.split("\t") for line in capsys.readouterr().out.splitlines()[1:]]
    by_id = {row[0]: row for row in rows}
    assert set(by_id) == set(_committed_ids())
    assert by_id["006b"][5] == "0/30"  # post-remap committed file


def test_windows_come_from_fs_not_1000_hz() -> None:
    fs = 500
    n = 25 * fs  # 2 full 10 s windows (5000 samples) + a 5 s tail
    rng = np.random.default_rng(0)
    lead_i = rng.normal(size=n)
    lead_iii = rng.normal(size=n)
    lead_ii = lead_i + lead_iii
    lead_ii[6000:6010] += 1.0  # inside window 1 only
    assert SLI.window_samples(500) == 5000 and SLI.window_samples(1000) == 10_000
    assert SLI.window_counts(lead_i, lead_ii, lead_iii, fs) == (1, 3)
    # A hard-coded 1000 Hz would see 1 window of 10 000 samples plus a 5000-sample tail.
    assert SLI.window_counts(lead_i, lead_ii, lead_iii, 1000) == (1, 2)
    # Tail shorter than 1 s of samples is not counted.
    assert SLI.window_counts(lead_i[: 10 * fs + 100], lead_ii[: 10 * fs + 100], lead_iii[: 10 * fs + 100], fs) == (0, 1)


# ---------------------------------------------------------------------------
# AC10: gate semantics
# ---------------------------------------------------------------------------


def test_zero_counted_windows_does_not_raise_and_all_fail_with_one_does() -> None:
    zeros = np.zeros(8)
    bad = np.ones(8)
    out = SLI.check_limb_identity_gate("x", bad, zeros, zeros, 100, listed=False)
    assert (out["fail_windows"], out["counted_windows"]) == (0, 0)
    n = 1000
    with pytest.raises(SLI.StaffIIILimbIdentityError):
        SLI.check_limb_identity_gate("x", np.ones(n), np.zeros(n), np.zeros(n), 100, listed=False)
    # Not every window fails: no raise.
    lead_ii = np.zeros(2 * n)
    lead_ii[:n] = 1.0
    out = SLI.check_limb_identity_gate("x", np.zeros(2 * n), lead_ii, np.zeros(2 * n), 100, listed=False)
    assert (out["fail_windows"], out["counted_windows"]) == (1, 2)


def test_tolerance_is_unchanged() -> None:
    assert SLI.IDENTITY_TOLERANCE_MV == 0.075 == TABLE["tolerance_mV"]
    assert TABLE["window_seconds"] == SLI.ANALYSIS_WINDOW_SECONDS == 10


def test_8_sample_fake_converts_with_table_ids_do_not_raise(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc = _redirect_datasets(monkeypatch, tmp_path / "datasets")

    class _Record:
        p_signal = np.zeros((8, 12), dtype=np.float64)
        sig_name = ["V1", "V2", "V3", "V4", "V5", "V6", "I", "II", "III", "aVR", "aVL", "aVF"]
        fs = 100
        sig_len = 8
        comments: list[str] = []

    monkeypatch.setattr("evaluation.common.wfdb.rdrecord", lambda _p: _Record())
    monkeypatch.setattr("evaluation.common.load_staff_events", lambda _s: [])
    for record_id in ("004c", "005c", "006c", "089c"):
        C.convert_staff_record(tmp_path / record_id, proc, record_id, S.annotations_for(record_id))
        label = json.loads(
            (C.committed_recording_dir(proc, record_id) / C.UPLOADED_LABEL_FILENAME).read_text(encoding="utf-8")
        )
        warning = label["ground_truth"]["lead_warning"]
        assert warning["issue"] == "leads_may_be_reversed_or_sign_flipped"
        assert warning["recording_level"]["identity_after_remap"]["counted_windows"] == 0


def test_load_and_reasoning_never_remap() -> None:
    """Only the converter applies the table; load / reasoning / signal-check read files as stored."""
    src = S.REPO / "src"
    allowed = {"evaluation/common.py", "evaluation/staff_lead_identity.py", "evaluation/staff_eval.py"}
    for path in src.rglob("*.py"):
        rel = path.relative_to(src).as_posix()
        text = path.read_text(encoding="utf-8")
        if "staff_lead_identity" in text or "staff_iii_channel_remap" in text:
            assert rel in allowed, rel
        if "relabel_channels" in text or "header_name_to_true_lead" in text:
            assert rel in {"evaluation/common.py", "evaluation/staff_lead_identity.py"}, rel
    staff_eval_text = (src / "evaluation" / "staff_eval.py").read_text(encoding="utf-8")
    assert "relabel_channels" not in staff_eval_text and "load_remap_table" not in staff_eval_text


# ---------------------------------------------------------------------------
# AC7: limb orientation vs same-patient references
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "test_id, reference_id",
    [("006b", "006a"), ("089b", "089a")],
)
def test_ac7_table_map_beats_limb_and_precordial_swaps(test_id: str, reference_id: str) -> None:
    test, _ = S.load_committed(test_id)
    reference, _ = S.load_committed(reference_id)
    _assert_orientation_matches_reference(test, reference)


def _assert_orientation_matches_reference(test, reference) -> None:
    """Passes for the table map; fails when I and III, or V1 and V2, are swapped in ``test``."""
    own = S.group_rmse(S.median_beat_rmse(test, reference))
    limb_swap = S.group_rmse(S.median_beat_rmse(S.swapped(test, "I", "III"), reference))
    chest_swap = S.group_rmse(S.median_beat_rmse(S.swapped(test, "V1", "V2"), reference))
    assert own["limb"] < 0.025  # mV
    assert limb_swap["limb"] > 2 * own["limb"]  # a stored I<->III swap would be the better fit
    assert chest_swap["precordial"] > 2 * own["precordial"]
    assignment, correlations = S.hungarian_precordial_assignment(test, reference)
    assert assignment == S.PRECORDIALS
    assert min(correlations) > 0.95


@pytest.mark.parametrize(
    "a, b",
    [("V1", "V3"), ("V4", "V5")],
    ids=["I<->III swap (V1->III, V3->I)", "V1<->V2 swap (V4<->V5 headers)"],
)
def test_ac7_swapped_table_maps_turn_the_orientation_check_red(
    a: str, b: str, stems, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A production table with I<->III (or V1<->V2) swapped still passes Einthoven, but not AC7."""
    mutant = json.loads(json.dumps(TABLE))
    mapping = mutant["permutations"]["limb_first_under_staff_names"]["header_name_to_true_lead"]
    mapping[a], mapping[b] = mapping[b], mapping[a]
    monkeypatch.setattr(SLI, "load_remap_table", lambda: mutant)
    proc = _redirect_datasets(monkeypatch, tmp_path / "datasets")
    signal, meta, _ = _convert(stems("006b"), "006b", proc)  # gate passes: identity is symmetric
    leads = {name: signal[i] for i, name in enumerate(meta["channels"])}
    reference, _ = S.load_committed("006a")
    with pytest.raises(AssertionError):
        _assert_orientation_matches_reference(leads, reference)


def test_ac7_006b_median_beat_rmse_values() -> None:
    """Table 0.017 mV vs I<->III swap 0.046 mV (investigation.md), tolerance 0.001 mV.

    Measured with the helper in ``staff_remap_support`` (mean-removed median beats,
    mean over I, II, III). The 089b/089a pair is pinned by ordering above; the
    investigation's 0.012 vs 0.119 mV were produced with a helper that is not in the repo.
    """
    test, _ = S.load_committed("006b")
    reference, _ = S.load_committed("006a")
    table_map = S.group_rmse(S.median_beat_rmse(test, reference))["limb"]
    limb_swap = S.group_rmse(S.median_beat_rmse(S.swapped(test, "I", "III"), reference))["limb"]
    assert table_map == pytest.approx(0.017, abs=0.001)
    assert limb_swap == pytest.approx(0.046, abs=0.001)


# ---------------------------------------------------------------------------
# AC8: no duplicate content
# ---------------------------------------------------------------------------


def _lead_digests(leads) -> list[str]:
    return sorted(
        hashlib.sha256(np.ascontiguousarray(leads[name], dtype=np.float64).tobytes()).hexdigest()
        for name in S.ALL_LEADS
    )


def _content_hash(leads) -> str:
    return hashlib.sha256("".join(_lead_digests(leads)).encode()).hexdigest()


def _collisions(ids: list[str]) -> list[list[str]]:
    groups: dict[str, list[str]] = {}
    for record_id in ids:
        leads, _ = S.load_committed(record_id)
        groups.setdefault(_content_hash(leads), []).append(record_id)
    return [sorted(group) for group in groups.values() if len(group) > 1]


def test_ac8_no_duplicate_content_after_089d_is_excluded() -> None:
    excluded = SLI.excluded_record_ids()
    hashed = [r for r in _committed_ids() if r not in excluded]
    assert _collisions(hashed) == []


def test_ac8_hash_detects_089d_089e_when_089d_is_not_excluded() -> None:
    """Red on the pre-STA-479 tree: uploaded 089d is sample-identical to 089e."""
    assert _collisions(_committed_ids()) == [["089d", "089e"]]


def test_ac8_hash_is_permutation_invariant_and_matches_the_11_channel_read(stems) -> None:
    converted, _ = S.load_committed("089e")
    raw = np.fromfile(stems("089e").with_suffix(".dat"), dtype="<i2", offset=512).reshape(-1, 11)
    header_named = {h: raw[:, 2 + i].astype(np.float64) / 1600.0 for i, h in enumerate(S.HEADER_ORDER)}
    # Header-named raw leads are a different naming of the same nine arrays.
    assert _lead_digests(header_named) == _lead_digests(converted)
    shuffled = {name: converted[S.ALL_LEADS[(i + 3) % 9]] for i, name in enumerate(S.ALL_LEADS)}
    assert _content_hash(shuffled) == _content_hash(converted)
