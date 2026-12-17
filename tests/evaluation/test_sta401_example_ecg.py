"""STA-401: the KB-builder example ECG follows the published record.

``load_example_ecg`` is not patched. The stand-in roots are the only trees it may read.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest


_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def test_load_example_ecg_reads_published_ptb_xl_when_uploaded_is_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import delineation.signal_utils as signal_utils
    import ecgpipeline.paths as pathmod
    import symptom_detection.ecg_scripts as scripts

    datasets = tmp_path / "datasets"
    record = datasets / "ptb_xl" / "records" / "00400_hr"
    record.mkdir(parents=True)
    signal_path = record / "signal.npy"
    np.save(signal_path, np.zeros((12, 200), dtype=np.float64))
    (record / "label.json").write_text(
        json.dumps({"fs": 500, "channels": _LEADS}),
        encoding="utf-8",
    )
    uploaded = tmp_path / "uploaded"
    uploaded.mkdir()
    monkeypatch.setattr(pathmod, "DATASETS_ROOT", datasets)
    monkeypatch.setattr(pathmod, "UPLOADED_ROOT", uploaded)
    for module in (signal_utils, scripts):
        if hasattr(module, "DATASETS_ROOT"):
            monkeypatch.setattr(module, "DATASETS_ROOT", datasets)
        if hasattr(module, "UPLOADED_ROOT"):
            monkeypatch.setattr(module, "UPLOADED_ROOT", uploaded)
    monkeypatch.setattr(scripts, "EXAMPLE_CACHE", tmp_path / "example-cache")

    assert signal_utils.get_default_signal_sampling_rate() == 500

    seen: list[Path] = []
    real_load = np.load

    def spy(file, *args, **kwargs):
        seen.append(Path(file))
        return real_load(file, *args, **kwargs)

    monkeypatch.setattr(np, "load", spy)
    caught: BaseException | None = None
    try:
        scripts.load_example_ecg()
    except scripts.ScriptError as exc:
        assert "could not be loaded" not in str(exc)
        caught = exc
    except ValueError as exc:
        caught = exc

    loaded = {path.resolve() for path in seen}
    assert signal_path.resolve() in loaded
    assert all(uploaded.resolve() not in path.parents for path in loaded)
    assert not any(uploaded.iterdir())
    assert pathmod.REPO_ROOT.resolve() not in signal_path.resolve().parents
    if isinstance(caught, ValueError):
        raise caught
