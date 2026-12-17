import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.error_logging import write_error_log


def test_write_error_log_creates_file(tmp_path: Path, monkeypatch):
    log_dir = tmp_path / "logs"
    monkeypatch.setattr(
        "app.error_logging._logs_dir",
        lambda: log_dir,
    )

    exc = ValueError("something went wrong")
    request = MagicMock()
    request.method = "POST"
    request.url = "http://localhost:8000/api/signals/evaluate"
    request.client = MagicMock()
    request.client._asdict.return_value = {"host": "127.0.0.1", "port": 12345}
    request.headers = {"content-type": "application/json"}

    log_path = write_error_log(
        exc=exc,
        endpoint="/api/signals/evaluate",
        request=request,
        extra_context={"graph_path": "test.graphml", "signal_id": "builtin:test"},
    )

    assert log_path.exists()
    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["endpoint"] == "/api/signals/evaluate"
    assert data["exception"]["type"] == "ValueError"
    assert "something went wrong" in data["exception"]["message"]
    assert data["context"]["graph_path"] == "test.graphml"
