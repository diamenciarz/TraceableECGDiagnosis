"""STA-383: the KB cost counter sums es2 job ledgers."""

from __future__ import annotations

import json
from pathlib import Path

from app.evaluation_cost import cost_context, emit_usage
from app.evaluation_job import kb_spend_summary
from ecgpipeline.atomic_io import replace_text


def _manifest(run_dir: Path, kb_hash: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    replace_text(
        run_dir / "run_manifest.json",
        json.dumps({"metadata": {"kb_hash": kb_hash}}, indent=2) + "\n",
    )


def test_kb_spend_summary_includes_es2_job_spend(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    first = runs / "job-a"
    second = runs / "job-b"
    other = runs / "job-other"
    _manifest(first, "kb-es2")
    _manifest(second, "kb-es2")
    _manifest(other, "kb-other")
    with cost_context(first, phase="reasoning", signal_id="dataset:tiny/r1"):
        emit_usage(usd=0.25, model="m", prompt_tokens=3, completion_tokens=1, run_path=first)
    with cost_context(second, phase="mapping", signal_id="dataset:tiny/r2"):
        emit_usage(usd=0.10, model="m", prompt_tokens=2, completion_tokens=1, run_path=second)
    with cost_context(other, phase="judge", signal_id="dataset:tiny/r3"):
        emit_usage(usd=9.0, model="m", prompt_tokens=1, completion_tokens=1, run_path=other)
    cells = tmp_path / "evaluation_cells" / "kb-es2" / "reasoning"
    cells.mkdir(parents=True)
    replace_text(
        cells / "old-cell.json",
        json.dumps({"step": "reasoning", "status": "done", "cache_key": "ck", "cost": {"usd": 4.0, "usd_known": True}})
        + "\n",
    )

    summary = kb_spend_summary("kb-es2", runs_root=runs)

    assert summary["kb_hash"] == "kb-es2"
    assert summary["usd_known"] is True
    assert summary["total"] == 0.35
    assert summary["by_phase"]["reasoning"]["usd"] == 0.25
    assert summary["by_phase"]["mapping"]["usd"] == 0.10
    assert summary["by_phase"]["judge"]["usd"] == 0.0
    assert summary["by_phase"]["rules"]["calls"] == 0


def test_torn_cost_line_makes_the_total_unknown(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    job = runs / "job-a"
    _manifest(job, "kb-es2")
    replace_text(
        job / "cost.jsonl",
        '{"phase":"reasoning","usd":0.5,"usd_known":true,"usd_source":"provider",'
        '"prompt_tokens":1,"completion_tokens":1,"model":"m"}\n'
        '{"phase":"reas\n',
    )
    summary = kb_spend_summary("kb-es2", runs_root=runs)
    assert summary["usd_known"] is False
    assert summary["total"] is None


def test_non_utf8_ledger_is_skipped_on_the_cost_route(tmp_path: Path, monkeypatch) -> None:
    import networkx as nx
    from fastapi.testclient import TestClient

    from app.active_kb import save_active_kb
    from app.cache_resolve import kb_hash_for
    from app.config import settings
    from app.main import app

    graphs = tmp_path / "graphs"
    run = graphs / "kb"
    run.mkdir(parents=True)
    nx.write_graphml(nx.DiGraph(), run / "Graph.graphml")
    relative = "kb/Graph.graphml"
    active = tmp_path / "active_kb.json"
    monkeypatch.setattr("app.active_kb.SETTINGS_PATH", active)
    monkeypatch.setattr(type(settings), "graph_root_resolved", property(lambda self: graphs))
    save_active_kb(relative, graphs, active)
    digest = kb_hash_for(relative, graphs)
    generated = tmp_path / "generated"
    job = generated / "evaluation_setups" / "runs" / "job-bad"
    _manifest(job, digest)
    (job / "cost.jsonl").write_bytes(b'{"phase":"reasoning","usd":0.5}\n\xff\xfe')
    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", generated)

    response = TestClient(app).get("/api/evaluation/cost")

    assert response.status_code == 200
    body = response.json()
    assert body["usd_known"] is False
    assert body["total"] is None
