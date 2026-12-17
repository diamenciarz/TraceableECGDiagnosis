"""Read-only check of a built knowledge graph against the troponin rules.

This script does not build a graph and does not write one. It prints
``extra.audit`` and whether the root Graph.graphml still matches the last
state manifest.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from graph_building.run_state import Persister


def manifest_graph_check(run_path: Path) -> str | None:
    """None when the newest state manifest hash-checks and names its graph file."""
    persister = Persister(run_path)
    loaded = persister.load_latest()
    if loaded is None:
        return "no state manifest"
    _version, _stores, manifest = loaded
    reason = persister.manifest_complete(manifest, check_hash=True)
    if reason:
        return reason
    root = Path(run_path) / "Graph.graphml"
    if not root.is_file():
        return "Graph.graphml is missing"
    files = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    meta = files.get("graph") if isinstance(files, dict) else None
    if not isinstance(meta, dict) or not meta.get("path"):
        return "manifest has no graph store"
    stored = persister.state_dir / str(meta["path"])
    root_bytes = root.read_bytes()
    stored_bytes = stored.read_bytes()
    if hashlib.sha256(root_bytes).hexdigest() != hashlib.sha256(stored_bytes).hexdigest():
        return "Graph.graphml does not match the state graph"
    return None


def _load_graph(run_path: Path):
    from graph_building.graph_saving import load_graphml

    return load_graphml(Path(run_path) / "Graph.graphml")


def _json_attr(value):
    if isinstance(value, str) and value[:1] in "[{":
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _nodes(graph) -> list[tuple[str, dict]]:
    rows = []
    for name, data in graph.nodes(data=True):
        item = dict(data)
        item["inferred_branches"] = _json_attr(item.get("inferred_branches"))
        item["review"] = _json_attr(item.get("review"))
        rows.append((str(name), item))
    return rows


def _formula(data: dict) -> str:
    return str(data.get("formula") or "")


def evaluate(run_path: Path) -> dict:
    """Structural checks. A missing graph returns the problems and does not write."""
    problems: list[str] = []
    graph_path = Path(run_path) / "Graph.graphml"
    if not graph_path.is_file():
        problems.append("Graph.graphml is missing")
        graph = None
    else:
        graph = _load_graph(run_path)
    rules = []
    patients = []
    if graph is not None:
        for name, data in _nodes(graph):
            kind = str(data.get("type") or "")
            if kind == "Rule":
                rules.append((name, data))
            elif kind == "Patient":
                patients.append((name, data))
        type4 = [row for row in rules if "type_4a" in row[0] or "type4a" in row[0].lower()]
        if not type4:
            problems.append("no type 4a rule node")
        else:
            formula = _formula(type4[0][1])
            if " and " in formula and " or " in formula and "(" not in formula:
                problems.append("type 4a mixes and/or without parentheses")
            if "autopsy" not in formula.lower() and "thrombus" not in formula.lower():
                problems.append("type 4a does not leave an autopsy thrombus branch standing")
        windows = [
            row
            for row in patients
            if "48" in _formula(row[1]) or "48" in str(row[1].get("description") or "")
        ]
        if not windows:
            problems.append("no 48 hour window node")
        else:
            window_ids = {row[0] for row in windows}
            used = [row for row in rules if any(node_id in _formula(row[1]) for node_id in window_ids)]
            if not used:
                problems.append("no rule uses the 48 hour window node")
        stable = [
            row
            for row in rules
            if "stable" in row[0] or "falling" in row[0] or "20" in _formula(row[1])
        ]
        stated = [row for row in stable if "20" in _formula(row[1]) or "20" in str(row[1].get("description") or "")]
        if len(stated) < 2:
            problems.append("fewer than two stable-or-falling nodes state 20%")
        reinfarction = [row for row in rules if "reinfarct" in row[0].lower()]
        if reinfarction:
            _name, data = reinfarction[0]
            formula = _formula(data)
            branches = data.get("inferred_branches")
            parenthesised = "(" in formula and " and " in formula
            listed = isinstance(branches, (list, str)) and bool(branches)
            review = data.get("review") if isinstance(data.get("review"), dict) else {}
            if not parenthesised and not (listed and review.get("verdict")):
                problems.append(
                    "reinfarction is not parenthesised and does not list the unstated branch "
                    "in inferred_branches with a reviewer verdict"
                )
    manifest_path = Path(run_path) / "run_manifest.json"
    audit = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
        extra = manifest.get("extra") if isinstance(manifest.get("extra"), dict) else {}
        audit = extra.get("audit") if isinstance(extra.get("audit"), dict) else {}
    byte_check = manifest_graph_check(run_path) if graph_path.is_file() else "Graph.graphml is missing"
    return {"problems": problems, "audit": audit, "graph_check": byte_check}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python scripts/check_kb_troponin.py RUN_DIR", file=sys.stderr)
        return 2
    report = evaluate(Path(argv[1]))
    print(json.dumps(report["audit"], ensure_ascii=False, indent=2))
    if report["graph_check"]:
        print(f"graph: {report['graph_check']}")
    if report["problems"]:
        for item in report["problems"]:
            print(f"problem: {item}")
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
