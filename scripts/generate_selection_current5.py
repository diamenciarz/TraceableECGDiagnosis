"""Generate the builder source selection ``selection_current5.json``.

Input: Researcher's ``page-ranges-v2-current4.json`` (``final_allow_list`` keyed by ``Name/Version``).
Output: the builder format ``{files: [{name, version, sections}]}`` read by
``graph_building.source_selection.load_source_selection``.

Decision D-A1 (case B spec): ED/39 (prognosis / risk index) is dropped so the cut rule has no exceptions.
Run from the repo root:  python scripts/generate_selection_current5.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "specs" / "caseB-fixes" / "inputs" / "page-ranges-v2-current4.json"
TARGET = ROOT / "data" / "graph_building" / "agents" / "V8" / "selection_current5.json"
# source key -> section ids dropped on top of Researcher's final_allow_list (decision D-A1)
DROPPED = {"ECG_Emergency_Decision_Making/V1": {39}}


def build(source: dict) -> dict:
    files = []
    for key, sections in source["final_allow_list"].items():
        name, version = key.rsplit("/", 1)
        kept = sorted({int(s) for s in sections} - DROPPED.get(key, set()))
        files.append({"name": name, "version": version, "sections": kept})
    return {"files": files}


def main() -> None:
    payload = build(json.loads(SOURCE.read_text(encoding="utf-8")))
    TARGET.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {TARGET} ({sum(len(f['sections']) for f in payload['files'])} sections)")


if __name__ == "__main__":
    main()
