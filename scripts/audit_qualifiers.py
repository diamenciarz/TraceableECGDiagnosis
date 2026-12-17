#!/usr/bin/env python3
"""Count Qualifier structure on a GraphML file. No LLM."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from graph_building.GraphBuilder import GraphBuilder
from graph_building.qualifier_audit import audit_qualifiers, format_table


def _load_graph(path: Path):
    builder = GraphBuilder()
    builder.set_persist_quotes(False)
    builder.load_graph(path)
    return builder.G


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Count Qualifier structure on a GraphML file (no LLM).",
    )
    parser.add_argument("graphml", help="Path to a GraphML file.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit counts as JSON instead of a table.",
    )
    args = parser.parse_args(argv)
    path = Path(args.graphml)
    if not path.is_file():
        print(f"Error: GraphML not found: {path}", file=sys.stderr)
        return 1
    counts = audit_qualifiers(_load_graph(path))
    if args.json:
        print(json.dumps(counts, indent=2, ensure_ascii=False))
    else:
        print(format_table(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
