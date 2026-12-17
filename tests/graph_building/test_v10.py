import ast
from pathlib import Path

from graph_building import subagents
from graph_building.tools import get_book_tools


def test_spawn_research_has_no_file_argument():
    source = Path(subagents.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    found = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "spawn_research_subagent":
            found = node
            break
    assert found is not None
    names = [arg.arg for arg in found.args.args]
    assert "file" not in names
    assert "files" not in names
    assert "goal" in names
    assert "source_ids" in names


def test_get_book_tools_omits_document_overview():
    names = [item.name for item in get_book_tools()]
    assert "list_files" in names
    assert "list_sections" in names
    assert "get_sections" in names
    assert "get_section" not in names
    assert "find_sections_about" in names
    assert "find_sections_mentioning" in names
    assert "find_exact_text" in names
    assert "search_documents" not in names
    assert "get_document_overview" not in names
