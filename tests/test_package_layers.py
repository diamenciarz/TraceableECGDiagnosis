"""ADR-0001 package layer import rules for src/ and versioned agent packages under data/."""

from __future__ import annotations

import ast
import json
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
ALLOWLIST_PATH = Path(__file__).with_name("package_layers_allowlist.json")

CLI_MODULE_PATHS = frozenset(
    {
        "ecgpipeline/cli.py",
        "ecgpipeline/cli_app.py",
        "ecgpipeline/cli_eval.py",
        "ecgpipeline/cli_datasets.py",
        "ecgpipeline/make_sex_enum_kb.py",
    }
)

PACKAGE_LAYERS: dict[str, int] = {
    "agent_harness": 0,
    "ecgpipeline": 0,
    "run_records": 0,
    "delineation": 1,
    "symptom_detection": 1,
    "evaluation": 1,
    "kb": 1,
    "graph_building": 2,
    "reasoning": 2,
    "literature": 2,
    "mapping": 2,
    "app": 3,
}

# Lower index must not import a higher one.
# symptom_detection may import delineation; evaluation may import both.
ENGINE_PACKAGE_ORDER: dict[str, int] = {
    "delineation": 0,
    "symptom_detection": 1,
    "evaluation": 2,
}

SRC_PACKAGES = frozenset(PACKAGE_LAYERS)

ARCHIVIZED_RUNS = "archivized_runs"
_AGENTS_SUFFIX = "_agents"


@dataclass(frozen=True, slots=True)
class ImportRef:
    line: int
    imported_package: str
    private_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Violation:
    src_rel: str
    line: int
    rule: str
    imported_package: str
    detail: str = ""

    @property
    def edge_key(self) -> tuple[str, str]:
        return (self.src_rel, self.imported_package)

    @property
    def message(self) -> str:
        base = (
            f"{self.src_rel}:{self.line}: {self.rule} "
            f"(imports {self.imported_package})"
        )
        return f"{base} — {self.detail}" if self.detail else base


def is_data_agent_rel(src_rel: str) -> bool:
    parts = src_rel.split("/")
    if ARCHIVIZED_RUNS in parts:
        return False
    if len(parts) >= 3 and parts[0] == "data" and parts[1].endswith(_AGENTS_SUFFIX):
        return True
    return (
        len(parts) >= 4
        and parts[0] == "data"
        and parts[1] == "graph_building"
        and parts[2] == "agents"
    ) or (
        len(parts) >= 5
        and parts[0] == "data"
        and parts[1] == "literature"
        and parts[3] == "generated_documents"
    )


def data_agent_family(src_rel: str) -> str | None:
    if not is_data_agent_rel(src_rel):
        return None
    parts = src_rel.split("/")
    if parts[1] == "literature" and len(parts) >= 5 and parts[3] == "generated_documents":
        return "literature"
    if parts[1].endswith(_AGENTS_SUFFIX):
        return parts[1][: -len(_AGENTS_SUFFIX)]
    return "graph_building"


def module_layer(src_rel: str) -> int:
    if src_rel in CLI_MODULE_PATHS:
        return 3
    if is_data_agent_rel(src_rel):
        return 2
    top = src_rel.split("/", 1)[0]
    if top not in PACKAGE_LAYERS:
        msg = f"unknown package for {src_rel}"
        raise ValueError(msg)
    return PACKAGE_LAYERS[top]


def importer_package(src_rel: str) -> str:
    family = data_agent_family(src_rel)
    if family is not None:
        return family
    return src_rel.split("/", 1)[0]


def _resolve_relative(module_parts: tuple[str, ...], level: int, node_module: str | None) -> str | None:
    if level > len(module_parts):
        return None
    base = module_parts[: len(module_parts) - level]
    if node_module:
        base = (*base, *node_module.split("."))
    if not base:
        return None
    return base[0]


def collect_import_refs(tree: ast.AST, module_parts: tuple[str, ...]) -> list[ImportRef]:
    refs: list[ImportRef] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in SRC_PACKAGES:
                    refs.append(ImportRef(node.lineno, top, ()))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                top = _resolve_relative(module_parts, node.level, node.module)
            elif node.module:
                top = node.module.split(".", 1)[0]
            else:
                top = None
            if not top or top not in SRC_PACKAGES:
                continue
            priv = tuple(
                alias.name
                for alias in node.names
                if alias.name != "*" and alias.name.startswith("_")
            )
            refs.append(ImportRef(node.lineno, top, priv))
    return refs


def violations_for_import(
    src_rel: str,
    imp: ImportRef,
) -> list[Violation]:
    imp_pkg = importer_package(src_rel)
    imp_layer = module_layer(src_rel)
    tgt = imp.imported_package
    tgt_layer = PACKAGE_LAYERS[tgt]

    out: list[Violation] = []

    if tgt_layer > imp_layer:
        out.append(
            Violation(
                src_rel,
                imp.line,
                "layer_up",
                tgt,
                f"layer {imp_layer} -> layer {tgt_layer}",
            )
        )

    if imp_layer == 2 and tgt_layer == 2 and imp_pkg != tgt:
        out.append(
            Violation(
                src_rel,
                imp.line,
                "agent_cross",
                tgt,
                f"{imp_pkg} must not import {tgt}",
            )
        )

    if (
        imp_layer == 1
        and imp_pkg in ENGINE_PACKAGE_ORDER
        and tgt in ENGINE_PACKAGE_ORDER
        and imp_pkg != tgt
        and ENGINE_PACKAGE_ORDER[imp_pkg] < ENGINE_PACKAGE_ORDER[tgt]
    ):
        out.append(
            Violation(
                src_rel,
                imp.line,
                "engine_wrong_direction",
                tgt,
                f"{imp_pkg} must not import {tgt}",
            )
        )

    if imp_pkg != tgt:
        for name in imp.private_names:
            out.append(
                Violation(
                    src_rel,
                    imp.line,
                    "private_cross_package",
                    tgt,
                    f"imports private name {name!r}",
                )
            )

    return out


def file_src_rel(path: Path) -> str:
    if path.is_relative_to(SRC_ROOT):
        return path.relative_to(SRC_ROOT).as_posix()
    return path.relative_to(REPO_ROOT).as_posix()


def scan_file(path: Path) -> list[Violation]:
    src_rel = file_src_rel(path)
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=src_rel)
    module_parts = tuple(src_rel[:-3].split("/"))
    violations: list[Violation] = []
    for imp in collect_import_refs(tree, module_parts):
        violations.extend(violations_for_import(src_rel, imp))
    return violations


def _version_py_files(agents_root: Path) -> Iterator[Path]:
    for version_dir in sorted(path for path in agents_root.iterdir() if path.is_dir()):
        if version_dir.name == ARCHIVIZED_RUNS:
            continue
        for path in sorted(version_dir.rglob("*.py")):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if ARCHIVIZED_RUNS in rel.split("/"):
                continue
            yield path


def iter_agent_layer_py_files(repo_root: Path = REPO_ROOT) -> Iterator[Path]:
    data_root = repo_root / "data"
    if not data_root.is_dir():
        return
    for agents_root in sorted(data_root.glob("*_agents")):
        if agents_root.is_dir():
            yield from _version_py_files(agents_root)
    builder_root = data_root / "graph_building" / "agents"
    if builder_root.is_dir():
        yield from _version_py_files(builder_root)
    literature_root = data_root / "literature"
    if literature_root.is_dir():
        for book_dir in sorted(path for path in literature_root.iterdir() if path.is_dir()):
            generated_root = book_dir / "generated_documents"
            if generated_root.is_dir():
                yield from _version_py_files(generated_root)


def scan_tree(src_root: Path = SRC_ROOT) -> list[Violation]:
    all_v: list[Violation] = []
    for path in sorted(src_root.rglob("*.py")):
        all_v.extend(scan_file(path))
    if src_root == SRC_ROOT:
        for path in iter_agent_layer_py_files():
            all_v.extend(scan_file(path))
    return all_v


def load_allowlist_raw() -> dict:
    return json.loads(ALLOWLIST_PATH.read_text(encoding="utf-8"))


def load_allowlist() -> tuple[frozenset[tuple[str, str]], frozenset[tuple[str, str, str]]]:
    raw = load_allowlist_raw()
    edges = frozenset(tuple(pair) for pair in raw["edges"])
    private = frozenset(tuple(triple) for triple in raw["private_imports"])
    return edges, private


def partition_violations(
    violations: Iterable[Violation],
    allowed_edges: frozenset[tuple[str, str]],
    allowed_private: frozenset[tuple[str, str, str]],
) -> tuple[list[Violation], list[tuple[str, str]], list[tuple[str, str, str]]]:
    unlisted: list[Violation] = []
    seen_edges: set[tuple[str, str]] = set()
    seen_private: set[tuple[str, str, str]] = set()

    for v in violations:
        if v.rule == "private_cross_package":
            name = v.detail.rsplit(" ", 1)[-1].strip("'")
            key = (v.src_rel, v.imported_package, name)
            seen_private.add(key)
            if key not in allowed_private:
                unlisted.append(v)
        else:
            seen_edges.add(v.edge_key)
            if v.edge_key not in allowed_edges:
                unlisted.append(v)

    stale_edges = sorted(allowed_edges - seen_edges)
    stale_private = sorted(allowed_private - seen_private)
    return unlisted, stale_edges, stale_private


def check_sources(
    allowed_edges: frozenset[tuple[str, str]] | None = None,
    allowed_private: frozenset[tuple[str, str, str]] | None = None,
) -> None:
    if allowed_edges is None or allowed_private is None:
        allowed_edges, allowed_private = load_allowlist()

    violations = scan_tree()
    unlisted, stale_edges, stale_private = partition_violations(
        violations, allowed_edges, allowed_private
    )

    errors: list[str] = []
    for v in sorted(unlisted, key=lambda x: (x.src_rel, x.line, x.rule)):
        errors.append(v.message)
    for edge in stale_edges:
        errors.append(f"remove the stale entry: edge {edge[0]!r} -> {edge[1]!r}")
    for triple in stale_private:
        errors.append(
            "remove the stale entry: private import "
            f"{triple[0]!r} from {triple[1]!r} ({triple[2]!r})"
        )
    if errors:
        raise AssertionError("\n".join(errors))


def test_package_layers_match_adr_allowlist() -> None:
    check_sources()


def test_importlib_agent_loads_are_scanned() -> None:
    """A version that executes another version's run.py cannot hide that file.

    The target stays in the scanned tree, so its layer edges are allow-listed
    on the target itself. V3 mapping loads V2 this way and does not add an edge.
    """
    scanned = {path.relative_to(REPO_ROOT).as_posix() for path in iter_agent_layer_py_files()}
    loads: list[tuple[str, str]] = []
    for path in iter_agent_layer_py_files():
        text = path.read_text(encoding="utf-8")
        if "spec_from_file_location" not in text:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if 'parent / "V2" / "run.py"' not in text:
            raise AssertionError(f"{rel} loads a file the layer test does not resolve")
        target = str(Path(rel).parent.parent / "V2" / "run.py")
        if target not in scanned:
            raise AssertionError(f"{rel} loads {target}, which is outside the layer scan")
        loads.append((rel, target))
    assert loads == [("data/mapping_agents/V3/run.py", "data/mapping_agents/V2/run.py")]
    v3_violations = scan_file(REPO_ROOT / "data/mapping_agents/V3/run.py")
    assert v3_violations == []
    v2_edges = {v.edge_key for v in scan_file(REPO_ROOT / "data/mapping_agents/V2/run.py")}
    allowed, _private = load_allowlist()
    assert v2_edges
    assert v2_edges <= allowed


def allowlist_ceiling_errors(raw: dict) -> list[str]:
    """Ceilings must equal row counts. Going up needs Stan; going down uses the regenerator."""
    errors: list[str] = []
    edge_count = len(raw["edges"])
    private_count = len(raw["private_imports"])
    edge_ceiling = int(raw["edge_ceiling"])
    private_ceiling = int(raw["private_ceiling"])
    if edge_count > edge_ceiling:
        errors.append(
            f"allow-list has {edge_count} back-edges but ceiling is {edge_ceiling}; "
            "raising the ceiling needs Stan's approval"
        )
    elif edge_count < edge_ceiling:
        errors.append(
            f"allow-list has {edge_count} back-edges but ceiling is {edge_ceiling}; "
            "run python tests/test_package_layers.py to lower edge_ceiling and update ADR-0001"
        )
    if private_count > private_ceiling:
        errors.append(
            f"allow-list has {private_count} private imports but ceiling is "
            f"{private_ceiling}; raising the ceiling needs Stan's approval"
        )
    elif private_count < private_ceiling:
        errors.append(
            f"allow-list has {private_count} private imports but ceiling is "
            f"{private_ceiling}; run python tests/test_package_layers.py to lower "
            "private_ceiling and update ADR-0001"
        )
    return errors


def test_allowlist_counts_match_ceilings() -> None:
    errors = allowlist_ceiling_errors(load_allowlist_raw())
    if errors:
        raise AssertionError("\n".join(errors))


def test_allowlist_counts_below_ceiling_must_run_regenerator() -> None:
    raw = {
        "edge_ceiling": 5,
        "private_ceiling": 2,
        "edges": [["a.py", "app"]],
        "private_imports": [["a.py", "app", "_x"]],
    }
    errors = allowlist_ceiling_errors(raw)
    assert len(errors) == 2
    assert all("tests/test_package_layers.py" in error for error in errors)


def test_hand_deleted_row_then_new_edge_needs_stan() -> None:
    """Slack under the ceiling must not leave room to swap in a new back-edge row."""
    fixed_edges = [[f"fixed{i}.py", "app"] for i in range(59)]
    raw_slack = {
        "edge_ceiling": 60,
        "private_ceiling": 0,
        "edges": fixed_edges,
        "private_imports": [],
    }
    assert allowlist_ceiling_errors(raw_slack)
    tightened = {
        "edge_ceiling": 59,
        "private_ceiling": 0,
        "edges": fixed_edges,
        "private_imports": [],
    }
    assert allowlist_ceiling_errors(tightened) == []
    tightened["edges"] = fixed_edges + [["new_back_edge.py", "app"]]
    errors = allowlist_ceiling_errors(tightened)
    assert len(errors) == 1
    assert "Stan's approval" in errors[0]


def test_allowlist_count_above_ceiling_needs_stan_approval() -> None:
    raw = {
        "edge_ceiling": 0,
        "private_ceiling": 0,
        "edges": [["a.py", "app"]],
        "private_imports": [["a.py", "app", "_x"]],
    }
    errors = allowlist_ceiling_errors(raw)
    assert len(errors) == 2
    assert all("Stan's approval" in error for error in errors)


TESTS_ROOT = Path(__file__).resolve().parent


def _app_run_files_import_needle() -> str:
    return "app." + "run_files"


def _py_paths_with_needle(root: Path, needle: str) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*.py")
        if needle in path.read_text(encoding="utf-8")
    )


def test_sta389_app_run_files_module_removed() -> None:
    assert not (SRC_ROOT / "app" / "run_files.py").is_file()


def test_sta389_no_app_run_files_import_references() -> None:
    needle = _app_run_files_import_needle()
    hits = _py_paths_with_needle(SRC_ROOT, needle)
    hits.extend(_py_paths_with_needle(TESTS_ROOT, needle))
    assert hits == []


def test_sta389_guard_needle_does_not_match_guard_source() -> None:
    needle = _app_run_files_import_needle()
    assert needle not in Path(__file__).read_text(encoding="utf-8")


def test_sta389_run_files_imports_only_graph_building() -> None:
    rel = "graph_building/run_files.py"
    path = SRC_ROOT / rel
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    module_parts = tuple(rel[:-3].split("/"))
    pkgs = {ref.imported_package for ref in collect_import_refs(tree, module_parts)}
    assert pkgs <= {"graph_building"}


# --- unit tests on in-memory AST fixtures ---


def _violations_from_source(src_rel: str, source: str) -> list[Violation]:
    tree = ast.parse(source)
    module_parts = tuple(src_rel[:-3].split("/"))
    out: list[Violation] = []
    for imp in collect_import_refs(tree, module_parts):
        out.extend(violations_for_import(src_rel, imp))
    return out


def test_fixture_new_layer_violation_is_caught() -> None:
    src = "from app import main\n"
    vs = _violations_from_source("reasoning/example.py", src)
    assert any(v.rule == "layer_up" for v in vs)
    unlisted, _, _ = partition_violations(vs, frozenset(), frozenset())
    assert unlisted


def test_fixture_stale_allowlist_entry_is_caught() -> None:
    vs = _violations_from_source("reasoning/example.py", "import run_records\n")
    assert not vs
    _, stale, _ = partition_violations(
        vs, frozenset({("reasoning/example.py", "app")}), frozenset()
    )
    assert stale == [("reasoning/example.py", "app")]


def test_fixture_function_local_import_is_caught() -> None:
    src = "def f():\n    from graph_building import progress\n"
    vs = _violations_from_source("reasoning/local.py", src)
    assert any(v.rule == "agent_cross" for v in vs)
    assert vs[0].line == 2


def test_fixture_engine_order_symptom_detection_must_not_import_evaluation() -> None:
    src = "from evaluation import common\n"
    vs = _violations_from_source("symptom_detection/example.py", src)
    assert any(v.rule == "engine_wrong_direction" for v in vs)


def test_fixture_engine_order_delineation_must_not_import_evaluation() -> None:
    src = "from evaluation.openecg_pin import require_verified\n"
    vs = _violations_from_source("delineation/example.py", src)
    assert any(v.rule == "engine_wrong_direction" for v in vs)


def test_fixture_engine_order_delineation_must_not_import_symptom_detection() -> None:
    src = "from symptom_detection import beat_ir\n"
    vs = _violations_from_source("delineation/example.py", src)
    assert any(v.rule == "engine_wrong_direction" for v in vs)


def test_fixture_evaluation_may_import_lower_engine_packages() -> None:
    src = "from delineation import delineation_utils\nfrom symptom_detection import beat_ir\n"
    vs = _violations_from_source("evaluation/example.py", src)
    assert not any(v.rule == "engine_wrong_direction" for v in vs)


def test_fixture_symptom_detection_may_import_delineation() -> None:
    src = "from delineation.delineation_utils import Signal\n"
    vs = _violations_from_source("symptom_detection/example.py", src)
    assert not any(v.rule == "engine_wrong_direction" for v in vs)


def test_data_agent_paths_are_layer_2_families() -> None:
    assert module_layer("data/reasoning_agents/V8/run.py") == 2
    assert importer_package("data/reasoning_agents/V8/run.py") == "reasoning"
    assert module_layer("data/graph_building/agents/V2/run.py") == 2
    assert importer_package("data/graph_building/agents/V2/run.py") == "graph_building"
    assert module_layer("data/mapping_agents/V1/run.py") == 2
    assert importer_package("data/mapping_agents/V1/run.py") == "mapping"
    rel = "data/literature/Fourth_Definition_of_MI_2018/generated_documents/V2/interface.py"
    assert module_layer(rel) == 2
    assert importer_package(rel) == "literature"
    assert not is_data_agent_rel("data/graph_building/archivized_runs/V1/run.py")
    assert not is_data_agent_rel("data/graph_building/agents/archivized_runs/V1/run.py")


def test_fixture_data_agent_upward_import_is_caught() -> None:
    src = "from app.ui_preferences import PREFERENCES_PATH\n"
    vs = _violations_from_source("data/graph_building/agents/V2/run.py", src)
    assert any(v.rule == "layer_up" and v.imported_package == "app" for v in vs)


def test_fixture_data_agent_cross_import_is_caught() -> None:
    src = "from graph_building.control import stop_mode\n"
    vs = _violations_from_source("data/reasoning_agents/V8/run.py", src)
    assert any(v.rule == "agent_cross" for v in vs)


def test_fixture_data_agent_may_import_its_own_package() -> None:
    src = "from graph_building.runner import AgentCallbacks\n"
    vs = _violations_from_source("data/graph_building/agents/V7/run.py", src)
    assert vs == []


def test_agent_scan_skips_archivized_runs() -> None:
    rels = [path.relative_to(REPO_ROOT).as_posix() for path in iter_agent_layer_py_files()]
    assert rels
    assert all(ARCHIVIZED_RUNS not in rel.split("/") for rel in rels)
    assert any(rel.startswith("data/mapping_agents/") for rel in rels)
    assert any(rel.startswith("data/graph_building/agents/") for rel in rels)
    assert any(rel.startswith("data/reasoning_agents/") for rel in rels)


def test_literature_generated_documents_interface_py_is_scanned() -> None:
    rels = [path.relative_to(REPO_ROOT).as_posix() for path in iter_agent_layer_py_files()]
    expected = {
        "data/literature/AHA_Ischemia_Infarction_2009_PartVI/generated_documents/V1/interface.py",
        "data/literature/AHA_Standard_Statements_2007_PartII/generated_documents/V1/interface.py",
        "data/literature/ECG_Emergency_Decision_Making/generated_documents/V1/interface.py",
        "data/literature/Fourth_Definition_of_MI_2018/generated_documents/V1/interface.py",
        "data/literature/Fourth_Definition_of_MI_2018/generated_documents/V2/interface.py",
    }
    assert expected <= set(rels)
    for rel in expected:
        vs = scan_file(REPO_ROOT / rel)
        assert vs == []


# --- STA-271: evaluation must never import or name clinician annotations ---


_EVALUATION_SCAN = (
    SRC_ROOT / "evaluation",
    SRC_ROOT / "app" / "evaluation_service.py",
)

_ACTIVE_KB_FUNCS = frozenset(
    {
        "active_kb_info",
        "resolve_active_kb",
        "load_stored_active_kb",
        "save_active_kb",
    }
)


def _evaluation_python_files() -> list[Path]:
    files: list[Path] = []
    root = _EVALUATION_SCAN[0]
    files.extend(sorted(root.rglob("*.py")))
    files.append(_EVALUATION_SCAN[1])
    return files


def evaluation_layer_python_files() -> list[Path]:
    """STA-295/STA-301: evaluation package, app/evaluation_*.py, and CLI eval."""
    files = sorted((SRC_ROOT / "evaluation").rglob("*.py"))
    files.extend(sorted((SRC_ROOT / "app").glob("evaluation_*.py")))
    files.append(SRC_ROOT / "ecgpipeline" / "cli_eval.py")
    return files


def evaluation_annotation_leaks(source: str) -> list[str]:
    """Import of app.annotations (any form) or the string annotations.json."""
    leaks: list[str] = []
    if "annotations.json" in source:
        leaks.append("annotations.json")
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return leaks
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "app.annotations" or alias.name.startswith("app.annotations."):
                    leaks.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "app.annotations" or module.startswith("app.annotations."):
                leaks.append(f"from {module} import ...")
            if module == "app" and any(alias.name == "annotations" for alias in node.names):
                leaks.append("from app import annotations")
    return leaks


def test_evaluation_must_not_import_annotations_or_mention_annotations_json() -> None:
    errors: list[str] = []
    for path in _evaluation_python_files():
        source = path.read_text(encoding="utf-8")
        rel = path.relative_to(SRC_ROOT).as_posix()
        for leak in evaluation_annotation_leaks(source):
            errors.append(f"{rel}: {leak}")
    assert errors == []


def evaluation_active_kb_leaks(source: str) -> list[str]:
    """Import or call of the active-KB lookup, or a read of active_kb.json."""
    leaks: list[str] = []
    if "active_kb.json" in source:
        leaks.append("active_kb.json")
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return leaks
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "app.active_kb" or alias.name.startswith("app.active_kb."):
                    leaks.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "app.active_kb" or module.startswith("app.active_kb."):
                leaks.append(f"from {module} import ...")
            if module == "app" and any(alias.name == "active_kb" for alias in node.names):
                leaks.append("from app import active_kb")
            for alias in node.names:
                if alias.name in _ACTIVE_KB_FUNCS:
                    leaks.append(f"from {module} import {alias.name}")
        elif isinstance(node, ast.Call):
            func = node.func
            name = None
            if isinstance(func, ast.Name):
                name = func.id
            elif isinstance(func, ast.Attribute):
                name = func.attr
            if name in _ACTIVE_KB_FUNCS:
                leaks.append(f"call {name}")
    return leaks


def evaluation_active_kb_violations(files: list[Path] | None = None) -> list[str]:
    errors: list[str] = []
    for path in files if files is not None else evaluation_layer_python_files():
        source = path.read_text(encoding="utf-8")
        try:
            rel = path.relative_to(SRC_ROOT).as_posix()
        except ValueError:
            rel = path.as_posix()
        for leak in evaluation_active_kb_leaks(source):
            errors.append(f"{rel}: {leak}")
    return errors


def test_evaluation_must_not_read_active_kb() -> None:
    assert evaluation_active_kb_violations() == []


def test_fixture_evaluation_active_kb_read_is_caught(tmp_path: Path) -> None:
    offending = tmp_path / "evaluation" / "leaky.py"
    offending.parent.mkdir(parents=True)
    offending.write_text(
        "from app.active_kb import resolve_active_kb, active_kb_info\n"
        "from app import active_kb\n"
        "import app.active_kb\n"
        "def f():\n"
        "    info = active_kb_info()\n"
        "    resolve_active_kb(active_kb.SETTINGS_PATH)\n"
        "    path = 'active_kb.json'\n",
        encoding="utf-8",
    )
    leaks = evaluation_active_kb_leaks(offending.read_text(encoding="utf-8"))
    assert "from app.active_kb import ..." in leaks
    assert "from app.active_kb import resolve_active_kb" in leaks
    assert "from app.active_kb import active_kb_info" in leaks
    assert "from app import active_kb" in leaks
    assert "import app.active_kb" in leaks
    assert "call active_kb_info" in leaks
    assert "call resolve_active_kb" in leaks
    assert "active_kb.json" in leaks


def test_fixture_evaluation_annotations_import_is_caught(tmp_path: Path) -> None:
    offending = tmp_path / "evaluation" / "leaky.py"
    offending.parent.mkdir(parents=True)
    offending.write_text(
        "from app.annotations import render_annotations_document\n"
        "from app import annotations\n"
        "import app.annotations\n"
        "def f():\n"
        "    from app.annotations import AnnotationsPutRequest\n"
        "    path = 'annotations.json'\n",
        encoding="utf-8",
    )
    source = offending.read_text(encoding="utf-8")
    leaks = evaluation_annotation_leaks(source)
    assert "from app.annotations import ..." in leaks
    assert "from app import annotations" in leaks
    assert "import app.annotations" in leaks
    assert "annotations.json" in leaks


def _violations_to_allowlist_keys(
    violations: Iterable[Violation],
) -> tuple[set[tuple[str, str]], set[tuple[str, str, str]]]:
    edges: set[tuple[str, str]] = set()
    private: set[tuple[str, str, str]] = set()
    for v in violations:
        if v.rule == "private_cross_package":
            name = v.detail.rsplit(" ", 1)[-1].strip("'")
            private.add((v.src_rel, v.imported_package, name))
        else:
            edges.add(v.edge_key)
    return edges, private


@dataclass(frozen=True, slots=True)
class RegeneratorResult:
    """``payload`` is None when the file must not be rewritten."""

    payload: dict | None
    refused: tuple[str, ...]


def regenerate_allowlist(raw: dict, violations: Iterable[Violation]) -> RegeneratorResult:
    """Drop stale rows and lower ceilings. Never add a row or raise a ceiling.

    New violations are refused and the file is left untouched. This is what
    ``python tests/test_package_layers.py`` runs.
    """
    allowed_edges = {tuple(pair) for pair in raw["edges"]}
    allowed_private = {tuple(triple) for triple in raw["private_imports"]}
    edge_ceiling = int(raw["edge_ceiling"])
    private_ceiling = int(raw["private_ceiling"])
    seen_edges, seen_private = _violations_to_allowlist_keys(violations)

    refused: list[str] = []
    for edge in sorted(seen_edges - allowed_edges):
        refused.append(f"refusing to add new allow-list edge: {edge[0]!r} -> {edge[1]!r}")
    for triple in sorted(seen_private - allowed_private):
        refused.append(
            "refusing to add new allow-list private import: "
            f"{triple[0]!r} from {triple[1]!r} ({triple[2]!r})"
        )
    if refused:
        return RegeneratorResult(None, tuple(refused))

    kept_edges = allowed_edges & seen_edges
    kept_private = allowed_private & seen_private
    next_edge_ceiling = len(kept_edges)
    next_private_ceiling = len(kept_private)
    if next_edge_ceiling > edge_ceiling or next_private_ceiling > private_ceiling:
        raise AssertionError("regenerator must not raise a ceiling")

    needs_rewrite = (
        kept_edges != allowed_edges
        or kept_private != allowed_private
        or edge_ceiling != next_edge_ceiling
        or private_ceiling != next_private_ceiling
    )
    if not needs_rewrite:
        return RegeneratorResult(None, ())

    payload = {
        key: value
        for key, value in raw.items()
        if key not in {"edge_ceiling", "private_ceiling", "edges", "private_imports"}
    }
    payload["edge_ceiling"] = next_edge_ceiling
    payload["private_ceiling"] = next_private_ceiling
    payload["edges"] = [list(pair) for pair in sorted(kept_edges)]
    payload["private_imports"] = [list(triple) for triple in sorted(kept_private)]
    return RegeneratorResult(payload, ())


def regenerator_change_message(raw: dict, payload: dict) -> str:
    """Say what the rewrite did. A sync-only run did not remove a row."""
    edges_before = {tuple(pair) for pair in raw["edges"]}
    edges_after = {tuple(pair) for pair in payload["edges"]}
    private_before = {tuple(triple) for triple in raw["private_imports"]}
    private_after = {tuple(triple) for triple in payload["private_imports"]}
    detail = (
        f"edges {len(raw['edges'])} -> {len(payload['edges'])} "
        f"(ceiling {raw['edge_ceiling']} -> {payload['edge_ceiling']}), "
        f"private_imports {len(raw['private_imports'])} -> {len(payload['private_imports'])} "
        f"(ceiling {raw['private_ceiling']} -> {payload['private_ceiling']})"
    )
    if edges_before == edges_after and private_before == private_after:
        return f"synced the ceilings; {detail}"
    return f"removed stale entries; {detail}"


def test_regenerator_sync_only_message_says_it_synced_the_ceilings() -> None:
    raw = {
        "edge_ceiling": 2,
        "private_ceiling": 2,
        "edges": [["a.py", "app"]],
        "private_imports": [["a.py", "app", "_x"]],
    }
    payload = {
        "edge_ceiling": 1,
        "private_ceiling": 1,
        "edges": [["a.py", "app"]],
        "private_imports": [["a.py", "app", "_x"]],
    }
    message = regenerator_change_message(raw, payload)
    assert message.startswith("synced the ceilings;")
    assert "edges 1 -> 1" in message
    assert "removed stale entries" not in message

    dropped = regenerator_change_message(
        {
            "edge_ceiling": 2,
            "private_ceiling": 1,
            "edges": [["a.py", "app"], ["stale.py", "app"]],
            "private_imports": [["a.py", "app", "_x"]],
        },
        {
            "edge_ceiling": 1,
            "private_ceiling": 1,
            "edges": [["a.py", "app"]],
            "private_imports": [["a.py", "app", "_x"]],
        },
    )
    assert dropped.startswith("removed stale entries;")


def test_regenerator_drops_stale_rows_and_lowers_ceilings() -> None:
    raw = {
        "_comment": "keep",
        "edge_ceiling": 10,
        "private_ceiling": 4,
        "edges": [["a.py", "app"], ["stale.py", "app"]],
        "private_imports": [["a.py", "app", "_x"], ["stale.py", "app", "_z"]],
    }
    violations = [
        Violation("a.py", 1, "layer_up", "app"),
        Violation("a.py", 2, "private_cross_package", "app", "imports private name '_x'"),
    ]
    result = regenerate_allowlist(raw, violations)
    assert result.refused == ()
    assert result.payload is not None
    assert result.payload["_comment"] == "keep"
    assert result.payload["edges"] == [["a.py", "app"]]
    assert result.payload["private_imports"] == [["a.py", "app", "_x"]]
    assert result.payload["edge_ceiling"] == 1
    assert result.payload["private_ceiling"] == 1
    assert result.payload["edge_ceiling"] < raw["edge_ceiling"]
    assert result.payload["private_ceiling"] < raw["private_ceiling"]


def test_regenerator_refuses_to_add_rows() -> None:
    raw = {
        "edge_ceiling": 1,
        "private_ceiling": 0,
        "edges": [["a.py", "app"]],
        "private_imports": [],
    }
    violations = [
        Violation("a.py", 1, "layer_up", "app"),
        Violation("b.py", 1, "layer_up", "app"),
        Violation("c.py", 3, "private_cross_package", "app", "imports private name '_n'"),
    ]
    result = regenerate_allowlist(raw, violations)
    assert result.payload is None
    assert any("b.py" in line and "refusing to add" in line for line in result.refused)
    assert any("_n" in line and "refusing to add" in line for line in result.refused)


def test_regenerator_raises_when_a_ceiling_would_rise() -> None:
    """Live rows above the stored ceiling must not be written back higher."""
    raw = {
        "edge_ceiling": 1,
        "private_ceiling": 1,
        "edges": [["a.py", "app"], ["b.py", "app"]],
        "private_imports": [["a.py", "app", "_x"], ["b.py", "app", "_y"]],
    }
    violations = [
        Violation("a.py", 1, "layer_up", "app"),
        Violation("b.py", 1, "layer_up", "app"),
        Violation("a.py", 2, "private_cross_package", "app", "imports private name '_x'"),
        Violation("b.py", 2, "private_cross_package", "app", "imports private name '_y'"),
    ]
    with pytest.raises(AssertionError, match="regenerator must not raise a ceiling"):
        regenerate_allowlist(raw, violations)


def test_regenerator_never_raises_a_ceiling() -> None:
    violations = [
        Violation("a.py", 1, "layer_up", "app"),
        Violation("b.py", 1, "layer_up", "app"),
        Violation("a.py", 2, "private_cross_package", "app", "imports private name '_x'"),
        Violation("b.py", 2, "private_cross_package", "app", "imports private name '_y'"),
    ]
    sync = regenerate_allowlist(
        {
            "edge_ceiling": 2,
            "private_ceiling": 2,
            "edges": [["a.py", "app"], ["b.py", "app"]],
            "private_imports": [["a.py", "app", "_x"], ["b.py", "app", "_y"]],
        },
        violations,
    )
    assert sync.payload is None
    assert sync.refused == ()

    # Ceiling slack with matching rows syncs down on rewrite.
    slack = regenerate_allowlist(
        {
            "edge_ceiling": 2,
            "private_ceiling": 2,
            "edges": [["a.py", "app"]],
            "private_imports": [["a.py", "app", "_x"]],
        },
        [
            Violation("a.py", 1, "layer_up", "app"),
            Violation("a.py", 2, "private_cross_package", "app", "imports private name '_x'"),
        ],
    )
    assert slack.payload is not None
    assert slack.payload["edge_ceiling"] == 1
    assert slack.payload["private_ceiling"] == 1

    # A stale private row is dropped, but the edge ceiling stays below a raise.
    shrink = regenerate_allowlist(
        {
            "edge_ceiling": 1,
            "private_ceiling": 2,
            "edges": [["a.py", "app"]],
            "private_imports": [["a.py", "app", "_x"], ["gone.py", "app", "_z"]],
        },
        [
            Violation("a.py", 1, "layer_up", "app"),
            Violation("a.py", 2, "private_cross_package", "app", "imports private name '_x'"),
        ],
    )
    assert shrink.payload is not None
    assert shrink.payload["edge_ceiling"] == 1
    assert shrink.payload["private_ceiling"] == 1
    assert shrink.payload["edges"] == [["a.py", "app"]]
    assert shrink.payload["private_imports"] == [["a.py", "app", "_x"]]


# --- STA-341 B1: agent callers load labels only through load_agent_signal ---

# Agent-facing modules. ``load_signal`` returns every parsed label.json field;
# these modules must use ``load_agent_signal`` (labels reduced to the named
# agent keys). A symbol use outside an exemption below fails the scan.
_AGENT_CALLER_MODULES = (
    "reasoning/seed.py",
    "reasoning/rerun.py",
    "reasoning/long_signal.py",
    "reasoning/report_measurements.py",
    "app/case_session.py",
    "app/signal_service.py",
)
_BANNED_AGENT_SYMBOLS = frozenset({"load_signal"})
# (module, enclosing function) pairs that may name a banned symbol, with why.
_AGENT_SYMBOL_EXEMPTIONS: dict[tuple[str, str], str] = {
    ("app/signal_service.py", "<module>"): "import binds the name for the viewer path below",
    ("app/signal_service.py", "_evaluate_signal_against_graph_unlocked"): (
        "builds the viewer payload; regions and events are drawn, not sent to an agent"
    ),
}
# Old names kept as aliases for one release. Nothing under src/ may use them
# except their definition modules.
_DEPRECATED_ALIAS_DEFINITIONS = {
    "reasoning_label_opt_in": "symptom_detection/signal_eval.py",
    "REASONING_LABEL_KEYS": "kb/qualifier_context.py",
}


def _banned_symbol_uses(tree: ast.AST, banned: frozenset[str]) -> list[tuple[int, str, str]]:
    found: list[tuple[int, str, str]] = []

    def visit(node: ast.AST, scope: str) -> None:
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else scope
            if isinstance(child, ast.Name) and child.id in banned:
                found.append((child.lineno, scope, child.id))
            elif isinstance(child, ast.Attribute) and child.attr in banned:
                found.append((child.lineno, scope, child.attr))
            elif isinstance(child, ast.ImportFrom):
                for alias in child.names:
                    if alias.name in banned:
                        found.append((child.lineno, scope, alias.name))
            visit(child, inner)

    visit(tree, "<module>")
    return found


def _agent_symbol_violations(src_root: Path) -> list[str]:
    problems: list[str] = []
    for rel in _AGENT_CALLER_MODULES:
        tree = ast.parse((src_root / rel).read_text(encoding="utf-8"))
        for line, scope, name in _banned_symbol_uses(tree, _BANNED_AGENT_SYMBOLS):
            if (rel, scope) not in _AGENT_SYMBOL_EXEMPTIONS:
                problems.append(f"{rel}:{line}: {name} in {scope}")
    for path in sorted(src_root.rglob("*.py")):
        rel = path.relative_to(src_root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for line, scope, name in _banned_symbol_uses(tree, frozenset(_DEPRECATED_ALIAS_DEFINITIONS)):
            if rel != _DEPRECATED_ALIAS_DEFINITIONS[name]:
                problems.append(f"{rel}:{line}: deprecated alias {name} in {scope}")
    return problems


def test_sta341_agent_callers_use_load_agent_signal() -> None:
    assert _agent_symbol_violations(SRC_ROOT) == []


def test_sta341_exemptions_are_live() -> None:
    """An exemption that no longer matches a use is stale and must be removed."""
    live: set[tuple[str, str]] = set()
    for rel in _AGENT_CALLER_MODULES:
        tree = ast.parse((SRC_ROOT / rel).read_text(encoding="utf-8"))
        for _line, scope, _name in _banned_symbol_uses(tree, _BANNED_AGENT_SYMBOLS):
            live.add((rel, scope))
    assert set(_AGENT_SYMBOL_EXEMPTIONS) <= live


def test_sta341_fixture_load_signal_in_agent_module_is_caught(tmp_path: Path) -> None:
    for rel in _AGENT_CALLER_MODULES:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x = 1\n", encoding="utf-8")
    seed = tmp_path / "reasoning/seed.py"
    seed.write_text(
        "from symptom_detection.signal_eval import load_signal\n"
        "def run():\n    return load_signal('a', 'b', 'c')\n",
        encoding="utf-8",
    )
    problems = _agent_symbol_violations(tmp_path)
    assert any("reasoning/seed.py:1" in item for item in problems)
    assert any("reasoning/seed.py:3" in item and "run" in item for item in problems)


def test_demo_cases_writer_stays_retired() -> None:
    """STA-251 (4g): the STAFF III demo writer is retired. No file, path or import survives.

    The needles are built at runtime so this guard cannot match its own source.
    """
    stem = "demo_cases"
    for rel in (f"src/evaluation/{stem}.py", f"src/app/{stem}.py"):
        assert not (REPO_ROOT / rel).exists(), rel
    package_needle = "evaluation" + "." + stem
    path_needle = "/" + stem + ".py"
    scanned = [*sorted((REPO_ROOT / "src").rglob("*.py")), *sorted((REPO_ROOT / "tests").rglob("*.py"))]
    scanned.append(REPO_ROOT / "src/ecgpipeline.egg-info/SOURCES.txt")
    hits = []
    for path in scanned:
        text = path.read_text(encoding="utf-8")
        if package_needle in text or path_needle in text:
            hits.append(path.relative_to(REPO_ROOT).as_posix())
    assert not hits, hits


if __name__ == "__main__":
    # Drop stale allow-list rows and lower ceilings. Never add rows or raise a ceiling.
    raw = load_allowlist_raw()
    result = regenerate_allowlist(raw, scan_tree())
    if result.refused:
        for line in result.refused:
            print(line)
        print(
            "Add entries manually after Stan approves; "
            "the regenerator only removes stale rows and lowers ceilings."
        )
        sys.exit(1)
    if result.payload is None:
        print(
            f"allow-list unchanged: edges={len(raw['edges'])}, "
            f"private_imports={len(raw['private_imports'])}"
        )
        sys.exit(0)
    ALLOWLIST_PATH.write_text(
        json.dumps(result.payload, indent=2) + "\n",
        encoding="utf-8",
    )
    print(regenerator_change_message(raw, result.payload))
