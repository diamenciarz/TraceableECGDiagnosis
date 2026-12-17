"""STA-413: closed-grammar formulas, Kleene unknown, and reasoning keys.

Own choices recorded with the tests:

- Expression depth counts expression nodes only (not ``Load`` or operator
  tokens). The root is depth 1, so 63 nested ``not``s plus a name is depth 64.
- Parentheses are counted on the source because the AST drops them.
- A list literal is allowed only as the right-hand side of ``in`` / ``not in``
  or as the single argument of ``any``, ``all``, ``min``, or ``max``.
- Text-literal arithmetic is rejected by the gate. A name times a number is
  allowed by the gate and unknown at runtime when the name is text.
- Ordering of mixed types is unknown. ``==`` / ``!=`` of different types stays
  a boolean (``"male" == 5`` is false).
- AC6a uses a synthetic graph in which every diagnosis has a rule and every
  input is present, so the zero-rule change is outside that equality and is
  covered by AC8. The golden stores the master snapshot taken before this
  change. The test reruns only the new interpreter.
- Test formula literals are ``formula=`` string constants, dict values for the
  key ``formula``, and assignments to names containing ``formula``, in
  ``tests/**/*.py`` outside this module. That count is not the spec's 186;
  the GraphML census is ``git ls-files '*.graphml'`` (47 files, 2364 formula
  nodes, 719 distinct). Gitignored local runs are not part of that census.
"""

from __future__ import annotations

import ast
import builtins
import io
import json
import re
import subprocess
import time
import traceback
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from app.cache_keys import (
    CONTEXT_TABS_INPUT_FIELDS,
    build_reasoning_inputs,
    build_rule_inputs,
    judge_key,
    reasoning_key_hash,
    rule_key_hash,
)
from ecgpipeline.atomic_io import write_text_atomic
from evaluation.diagnosis_metrics import states_from_rules
from evaluation.plan import (
    DELINEATION_INPUT_FIELDS,
    PATIENT_VALUES_INPUT_FIELDS,
    REASONING_INPUT_FIELDS,
    V10_REASONING_KEY_FIELDS,
)
from evaluation.setup import reasoning_dependencies, rules_dependencies, stage_key
from graph_building.GraphBuilder import GraphBuilder
from graph_building.history_wrap import get_history_graph_tools
from graph_building.node_history import NodeHistoryLog
from kb.quote_spans import SectionRecord
from reasoning.case_builder import (
    MATH_STATUS_PENDING,
    MATH_STATUS_UNKNOWN,
    MATH_STATUS_UNKNOWN_NO_RULE,
    build_case_store,
    math_status_from_rules,
)
from reasoning.mapped_context import v10_key_inputs
from reasoning.preclose import STATUS_OPEN, preclose_uncontested_rows
from reasoning.report_render import render_code_sections
from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.beat_ir import BeatBoundary, DelineationIR, HeartbeatRecord
from symptom_detection.formula_engine import (
    ALLOWED_GRAMMAR,
    MAX_CHARS,
    MAX_DEPTH,
    MAX_INT_ABS,
    MAX_TEXT,
    FormulaRejected,
    check_formula,
    evaluate_formula,
)
from symptom_detection.kleene_logic import RULE_LOGIC_VERSION
from symptom_detection.rule_cache import RULE_CACHE_VERSION, _entry_matches

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).resolve().parent / "goldens" / "sta413_formula_delta.json"
QUOTE = "ST elevation in lead III exceeds lead II."
S1 = "Book/V2/0"

ATTACKS = [
    ("().__class__.__base__.__subclasses__()", "an attribute"),
    ("().__class__.__mro__[1].__init__.__globals__", "an attribute"),
    ("__import__('os')", "a call to __import__"),
    ("__builtins__", "a dunder name"),
    ("_logical_and(a, b)", "a call to _logical_and"),
    ("eval('1')", "a call to eval"),
    ("exec('1')", "a call to exec"),
    ("getattr(a, 'x')", "a call to getattr"),
    ("open('x')", "a call to open"),
    ("type(a)", "a call to type"),
    ("globals()", "a call to globals"),
    ("lambda: 1", "a lambda"),
    ("[a for a in b]", "a comprehension"),
    ("{a for a in b}", "a comprehension"),
    ("{a: b for a in c}", "a comprehension"),
    ("(a for a in b)", "a generator"),
    ("(a := 1)", "a walrus operator"),
    ("f'{a}'", "an f-string"),
    ("'{0.__class__}'.format(a)", "an attribute"),
    ("'%s' % a", "text in arithmetic"),
    ("'a' * 99999", "text in arithmetic"),
    ("a[0]", "a subscript"),
    ("{'a': 1}", "a dict literal"),
    ("{1, 2}", "a set literal"),
    ("f(*a)", "a starred argument"),
    ("abs(x=1)", "a keyword argument"),
    ("9**9**9", "a power whose exponent"),
    ("2**10000", "a power whose exponent"),
    ("a ** b", "a power whose exponent"),
    ("a == 12345678901234567890", "an integer literal above 1e15"),
    ("range(10**9)", "a call to range"),
    ("pow(2, 3)", "a call to pow"),
    ("len(a)", "a call to len"),
    ("any(a, b)", "a call to any with 2 arguments"),
    ("(" * 300 + "a" + ")" * 300, "nesting deeper than 64"),
    ("not " * 200 + "a", "nesting deeper than 64"),
    ("a" + (" " * (MAX_CHARS - 3)) + "> 0", "a formula longer than 4000 characters"),
]


def _ir(n: int = 3) -> DelineationIR:
    beats = [
        HeartbeatRecord(beat_id=i, boundary=BeatBoundary(i * 10, i * 10 + 10), anchor=i * 10 + 5)
        for i in range(n)
    ]
    return DelineationIR(beats=beats, lead_names=["II"], fs=250, signal_length=n * 10)


def _signal(n: int = 30) -> dict[str, np.ndarray]:
    return {"II": np.zeros(n)}


def _complete_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("always", type="ECG", formula="1 > 0")
    graph.add_node("age", type="Patient", datatype="number", subject_key="age")
    graph.add_node("sex", type="Patient", datatype="string", subject_key="sex")
    graph.add_node("older", type="Patient", datatype="bool", formula="age > 65")
    graph.add_node("near", type="Patient", datatype="bool", formula="abs(age - 70) < 5")
    graph.add_node("score", type="Patient", datatype="number", formula="5 if age > 65 else 0")
    graph.add_node("rule_older_male", type="Rule", formula='always and older and sex == "male"')
    graph.add_node("rule_age_num", type="Rule", formula="age + 1 > 66")
    graph.add_node("rule_score", type="Rule", formula="score > 0 and near")
    graph.add_node("dx_older_male", type="Diagnosis")
    graph.add_node("dx_age", type="Diagnosis")
    graph.add_node("dx_score", type="Diagnosis")
    edges = [
        ("age", "older", "derived_from"),
        ("age", "near", "derived_from"),
        ("age", "score", "derived_from"),
        ("always", "rule_older_male", "triggers"),
        ("older", "rule_older_male", "triggers"),
        ("sex", "rule_older_male", "triggers"),
        ("age", "rule_age_num", "triggers"),
        ("score", "rule_score", "triggers"),
        ("near", "rule_score", "triggers"),
        ("rule_older_male", "dx_older_male", "results_in"),
        ("rule_age_num", "dx_age", "results_in"),
        ("rule_score", "dx_score", "results_in"),
    ]
    for src, dst, rel in edges:
        graph.add_edge(src, dst, relationship=rel)
    return graph


def _missing_graph() -> nx.DiGraph:
    graph = _complete_graph()
    graph.add_node("bad_script", type="ECG", feature_script="ecg_features/missing.py", feature_scope="recording")
    graph.add_node("rule_not_script", type="Rule", formula="not bad_script")
    graph.add_node("rule_or_script", type="Rule", formula="always or bad_script")
    graph.add_node("rule_age_only", type="Rule", formula="age > 65")
    graph.add_node("dx_script", type="Diagnosis")
    graph.add_node("dx_or", type="Diagnosis")
    graph.add_node("dx_pending", type="Diagnosis")
    graph.add_node("dx_zero", type="Diagnosis")
    for src, dst, rel in [
        ("bad_script", "rule_not_script", "triggers"),
        ("bad_script", "rule_or_script", "triggers"),
        ("always", "rule_or_script", "triggers"),
        ("age", "rule_age_only", "triggers"),
        ("rule_not_script", "dx_script", "results_in"),
        ("rule_or_script", "dx_or", "results_in"),
        ("rule_age_only", "dx_pending", "results_in"),
    ]:
        graph.add_edge(src, dst, relationship=rel)
    return graph


def _plain(value):
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.bool_, np.integer, np.floating)):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _snapshot(graph: nx.DiGraph, subject: dict) -> dict:
    detector = AnomalyDetector(graph, script_root=Path("/tmp/sta413-no-scripts"))
    result = detector.evaluate_rules(_signal(), 250, _ir(), include_trace=True, subject=subject)
    rules = [_plain(row) for row in result["trace"]["rules"]]
    by_dx: dict[str, list] = {}
    for row in rules:
        for dx in row.get("resulting_diagnoses") or []:
            by_dx.setdefault(dx, []).append(row)
    math = {
        node: math_status_from_rules([], by_dx.get(node) or [], graph=graph)
        for node, data in graph.nodes(data=True)
        if data.get("type") == "Diagnosis"
    }
    return {
        "satisfied_rules": result["satisfied_rules"],
        "resulting_diagnoses": result["resulting_diagnoses"],
        "rules": rules,
        "math_status": math,
        "rules_arm": states_from_rules({"visualization": rules}),
        "diagnoses": _plain(result["trace"].get("diagnoses") or {}),
    }


def _slim(snapshot: dict) -> dict:
    rules = [
        {
            "rule_name": row["rule_name"],
            "satisfied": row["satisfied"],
            "unavailable": row["unavailable"],
            "value": row.get("value"),
        }
        for row in snapshot["rules"]
    ]
    rules.sort(key=lambda row: row["rule_name"])
    return {
        "satisfied_rules": sorted(snapshot["satisfied_rules"]),
        "resulting_diagnoses": sorted(snapshot["resulting_diagnoses"]),
        "rules": rules,
        "math_status": snapshot["math_status"],
        "rules_arm": snapshot["rules_arm"],
    }


def _attack_graph(formula: str) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("a", type="ECG", formula="1 > 0")
    graph.add_node("b", type="ECG", formula="1 > 0")
    graph.add_node("rule_attack", type="Rule", formula=formula, sources="Book")
    graph.add_node("dx", type="Diagnosis")
    graph.add_edge("a", "rule_attack", relationship="triggers")
    graph.add_edge("b", "rule_attack", relationship="triggers")
    graph.add_edge("rule_attack", "dx", relationship="results_in")
    return graph


def _write_graphml(graph: nx.DiGraph, path: Path) -> None:
    buffer = io.BytesIO()
    nx.write_graphml(graph, buffer)
    write_text_atomic(path, buffer.getvalue().decode("utf-8"))


def _builder(tmp_path: Path) -> tuple[GraphBuilder, object]:
    graph = GraphBuilder()

    def lookup(section_id: str):
        if section_id != S1:
            return None
        return SectionRecord(section_id=section_id, text=QUOTE, source_version="2")

    graph.set_section_record_lookup(lookup)
    graph.set_persist_quotes(False)
    history = NodeHistoryLog(tmp_path, agent_name="V7")
    tools = {item.name: item for item in get_history_graph_tools(graph, history, tmp_path)}
    return graph, tools["propose_tree"]


def _propose_payload(node_id: str, formula: str) -> dict:
    payload = {
        "nodes": [
            {
                "action": "add",
                "type": "ECG",
                "node_id": node_id,
                "Name": node_id.replace("_", " ").title(),
                "datatype": "float",
                "formula": formula,
                "description": "attack",
                "thoughts": "The section states this criterion.",
                "quote": {
                    "section_id": S1,
                    "source_id": "Book",
                    "source_version": "2",
                    "section": "Criteria",
                    "start": 0,
                    "end": len(QUOTE),
                    "span_kind": "verbatim",
                    "text": QUOTE,
                },
            }
        ]
    }
    return payload


def _propose(tmp_path: Path, formula: str) -> str:
    _graph, propose = _builder(tmp_path)
    return str(propose.invoke(_propose_payload("leaf_a", formula)))


_FORMULA_ENGINE = "symptom_detection/formula_engine.py"
_ANOMALY_DETECTOR = "symptom_detection/AnomalyDetector.py"
_RUNTIME_FORMULA_FRAMES = ("evaluate_formula",)
_BUILDER_FORMULA_FRAMES = (
    "__verify_formula",
    "formula_variable_names",
    "check_formula",
)
_OTHER_FORMULA_FILES = (
    "graph_building/formula_cutoffs.py",
    "graph_building/repeatability.py",
    "kb/formula_compare.py",
    "reasoning/long_signal.py",
)


def _on_formula_path(stack: str) -> bool:
    if _FORMULA_ENGINE in stack:
        return True
    if _ANOMALY_DETECTOR in stack and any(frame in stack for frame in _RUNTIME_FORMULA_FRAMES):
        return True
    if any(marker in stack for marker in _OTHER_FORMULA_FILES):
        return True
    if "graph_building/GraphBuilder.py" in stack and any(frame in stack for frame in _BUILDER_FORMULA_FRAMES):
        return True
    return False


class _Canary:
    """Raise from eval/exec/compile only on the closed-grammar formula path.

    Import-time compile in the rest of Python is not formula evaluation.
    """

    def __enter__(self) -> list[int]:
        self._counter = [0]
        self._originals = {
            "eval": builtins.eval,
            "exec": builtins.exec,
            "compile": builtins.compile,
        }

        def make(which: str):
            def call(*args, **kwargs):
                joined = "".join(traceback.format_stack())
                if not _on_formula_path(joined):
                    return self._originals[which](*args, **kwargs)
                self._counter[0] += 1
                raise RuntimeError("formula canary")

            return call

        builtins.eval = make("eval")
        builtins.exec = make("exec")
        builtins.compile = make("compile")
        return self._counter

    def __exit__(self, *_exc) -> None:
        builtins.eval = self._originals["eval"]
        builtins.exec = self._originals["exec"]
        builtins.compile = self._originals["compile"]


def test_ac1_formula_paths_do_not_call_eval(tmp_path: Path) -> None:
    with _Canary() as counter:
        graph, propose = _builder(tmp_path)
        message = str(
            propose.invoke(
                {
                    "nodes": [
                        {
                            "action": "add",
                            "type": "ECG",
                            "node_id": "always",
                            "Name": "Always",
                            "datatype": "bool",
                            "formula": "1 > 0",
                            "description": "always",
                            "thoughts": "The section states this criterion.",
                            "quote": {
                                "section_id": S1,
                                "source_id": "Book",
                                "source_version": "2",
                                "section": "Criteria",
                                "start": 0,
                                "end": len(QUOTE),
                                "span_kind": "verbatim",
                                "text": QUOTE,
                            },
                        }
                    ]
                }
            )
        )
        assert message.startswith("Wrote")
        graph._GraphBuilder__verify_formula("1 > 0", allowed_types=graph._ecg_formula_types())
        audit = graph.validate_graph()
        assert not any("not allowed" in item.get("issue", "") for item in audit)
        path = tmp_path / "live.graphml"
        _write_graphml(_complete_graph(), path)
        detector = AnomalyDetector.from_graphml(path)
        result = detector.evaluate_rules(
            _signal(), 250, _ir(), include_trace=True, subject={"age": 70, "sex": "male"}
        )
        assert result["satisfied_rules"]
        probe = detector.probe_missing_patient_fields(
            _signal(), 250, _ir(), {"sex": "male"}, fields=["age"]
        )
        assert probe.get("ok") is not False
        assert counter[0] == 0

    leftovers = []
    call_hits = []
    for path in (ROOT / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        relative = path.relative_to(ROOT).as_posix()
        for pattern in (
            r"\b_safe_eval_formula\b",
            r"\b_LogicalOperatorTransformer\b",
            r"\bsafe_builtins\b",
            r"\bbuiltin_functions\b",
        ):
            if re.search(pattern, text):
                leftovers.append((relative, pattern))
        for lineno, line in enumerate(text.splitlines(), 1):
            if re.search(r"(?<![\w.])eval\s*\(", line) or (
                re.search(r"(?<![\w.])(exec|compile)\s*\(", line)
                and relative != "src/symptom_detection/ecg_script_sandbox.py"
            ):
                call_hits.append(f"{relative}:{lineno}")
    assert leftovers == []
    assert call_hits == []


def test_ac2_attacks_are_rejected_without_running(tmp_path: Path) -> None:
    with _Canary() as counter:
        _reject_attacks(tmp_path)
        assert counter[0] == 0


def _reject_attacks(tmp_path: Path) -> None:
    _graph, propose = _builder(tmp_path / "tree")
    propose.invoke(_propose_payload("warm", "1 > 0"))
    AnomalyDetector(_attack_graph("1 > 0")).evaluate_rules(_signal(), 250, _ir(), include_trace=True, subject={})
    for index, (formula, construct) in enumerate(ATTACKS):
        started = time.perf_counter()
        with pytest.raises(FormulaRejected) as caught:
            check_formula(formula)
        assert construct in str(caught.value)
        assert ALLOWED_GRAMMAR in str(caught.value)
        assert time.perf_counter() - started < 0.05

        graph = _attack_graph(formula)
        audit = GraphBuilder()
        audit.G = graph
        flags = audit.validate_graph()
        assert any(construct in item["issue"] and ALLOWED_GRAMMAR in item["issue"] for item in flags)

        path = tmp_path / f"attack_{index}.graphml"
        _write_graphml(graph, path)
        loaded = AnomalyDetector.from_graphml(path)
        result = loaded.evaluate_rules(_signal(), 250, _ir(), include_trace=True, subject={"a": 1})
        traced = {row["rule_name"]: row for row in result["trace"]["rules"]}
        assert traced["rule_attack"]["value"] is None
        assert construct in traced["rule_attack"]["error"]
        assert "dx" not in result["resulting_diagnoses"]

        reject_graph = GraphBuilder()
        reject_graph.G = graph
        started = time.perf_counter()
        with pytest.raises(ValueError) as caught:
            reject_graph._GraphBuilder__verify_formula(
                formula,
                allowed_types=reject_graph._ecg_formula_types(),
            )
        assert construct in str(caught.value)
        assert ALLOWED_GRAMMAR in str(caught.value)
        assert time.perf_counter() - started < 0.05

        written = str(propose.invoke(_propose_payload(f"leaf_{index}", formula)))
        assert construct in written
        assert ALLOWED_GRAMMAR in written


def test_ac3_runtime_types_are_unknown_quickly(tmp_path: Path) -> None:
    sex = np.array(["male", "female"])
    number = np.array([2.0, -4.0])
    cases = [
        ("sex * 1000000000000000", {"sex": np.array(["male"])}),
        ("sex + sex", {"sex": sex}),
        ("max(sex, 'z')", {"sex": "male"}),
        ("float(sex)", {"sex": "female"}),
        ("((int(x)**8)**8)**8", {"x": np.float64(10.0)}),
        ("x ** 0.5", {"x": np.array([-4.0])}),
        ("1e308 * 1e308", {}),
    ]
    check_formula("sex * 1000000000000000")
    with pytest.raises(FormulaRejected):
        check_formula("'a' * 99999")
    with pytest.raises(FormulaRejected):
        check_formula("'%s' % a")
    for formula, variables in cases:
        graph = nx.DiGraph()
        subject: dict[str, object] = {}
        for name, raw in variables.items():
            kind = "string" if name == "sex" else "number"
            graph.add_node(name, type="Patient", datatype=kind, subject_key=name)
            sample = raw.reshape(-1)[0] if isinstance(raw, np.ndarray) else raw
            subject[name] = "male" if name == "sex" else float(sample)
        graph.add_node("rule_runtime", type="Rule", formula=formula)
        graph.add_node("dx", type="Diagnosis")
        for name in variables:
            graph.add_edge(name, "rule_runtime", relationship="triggers")
        graph.add_edge("rule_runtime", "dx", relationship="results_in")
        started = time.perf_counter()
        value = evaluate_formula(formula, variables)
        assert AnomalyDetector.reduce_stored_rule_value(value) is None
        assert time.perf_counter() - started < 0.05
        result = AnomalyDetector(graph).evaluate_rules(
            _signal(), 250, _ir(), include_trace=True, subject=subject
        )
        traced = {row["rule_name"]: row for row in result["trace"]["rules"]}
        assert traced["rule_runtime"]["value"] is None
        assert "dx" not in result["resulting_diagnoses"]


def test_ac4_limits_evaluate_on_a_long_recording() -> None:
    beats = np.ones(300)
    at_depth = ("not " * 63) + "a"
    # A chained comparison is one flat node, so 999 names are 1000 parts
    # without a deep spine and without crossing 4000 characters. ``a or a``
    # cannot: 999 names joined by `` or `` are longer than 4000 characters.
    at_parts = "==".join(["a"] * 999)
    tail = "> 0"
    at_chars = "a" + (" " * (MAX_CHARS - 1 - len(tail))) + tail
    at_int = f"a == {MAX_INT_ABS}"
    at_text = "a == '" + ("x" * MAX_TEXT) + "'"
    assert len(at_chars) == MAX_CHARS
    for formula in (at_depth, at_parts, at_chars, at_int, at_text):
        check_formula(formula)
        started = time.perf_counter()
        evaluate_formula(formula, {"a": beats})
        assert time.perf_counter() - started < 1.0
    with pytest.raises(FormulaRejected):
        check_formula("(" * 300 + "a" + ")" * 300)
    with pytest.raises(FormulaRejected):
        check_formula("not " * 200 + "a")
    with pytest.raises(FormulaRejected):
        check_formula("not " * 64 + "a")
    with pytest.raises(FormulaRejected):
        check_formula("==".join(["a"] * 1000))
    with pytest.raises(FormulaRejected):
        check_formula("a == '" + ("x" * (MAX_TEXT + 1)) + "'")
    with pytest.raises(FormulaRejected):
        check_formula(f"a == {MAX_INT_ABS + 1}")


def _test_formula_literals() -> list[str]:
    found: list[str] = []
    for path in (ROOT / "tests").rglob("*.py"):
        if path.name == "test_sta413_formula_gate.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.keyword)
                and node.arg == "formula"
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
                and node.value.value.strip()
            ):
                found.append(node.value.value.strip())
            if isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values):
                    if (
                        isinstance(key, ast.Constant)
                        and key.value == "formula"
                        and isinstance(value, ast.Constant)
                        and isinstance(value.value, str)
                        and value.value.strip()
                    ):
                        found.append(value.value.strip())
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                names = [target.id for target in node.targets if isinstance(target, ast.Name)]
                if any("formula" in name.lower() for name in names) and node.value.value.strip():
                    found.append(node.value.value.strip())
    return found


def test_ac5_every_stored_formula_is_accepted() -> None:
    # Repo GraphML only. A full pytest leaves gitignored local runs
    # (data/generated, the sex-enum run) that are not part of the 47-file census.
    tracked = subprocess.check_output(
        ["git", "ls-files", "*.graphml"], cwd=ROOT, text=True
    )
    files = sorted(ROOT / line for line in tracked.splitlines() if line)
    formulas: list[str] = []
    for path in files:
        graph = nx.read_graphml(io.BytesIO(path.read_bytes()))
        for _node, data in graph.nodes(data=True):
            raw = data.get("formula")
            if raw is None:
                continue
            text = str(raw).strip()
            if not text or text in {"None", "nan"}:
                continue
            formulas.append(text)
            check_formula(text)
    assert len(files) == 47
    assert len(formulas) == 2364
    assert len(set(formulas)) == 719
    literals = _test_formula_literals()
    # 180, plus the shared STA-414 firing graph (two literals), plus five STA-416 Kleene pins,
    # plus two STA-388 update graphs (`age >= 70`),
    # plus three STA-381 builder formulas (a parenthesised or-chain, a shorter or, a cutoff),
    # plus the mixed `and`/`or` literal the grouping write-site test refuses.
    assert len(literals) == 194
    for formula in literals:
        check_formula(formula)


def test_ac6_complete_inputs_match_master_and_missing_inputs_match_the_recorded_delta() -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    complete = _slim(_snapshot(_complete_graph(), {"age": 70, "sex": "male"}))
    missing = _slim(_snapshot(_missing_graph(), {"sex": "male"}))
    assert complete == golden["head"]["complete"]
    assert missing == golden["head"]["missing"]
    assert complete == golden["master"]["complete"]
    assert missing != golden["master"]["missing"]
    assert golden["delta"]["missing"]["rules"]
    assert golden["delta"]["missing"]["math_status"]["dx_zero"] == {
        "master": "absent",
        "head": "unknown (no rule)",
    }


def test_ac7_kleene_truth_table_scalar_and_per_beat() -> None:
    values = {"T": True, "F": False, "U": None}
    for name, value in values.items():
        assert evaluate_formula("not a", {"a": value}) is {"T": False, "F": True, "U": None}[name]
    expected_and = {
        ("T", "T"): True,
        ("T", "F"): False,
        ("T", "U"): None,
        ("F", "T"): False,
        ("F", "F"): False,
        ("F", "U"): False,
        ("U", "T"): None,
        ("U", "F"): False,
        ("U", "U"): None,
    }
    expected_or = {
        ("T", "T"): True,
        ("T", "F"): True,
        ("T", "U"): True,
        ("F", "T"): True,
        ("F", "F"): False,
        ("F", "U"): None,
        ("U", "T"): True,
        ("U", "F"): None,
        ("U", "U"): None,
    }
    for pair, expected in expected_and.items():
        env = {"a": values[pair[0]], "b": values[pair[1]]}
        assert evaluate_formula("a and b", env) is expected
        assert evaluate_formula("a or b", env) is expected_or[pair]
    unknown_beats = np.array([True, None, False], dtype=object)
    per_beat = evaluate_formula("a and b", {"a": unknown_beats, "b": np.array([True, True, None], dtype=object)})
    assert list(per_beat) == [True, None, False]
    assert evaluate_formula("0 < x < 2", {"x": None}) is None
    assert evaluate_formula("u * 0", {"u": None}) is None
    assert evaluate_formula("u - u", {"u": None}) is None
    assert evaluate_formula("a / b", {"a": 1, "b": 0}) is None
    assert evaluate_formula("a % b", {"a": 1, "b": 0}) is None
    assert evaluate_formula("a + 1", {"a": float("inf")}) is None
    assert evaluate_formula("a + 1", {"a": float("-inf")}) is None
    for call in ("abs(u)", "min(u, 1)", "max(u, 1)", "round(u)", "int(u)", "float(u)", "bool(u)", "any([u])", "all([u])"):
        assert evaluate_formula(call, {"u": None}) is None
    assert evaluate_formula("bool(a)", {"a": float("nan")}) is None
    assert evaluate_formula("any([a, b])", {"a": True, "b": None}) is True
    assert evaluate_formula("any([a, b])", {"a": False, "b": None}) is None
    assert evaluate_formula("all([a, b])", {"a": False, "b": None}) is False
    assert evaluate_formula("all([a, b])", {"a": True, "b": None}) is None
    assert evaluate_formula("a in [1, 2]", {"a": None}) is None
    assert evaluate_formula("a in [1, 2]", {"a": 1}) is True
    assert evaluate_formula("a not in [1]", {"a": None}) is None
    assert evaluate_formula("a not in [1]", {"a": 3}) is True
    assert evaluate_formula("body if test else other", {"test": None, "body": 1, "other": 0}) is None
    assert evaluate_formula("sex < 5", {"sex": "male"}) is None
    assert evaluate_formula("0 and False", {}) is False
    assert evaluate_formula("False or 0", {}) is False

    graph = nx.DiGraph()
    graph.add_node("bad_script", type="ECG", feature_script="ecg_features/missing.py", feature_scope="recording")
    graph.add_node("f", type="ECG", formula="bad_script > 0")
    graph.add_node("rule_not", type="Rule", formula="not f")
    graph.add_node("dx", type="Diagnosis")
    graph.add_edge("bad_script", "f", relationship="derived_from")
    graph.add_edge("f", "rule_not", relationship="triggers")
    graph.add_edge("rule_not", "dx", relationship="results_in")
    result = AnomalyDetector(graph, script_root=Path("/tmp/sta413-no-scripts")).evaluate_rules(
        _signal(), 250, _ir(), include_trace=True, subject={}
    )
    assert AnomalyDetector.reduce_stored_rule_value(result["trace"]["diagnoses"]["dx"]) is None
    traced = {row["rule_name"]: row for row in result["trace"]["rules"]}
    assert traced["rule_not"]["value"] is None
    assert "dx" not in result["resulting_diagnoses"]


def test_ac8_unknown_diagnoses_are_never_absent(tmp_path: Path) -> None:
    graph = _missing_graph()
    result = AnomalyDetector(graph, script_root=Path("/tmp/sta413-no-scripts")).evaluate_rules(
        _signal(), 250, _ir(), include_trace=True, subject={"sex": "male"}
    )
    assert AnomalyDetector.reduce_stored_rule_value(result["trace"]["diagnoses"]["dx_zero"]) is None
    assert AnomalyDetector.reduce_stored_rule_value(result["trace"]["diagnoses"]["dx_script"]) is None
    assert "dx_zero" not in result["resulting_diagnoses"]
    assert "dx_script" not in result["resulting_diagnoses"]
    traced = {row["rule_name"]: row for row in result["trace"]["rules"]}
    assert traced["rule_not_script"]["value"] is None

    rules = [_plain(row) for row in result["trace"]["rules"]]
    case = build_case_store(graph, visualization=rules, beats=[{"ordinal": i, "r_peak_sample": i * 10} for i in range(3)])
    by_id = {row["id"]: row for row in case["candidates"]}
    assert by_id["dx_zero"]["math_status"] == MATH_STATUS_UNKNOWN_NO_RULE
    assert by_id["dx_script"]["math_status"] == MATH_STATUS_UNKNOWN
    assert by_id["dx_pending"]["math_status"] == MATH_STATUS_PENDING

    from app.values_snapshots import stub_case_from_visualization

    ranking = [
        {"name": "dx_zero", "active": False, "active_r_peaks": []},
        {"name": "dx_script", "active": False, "active_r_peaks": []},
        {"name": "dx_pending", "active": False, "active_r_peaks": []},
    ]
    stub = stub_case_from_visualization(rules, ranking)
    stub_by_id = {row["id"]: row for row in stub["candidates"]}
    assert stub_by_id["dx_zero"]["math_status"] == MATH_STATUS_UNKNOWN_NO_RULE
    assert stub_by_id["dx_script"]["math_status"] == MATH_STATUS_UNKNOWN
    assert stub_by_id["dx_pending"]["math_status"] == MATH_STATUS_PENDING

    closed = preclose_uncontested_rows(case, graph=graph, visualization=rules, config={"enabled": True})
    assert closed["rows"]["dx_zero"]["status"] == STATUS_OPEN
    assert closed["rows"]["dx_script"]["status"] == STATUS_OPEN
    assert closed["rows"]["dx_pending"]["status"] == STATUS_OPEN
    sections = render_code_sections(case=case, ledger=closed, graph=graph)
    excluded = sections["considered_excluded"]["folds"][0]["body"]
    assessed = {item["diagnosis"] for item in sections["not_assessed"]["items"]}
    for name in ("dx_zero", "dx_script"):
        assert name not in excluded
        assert name in assessed
    assert "dx_pending" not in assessed


def test_ac9_rules_key_enters_reasoning_keys() -> None:
    assert str(RULE_LOGIC_VERSION) == "3"
    assert RULE_CACHE_VERSION == 14
    base = dict(values_key="values", kb_hash="kb", scripts_hash="scripts", delineation_key="delin", strategy="NeurokitDwt")
    current = rule_key_hash(build_rule_inputs(**base))
    previous = rule_key_hash(build_rule_inputs(**base, rule_logic_version="1"))
    assert current != previous
    assert build_rule_inputs(**base)["rule_logic_version"] == "3"

    class OldEntry:
        cache_version = 12
        patient_values_key = "values"

    assert _entry_matches(OldEntry(), "values") is False

    other_hash = rule_key_hash(build_rule_inputs(**{**base, "scripts_hash": "other"}))
    assert other_hash != current
    v9_current = build_reasoning_inputs(
        signal_content="signal",
        documents=[],
        annotations=[],
        kb_hash="kb",
        model_id="model",
        prompt_version="V9",
        delineation_key="delin",
        values_key="values",
        rules_key=current,
        labels_digest="lb1:test",
    )
    v9_other = {**v9_current, "rules_key": other_hash}
    assert "rules_key" in REASONING_INPUT_FIELDS
    assert reasoning_key_hash(v9_current) != reasoning_key_hash(v9_other)
    v10_current = v10_key_inputs(
        values={},
        items=[],
        clinician_block="",
        kb_hash="kb",
        model_id="model",
        prompt_version="V10",
        rules_key=current,
        labels_digest="lb1:test",
    )
    v10_other = {**v10_current, "rules_key": other_hash}
    assert "rules_key" in V10_REASONING_KEY_FIELDS
    assert reasoning_key_hash(v10_current) != reasoning_key_hash(v10_other)
    shared = dict(
        rules_output_digest="rules-out",
        delineation_output_digest="delin-out",
        mapping_context_digest="map",
        kb_hash="kb",
        version="V9",
        model="model",
        config_digest="cfg",
        preclose={},
        document_bundle_digest="docs",
    )
    eval_current = stage_key(reasoning_dependencies(**shared, rules_key=current, labels_digest="lb1:test"))
    eval_other = stage_key(reasoning_dependencies(**shared, rules_key=other_hash, labels_digest="lb1:test"))
    assert eval_current != eval_other
    assert "rules_key" in reasoning_dependencies(**shared, rules_key=current, labels_digest="lb1:test")
    rules_a = stage_key(rules_dependencies(
        delineation_output_digest="d",
        mapping_projection_digest="m",
        kb_hash="kb",
        scripts_hash="scripts",
    ))
    rules_b = stage_key(rules_dependencies(
        delineation_output_digest="d",
        mapping_projection_digest="m",
        kb_hash="kb",
        scripts_hash="other",
    ))
    assert stage_key(reasoning_dependencies(**shared, rules_key=rules_a, labels_digest="lb1:test")) != stage_key(
        reasoning_dependencies(**shared, rules_key=rules_b, labels_digest="lb1:test")
    )
    assert judge_key(reasoning_key_hash(v9_current), "judge", "v1") != judge_key(
        reasoning_key_hash(v9_other), "judge", "v1"
    )
    assert "rules_key" not in PATIENT_VALUES_INPUT_FIELDS
    assert "rules_key" not in CONTEXT_TABS_INPUT_FIELDS
    assert "rules_key" not in DELINEATION_INPUT_FIELDS
    assert PATIENT_VALUES_INPUT_FIELDS == (
        "signal_content",
        "context_hash",
        "patient_nodes_hash",
        "model_id",
        "prompt_version",
    )
    assert DELINEATION_INPUT_FIELDS == ("signal_content", "strategy", "ground_truth_hash", "loading")


def test_v10_reasoning_inputs_rules_key_from_app_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """``app.reasoning_cache._reasoning_inputs`` must carry the rules key for V10."""
    from app import reasoning_cache

    patient_inputs = {
        "signal_content": "sig-content",
        "context_hash": "ctx",
        "patient_nodes_hash": "pn",
        "model_id": "pv-model",
        "prompt_version": "pv",
    }
    scripts = {"value": "scripts-a"}
    monkeypatch.setattr(
        "app.patient_assignment_cache._inputs_for",
        lambda *args, **kwargs: dict(patient_inputs),
    )
    monkeypatch.setattr(
        "app.patient_assignment_cache.patient_values_key_hash",
        lambda inputs: "values-key",
    )
    monkeypatch.setattr("app.cache_resolve.kb_hash_for", lambda graph_path: "kb-hash")
    monkeypatch.setattr("app.cache_resolve.delineation_key_for", lambda *args, **kwargs: "delin-key")
    monkeypatch.setattr("app.cache_resolve.signal_content_for", lambda signal_id: "sig-content")
    monkeypatch.setattr("app.cache_resolve.reasoning_model_id", lambda: "reason-model")
    monkeypatch.setattr("app.cache_resolve.reasoning_prompt_version", lambda version: str(version))
    monkeypatch.setattr(
        "reasoning.mapped_context.cache_view",
        lambda *args, **kwargs: ({"age": 70}, [{"id": "n"}], "block"),
    )
    monkeypatch.setattr(
        "symptom_detection.signal_eval.scripts_hash_for_graph",
        lambda path: scripts["value"],
    )

    signal_id = "uploaded:sta413/rec"
    graph_path = "run_x/Graph.graphml"
    base = reasoning_cache._reasoning_inputs(
        signal_id,
        graph_path,
        agent_version="V10",
        strategy="OpenEcg",
    )
    assert base.get("rules_key")
    assert base.get("mapped_context_only") == "true"

    scripts["value"] = "scripts-b"
    other = reasoning_cache._reasoning_inputs(
        signal_id,
        graph_path,
        agent_version="V10",
        strategy="OpenEcg",
    )
    assert other["rules_key"] != base["rules_key"]
    assert reasoning_key_hash(base) != reasoning_key_hash(other)


def test_ac10_gate_uses_no_process_and_paths_use_pathlib(tmp_path: Path) -> None:
    source = (ROOT / "src" / "symptom_detection" / "formula_engine.py").read_text(encoding="utf-8")
    for banned in ("os.fork", "multiprocessing", "subprocess", "threading", "signal.alarm", "resource.setrlimit"):
        assert banned not in source
    path = Path(tmp_path) / "windows" / "formula.graphml"
    _write_graphml(_complete_graph(), path)
    assert path.is_file()
    AnomalyDetector.from_graphml(path)


def test_ac12_docs_describe_the_gate_and_unknown_diagnoses() -> None:
    schema = (ROOT / "docs" / "graph_building" / "SCHEMA.md").read_text(encoding="utf-8")
    builder = (ROOT / "thesis" / "KnowledgeBaseBuilder.md").read_text(encoding="utf-8")
    evaluation = (ROOT / "thesis" / "Evaluation.md").read_text(encoding="utf-8")
    for text in (schema, builder, evaluation):
        assert "Kleene" in text
        assert "unknown" in text
    assert "no Python eval" in schema
    assert "closed-grammar" in builder
    assert "never absent" in builder
    assert "stays uncovered" in evaluation
    assert "does not fire" not in evaluation
    assert "fails that branch closed" not in schema
    assert "fails the Rule closed" not in builder
    assert "Python expression over Patient" not in schema
    assert "Missing Patient data fails closed" not in builder


def test_ac13_only_the_latest_builder_skill_changes() -> None:
    v7 = ROOT / "data" / "graph_building" / "agents" / "V7" / "skills"
    application = (v7 / "application.md").read_text(encoding="utf-8")
    node_types = (v7 / "node_types.md").read_text(encoding="utf-8")
    ecg_scripts = (v7 / "ecg_scripts.md").read_text(encoding="utf-8")
    assert "Kleene" in application
    assert "literal exponent of at most 8" in application
    assert "fails the parent and the Rule closed" not in application
    assert "unknown, not false" in node_types
    assert "fails the parent and the Rule closed" not in node_types
    assert "unknown value" in ecg_scripts
    assert "does not fire" not in ecg_scripts
    for version in ("V2", "V3", "V4", "V5"):
        body = (ROOT / "data" / "graph_building" / "agents" / version / "skills" / "application.md").read_text(encoding="utf-8")
        assert "A missing or uncastable leaf fails the parent and the Rule closed. False is a value." in body
    golden = json.loads((ROOT / "tests" / "agent_harness" / "goldens" / "master_prompts.json").read_text(encoding="utf-8"))
    v7_golden = golden["builder"]["V7"]["skills"]
    assert "Kleene" in v7_golden["each"]["application"]
    assert "unknown, not false" in v7_golden["each"]["node_types"]
    assert "unknown value" in v7_golden["each"]["ecg_scripts"]
    assert "fails the parent and the Rule closed" in golden["builder"]["V2"]["skills"]["each"]["application"]
    blob = v7_golden["prefix_blob"]
    assert "fails the parent and the Rule closed" not in blob
    assert "Kleene" in blob
    assert "unknown, not false" in blob
