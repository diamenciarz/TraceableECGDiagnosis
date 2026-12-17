from __future__ import annotations

from logging.handlers import MemoryHandler
import ast
import keyword
import logging
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import Any, Literal

import networkx as nx
import re

from graph_building.dependency_cycles import find_dependency_cycle
from graph_building.graph_saving import save_graphml, load_graphml
from graph_building.quote_spans import (
    prepare_write_quotes,
    verify_quote_span,
)
from kb.display_names import default_display_name
from kb.quote_spans import (
    LEGACY_MAP_ERROR,
    is_span_payload,
    spans_from,
    union_spans,
)
from kb.qualifier_fields import (
    ALLOWED_CONDITION,
    ALLOWED_EFFECT_OBJECT,
    QUALIFIER_ACTIVATIONS,
    field_error,
    hydrate_qualifier,
    infer_activation,
    parse_condition,
    parse_effect,
    parse_targets,
    qualifier_needs_trigger,
    qualifier_trigger_reason,
    restore_qualifier_attrs,
)
from graph_building.sources import coerce_sources, is_builtin_source, union_sources
from kb.formula_compare import enum_formula_error
from kb.patient_datatypes import (
    ALLOWED_VALUES_ATTR,
    PATIENT_DATATYPES_V5,
    allowed_values_error,
    decode_allowed_values,
    patient_datatypes_for,
    patient_datatypes_phrase,
    restore_patient_node_attrs,
)


QUALIFIER_LINK_TARGETS = {"Diagnosis", "ECG", "Patient", "Rule", "Qualifier"}
TRIGGER_SOURCES = {"Rule", "ECG", "Patient", "Diagnosis", "Qualifier"}
from graph_building.signed_comparison import CHECK_NAME as SIGNED_COMPARISON_CHECK  # noqa: E402

ECG_FORMULA_TYPES = {"ECG"}
RULE_FORMULA_TYPES = {"ECG", "Patient", "Rule", "Diagnosis"}
PATIENT_FORMULA_TYPES = {"Patient"}
FORMULA_POLICY_V11 = "v11"
FORMULA_SHAPE = (
    "An ECG formula combines ECG nodes. "
    "A Patient formula combines Patient nodes. "
    "A Rule mixes those parents and may use a Diagnosis as a boolean input."
)
PATIENT_DATATYPES = PATIENT_DATATYPES_V5
CANONICAL_RELATIONSHIPS = {"derived_from", "triggers", "results_in", "qualifies", "subtype_of"}
NODE_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
DISPLAY_NAME_ATTR = "Name"
_MISSING_LEAD_RE = re.compile(r"V3R|V4R|V7|V8|V9|posterior", re.IGNORECASE)
MISSING_LEAD_SENTENCE = (
    "Computed leads are V1, V2, V3, V4, V5, V6, I, II, III, aVR, aVL, aVF. "
    "V3R, V4R, V7, V8, V9, and posterior leads are not computed. "
    "Do not encode V4 as V4R. Those criteria belong in a Qualifier."
)


def normalize_display_name(Name: str) -> str:
    return re.sub(r"\s+", " ", str(Name or "").strip())


LOWERCASE_LITERALS = {"true": True, "false": False, "none": None}

FORMULA_BUILTINS = {
    "abs", "min", "max", "round", "int", "float", "bool", "any", "all",
}


def _formula_parse_error(formula: str, exc: SyntaxError) -> ValueError:
    msg = exc.msg or "invalid syntax"
    col = exc.offset
    if col is not None:
        return ValueError(f"formula does not parse: {msg} (col {col})")
    return ValueError(f"formula does not parse: {msg}")


def formula_variable_names(formula: str) -> list[str]:
    """Names used as values in a formula; Python keywords and builtins are omitted.

    A blank formula names nothing. A formula that does not parse raises ValueError.
    """
    if not str(formula or "").strip():
        return []
    from symptom_detection.formula_engine import FormulaRejected, parse_formula

    try:
        tree = parse_formula(str(formula))
    except SyntaxError as exc:
        raise _formula_parse_error(str(formula), exc) from exc
    except FormulaRejected as exc:
        raise ValueError(str(exc)) from exc
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
    names -= FORMULA_BUILTINS
    names -= set(keyword.kwlist)
    names -= {"True", "False", "None", "true", "false", "none"}
    return sorted(names)


def subtype_of_reason(graph: Any, src: str, dst: str) -> str | None:
    """Return why ``src -subtype_of-> dst`` is illegal, or None when it is legal.

    The source is the more specific Diagnosis. The target is the broader one.
    A self-loop is refused. A cycle is refused when walking outgoing subtype_of
    edges from the target reaches the source. A diagnosis may have several
    broader parents.
    """
    src_type = str(graph.nodes[src].get("type") or "")
    dst_type = str(graph.nodes[dst].get("type") or "")
    if src_type != "Diagnosis" or dst_type != "Diagnosis":
        return "Diagnosis -subtype_of-> Diagnosis."
    if src == dst:
        return "subtype_of cannot connect a node to itself."
    if _subtype_of_reaches(graph, dst, src):
        return "subtype_of would create a cycle."
    return None


def _subtype_of_reaches(graph: Any, start: str, goal: str) -> bool:
    seen: set[str] = set()
    pending = [start]
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if not graph.has_node(node):
            continue
        for succ in graph.successors(node):
            data = graph.get_edge_data(node, succ) or {}
            rel = str(data.get("relationship") or data.get("relation") or "")
            if rel != "subtype_of":
                continue
            if succ == goal:
                return True
            pending.append(str(succ))
    return False


class GraphBuilder:
    @property
    def G(self):
        """Owner thread with an open transaction: its draft. Everyone else: the committed graph."""
        state = self.__dict__.get("_run_state")
        if state is not None:
            tx = state.active_tx()
            if tx is not None and tx.graph_draft is not None:
                return tx.graph_draft
        return self.__dict__.get("_G")

    @G.setter
    def G(self, value) -> None:
        state = self.__dict__.get("_run_state")
        if state is None:
            self._G = value
            return
        tx = state.active_tx()
        if tx is None:
            raise RuntimeError(
                "builder.G can only be set inside a transaction (attach and load use _publish_graph)"
            )
        tx.set_graph_draft(value)

    def _publish_graph(self, graph) -> None:
        """Install the committed graph. Only attach/load and commit call this, under the lock."""
        self._G = graph

    def __init__(
        self,
        logging_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO",
        persist_quotes: bool = True,
        lock: Any | None = None,
        *,
        agent_version: str | None = None,
        patient_datatypes: Any | None = None,
    ):
        self.G = nx.DiGraph()
        self._lock = lock if lock is not None else RLock()
        self._run_state: Any | None = None
        self.formula_policy = FORMULA_POLICY_V11
        if patient_datatypes is not None:
            self.patient_datatypes = tuple(str(item).strip().lower() for item in patient_datatypes)
        else:
            self.patient_datatypes = patient_datatypes_for(agent_version)
        self._section_text_lookup = None
        self._section_record_lookup = None
        self._section_text_cache: dict[str, str | None] = {}
        self.persist_quotes = persist_quotes
        self.kb_checks: tuple[str, ...] = ()

        self.logger = logging.getLogger("GraphBuilder")
        self.logger.setLevel(getattr(logging, logging_level, logging.INFO))
        self.logger.propagate = False

        self._memory_handler = MemoryHandler(
            capacity=10000,
            flushLevel=logging.CRITICAL + 1,
            target=None,
        )

        if not any(isinstance(h, MemoryHandler) for h in self.logger.handlers):
            self.logger.addHandler(self._memory_handler)
        else:
            for handler in self.logger.handlers:
                if isinstance(handler, MemoryHandler):
                    self._memory_handler = handler
                    break

        self.logger.debug(f"Logger initialized with level={logging_level}")
        self.logger.debug("Initializing graph structure")
        self.initiate_graph()

    def set_patient_datatypes(self, datatypes: Any) -> None:
        """Writable Patient datatypes for this builder, from the agent version/config."""
        self.patient_datatypes = tuple(str(item).strip().lower() for item in datatypes)

    def _normalize_patient_kind(self, datatype: Any) -> str:
        kind = str(datatype or "").strip().lower()
        if kind in {"float", "int"}:
            return "number"
        return kind

    def _patient_datatype_error(self, got: Any) -> str:
        phrase = patient_datatypes_phrase(self.patient_datatypes)
        kind = self._normalize_patient_kind(got)
        if kind == "string" and "string" not in self.patient_datatypes:
            return f"Error: Patient nodes are {phrase}."
        return f"Error: Patient datatype must be one of {self.patient_datatypes}, got {got!r}."

    def _enum_nodes_allowed(self) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for name, data in self.G.nodes(data=True):
            if str(data.get("type") or "") != "Patient":
                continue
            if self._normalize_patient_kind(data.get("datatype")) != "enum":
                continue
            found[str(name)] = decode_allowed_values(data.get(ALLOWED_VALUES_ATTR)) or []
        return found

    def set_formula_policy(self, policy: str) -> None:
        """ECG formulas may name ECG nodes only. Patient names belong in Patient formulas."""
        name = str(policy or FORMULA_POLICY_V11).strip().lower()
        if name != FORMULA_POLICY_V11:
            raise ValueError(f"Unknown formula policy {policy!r}.")
        self.formula_policy = name

    def _ecg_formula_types(self) -> set[str]:
        return set(ECG_FORMULA_TYPES)

    def set_persist_quotes(self, enabled: bool) -> None:
        """Quotes live in node_history.json, not on GraphML nodes."""
        self.persist_quotes = enabled
        if not enabled:
            with self._mutating():
                self._strip_node_quotes()

    def set_kb_checks(self, checks: Any) -> None:
        """Named write-time checks. Empty leaves V5 and V7 behaviour unchanged."""
        names: list[str] = []
        for item in checks or []:
            text = str(item or "").strip()
            if text and text not in names:
                names.append(text)
        self.kb_checks = tuple(names)

    def _prepare_write(self) -> None:
        """Copy-on-write the graph when this builder is in a RunState transaction."""
        state = self._run_state
        if state is not None:
            tx = state.active_tx()
            if tx is None:
                raise RuntimeError("a graph write needs an open transaction")
            tx.touch_graph()
            return
        if getattr(self.G, "frozen", False):
            from graph_building.run_state import unfrozen_copy

            self.G = unfrozen_copy(self.G)

    @contextmanager
    def _mutating(self):
        state = self._run_state
        if state is not None:
            from graph_building.run_state import run_transaction

            with run_transaction(state.run_dir, "graph"):
                with self._lock:
                    self._prepare_write()
                    yield
            return
        with self._lock:
            self._prepare_write()
            yield

    def _ok(self, message: str) -> str:
        return message

    def save_graph(self, filename: str | Path, *, quiet: bool = False):
        """Save the graph as .graphml using GraphML-safe attributes."""
        with self._lock:
            save_graphml(self._persist_copy(), Path(filename))
        if not quiet:
            self.logger.info(f"Graph saved to {filename}")

    def _persist_copy(self):
        """Sanitized unfrozen copy for GraphML. Does not mutate the live graph."""
        graph = self.G.copy() if getattr(self.G, "frozen", False) else self.G
        self._strip_edge_descriptions_on(graph)
        if not self.persist_quotes:
            for _, data in graph.nodes(data=True):
                data.pop("quote", None)
        return graph

    def load_graph(self, filename: str | Path):
        """Load a graph from a GraphML file into self.G."""
        with self._mutating():
            self.G = load_graphml(Path(filename))
            self._restore_structured_attrs()
        self.logger.info(f"Graph loaded from {filename}")

    def set_section_text_lookup(self, lookup) -> None:
        """Optional ``lookup(source_id) -> section text | None`` for quote checks."""
        self._section_text_lookup = lookup
        self._section_text_cache = {}

    def set_section_record_lookup(self, lookup) -> None:
        """Optional ``lookup(section_id) -> section record | None`` for span checks.

        When this is set, a missing id is unknown. It does not fall through to the corpus.
        """
        self._section_record_lookup = lookup

    def section_record(self, section_id: str):
        """Section text and metadata for ``quote()`` and the span verifier."""
        from kb.quote_spans import coerce_section
        from graph_building.quote_spans import record_from_corpus

        if self._section_record_lookup is not None:
            try:
                raw = self._section_record_lookup(section_id)
            except Exception:
                raw = None
            if raw is None:
                return None
            return coerce_section(section_id, raw)
        if self._section_text_lookup is not None:
            text = self._section_text(section_id)
            if text is None:
                return None
            return coerce_section(section_id, text)
        return record_from_corpus(section_id)

    def _restore_structured_attrs(self) -> None:
        from kb.quote_spans import coerce_stored_quotes

        for name, data in self.G.nodes(data=True):
            sources = coerce_sources(data.get("sources"))
            data["sources"] = sources
            if self.persist_quotes:
                data["quote"] = coerce_stored_quotes(data.get("quote"), sources)
            else:
                data.pop("quote", None)
            restore_qualifier_attrs(data)
            restore_patient_node_attrs(data)
            if data.get("type") == "Qualifier":
                hydrate_qualifier(self.G, str(name))
        for _, _, data in self.G.edges(data=True):
            data["sources"] = coerce_sources(data.get("sources"))
            data.pop("description", None)

    def _strip_edge_descriptions(self) -> None:
        self._strip_edge_descriptions_on(self.G)

    def _strip_edge_descriptions_on(self, graph: Any) -> None:
        for _, _, data in graph.edges(data=True):
            data.pop("description", None)

    def _strip_node_quotes(self) -> None:
        for _, data in self.G.nodes(data=True):
            data.pop("quote", None)

    def _prepare_citations(self, sources: Any, quote: Any) -> tuple[list[str], Any] | str:
        combined, spans, err = prepare_write_quotes(
            self.section_record,
            quote,
            sources,
            require_any=False,
        )
        if err:
            return err
        return combined, spans

    def _cite_kwargs(self, sources: list[str], quotes: dict[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {"sources": sources}
        if self.persist_quotes:
            payload["quote"] = quotes
        return payload

    def _section_text(self, source_id: str) -> str | None:
        if source_id in self._section_text_cache:
            return self._section_text_cache[source_id]
        text = None
        if self._section_text_lookup is not None:
            try:
                text = self._section_text_lookup(source_id)
            except Exception:
                text = None
        self._section_text_cache[source_id] = text
        return text

    def _display_name_owner(self, Name: str, *, exclude: set[str] | None = None) -> str | None:
        wanted = normalize_display_name(Name).casefold()
        if not wanted:
            return None
        skip = exclude or set()
        for other, data in self.G.nodes(data=True):
            if other in skip:
                continue
            existing = normalize_display_name(str(data.get(DISPLAY_NAME_ATTR) or ""))
            if existing and existing.casefold() == wanted:
                return other
        return None

    def _resolve_identity(
        self,
        node_name: str,
        Name: str = "",
        *,
        exclude: set[str] | None = None,
        required: bool = False,
    ) -> tuple[str, str] | str:
        """Return ``(label, Name)`` or an Error string.

        ``label`` is the unique snake_case node id. ``Name`` is the canvas title.
        """
        label = str(node_name)
        display = normalize_display_name(Name)
        if not display:
            if required:
                return (
                    "Error: Name is required — a unique display title with capitals, "
                    'e.g. "RCA Occlusion" or "ST-deviation J-point lead-I". '
                    "node_name / label stays the unique snake_case id."
                )
            display = default_display_name(label)
        if not display:
            return "Error: Name must be a non-empty display title."
        owner = self._display_name_owner(display, exclude=exclude)
        if owner is not None:
            owner_name = normalize_display_name(
                str(self.G.nodes[owner].get(DISPLAY_NAME_ATTR) or "")
            )
            return (
                f"Error: Name {display!r} is already used by label {owner!r}"
                f" (Name {owner_name!r}). "
                "Reuse that node with action modify or link to it, or choose a different Name."
            )
        return label, display

    def _identity_attrs(
        self,
        node_name: str,
        Name: str = "",
        *,
        exclude: set[str] | None = None,
        required: bool = False,
    ) -> dict[str, str] | str:
        resolved = self._resolve_identity(
            node_name, Name, exclude=exclude, required=required
        )
        if isinstance(resolved, str):
            return resolved
        label, display = resolved
        return {"label": label, DISPLAY_NAME_ATTR: display}

    def validate_graph(self) -> list[dict[str, str]]:
        """Deterministic hygiene flags (missing/short/non-substring quotes, trigger links)."""
        flags: list[dict[str, str]] = []
        for name, data in self.G.nodes(data=True):
            sources = coerce_sources(data.get("sources"))
            raw_quote = data.get("quote")
            literature = [sid for sid in sources if not is_builtin_source(sid)]
            if not literature:
                continue
            spans = spans_from(raw_quote) if is_span_payload(raw_quote) else []
            if self.persist_quotes:
                have = {str(span.get("section_id") or "") for span in spans}
                missing = [sid for sid in literature if sid not in have]
                if missing:
                    flags.append(
                        {
                            "item": name,
                            "issue": f"Missing quotes for {missing}.",
                            "severity": "high",
                        }
                    )
            if raw_quote not in (None, "", {}, []) and not is_span_payload(raw_quote):
                flags.append({"item": name, "issue": LEGACY_MAP_ERROR, "severity": "high"})
            else:
                for span in spans:
                    checked = verify_quote_span(self.section_record, span, node=str(name))
                    if isinstance(checked, str):
                        flags.append({"item": name, "issue": checked, "severity": "high"})
            if data.get("type") == "Qualifier" and qualifier_needs_trigger(self.G, str(name), data):
                has_trigger = any(
                    (edata.get("relationship") or "") == "triggers"
                    and qualifier_trigger_reason(self.G, str(src), str(name)) is None
                    for src, _, edata in self.G.in_edges(name, data=True)
                )
                if not has_trigger:
                    flags.append(
                        {
                            "item": name,
                            "issue": "Boolean Qualifier has no triggers edge from graph state.",
                            "severity": "high",
                        }
                    )
            if data.get("type") == "Diagnosis":
                has_rule = any(
                    self.G.nodes[src].get("type") == "Rule"
                    and (edata.get("relationship") or "") == "results_in"
                    for src, _, edata in self.G.in_edges(name, data=True)
                )
                if not has_rule:
                    flags.append(
                        {
                            "item": name,
                            "issue": (
                                "No Rule results_in this Diagnosis. "
                                "Attach a Rule when the cited sections support one. "
                                "Leaving it without a Rule is allowed."
                            ),
                            "severity": "low",
                        }
                    )
            formula = str(data.get("formula") or "").strip()
            if data.get("type") == "ECG" and formula:
                try:
                    self.__verify_formula(formula, allowed_types=self._ecg_formula_types())
                except ValueError as exc:
                    flags.append({"item": name, "issue": str(exc), "severity": "high"})
            if data.get("type") == "Patient" and formula:
                try:
                    self.__verify_formula(formula, allowed_types=PATIENT_FORMULA_TYPES)
                except ValueError as exc:
                    flags.append({"item": name, "issue": str(exc), "severity": "high"})
            if data.get("type") == "Rule":
                if not formula:
                    flags.append(
                        {
                            "item": name,
                            "issue": "Rule is missing a formula.",
                            "severity": "high",
                        }
                    )
                else:
                    try:
                        self.__verify_formula(formula, allowed_types=RULE_FORMULA_TYPES)
                    except ValueError as exc:
                        flags.append({"item": name, "issue": str(exc), "severity": "high"})
            if literature and self.G.degree(name) == 0:
                flags.append(
                    {
                        "item": name,
                        "issue": "Literature node has no edges; delete or connect it.",
                        "severity": "medium",
                    }
                )
            display = normalize_display_name(str(data.get(DISPLAY_NAME_ATTR) or ""))
            if not display:
                flags.append(
                    {
                        "item": name,
                        "issue": 'Missing Name (display title, e.g. "RCA Occlusion").',
                        "severity": "medium",
                    }
                )
        for src, dst, data in self.G.edges(data=True):
            rel = str(data.get("relationship") or data.get("relation") or "")
            if rel and rel not in CANONICAL_RELATIONSHIPS:
                flags.append(
                    {
                        "item": f"{src}->{dst}",
                        "issue": (
                            f"Illegal relationship {rel!r}. "
                            f"Use one of {sorted(CANONICAL_RELATIONSHIPS)}."
                        ),
                        "severity": "high",
                    }
                )
        return flags

    def get_graph_summary(self) -> dict[str, int | dict[str, int]]:
        """Return a summary of the graph: total nodes/edges and counts per node type."""
        type_counts: dict[str, int] = {}
        for _, node_data in self.G.nodes(data=True):
            node_type = node_data.get("type", "Unknown")
            type_counts[node_type] = type_counts.get(node_type, 0) + 1

        edge_relationship_counts: dict[str, int] = {}
        for _, _, edge_data in self.G.edges(data=True):
            relationship = edge_data.get("relationship", "unspecified")
            edge_relationship_counts[relationship] = edge_relationship_counts.get(relationship, 0) + 1

        return {
            "node_count": self.G.number_of_nodes(),
            "edge_count": self.G.number_of_edges(),
            "node_types": type_counts,
            "edge_relationships": edge_relationship_counts,
        }

    def initiate_graph(self):
        """Initialize the graph with nodes and edges representing ECG features and relationships."""
        self.logger.debug("Starting symptom node initialization")
        self.initiate_symptom_nodes()
        self.logger.debug("Graph initialization completed")

    def initiate_symptom_nodes(self):
        """Add feature nodes to graph. These represent measurable ECG metrics and derived values."""
        global_timing_features = {
            "heart_rate": "Heart rate (bpm)",
            "hr_min": "Minimum heart rate (bpm)",
            "hr_max": "Maximum heart rate (bpm)",
            "PR_interval": "PR interval (ms) - time from P wave start to QRS start",
            "RR_interval": "RR interval (ms) - time between successive R waves",
            "QRS_duration": "QRS duration (ms) - ventricular depolarization time",
            "QT_interval": "QT interval (ms) - ventricular depolarization and repolarization",
            "JT_interval": "JT interval (ms) - ventricular repolarization time",
            "QTc_Bazett": "QTc (Bazett) - heart-rate corrected QT interval",
            "QTc_Fridericia": "QTc (Fridericia) - heart-rate corrected QT interval",
        }

        for feature, description in global_timing_features.items():
            self.G.add_node(
                feature,
                label=feature,
                Name=default_display_name(feature),
                ecg_feature={"name": feature, "lead": "II"},
                type="ECG",
                datatype=float,
                description=description,
                sources=[-1],
                quote=[],
                lead_scope="single_lead",
            )
        self.logger.debug(f"Added {len(global_timing_features)} global timing symptom nodes")

        ecg_leads = ["V1", "V2", "V3", "V4", "V5", "V6", "I", "II", "III", "aVR", "aVL", "aVF"]

        st_deviation_types = {
            "ST_deviation_J_point": "at the J-point",
            "ST_deviation_60ms": "60 ms after the J-point",
            "ST_deviation_80ms": "80 ms after the J-point",
        }
        st_deviation_note = (
            "Signed: positive is above the PQ baseline, negative is below. "
            "This is not age- or sex-adjusted ST elevation; formulas usually compare it to a threshold."
        )

        for metric_name, when in st_deviation_types.items():
            for lead in ecg_leads:
                node_name = f"{metric_name}_lead_{lead}"
                self.G.add_node(
                    node_name,
                    label=node_name,
                    Name=default_display_name(node_name),
                    ecg_feature={"name": metric_name, "lead": lead},
                    type="ECG",
                    signed=True,
                    datatype=float,
                    description=(
                        f"ST-deviation {when} (mm) in lead {lead}. {st_deviation_note}"
                    ),
                    sources=[-1],
                    quote=[],
                    lead_scope="single_lead",
                )
        self.logger.debug(
            f"Added {len(st_deviation_types) * len(ecg_leads)} ST-deviation symptom nodes"
        )

        amplitude_types = {
            "P_amplitude": "P wave amplitude (mV)",
            "R_amplitude": "R wave amplitude (mV)",
            "S_amplitude": "S wave amplitude (mV)",
            "T_amplitude": "T wave amplitude (mV)",
        }

        for amp_type, description in amplitude_types.items():
            for lead in ecg_leads:
                node_name = f"{amp_type}_lead_{lead}"
                self.G.add_node(
                    node_name,
                    label=node_name,
                    Name=default_display_name(node_name),
                    ecg_feature={"name": amp_type, "lead": lead},
                    type="ECG",
                    datatype=float,
                    description=f"{description} in lead {lead}",
                    sources=[-1],
                    quote=[],
                    lead_scope="single_lead",
                )
        self.logger.debug(
            f"Added {len(amplitude_types) * len(ecg_leads)} amplitude symptom nodes"
        )

        total_features = (
            len(global_timing_features)
            + len(st_deviation_types) * len(ecg_leads)
            + len(amplitude_types) * len(ecg_leads)
        )
        self.logger.info(f"Initialized graph with {total_features} ECG feature nodes")

    def get_all_ecg_nodes(self):
        return [node for node, data in self.G.nodes(data=True) if data.get("type") == "ECG"]

    def get_all_symptoms(self):
        return self.get_all_ecg_nodes()

    def get_all_qualifiers(self):
        return [node for node, data in self.G.nodes(data=True) if data.get("type") == "Qualifier"]

    def get_logs(self, level: str | None = None):
        if self._memory_handler is None:
            return []

        entries = []
        level_upper = level.upper() if level is not None else None
        for record in self._memory_handler.buffer:
            if level_upper is None or record.levelname == level_upper:
                entries.append({
                    "level": record.levelname,
                    "message": record.getMessage(),
                })
        return entries

    def clear_logs(self):
        if self._memory_handler is not None:
            self._memory_handler.buffer.clear()

    def is_builtin_node(self, node_name: str) -> bool:
        if not self.G.has_node(node_name):
            return False
        sources = coerce_sources(self.G.nodes[node_name].get("sources"))
        return bool(sources) and all(is_builtin_source(sid) for sid in sources)

    def _neighbour_payload(self, src: str, dst: str, neighbour: str) -> dict[str, Any]:
        data = self.G.get_edge_data(src, dst) or {}
        return {
            "id": neighbour,
            "relationship": str(data.get("relationship") or data.get("relation") or ""),
            "sources": coerce_sources(data.get("sources")),
        }

    def get_node_details(self, node_name) -> dict[str, Any]:
        if self.G.has_node(node_name):
            node_data = self.G.nodes[node_name].copy()
            node_data["predecessors"] = [
                self._neighbour_payload(pred, node_name, pred)
                for pred in self.G.predecessors(node_name)
            ]
            node_data["successors"] = [
                self._neighbour_payload(node_name, succ, succ)
                for succ in self.G.successors(node_name)
            ]
            return node_data
        self.logger.warning(f"Node '{node_name}' does not exist in the graph.")
        return {"error": f"Node '{node_name}' does not exist in the graph."}

    def get_edge_details(self, from_node, to_node) -> dict[str, Any]:
        if self.G.has_edge(from_node, to_node):
            return dict(self.G.get_edge_data(from_node, to_node) or {})
        self.logger.warning(f"Edge from '{from_node}' to '{to_node}' does not exist in the graph.")
        return {"error": f"Edge from '{from_node}' to '{to_node}' does not exist in the graph."}

    def _set_edge(
        self,
        from_node: str,
        to_node: str,
        relationship: str,
        sources: Any,
        **extra: Any,
    ) -> None:
        extra = {key: value for key, value in extra.items() if key != "description"}
        payload = {
            "relationship": relationship,
            "relation": relationship,
            "sources": coerce_sources(sources),
            **extra,
        }
        self.G.add_edge(from_node, to_node, **payload)

    def _dependency_error(self, **kwargs: Any) -> str | None:
        loop = find_dependency_cycle(self.G, **kwargs)
        if not loop:
            return None
        return f"Error: {loop}"

    def _replace_incoming(
        self,
        node_name: str,
        relationship: str,
        from_nodes: list[str],
        sources: Any,
    ) -> None:
        for pred in list(self.G.predecessors(node_name)):
            data = self.G.get_edge_data(pred, node_name) or {}
            if data.get("relationship") == relationship:
                self.G.remove_edge(pred, node_name)
        for var in from_nodes:
            if var != node_name and self.G.has_node(var):
                self._set_edge(var, node_name, relationship, sources)

    def _replace_outgoing(
        self,
        node_name: str,
        relationship: str,
        to_node: str,
        sources: Any,
    ) -> None:
        self._replace_outgoing_many(node_name, relationship, [to_node], sources)

    def _replace_outgoing_many(
        self,
        node_name: str,
        relationship: str,
        to_nodes: list[str],
        sources: Any,
    ) -> None:
        wanted = [str(name) for name in to_nodes if str(name).strip()]
        for succ in list(self.G.successors(node_name)):
            data = self.G.get_edge_data(node_name, succ) or {}
            if data.get("relationship") == relationship:
                self.G.remove_edge(node_name, succ)
        for target in wanted:
            if target != node_name and self.G.has_node(target):
                self._set_edge(node_name, target, relationship, sources)

    def delete_node(self, node_name) -> str:
        with self._mutating():
            if not self.G.has_node(node_name):
                self.logger.warning(f"Node '{node_name}' does not exist in the graph.")
                return f"Error: Node '{node_name}' does not exist in the graph."
            if self.is_builtin_node(node_name):
                return (
                    f"Error: '{node_name}' is a builtin ECG feature. "
                    "Keep it even if unused; the evaluation engine requires the full feature set."
                )
            self.G.remove_node(node_name)
            self.logger.info(f"Node '{node_name}' deleted from the graph.")
            return self._ok(f"Node '{node_name}' deleted from the graph.")

    def merge_nodes(self, node1, node2, new_node_name, new_description, Name: str = "") -> str:
        """Merge two nodes of the same type, preserving attributes and edge data."""
        if not NODE_NAME_RE.match(str(new_node_name)):
            return (
                f"Error: node name {new_node_name!r} must be snake_case "
                "(letters, digits, underscores; start with a letter)."
            )
        with self._mutating():
            if not self.G.has_node(node1) or not self.G.has_node(node2):
                message = f"Cannot merge '{node1}' and '{node2}': one or both nodes do not exist."
                self.logger.warning(message)
                return f"Error: {message}"

            type1 = self.G.nodes[node1].get("type")
            type2 = self.G.nodes[node2].get("type")
            if type1 and type2 and type1 != type2:
                message = (
                    f"Cannot merge '{node1}' ({type1}) and '{node2}' ({type2}): types differ."
                )
                self.logger.warning(message)
                return f"Error: {message}"

            attrs1 = dict(self.G.nodes[node1])
            attrs2 = dict(self.G.nodes[node2])
            merged_attrs = dict(attrs1)
            for key, value in attrs2.items():
                if key in {"sources", "quote", "inferred_branches"}:
                    continue
                if key not in merged_attrs or merged_attrs[key] in (None, "", []):
                    merged_attrs[key] = value
            merged_attrs["description"] = new_description
            merged_attrs["sources"] = union_sources(attrs1.get("sources"), attrs2.get("sources"))
            if self.persist_quotes:
                merged_attrs["quote"] = union_spans(attrs1.get("quote"), attrs2.get("quote"))
            else:
                merged_attrs.pop("quote", None)
            if type1 or type2:
                merged_attrs["type"] = type1 or type2

            incoming: list[tuple[str, dict[str, Any]]] = []
            outgoing: list[tuple[str, dict[str, Any]]] = []
            for src_node in (node1, node2):
                for pred in list(self.G.predecessors(src_node)):
                    if pred in {node1, node2}:
                        continue
                    incoming.append((pred, dict(self.G.get_edge_data(pred, src_node) or {})))
                for succ in list(self.G.successors(src_node)):
                    if succ in {node1, node2}:
                        continue
                    outgoing.append((succ, dict(self.G.get_edge_data(src_node, succ) or {})))

            if new_node_name not in {node1, node2} and self.G.has_node(new_node_name):
                message = f"Cannot merge into existing node '{new_node_name}'."
                self.logger.warning(message)
                return f"Error: {message}"

            inherited = Name or merged_attrs.get(DISPLAY_NAME_ATTR) or ""
            identity = self._identity_attrs(
                new_node_name,
                inherited,
                exclude={str(node1), str(node2), str(new_node_name)},
            )
            if isinstance(identity, str):
                return identity
            merged_attrs.update(identity)

            loop = self._dependency_error(merge=(str(node1), str(node2), str(new_node_name)))
            if loop:
                return loop

            self.G.remove_node(node1)
            if node2 != node1 and self.G.has_node(node2):
                self.G.remove_node(node2)

            self.G.add_node(new_node_name, **merged_attrs)

            def _merge_edge_bucket(bucket: list[tuple[str, dict[str, Any]]], direction: str) -> None:
                combined: dict[tuple[str, str], dict[str, Any]] = {}
                for neighbor, attrs in bucket:
                    rel = str(attrs.get("relationship") or attrs.get("relation") or "unspecified")
                    key = (neighbor, rel)
                    if key not in combined:
                        combined[key] = dict(attrs)
                        combined[key]["sources"] = coerce_sources(attrs.get("sources"))
                        continue
                    existing = combined[key]
                    existing["sources"] = union_sources(existing.get("sources"), attrs.get("sources"))
                for neighbor, attrs in ((n, a) for (n, _), a in combined.items()):
                    relationship = str(attrs.get("relationship") or attrs.get("relation") or "unspecified")
                    extra = {
                        k: v
                        for k, v in attrs.items()
                        if k not in {"relationship", "relation", "description", "sources"}
                    }
                    if direction == "in":
                        self._set_edge(neighbor, new_node_name, relationship, attrs.get("sources"), **extra)
                    else:
                        self._set_edge(new_node_name, neighbor, relationship, attrs.get("sources"), **extra)

            _merge_edge_bucket(incoming, "in")
            _merge_edge_bucket(outgoing, "out")

            self.logger.info(f"Nodes '{node1}' and '{node2}' merged into '{new_node_name}'.")
            return self._ok(f"Nodes '{node1}' and '{node2}' merged into '{new_node_name}'.")

    def modify_node(
        self,
        node_name,
        new_description: str | None = None,
        new_sources: list[str] | None = None,
        new_quote: Any = None,
        new_text: str | None = None,
        new_name: str | None = None,
        new_formula: str | None = None,
        new_datatype: Any = None,
        new_activation: str | None = None,
        new_subject_key: str | None = None,
        new_diagnosis: str | None = None,
        new_effect: Any = None,
        new_condition: Any = None,
        new_targets: Any = None,
        new_allowed_values: Any = None,
    ) -> str:
        with self._mutating():
            if not self.G.has_node(node_name):
                self.logger.warning(f"Node '{node_name}' does not exist in the graph.")
                return f"Error: Node '{node_name}' does not exist in the graph."
            if self.is_builtin_node(node_name):
                return (
                    f"Error: '{node_name}' is a builtin ECG feature node. "
                    "Do not modify it. Create a derived ECG node instead."
                )
            node = self.G.nodes[node_name]
            kind = str(node.get("type") or "")

            sources = (
                coerce_sources(new_sources)
                if new_sources is not None
                else coerce_sources(node.get("sources"))
            )
            existing_quote = node.get("quote")
            empty_quote = new_quote in (None, "", {}, [])
            if empty_quote:
                if is_span_payload(existing_quote):
                    quotes = spans_from(existing_quote)
                elif existing_quote in (None, "", {}, []):
                    quotes = []
                else:
                    return LEGACY_MAP_ERROR
                if self.persist_quotes:
                    have = {str(span.get("section_id") or "") for span in quotes}
                    missing = [
                        sid for sid in sources if not is_builtin_source(sid) and sid not in have
                    ]
                    if missing:
                        return (
                            "Error: quote must include a span from quote(section_id, start, end) "
                            f"for each literature source. Missing quotes for: {missing}."
                        )
            elif is_span_payload(new_quote):
                prepared = self._prepare_citations(None, new_quote)
                if isinstance(prepared, str):
                    return prepared
                span_sources, quotes = prepared
                sources = list(dict.fromkeys([*sources, *span_sources]))
                if is_span_payload(existing_quote):
                    quotes = union_spans(spans_from(existing_quote), quotes)
                elif existing_quote not in (None, "", {}, []):
                    return LEGACY_MAP_ERROR
                if self.persist_quotes:
                    have = {str(span.get("section_id") or "") for span in quotes}
                    missing = [
                        sid for sid in sources if not is_builtin_source(sid) and sid not in have
                    ]
                    if missing:
                        return (
                            "Error: quote must include a span from quote(section_id, start, end) "
                            f"for each literature source. Missing quotes for: {missing}."
                        )
            else:
                return LEGACY_MAP_ERROR

            identity = None
            if new_name is not None:
                identity = self._identity_attrs(
                    node_name, new_name, exclude={str(node_name)}, required=True
                )
                if isinstance(identity, str):
                    return identity

            typed = self._prepare_typed_modify(
                node_name,
                kind,
                new_text=new_text,
                new_formula=new_formula,
                new_datatype=new_datatype,
                new_activation=new_activation,
                new_subject_key=new_subject_key,
                new_diagnosis=new_diagnosis,
                new_effect=new_effect,
                new_condition=new_condition,
                new_targets=new_targets,
                new_allowed_values=new_allowed_values,
            )
            if isinstance(typed, str):
                return typed

            if kind == "Rule" and ("formula" in typed or "diagnosis" in typed):
                loop = self._rule_dependency_error(node_name, typed)
                if loop:
                    return loop

            if new_description is not None:
                node["description"] = new_description
            if identity is not None:
                node.update(identity)
            elif not normalize_display_name(str(node.get(DISPLAY_NAME_ATTR) or "")):
                node.update({"label": str(node_name), DISPLAY_NAME_ATTR: default_display_name(str(node_name))})

            if "text" in typed:
                node["text"] = typed["text"]
            if "activation" in typed:
                node["activation"] = typed["activation"]
            if "effect" in typed:
                node["effect"] = typed["effect"]
            if "condition" in typed:
                node["condition"] = typed["condition"]
                trigger_ids = (
                    list(typed["condition"].get("trigger") or [])
                    if typed["condition"].get("type") == "boolean"
                    else []
                )
                self._replace_incoming(node_name, "triggers", trigger_ids, sources)
            if "targets" in typed:
                node["targets"] = typed["targets"]
                self._replace_outgoing_many(node_name, "qualifies", typed["targets"], sources)
            if kind == "Qualifier":
                hydrate_qualifier(self.G, str(node_name))
            if "datatype" in typed:
                node["datatype"] = typed["datatype"]
            if "drop_allowed_values" in typed:
                node.pop(ALLOWED_VALUES_ATTR, None)
            if ALLOWED_VALUES_ATTR in typed:
                node[ALLOWED_VALUES_ATTR] = typed[ALLOWED_VALUES_ATTR]
            if "subject_key" in typed:
                node["subject_key"] = typed["subject_key"]
            if "formula" in typed:
                node["formula"] = typed["formula"]
                if kind == "Patient":
                    node.pop("subject_key", None)
                rel = "triggers" if kind == "Rule" else "derived_from"
                names = [var for var in self._formula_variable_names(typed["formula"]) if var != node_name]
                self._replace_incoming(node_name, rel, names, sources)
            if "diagnosis" in typed:
                err = self._apply_rule_diagnosis(node_name, typed["diagnosis"], sources)
                if err:
                    return err

            node["sources"] = sources
            if self.persist_quotes:
                node["quote"] = quotes
            else:
                node.pop("quote", None)
            self.logger.info(f"Node '{node_name}' modified.")
            return self._ok(f"Node '{node_name}' modified.")

    def _prepare_typed_modify(
        self,
        node_name: str,
        kind: str,
        *,
        new_text: str | None,
        new_formula: str | None,
        new_datatype: Any,
        new_activation: str | None,
        new_subject_key: str | None,
        new_diagnosis: str | None,
        new_effect: Any = None,
        new_condition: Any = None,
        new_targets: Any = None,
        new_allowed_values: Any = None,
    ) -> dict[str, Any] | str:
        out: dict[str, Any] = {}
        if new_text is not None:
            if kind != "Qualifier":
                return f"Error: text is only valid on Qualifier nodes; '{node_name}' is {kind!r}."
            text = str(new_text).strip()
            if not text:
                return "Error: Qualifier text must be non-empty."
            out["text"] = text
        if new_effect is not None:
            if kind != "Qualifier":
                return f"Error: effect is only valid on Qualifier nodes; '{node_name}' is {kind!r}."
            effect, error = parse_effect(new_effect)
            if error:
                return error
            if effect is None:
                return field_error("effect", "is missing", ALLOWED_EFFECT_OBJECT)
            out["effect"] = effect
        if new_condition is not None:
            if kind != "Qualifier":
                return f"Error: condition is only valid on Qualifier nodes; '{node_name}' is {kind!r}."
            condition, error = parse_condition(new_condition)
            if error:
                return error
            if condition is None:
                return field_error("condition", "is missing", ALLOWED_CONDITION)
            out["condition"] = condition
            out["activation"] = infer_activation(condition)
        if new_targets is not None:
            if kind != "Qualifier":
                return f"Error: targets is only valid on Qualifier nodes; '{node_name}' is {kind!r}."
            targets, error = parse_targets(new_targets)
            if error:
                return error
            out["targets"] = targets or []
        if new_activation is not None and "activation" not in out:
            if kind != "Qualifier":
                return f"Error: activation is only valid on Qualifier nodes; '{node_name}' is {kind!r}."
            activation = str(new_activation).strip().lower()
            if activation not in QUALIFIER_ACTIVATIONS:
                return field_error(
                    "activation",
                    f"{new_activation!r} is invalid",
                    "always or triggered",
                )
            out["activation"] = activation
        if "condition" in out and out["condition"].get("type") == "boolean":
            preview = dict(self.G.nodes[node_name])
            preview["type"] = "Qualifier"
            preview["condition"] = out["condition"]
            preview["activation"] = out.get("activation") or infer_activation(out["condition"])
            for src in out["condition"].get("trigger") or []:
                reason = qualifier_trigger_reason(
                    self.G, src, node_name, dst_data=preview
                )
                if reason:
                    return reason
        if "targets" in out:
            for target in out["targets"]:
                if not self.G.has_node(target):
                    return f"Error: Target node '{target}' does not exist."
                target_type = self.G.nodes[target].get("type")
                if target_type not in QUALIFIER_LINK_TARGETS:
                    return (
                        f"Error: Qualifier can only qualify Diagnosis, ECG, Patient, Rule, or Qualifier; "
                        f"'{target}' has type {target_type!r}."
                    )
        if new_formula is not None:
            formula = str(new_formula).strip()
            if kind == "ECG":
                if str(self.G.nodes[node_name].get("feature_script") or "").strip():
                    return (
                        f"Error: '{node_name}' is an ECG script. "
                        "Use revise_ecg_script to change it."
                    )
                allowed = self._ecg_formula_types()
            elif kind == "Patient":
                allowed = PATIENT_FORMULA_TYPES
            elif kind == "Rule":
                allowed = RULE_FORMULA_TYPES
            else:
                return (
                    f"Error: formula is only valid on ECG, Patient, and Rule nodes; "
                    f"'{node_name}' is {kind!r}."
                )
            if not formula:
                return f"Error: {kind} formula must be non-empty."
            try:
                self.__verify_formula(formula, allowed_types=allowed)
            except ValueError as exc:
                return f"ArithmeticError: {exc}"
            out["formula"] = formula
        if new_datatype is not None:
            if kind == "ECG":
                type_map = {"float": float, "int": int, "str": str, "bool": bool}
                if isinstance(new_datatype, type):
                    out["datatype"] = new_datatype
                else:
                    mapped = type_map.get(str(new_datatype).strip())
                    if mapped is None:
                        return f"Error: ECG datatype must be one of {sorted(type_map)}, got {new_datatype!r}."
                    out["datatype"] = mapped
            elif kind == "Patient":
                patient_kind = self._normalize_patient_kind(new_datatype)
                if patient_kind not in self.patient_datatypes:
                    return self._patient_datatype_error(new_datatype)
                out["datatype"] = patient_kind
            else:
                return f"Error: datatype is only valid on ECG and Patient nodes; '{node_name}' is {kind!r}."
        if kind == "Patient" and (new_allowed_values is not None or "datatype" in out):
            next_kind = str(out.get("datatype") or self.G.nodes[node_name].get("datatype") or "")
            next_kind = self._normalize_patient_kind(next_kind)
            becoming_enum = (
                next_kind == "enum"
                and self._normalize_patient_kind(self.G.nodes[node_name].get("datatype")) != "enum"
            )
            values, allowed_error = allowed_values_error(
                next_kind,
                new_allowed_values,
                required=next_kind == "enum" and (new_allowed_values is not None or becoming_enum),
                field="allowed_values",
            )
            if allowed_error:
                return f"Error: {allowed_error}."
            if values is not None:
                out[ALLOWED_VALUES_ATTR] = values
            elif next_kind != "enum":
                out["drop_allowed_values"] = True
        if new_subject_key is not None:
            if kind != "Patient":
                return f"Error: subject_key is only valid on Patient nodes; '{node_name}' is {kind!r}."
            key = str(new_subject_key).strip()
            if not key:
                return "Error: Patient subject_key must be non-empty."
            out["subject_key"] = key
        if new_diagnosis is not None:
            if kind != "Rule":
                return f"Error: diagnosis is only valid on Rule nodes; '{node_name}' is {kind!r}."
            diagnosis = str(new_diagnosis).strip()
            if not diagnosis:
                return "Error: Rule diagnosis must be non-empty."
            if not self.G.has_node(diagnosis):
                return f"Error: Diagnosis node '{diagnosis}' does not exist."
            if self.G.nodes[diagnosis].get("type") != "Diagnosis":
                return f"Error: Node '{diagnosis}' is not a Diagnosis."
            out["diagnosis"] = diagnosis
        return out

    def _rule_dependency_error(self, node_name: str, typed: dict[str, Any]) -> str | None:
        """Simulate a Rule formula and/or diagnosis change. Caller has not mutated yet."""
        removes: list[tuple[str, str, str]] = []
        adds: list[tuple[str, str, str]] = []
        if "formula" in typed:
            for pred in list(self.G.predecessors(node_name)):
                data = self.G.get_edge_data(pred, node_name) or {}
                rel = str(data.get("relationship") or data.get("relation") or "")
                if rel == "triggers":
                    removes.append((str(pred), str(node_name), "triggers"))
            for var in self._formula_variable_names(typed["formula"]):
                if var != node_name and self.G.has_node(var):
                    adds.append((str(var), str(node_name), "triggers"))
        if "diagnosis" in typed:
            for succ in list(self.G.successors(node_name)):
                data = self.G.get_edge_data(node_name, succ) or {}
                rel = str(data.get("relationship") or data.get("relation") or "")
                if rel == "results_in":
                    removes.append((str(node_name), str(succ), "results_in"))
            adds.append((str(node_name), str(typed["diagnosis"]), "results_in"))
        return self._dependency_error(add=adds, remove=removes)

    def _apply_rule_diagnosis(self, node_name: str, diagnosis: str, sources: Any) -> str | None:
        if not self.G.has_node(diagnosis):
            return f"Error: Diagnosis node '{diagnosis}' does not exist."
        if self.G.nodes[diagnosis].get("type") != "Diagnosis":
            return f"Error: Node '{diagnosis}' is not a Diagnosis."
        self._replace_outgoing(node_name, "results_in", diagnosis, sources)
        return None

    def add_or_update_edge(
        self,
        from_node: str,
        to_node: str,
        relationship: str,
        sources: list[str],
    ) -> str:
        with self._mutating():
            if not self.G.has_node(from_node) or not self.G.has_node(to_node):
                message = f"Cannot add/update edge: '{from_node}' or '{to_node}' does not exist."
                self.logger.warning(message)
                return f"Error: {message}"
            rel = (relationship or "").strip()
            if rel not in CANONICAL_RELATIONSHIPS:
                return (
                    f"Error: relationship must be one of {sorted(CANONICAL_RELATIONSHIPS)}, "
                    f"got {rel!r}."
                )
            if rel == "subtype_of":
                reason = subtype_of_reason(self.G, from_node, to_node)
                if reason:
                    return f"Error: {reason}"
            old = self.G.get_edge_data(from_node, to_node) if self.G.has_edge(from_node, to_node) else None
            remove = None
            if old:
                old_rel = old.get("relationship") or old.get("relation")
                remove = [(from_node, to_node, old_rel)]
            loop = self._dependency_error(add=[(from_node, to_node, rel)], remove=remove)
            if loop:
                return loop
            self._set_edge(from_node, to_node, rel, sources)
            self.logger.info(
                f"Edge from '{from_node}' to '{to_node}' added/updated with relationship '{relationship}'."
            )
            return self._ok(
                f"Edge from '{from_node}' to '{to_node}' added/updated "
                f"with relationship '{relationship}'."
            )

    def query_node_names(self, node_name, top_k=3):
        from graph_building.search import closest_match

        query = str(node_name or "")
        ids = [str(nid) for nid in self.G.nodes]
        scored: dict[str, float] = {}
        for match in closest_match(query, ids, top_k=top_k):
            nid = ids[match.index]
            scored[nid] = max(scored.get(nid, 0.0), match.score)
        display_to_id: dict[str, str] = {}
        for nid, data in self.G.nodes(data=True):
            display = normalize_display_name(str(data.get(DISPLAY_NAME_ATTR) or ""))
            if display:
                display_to_id[display] = str(nid)
        displays = list(display_to_id)
        for match in closest_match(query, displays, top_k=top_k):
            nid = display_to_id[displays[match.index]]
            scored[nid] = max(scored.get(nid, 0.0), match.score)
        ranked = sorted(scored.items(), key=lambda item: (-item[1], item[0]))
        return [nid for nid, _score in ranked[:top_k]]

    def _formula_variable_names(self, formula: str) -> list[str]:
        return formula_variable_names(formula)

    def __verify_formula(
        self,
        formula: str,
        allowed_types: set[str] | None = None,
        staged_nodes: dict[str, Any] | None = None,
    ):
        from symptom_detection.formula_engine import FormulaRejected, check_formula

        self.logger.debug(f"Verifying formula: {formula}")
        try:
            check_formula(formula)
        except SyntaxError as exc:
            raise _formula_parse_error(formula, exc) from exc
        except FormulaRejected as exc:
            self.logger.error(str(exc))
            raise ValueError(str(exc)) from exc
        if "formula_grouping" in self.kb_checks:
            from graph_building.formula_cutoffs import formula_grouping_error

            grouping = formula_grouping_error(formula)
            if grouping:
                self.logger.error(grouping)
                raise ValueError(grouping)
        allowed = allowed_types or self._ecg_formula_types()
        try:
            variable_names = self._formula_variable_names(formula)
        except ValueError as exc:
            self.logger.error(str(exc))
            raise
        staged = staged_nodes or {}

        for var in variable_names:
            if self.G.has_node(var):
                node_type = self.G.nodes[var].get("type")
            elif var in staged:
                message = f"depends on draft node {var}; fix {var} first"
                self.logger.error(message)
                raise ValueError(message)
            else:
                closest = self.query_node_names(var, top_k=3)
                message = (
                    f"Variable '{var}' in formula does not correspond to any existing node. "
                    f"The closest matches are: {closest}"
                )
                if _MISSING_LEAD_RE.search(str(var)):
                    message = f"{MISSING_LEAD_SENTENCE} {message}"
                self.logger.error(message)
                raise ValueError(message)
            if node_type not in allowed:
                raise ValueError(
                    f"Variable '{var}' has type {node_type!r}. {FORMULA_SHAPE}"
                )

        enum_error = enum_formula_error(formula, self._enum_nodes_allowed())
        if enum_error:
            self.logger.error(enum_error)
            raise ValueError(enum_error)

        if SIGNED_COMPARISON_CHECK in self.kb_checks:
            from graph_building.signed_comparison import precondition_error, ungated_signed_comparisons

            ungated = ungated_signed_comparisons(formula, self._signed_leaf)
            if ungated:
                message = precondition_error(ungated)
                self.logger.error(message)
                raise ValueError(message)

    def _signed_leaf(self, name: str) -> tuple[bool, str]:
        """(is a signed measurement leaf, own formula) of a node, for the signed-comparison check."""
        if not self.G.has_node(name):
            return False, ""
        data = self.G.nodes[name]
        return bool(data.get("signed")), str(data.get("formula") or "")

    def define_ecg_node(
        self,
        node_name: str,
        datatype: type,
        formula: str,
        description: str,
        sources: list[str],
        quote: Any = None,
        Name: str = "",
    ) -> str:
        if not NODE_NAME_RE.match(str(node_name)):
            return (
                f"Error: node name {node_name!r} must be snake_case "
                "(letters, digits, underscores; start with a letter)."
            )
        prepared = self._prepare_citations(sources, quote)
        if isinstance(prepared, str):
            return prepared
        sources, quotes = prepared
        try:
            with self._mutating():
                identity = self._identity_attrs(node_name, Name, exclude={str(node_name)})
                if isinstance(identity, str):
                    return identity
                self.__verify_formula(formula, allowed_types=self._ecg_formula_types())
                self.G.add_node(
                    node_name,
                    type="ECG",
                    datatype=datatype,
                    description=description,
                    formula=formula,
                    lead_scope="derived",
                    **identity,
                    **self._cite_kwargs(sources, quotes),
                )
                for var in self._formula_variable_names(formula):
                    if self.G.has_node(var):
                        self._set_edge(var, node_name, "derived_from", sources)
        except ValueError as e:
            self.logger.error(f"Error defining ECG node '{node_name}': {e}")
            return f"ArithmeticError: {e}"

        self.logger.info(f"ECG node '{node_name}' defined with formula '{formula}'.")
        return self._ok(f"ECG node '{node_name}' defined successfully.")

    def define_ecg_script_node(
        self,
        node_name: str,
        datatype: type,
        feature_scope: str,
        description: str,
        sources: list[str],
        quote: Any = None,
        Name: str = "",
    ) -> str:
        """Add an ECG leaf that points at ecg_features/<label>.py. No formula."""
        from symptom_detection.ecg_scripts import relative_script

        if not NODE_NAME_RE.match(str(node_name)):
            return (
                f"Error: node name {node_name!r} must be snake_case "
                "(letters, digits, underscores; start with a letter)."
            )
        scope = str(feature_scope or "").strip().lower()
        if scope not in {"beat", "recording"}:
            return "Error: feature_scope must be 'beat' or 'recording'."
        if self.is_builtin_node(node_name):
            return (
                f"Error: '{node_name}' is a builtin ECG feature. "
                "Choose a new derived name."
            )
        if self.G.has_node(node_name):
            if str(self.G.nodes[node_name].get("feature_script") or "").strip():
                return f"Error: '{node_name}' already exists. Use revise_ecg_script."
            return f"Error: '{node_name}' already exists."
        prepared = self._prepare_citations(sources, quote)
        if isinstance(prepared, str):
            return prepared
        sources, quotes = prepared
        try:
            with self._mutating():
                identity = self._identity_attrs(node_name, Name, exclude={str(node_name)})
                if isinstance(identity, str):
                    return identity
                self.G.add_node(
                    node_name,
                    type="ECG",
                    datatype=datatype,
                    description=description,
                    feature_script=relative_script(node_name),
                    feature_scope=scope,
                    lead_scope="derived",
                    **identity,
                    **self._cite_kwargs(sources, quotes),
                )
        except ValueError as e:
            self.logger.error(f"Error defining ECG script '{node_name}': {e}")
            return f"ArithmeticError: {e}"
        self.logger.info(f"ECG script '{node_name}' defined ({scope}).")
        return self._ok(f"ECG script '{node_name}' defined successfully ({scope}).")

    def revise_ecg_script_node(
        self,
        node_name: str,
        datatype: type,
        feature_scope: str,
        description: str,
        sources: list[str],
        quote: Any = None,
        Name: str = "",
    ) -> str:
        """Update an existing ECG script leaf. Keeps the same label."""
        from symptom_detection.ecg_scripts import relative_script

        if not NODE_NAME_RE.match(str(node_name)):
            return (
                f"Error: node name {node_name!r} must be snake_case "
                "(letters, digits, underscores; start with a letter)."
            )
        scope = str(feature_scope or "").strip().lower()
        if scope not in {"beat", "recording"}:
            return "Error: feature_scope must be 'beat' or 'recording'."
        if not self.G.has_node(node_name):
            return f"Error: '{node_name}' does not exist. Use define_ecg_script."
        if self.is_builtin_node(node_name):
            return (
                f"Error: '{node_name}' is a builtin ECG feature. "
                "Choose a new derived name."
            )
        kind = str(self.G.nodes[node_name].get("type") or "")
        if kind != "ECG":
            return f"Error: '{node_name}' is {kind!r}. Use modify_{kind.lower()}_node."
        if not str(self.G.nodes[node_name].get("feature_script") or "").strip():
            return (
                f"Error: '{node_name}' is not an ECG script. "
                "Use modify_ecg_node for a formula."
            )
        prepared = self._prepare_citations(sources, quote)
        if isinstance(prepared, str):
            return prepared
        sources, quotes = prepared
        try:
            with self._mutating():
                identity = self._identity_attrs(node_name, Name, exclude={str(node_name)})
                if isinstance(identity, str):
                    return identity
                node = self.G.nodes[node_name]
                node.update(identity)
                node["datatype"] = datatype
                node["description"] = description
                node["feature_script"] = relative_script(node_name)
                node["feature_scope"] = scope
                node["lead_scope"] = "derived"
                node.pop("formula", None)
                node.pop("ecg_feature", None)
                node.update(self._cite_kwargs(sources, quotes))
                if not self.persist_quotes:
                    node.pop("quote", None)
        except ValueError as e:
            self.logger.error(f"Error revising ECG script '{node_name}': {e}")
            return f"ArithmeticError: {e}"
        self.logger.info(f"ECG script '{node_name}' revised ({scope}).")
        return self._ok(f"ECG script '{node_name}' revised successfully ({scope}).")

    def define_patient_node(
        self,
        node_name: str,
        datatype: str,
        description: str,
        sources: list[str],
        quote: Any = None,
        subject_key: str = "",
        Name: str = "",
        formula: str = "",
        allowed_values: Any = None,
    ) -> str:
        if not NODE_NAME_RE.match(str(node_name)):
            return (
                f"Error: node name {node_name!r} must be snake_case "
                "(letters, digits, underscores; start with a letter)."
            )
        kind = self._normalize_patient_kind(datatype)
        if kind not in self.patient_datatypes:
            return self._patient_datatype_error(datatype)
        values, allowed_error = allowed_values_error(
            kind, allowed_values, required=True, field="allowed_values"
        )
        if allowed_error:
            return f"Error: {allowed_error}."
        prepared = self._prepare_citations(sources, quote)
        if isinstance(prepared, str):
            return prepared
        sources, quotes = prepared
        formula = str(formula or "").strip()
        key = str(subject_key or node_name).strip() or str(node_name)
        try:
            with self._mutating():
                identity = self._identity_attrs(node_name, Name, exclude={str(node_name)})
                if isinstance(identity, str):
                    return identity
                payload: dict[str, Any] = {
                    "type": "Patient",
                    "datatype": kind,
                    "description": description,
                    **identity,
                    **self._cite_kwargs(sources, quotes),
                }
                if values is not None:
                    payload[ALLOWED_VALUES_ATTR] = list(values)
                if formula:
                    self.__verify_formula(formula, allowed_types=PATIENT_FORMULA_TYPES)
                    payload["formula"] = formula
                    self.G.add_node(node_name, **payload)
                    for var in self._formula_variable_names(formula):
                        if self.G.has_node(var):
                            self._set_edge(var, node_name, "derived_from", sources)
                else:
                    payload["subject_key"] = key
                    self.G.add_node(node_name, **payload)
        except ValueError as e:
            self.logger.error(f"Error defining Patient node '{node_name}': {e}")
            return f"ArithmeticError: {e}"
        if formula:
            self.logger.info(f"Patient node '{node_name}' defined with formula '{formula}'.")
            return self._ok(f"Patient node '{node_name}' defined successfully (formula).")
        self.logger.info(f"Patient node '{node_name}' defined (datatype={kind}, subject_key={key}).")
        return self._ok(f"Patient node '{node_name}' defined successfully (datatype={kind}).")

    def define_rule_node(
        self,
        node_name: str,
        formula: str,
        description: str,
        sources: list[str],
        quote: Any = None,
        diagnosis: str = "",
        Name: str = "",
    ) -> str:
        if not NODE_NAME_RE.match(str(node_name)):
            return (
                f"Error: node name {node_name!r} must be snake_case "
                "(letters, digits, underscores; start with a letter)."
            )
        formula = str(formula or "").strip()
        if not formula:
            return "Error: Rule formula is required."
        prepared = self._prepare_citations(sources, quote)
        if isinstance(prepared, str):
            return prepared
        sources, quotes = prepared
        diagnosis = str(diagnosis or "").strip()
        try:
            with self._mutating():
                identity = self._identity_attrs(node_name, Name, exclude={str(node_name)})
                if isinstance(identity, str):
                    return identity
                self.__verify_formula(formula, allowed_types=RULE_FORMULA_TYPES)
                if diagnosis:
                    if not self.G.has_node(diagnosis):
                        return f"Error: Diagnosis node '{diagnosis}' does not exist."
                    if self.G.nodes[diagnosis].get("type") != "Diagnosis":
                        return f"Error: Node '{diagnosis}' is not a Diagnosis."
                adds = [
                    (var, node_name, "triggers")
                    for var in self._formula_variable_names(formula)
                    if self.G.has_node(var) and var != node_name
                ]
                if diagnosis:
                    adds.append((node_name, diagnosis, "results_in"))
                if adds:
                    loop = self._dependency_error(add=adds)
                    if loop:
                        return loop
                self.G.add_node(
                    node_name,
                    type="Rule",
                    description=description,
                    formula=formula,
                    **identity,
                    **self._cite_kwargs(sources, quotes),
                )
                for var in self._formula_variable_names(formula):
                    if self.G.has_node(var) and var != node_name:
                        self._set_edge(var, node_name, "triggers", sources)
                if diagnosis:
                    self._set_edge(node_name, diagnosis, "results_in", sources)
        except ValueError as e:
            self.logger.error(f"Error defining rule '{node_name}': {e}")
            return f"ArithmeticError: {e}"
        self.logger.info(f"Rule '{node_name}' defined with formula '{formula}'.")
        return self._ok(f"Rule '{node_name}' defined successfully.")

    def define_diagnosis_node(
        self,
        node_name: str,
        description: str,
        sources: list[str],
        quote: Any = None,
        Name: str = "",
    ) -> str:
        if not NODE_NAME_RE.match(str(node_name)):
            return (
                f"Error: node name {node_name!r} must be snake_case "
                "(letters, digits, underscores; start with a letter)."
            )
        prepared = self._prepare_citations(sources, quote)
        if isinstance(prepared, str):
            return prepared
        sources, quotes = prepared
        with self._mutating():
            identity = self._identity_attrs(node_name, Name, exclude={str(node_name)})
            if isinstance(identity, str):
                return identity
            self.G.add_node(
                node_name,
                type="Diagnosis",
                description=description,
                **identity,
                **self._cite_kwargs(sources, quotes),
            )
        self.logger.info(f"Diagnosis node '{node_name}' defined.")
        return self._ok(f"Diagnosis node '{node_name}' defined successfully.")

    def define_qualifier_node(
        self,
        node_name: str,
        text: str,
        sources: list[str],
        activation: str = "",
        quote: Any = None,
        description: str = "",
        Name: str = "",
        effect: Any = None,
        condition: Any = None,
        targets: Any = None,
    ) -> str:
        """Create a free-form literature Qualifier node.

        `text` is what a later reasoning agent reads to rerank diagnoses.
        `description` is a shorter human label, usually simpler wording than `text`.
        `quote` maps each source id to an exact excerpt, or a list of excerpts, from that section.
        `condition` decides when the prose is shown; code infers `activation` from it.
        """
        if not NODE_NAME_RE.match(str(node_name)):
            return (
                f"Error: node name {node_name!r} must be snake_case "
                "(letters, digits, underscores; start with a letter)."
            )
        text = str(text).strip()
        if not text:
            return "Error: Qualifier text must be non-empty."
        parsed_effect, effect_error = parse_effect(effect)
        if effect_error:
            return effect_error
        parsed_condition, condition_error = parse_condition(condition)
        if condition_error:
            return condition_error
        parsed_targets, targets_error = parse_targets(targets)
        if targets_error:
            return targets_error
        activation = (activation or "").strip().lower()
        if parsed_condition is not None:
            activation = infer_activation(parsed_condition)
        elif activation in QUALIFIER_ACTIVATIONS:
            pass
        elif activation:
            return field_error(
                "activation",
                f"{activation!r} is invalid",
                "always or triggered",
            )
        else:
            return field_error("condition", "is missing", ALLOWED_CONDITION)

        prepared = self._prepare_citations(sources, quote)
        if isinstance(prepared, str):
            return prepared
        sources, quotes = prepared
        label = str(description).strip() or text
        payload: dict[str, Any] = {
            "type": "Qualifier",
            "text": text,
            "activation": activation,
            "description": label,
        }
        if parsed_effect is not None:
            payload["effect"] = parsed_effect
        if parsed_condition is not None:
            payload["condition"] = parsed_condition
        if parsed_targets is not None:
            payload["targets"] = parsed_targets
        preview = dict(payload)
        if parsed_condition and parsed_condition.get("type") == "boolean":
            for src in parsed_condition.get("trigger") or []:
                reason = qualifier_trigger_reason(
                    self.G, src, node_name, dst_data=preview
                )
                if reason:
                    return reason
        if parsed_targets:
            for target in parsed_targets:
                if not self.G.has_node(target):
                    return f"Error: Target node '{target}' does not exist."
                target_type = self.G.nodes[target].get("type")
                if target_type not in QUALIFIER_LINK_TARGETS:
                    return (
                        f"Error: Qualifier can only qualify Diagnosis, ECG, Patient, Rule, or Qualifier; "
                        f"'{target}' has type {target_type!r}."
                    )
        with self._mutating():
            identity = self._identity_attrs(node_name, Name, exclude={str(node_name)})
            if isinstance(identity, str):
                return identity
            self.G.add_node(
                node_name,
                **payload,
                **identity,
                **self._cite_kwargs(sources, quotes),
            )
            if parsed_targets:
                for target in parsed_targets:
                    self._set_edge(node_name, target, "qualifies", sources)
            if parsed_condition and parsed_condition.get("type") == "boolean":
                for src in parsed_condition.get("trigger") or []:
                    if self.G.has_node(src):
                        self._set_edge(src, node_name, "triggers", sources)
            hydrate_qualifier(self.G, node_name)
        self.logger.info(f"Qualifier node '{node_name}' defined (activation={activation}).")
        return self._ok(f"Qualifier node '{node_name}' defined successfully (activation={activation}).")

    def link_qualifier(
        self,
        qualifier: str,
        target: str,
        sources: list[str],
    ) -> str:
        """Add Qualifier -qualifies-> any node type."""
        sources = coerce_sources(sources)
        with self._mutating():
            if not self.G.has_node(qualifier):
                return f"Error: Qualifier node '{qualifier}' does not exist."
            if self.G.nodes[qualifier].get("type") != "Qualifier":
                return f"Error: Node '{qualifier}' is not a Qualifier."
            if not self.G.has_node(target):
                return f"Error: Target node '{target}' does not exist."
            target_type = self.G.nodes[target].get("type")
            if target_type not in QUALIFIER_LINK_TARGETS:
                return (
                    f"Error: Qualifier can only qualify Diagnosis, ECG, Patient, Rule, or Qualifier; "
                    f"'{target}' has type {target_type!r}."
                )
            self._set_edge(qualifier, target, "qualifies", sources)
            hydrate_qualifier(self.G, qualifier)
        return self._ok(f"Qualifier '{qualifier}' now qualifies '{target}'.")

    def trigger_qualifier(
        self,
        source: str,
        qualifier: str,
        sources: list[str],
    ) -> str:
        """Add a graph-state source -triggers-> Qualifier with a boolean condition."""
        sources = coerce_sources(sources)
        with self._mutating():
            if not self.G.has_node(source):
                return f"Error: Source node '{source}' does not exist."
            if not self.G.has_node(qualifier):
                return f"Error: Qualifier node '{qualifier}' does not exist."
            if self.G.nodes[qualifier].get("type") != "Qualifier":
                return f"Error: Node '{qualifier}' is not a Qualifier."
            reason = qualifier_trigger_reason(self.G, source, qualifier)
            if reason:
                return reason
            old = self.G.get_edge_data(source, qualifier) if self.G.has_edge(source, qualifier) else None
            remove = None
            if old:
                old_rel = old.get("relationship") or old.get("relation")
                remove = [(source, qualifier, old_rel)]
            loop = self._dependency_error(add=[(source, qualifier, "triggers")], remove=remove)
            if loop:
                return loop
            self._set_edge(source, qualifier, "triggers", sources)
            hydrate_qualifier(self.G, qualifier)
        return self._ok(f"'{source}' now triggers qualifier '{qualifier}'.")
