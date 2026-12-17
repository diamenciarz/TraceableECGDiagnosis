"""Graph mutation tools that require thoughts and append node_history.json."""

from __future__ import annotations

from typing import Any

from langchain.tools import tool

from graph_building.GraphBuilder import NODE_NAME_RE, GraphBuilder, normalize_display_name
from graph_building.history_changes import (
    perform_add_citation,
    perform_apply_global_rule,
    perform_delete,
    perform_link_cross_reference,
    perform_merge,
    perform_refine_criterion,
    perform_resolve_conflict,
    perform_split_node,
    perform_supersede_edition,
    read_history_text,
)
from graph_building.node_history import NodeHistoryLog
from graph_building.quote_spans import prepare_write_quotes
from graph_building.tool_descriptions import (
    ADD_EDGE,
    DEFINE_DIAGNOSIS,
    define_ecg_description,
    DEFINE_QUALIFIER,
    DEFINE_RULE,
    LINK_QUALIFIER,
    ADD_CITATION,
    APPLY_GLOBAL_RULE,
    DELETE_NODE,
    LINK_CROSS_REFERENCE,
    MERGE_NODES,
    MODIFY_DIAGNOSIS,
    MODIFY_ECG,
    MODIFY_QUALIFIER,
    MODIFY_RULE,
    PROPOSE_TREE,
    READ_HISTORY,
    VIEW_DRAFT,
    REMOVE_FROM_DRAFT,
    DISCARD_DRAFT,
    REFINE_CRITERION,
    RESOLVE_CONFLICT,
    SPLIT_NODE,
    SUPERSEDE_EDITION,
    TRIGGER_QUALIFIER,
    define_patient_description,
    modify_patient_description,
)
from graph_building.sources import coerce_sources, union_sources
from graph_building.batch_args import (
    coerce_item_list,
    coerce_name_list,
    err_line,
    format_batch,
    ok_line,
    payload_node_id,
)
from graph_building.tools import (
    _apply_batch,
    get_all_ecg_nodes_tool,
    get_edge_details_tool,
    get_node_details_tool,
    query_node_names_tool,
)
from graph_building.tree_write import discard_draft as _discard_draft
from graph_building.tree_write import propose_tree as _propose_tree
from graph_building.tree_write import remove_from_draft as _remove_from_draft
from graph_building.tree_write import view_draft as _view_draft


def _failed(message: str) -> bool:
    text = str(message or "")
    return text.startswith("Error") or text.startswith("ArithmeticError")


def _require_name(node_name: str) -> str | None:
    if not NODE_NAME_RE.match(str(node_name)):
        return (
            f"Error: node name {node_name!r} must be snake_case "
            "(letters, digits, underscores; start with a letter). "
            "That unique id is stored as label. Use Name for the canvas title."
        )
    return None


def _cite_node(item: dict[str, Any]) -> str:
    for key in ("node_id", "from", "node_name", "qualifier", "from_node", "source"):
        text = str(item.get(key) or "").strip()
        if text:
            return text
    return ""


def _require_display_name(Name: str) -> str | None:
    if not normalize_display_name(Name):
        return (
            "Error: Name is required — a unique display title with capitals, "
            'e.g. "RCA Occlusion", "ST-deviation J-point lead-I", or "Acute ST-Elevation Pattern". '
            "node_name is the unique snake_case label; Name is what the canvas shows."
        )
    return None


def _require_thoughts(thoughts: str) -> str | None:
    if not str(thoughts or "").strip():
        return "Error: thoughts must be non-empty (how this write used the cited sections)."
    return None


def _raw_quote(item: dict[str, Any]) -> Any:
    quote = item.get("quote")
    if isinstance(quote, (dict, list, str)):
        return quote
    return {}


def _prepare_citations(
    kg: GraphBuilder,
    quote: Any,
    sources: Any = None,
    *,
    require_any: bool = True,
    node: str = "",
    proposal: str = "",
) -> tuple[list[str], list[dict[str, Any]], str | None]:
    """Accept only span references from ``quote()``. Verify every span before returning."""
    return prepare_write_quotes(
        kg.section_record,
        quote,
        sources,
        node=node,
        proposal=proposal,
        require_any=require_any,
    )


def _log(
    history: NodeHistoryLog,
    *,
    op: str,
    node: str,
    thoughts: str,
    quotes: Any,
    sources: Any,
    tool: str,
    details: dict[str, Any] | None = None,
    target: str | None = None,
    edge: dict[str, Any] | None = None,
) -> None:
    history.append(
        op=op,
        node=node,
        thoughts=str(thoughts).strip(),
        quotes=quotes,
        sources=sources,
        tool=tool,
        details=details or {},
        target=target,
        edge=edge,
    )


_TYPED_WRITE_TOOLS = frozenset(
    {
        "define_ecg_node",
        "define_patient_node",
        "define_diagnosis_node",
        "define_rule_node",
        "define_qualifier_node",
        "modify_ecg_node",
        "modify_patient_node",
        "modify_rule_node",
        "modify_diagnosis_node",
        "modify_qualifier_node",
    }
)


def get_history_graph_tools(
    kg: GraphBuilder,
    history: NodeHistoryLog,
    run_path: Any = None,
    *,
    include_typed_writes: bool = True,
) -> list[Any]:
    history.bind_sections(kg.section_record)
    if run_path is not None:
        from graph_building.run_state import get_run_state

        get_run_state(run_path).attach_graph(kg)
    @tool(description=define_ecg_description())
    def define_ecg_node(nodes: list | dict) -> str:
        """Define derived ECG nodes."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one ECG node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            node_name = str(item.get("node_name") or "")
            Name = str(item.get("Name") or "")
            datatype = str(item.get("datatype") or "")
            formula = str(item.get("formula") or "")
            description = str(item.get("description") or "")
            thoughts = str(item.get("thoughts") or "")
            quote = _raw_quote(item)
            sources = item.get("sources") if "sources" in item else None
            err = _require_name(node_name) or _require_display_name(Name) or _require_thoughts(thoughts)
            if err:
                return err
            if kg.G.has_node(node_name) and kg.is_builtin_node(node_name):
                return (
                    f"Error: '{node_name}' is a builtin ECG feature. "
                    "Choose a new derived name."
                )
            type_map = {"float": float, "int": int, "str": str, "bool": bool}
            dt = type_map.get(datatype, float)
            sources, quotes, cite_err = _prepare_citations(kg, quote, sources, node=node_name)
            if cite_err:
                return cite_err
            message = kg.define_ecg_node(
                node_name,
                dt,
                formula,
                description,
                sources,
                quote=quotes,
                Name=Name,
            )
            if not _failed(message):
                _log(
                    history,
                    op="created",
                    node=node_name,
                    thoughts=thoughts,
                    quotes=quotes,
                    sources=sources,
                    tool="define_ecg_node",
                    details={"kind": "ECG"},
                )
            return message

        return _apply_batch(kg, items, one, verb="defined")

    def _write_patient(
        node_name: str,
        Name: str,
        datatype: str,
        description: str,
        thoughts: str,
        quote: dict,
        sources: list[str] | None = None,
        subject_key: str = "",
        formula: str = "",
        allowed_values: Any = None,
    ) -> str:
        err = _require_name(node_name) or _require_display_name(Name) or _require_thoughts(thoughts)
        if err:
            return err
        sources, quotes, cite_err = _prepare_citations(kg, quote, sources, node=node_name)
        if cite_err:
            return cite_err
        message = kg.define_patient_node(
            node_name,
            datatype,
            description,
            sources,
            quote=quotes,
            subject_key=subject_key,
            Name=Name,
            formula=formula,
            allowed_values=allowed_values,
        )
        if not _failed(message):
            _log(
                history,
                op="created",
                node=node_name,
                thoughts=thoughts,
                quotes=quotes,
                sources=sources,
                tool="define_patient_node",
                details={"kind": "Patient"},
            )
        return message

    def _text(item: dict[str, Any], key: str) -> str:
        return str(item.get(key) or "")

    def _sources(item: dict[str, Any]) -> Any:
        return item.get("sources") if "sources" in item else None

    def _quote(item: dict[str, Any]) -> Any:
        return _raw_quote(item)

    @tool(description=define_patient_description(kg.patient_datatypes))
    def define_patient_node(nodes: list | dict) -> str:
        """Define Patient nodes."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one Patient node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            return _write_patient(
                _text(item, "node_name"),
                _text(item, "Name"),
                _text(item, "datatype"),
                _text(item, "description"),
                _text(item, "thoughts"),
                _quote(item),
                sources=_sources(item),
                subject_key=_text(item, "subject_key"),
                formula=_text(item, "formula"),
                allowed_values=item.get("allowed_values"),
            )

        return _apply_batch(kg, items, one, verb="defined")

    @tool(description=DEFINE_DIAGNOSIS)
    def define_diagnosis_node(nodes: list | dict) -> str:
        """Define Diagnoses."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one Diagnosis node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            node_name = _text(item, "node_name")
            Name = _text(item, "Name")
            description = _text(item, "description")
            thoughts = _text(item, "thoughts")
            err = _require_name(node_name) or _require_display_name(Name) or _require_thoughts(thoughts)
            if err:
                return err
            if kg.G.has_node(node_name) and kg.is_builtin_node(node_name):
                return f"Error: '{node_name}' is a builtin ECG feature."
            sources, quotes, cite_err = _prepare_citations(
                kg,
                _quote(item),
                _sources(item),
                node=_cite_node(item),
            )
            if cite_err:
                return cite_err
            message = kg.define_diagnosis_node(
                node_name,
                description,
                sources,
                quote=quotes,
                Name=Name,
            )
            if not _failed(message):
                _log(
                    history,
                    op="created",
                    node=node_name,
                    thoughts=thoughts,
                    quotes=quotes,
                    sources=sources,
                    tool="define_diagnosis_node",
                    details={"kind": "Diagnosis"},
                )
            return message

        return _apply_batch(kg, items, one, verb="defined")

    @tool(description=DEFINE_RULE)
    def define_rule_node(nodes: list | dict) -> str:
        """Define Rules. A formula may use a Diagnosis as a boolean input. A loop is rejected."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one Rule node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            node_name = _text(item, "node_name")
            Name = _text(item, "Name")
            formula = _text(item, "formula")
            description = _text(item, "description")
            thoughts = _text(item, "thoughts")
            diagnosis = _text(item, "diagnosis")
            err = _require_name(node_name) or _require_display_name(Name) or _require_thoughts(thoughts)
            if err:
                return err
            sources, quotes, cite_err = _prepare_citations(
                kg,
                _quote(item),
                _sources(item),
                node=_cite_node(item),
            )
            if cite_err:
                return cite_err
            message = kg.define_rule_node(
                node_name,
                formula,
                description,
                sources,
                quote=quotes,
                diagnosis=diagnosis,
                Name=Name,
            )
            if not _failed(message):
                _log(
                    history,
                    op="created",
                    node=node_name,
                    thoughts=thoughts,
                    quotes=quotes,
                    sources=sources,
                    tool="define_rule_node",
                    details={"kind": "Rule", "diagnosis": diagnosis},
                )
            return message

        return _apply_batch(kg, items, one, verb="defined")

    @tool(description=DEFINE_QUALIFIER)
    def define_qualifier_node(nodes: list | dict) -> str:
        """Define Qualifiers."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one Qualifier node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            node_name = _text(item, "node_name")
            Name = _text(item, "Name")
            text = _text(item, "text")
            activation = _text(item, "activation")
            thoughts = _text(item, "thoughts")
            description = _text(item, "description")
            err = _require_name(node_name) or _require_display_name(Name) or _require_thoughts(thoughts)
            if err:
                return err
            sources, quotes, cite_err = _prepare_citations(
                kg,
                _quote(item),
                _sources(item),
                node=_cite_node(item),
            )
            if cite_err:
                return cite_err
            message = kg.define_qualifier_node(
                node_name,
                text,
                sources,
                activation,
                quote=quotes,
                description=description,
                Name=Name,
                effect=item.get("effect"),
                condition=item.get("condition"),
                targets=item.get("targets"),
            )
            if not _failed(message):
                _log(
                    history,
                    op="created",
                    node=node_name,
                    thoughts=thoughts,
                    quotes=quotes,
                    sources=sources,
                    tool="define_qualifier_node",
                    details={"kind": "Qualifier", "activation": activation},
                )
            return message

        return _apply_batch(kg, items, one, verb="defined")

    @tool(description=LINK_QUALIFIER)
    def link_qualifier(links: list | dict) -> str:
        """Attach Qualifiers."""
        items = coerce_item_list(links, empty_error="Error: pass at least one link.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            qualifier = _text(item, "from")
            target = _text(item, "to")
            thoughts = _text(item, "thoughts")
            err = _require_thoughts(thoughts)
            if err:
                return err
            sources, quotes, cite_err = _prepare_citations(
                kg,
                _quote(item),
                _sources(item),
                node=_cite_node(item),
            )
            if cite_err:
                return cite_err
            message = kg.link_qualifier(qualifier, target, sources)
            if not _failed(message):
                _log(
                    history,
                    op="created",
                    node=qualifier,
                    thoughts=thoughts,
                    quotes=quotes,
                    sources=sources,
                    tool="link_qualifier",
                    details={"to": target, "relationship": "qualifies"},
                    target="edge",
                    edge={"from": qualifier, "to": target, "relationship": "qualifies"},
                )
            return message

        return _apply_batch(kg, items, one, verb="linked")

    @tool(description=TRIGGER_QUALIFIER)
    def trigger_qualifier(links: list | dict) -> str:
        """Trigger Qualifiers."""
        items = coerce_item_list(links, empty_error="Error: pass at least one trigger.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            source = _text(item, "from")
            qualifier = _text(item, "to")
            thoughts = _text(item, "thoughts")
            err = _require_thoughts(thoughts)
            if err:
                return err
            sources, quotes, cite_err = _prepare_citations(
                kg,
                _quote(item),
                _sources(item),
                node=_cite_node(item),
            )
            if cite_err:
                return cite_err
            message = kg.trigger_qualifier(source, qualifier, sources)
            if not _failed(message):
                _log(
                    history,
                    op="created",
                    node=qualifier,
                    thoughts=thoughts,
                    quotes=quotes,
                    sources=sources,
                    tool="trigger_qualifier",
                    details={"source": source, "to": qualifier, "relationship": "triggers"},
                    target="edge",
                    edge={"from": source, "to": qualifier, "relationship": "triggers"},
                )
            return message

        return _apply_batch(kg, items, one, verb="triggered")

    def _keep(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            text = value.strip()
            return text or None
        return value

    def _modify(
        expected_type: str,
        tool: str,
        node_name: str,
        thoughts: str,
        quote: dict,
        sources: list[str] | None = None,
        **fields: Any,
    ) -> str:
        err = _require_thoughts(thoughts)
        if err:
            return err
        if not kg.G.has_node(node_name):
            from graph_building.tree_write import draft_only_message

            draft_error = draft_only_message(run_path, node_name, kg)
            if draft_error:
                return draft_error
            return f"Error: Node '{node_name}' does not exist in the graph."
        if kg.is_builtin_node(node_name):
            return (
                f"Error: '{node_name}' is a builtin ECG feature node. "
                "Do not modify it. Create a derived ECG node instead."
            )
        actual = str(kg.G.nodes[node_name].get("type") or "")
        if actual != expected_type:
            return f"Error: '{node_name}' is {actual!r}. Use modify_{actual.lower()}_node."
        existing = coerce_sources(kg.G.nodes[node_name].get("sources"))
        cited, quotes, cite_err = _prepare_citations(kg, quote, sources, node=node_name)
        if cite_err:
            return cite_err
        combined = union_sources(existing, cited) if sources is None else cited
        message = kg.modify_node(
            node_name,
            new_description=_keep(fields.get("description")),
            new_sources=combined if combined else None,
            new_quote=quotes,
            new_text=_keep(fields.get("text")),
            new_name=_keep(fields.get("Name")),
            new_formula=_keep(fields.get("formula")),
            new_datatype=_keep(fields.get("datatype")),
            new_activation=_keep(fields.get("activation")),
            new_subject_key=_keep(fields.get("subject_key")),
            new_diagnosis=_keep(fields.get("diagnosis")),
            new_effect=_keep(fields.get("effect")),
            new_condition=_keep(fields.get("condition")),
            new_targets=_keep(fields.get("targets")),
            new_allowed_values=fields.get("allowed_values"),
        )
        if not _failed(message):
            node_sources = coerce_sources(kg.G.nodes[node_name].get("sources"))
            _log(
                history,
                op="edited",
                node=node_name,
                thoughts=thoughts,
                quotes=quotes,
                sources=cited or node_sources,
                tool=tool,
                details={"kind": expected_type},
            )
        return message

    @tool(description=MODIFY_ECG)
    def modify_ecg_node(nodes: list | dict) -> str:
        """Edit derived ECG nodes."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one ECG node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            return _modify(
                "ECG",
                "modify_ecg_node",
                _text(item, "node_name"),
                _text(item, "thoughts"),
                _quote(item),
                _sources(item),
                formula=_text(item, "formula"),
                description=_text(item, "description"),
                Name=_text(item, "Name"),
                datatype=_text(item, "datatype"),
            )

        return _apply_batch(kg, items, one, verb="modified")

    @tool(description=modify_patient_description(kg.patient_datatypes))
    def modify_patient_node(nodes: list | dict) -> str:
        """Edit Patient nodes."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one Patient node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            return _modify(
                "Patient",
                "modify_patient_node",
                _text(item, "node_name"),
                _text(item, "thoughts"),
                _quote(item),
                _sources(item),
                formula=_text(item, "formula"),
                description=_text(item, "description"),
                Name=_text(item, "Name"),
                datatype=_text(item, "datatype"),
                subject_key=_text(item, "subject_key"),
                allowed_values=item.get("allowed_values") if "allowed_values" in item else None,
            )

        return _apply_batch(kg, items, one, verb="modified")

    @tool(description=MODIFY_RULE)
    def modify_rule_node(nodes: list | dict) -> str:
        """Edit Rules. A formula may use a Diagnosis as a boolean input. A loop is rejected."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one Rule node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            return _modify(
                "Rule",
                "modify_rule_node",
                _text(item, "node_name"),
                _text(item, "thoughts"),
                _quote(item),
                _sources(item),
                formula=_text(item, "formula"),
                description=_text(item, "description"),
                Name=_text(item, "Name"),
                diagnosis=_text(item, "diagnosis"),
            )

        return _apply_batch(kg, items, one, verb="modified")

    @tool(description=MODIFY_DIAGNOSIS)
    def modify_diagnosis_node(nodes: list | dict) -> str:
        """Edit Diagnoses."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one Diagnosis node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            return _modify(
                "Diagnosis",
                "modify_diagnosis_node",
                _text(item, "node_name"),
                _text(item, "thoughts"),
                _quote(item),
                _sources(item),
                description=_text(item, "description"),
                Name=_text(item, "Name"),
            )

        return _apply_batch(kg, items, one, verb="modified")

    @tool(description=MODIFY_QUALIFIER)
    def modify_qualifier_node(nodes: list | dict) -> str:
        """Edit Qualifiers."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one Qualifier node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            return _modify(
                "Qualifier",
                "modify_qualifier_node",
                _text(item, "node_name"),
                _text(item, "thoughts"),
                _quote(item),
                _sources(item),
                text=_text(item, "text"),
                description=_text(item, "description"),
                Name=_text(item, "Name"),
                activation=_text(item, "activation"),
                effect=item.get("effect"),
                condition=item.get("condition"),
                targets=item.get("targets"),
            )

        return _apply_batch(kg, items, one, verb="modified")

    @tool(description=MERGE_NODES)
    def merge_nodes(
        node_ids: list,
        new_node_id: str,
        new_description: str,
        thoughts: str,
        quote: dict | list | str,
        sources: list[str] | None = None,
        Name: str = "",
    ) -> str:
        """Merge two same-type literature nodes. A dependency loop is rejected."""
        names = coerce_name_list(node_ids)
        if isinstance(names, str):
            return names
        if len(names) != 2:
            return "Error: node_ids must be two node ids."
        return perform_merge(
            kg,
            history,
            node1=names[0],
            node2=names[1],
            new_node_name=new_node_id,
            new_description=new_description,
            thoughts=thoughts,
            quote=quote,
            sources=sources,
            Name=Name,
        )

    @tool(description=ADD_EDGE)
    def add_or_update_edge(edges: list | dict) -> str:
        """Add or update edges. A dependency loop is rejected."""
        items = coerce_item_list(edges, empty_error="Error: pass at least one edge.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            from_node = _text(item, "from")
            to_node = _text(item, "to")
            relationship = _text(item, "relationship")
            thoughts = _text(item, "thoughts")
            err = _require_thoughts(thoughts)
            if err:
                return err
            sources, quotes, cite_err = _prepare_citations(
                kg,
                _quote(item),
                _sources(item),
                node=_cite_node(item),
            )
            if cite_err:
                return cite_err
            message = kg.add_or_update_edge(from_node, to_node, relationship, sources)
            if not _failed(message):
                _log(
                    history,
                    op="created",
                    node=from_node,
                    thoughts=thoughts,
                    quotes=quotes,
                    sources=sources,
                    tool="add_or_update_edge",
                    details={"to": to_node, "relationship": relationship},
                    target="edge",
                    edge={"from": from_node, "to": to_node, "relationship": relationship},
                )
            return message

        return _apply_batch(kg, items, one, verb="updated")

    from graph_building.ecg_script_tools import make_ecg_script_tools
    from symptom_detection.ecg_script_sandbox import scripts_enabled

    script_tools = make_ecg_script_tools(kg, run_path, history) if scripts_enabled() else []

    @tool(description=PROPOSE_TREE)
    def propose_tree(nodes: list | dict, thoughts: str = "") -> str:
        """Commit a connected subtree."""
        return _propose_tree(kg, history, run_path, nodes, thoughts=thoughts)

    @tool(description=RESOLVE_CONFLICT)
    def resolve_conflict(
        node_id: str,
        quotes: list | dict | str,
        outcome: dict | str,
        reason: str,
        field: str = "",
    ) -> str:
        """Resolve a source disagreement on one node."""
        return perform_resolve_conflict(
            kg, history, node=node_id, quotes=quotes, outcome=outcome, reason=reason, field=field
        )

    @tool(description=SPLIT_NODE)
    def split_node(node_id: str, parts: list | str, quote: list | dict | str, field: str = "") -> str:
        """Split one node into several."""
        return perform_split_node(kg, history, node=node_id, parts=parts, quote=quote, field=field)

    @tool(description=ADD_CITATION)
    def add_citation(node_id: str, quote: list | dict | str) -> str:
        """Cite a section without changing the criterion."""
        return perform_add_citation(kg, history, node=node_id, quote=quote)

    @tool(description=REFINE_CRITERION)
    def refine_criterion(
        node_id: str,
        field: str,
        new: str,
        quote: list | dict | str,
        old: str = "",
    ) -> str:
        """Replace a criterion and record the quote that caused it."""
        return perform_refine_criterion(
            kg, history, node=node_id, field=field, old=old, new=new, quote=quote
        )

    @tool(description=SUPERSEDE_EDITION)
    def supersede_edition(
        node_id: str,
        old_quote: dict | str,
        new_quote: dict | str,
        wording: str,
    ) -> str:
        """Move a quote onto a newer source version."""
        return perform_supersede_edition(
            kg,
            history,
            node=node_id,
            old_quote=old_quote,
            new_quote=new_quote,
            wording=wording,
        )

    @tool(description=APPLY_GLOBAL_RULE)
    def apply_global_rule(
        node_id: str,
        rule_id: str,
        field: str,
        new: str,
        quote: list | dict | str,
        old: str = "",
    ) -> str:
        """Apply a builder rule to one node."""
        return perform_apply_global_rule(
            kg,
            history,
            node=node_id,
            rule_id=rule_id,
            field=field,
            old=old,
            new=new,
            quote=quote,
        )

    @tool(
        description=LINK_CROSS_REFERENCE,
        args_schema={
            "type": "object",
            "properties": {
                "from": {"type": "string", "description": "Start node id."},
                "to": {"type": "string", "description": "End node id."},
                "relationship": {"type": "string"},
                "from_section": {"description": "Span for the referring section."},
                "to_section": {"description": "Span for the referred section."},
                "findings": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Two finding ids: referring, then referred.",
                },
            },
            "required": ["from", "to", "relationship"],
        },
    )
    def link_cross_reference(
        **kwargs: Any,
    ) -> str:
        """Add an edge from a cross-reference."""
        return perform_link_cross_reference(
            kg,
            history,
            from_node=str(kwargs.get("from") or "").strip(),
            to_node=str(kwargs.get("to") or "").strip(),
            relationship=str(kwargs.get("relationship") or "").strip(),
            from_section=kwargs.get("from_section"),
            to_section=kwargs.get("to_section"),
        )

    @tool(description=READ_HISTORY)
    def read_history(node_id: str, edge_to: str = "", include_operations: bool | str = False) -> str:
        """Read typed history, or low-level operations when asked."""
        return read_history_text(
            history,
            node_id,
            edge_to=edge_to,
            include_operations=include_operations,
        )

    @tool(description=DELETE_NODE)
    def delete_node(node_ids: list | str) -> str:
        """Delete literature nodes."""
        names = coerce_name_list(node_ids)
        if isinstance(names, str):
            history.note_skipped(tool="delete_node", target="", reason="failed", detail=names)
            return names
        def _run() -> str:
            rows: list[tuple[bool, str]] = []
            for name in names:
                message = perform_delete(kg, history, name)
                if _failed(message) or str(message).startswith("No change"):
                    rows.append(err_line(name, message))
                else:
                    rows.append(ok_line(name))
            return format_batch(rows, verb="deleted")

        state = getattr(kg, "_run_state", None)
        if state is not None:
            from graph_building.run_state import run_transaction

            with run_transaction(state.run_dir, "deleted"):
                return _run()
        return _run()

    @tool(description=VIEW_DRAFT)
    def view_draft() -> str:
        """Show every draft node, its fields, and open problems."""
        return _view_draft(kg, run_path)

    @tool(description=REMOVE_FROM_DRAFT)
    def remove_from_draft(node_ids: list | str) -> str:
        """Remove nodes from the draft, then try to commit what remains."""
        return _remove_from_draft(kg, history, run_path, node_ids)

    @tool(description=DISCARD_DRAFT)
    def discard_draft() -> str:
        """Clear the draft without writing the graph."""
        return _discard_draft(kg, run_path)

    tools = [
        propose_tree,
        view_draft,
        remove_from_draft,
        discard_draft,
        define_ecg_node,
        define_patient_node,
        define_diagnosis_node,
        define_rule_node,
        define_qualifier_node,
        link_qualifier,
        trigger_qualifier,
        add_or_update_edge,
        delete_node,
        resolve_conflict,
        split_node,
        add_citation,
        refine_criterion,
        supersede_edition,
        apply_global_rule,
        link_cross_reference,
        read_history,
        get_all_ecg_nodes_tool(kg),
        get_edge_details_tool(kg),
        get_node_details_tool(kg),
        merge_nodes,
        modify_ecg_node,
        modify_patient_node,
        modify_rule_node,
        modify_diagnosis_node,
        modify_qualifier_node,
        query_node_names_tool(kg),
        *script_tools,
    ]
    if include_typed_writes:
        return tools
    return [item for item in tools if getattr(item, "name", "") not in _TYPED_WRITE_TOOLS]
