from __future__ import annotations
from collections.abc import Mapping
from typing import Any
from swiftgnas.ir.dag.ir import ALLOWED_FUSIONS, DagNodeSpec, DagSpec, normalize_edges, normalize_string_list


def parse_frontend_dag_json(dag_json: Mapping[str, Any]) -> DagSpec:
    if not isinstance(dag_json, Mapping):
        raise TypeError(f"dag_json must be a mapping, got {type(dag_json).__name__}")
    raw_nodes = dag_json.get("nodes")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ValueError("nodes must be a non-empty list")
    nodes: list[DagNodeSpec] = []
    for index, raw_node in enumerate(raw_nodes):
        if not isinstance(raw_node, Mapping):
            raise ValueError(f"nodes[{index}] must be an object")
        node_id = raw_node.get("id")
        if not isinstance(node_id, str) or not node_id:
            raise ValueError(f"nodes[{index}].id must be a non-empty string")
        display_name = raw_node.get("name", node_id)
        if not isinstance(display_name, str) or not display_name:
            raise ValueError(f"node {node_id} name must be a non-empty string")
        op_search_space = normalize_string_list(raw_node.get("op_search_space", []), f"node {node_id} op_search_space")
        fusion_search_spaces = normalize_string_list(
            raw_node.get("fusion_search_spaces", []), f"node {node_id} fusion_search_spaces"
        )
        invalid_fusions = [fusion for fusion in fusion_search_spaces if fusion not in ALLOWED_FUSIONS]
        if invalid_fusions:
            raise ValueError(
                f"node {node_id} fusion_search_spaces contains unsupported merges: {invalid_fusions}; supported={sorted(ALLOWED_FUSIONS)}"
            )
        position = raw_node.get("position")
        if position is not None and (not isinstance(position, Mapping)):
            raise ValueError(f"node {node_id} position must be an object when provided")
        fixed_attrs = dict(raw_node.get("attrs") or {})
        fixed_attrs.setdefault("node_category", "unresolved")
        fixed_attrs.setdefault("node_type", "unresolved")
        param_search_spaces = raw_node.get("param_search_spaces")
        if param_search_spaces is not None:
            fixed_attrs["param_search_spaces"] = normalize_param_search_spaces(
                param_search_spaces, f"node {node_id} param_search_spaces"
            )
        nodes.append(
            DagNodeSpec(
                id=node_id,
                display_name=display_name,
                position=dict(position) if position is not None else None,
                op_search_space=op_search_space,
                fusion_search_spaces=fusion_search_spaces,
                fixed_attrs=fixed_attrs,
            )
        )
    edges = normalize_edges(dag_json.get("edges", []))
    input_node = _optional_node_ref(dag_json.get("input_node"), "input_node")
    output_node = _optional_node_ref(dag_json.get("output_node"), "output_node")
    domain = dag_json.get("domain", "gnn")
    if not isinstance(domain, str) or not domain:
        raise ValueError("domain must be a non-empty string when provided")
    metadata = {}
    if "common_space_profile" in dag_json:
        from swiftgnas.ir.dag.per_head import PROFILES

        if dag_json["common_space_profile"] not in PROFILES:
            raise ValueError("unknown common_space_profile")
        metadata["common_space_profile"] = dag_json["common_space_profile"]
    if "regularization_recipe" in dag_json:
        from swiftgnas.policy.regularization import validate_recipe

        metadata["regularization_recipe"] = validate_recipe(dag_json["regularization_recipe"])
    return DagSpec(
        nodes=tuple(nodes),
        edges=edges,
        input_node=input_node,
        output_node=output_node,
        domain=domain,
        metadata=metadata,
    )


def _optional_node_ref(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty string when provided")
    return value


def normalize_param_search_spaces(value: Any, field_name: str) -> dict[str, tuple[Any, ...]]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be an object")
    normalized: dict[str, tuple[Any, ...]] = {}
    for param_name, raw_values in value.items():
        if not isinstance(param_name, str) or not param_name:
            raise ValueError(f"{field_name} keys must be non-empty strings")
        if not isinstance(raw_values, list) or not raw_values:
            raise ValueError(f"{field_name}.{param_name} must be a non-empty list")
        normalized[param_name] = tuple(raw_values)
    return normalized
