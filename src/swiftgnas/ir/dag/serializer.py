from __future__ import annotations
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from swiftgnas.ir.dag.ir import DagEdgeSpec, DagNodeSpec, DagSpec, normalize_edges, normalize_string_list
from swiftgnas.ir.dag.parser import normalize_param_search_spaces, parse_frontend_dag_json

FORMAT_VERSION = "1.1"
SUPPORTED_VERSIONS = {"1.0", "1.1"}


def dag_to_frontend_json(dag: DagSpec) -> dict[str, Any]:
    return {
        **(
            {"regularization_recipe": dict(dag.metadata["regularization_recipe"])}
            if "regularization_recipe" in dag.metadata
            else {}
        ),
        "domain": dag.domain,
        **(
            {"common_space_profile": dag.metadata["common_space_profile"]}
            if "common_space_profile" in dag.metadata
            else {}
        ),
        "nodes": [_frontend_node_dict(node) for node in dag.nodes],
        "edges": [{"source": edge.source, "target": edge.target} for edge in dag.edges],
        "input_node": dag.input_node,
        "output_node": dag.output_node,
    }


def dag_to_internal_dict(dag: DagSpec) -> dict[str, Any]:
    return {
        "version": FORMAT_VERSION,
        "domain": dag.domain,
        "nodes": [
            {
                "name": node.id,
                "id": node.id,
                "category": node.fixed_attrs.get("node_category", "unresolved"),
                "type": node.fixed_attrs.get("node_type", "unresolved"),
                "attrs": _internal_attrs(node),
                "inputs": list(dag.predecessors(node.id)),
                "position": dict(node.position) if node.position else None,
                "op_search_space": list(node.op_search_space),
                "fusion_search_spaces": list(node.fusion_search_spaces),
            }
            for node in dag.nodes
        ],
        "edges": [{"source": edge.source, "target": edge.target} for edge in dag.edges],
        "inputs": [dag.input_node] if dag.input_node else [],
        "outputs": [dag.output_node] if dag.output_node else [],
        "input_node": dag.input_node,
        "output_node": dag.output_node,
        "metadata": dict(dag.metadata),
    }


def internal_dict_to_dag(data: Mapping[str, Any]) -> DagSpec:
    if not isinstance(data, Mapping):
        raise TypeError(f"data must be a mapping, got {type(data).__name__}")
    version = data.get("version", "1.0")
    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"unsupported graph format version: {version}")
    raw_nodes = data.get("nodes")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ValueError("nodes must be a non-empty list")
    nodes: list[DagNodeSpec] = []
    for index, raw_node in enumerate(raw_nodes):
        if not isinstance(raw_node, Mapping):
            raise ValueError(f"nodes[{index}] must be an object")
        node_id = raw_node.get("id") or raw_node.get("name")
        if not isinstance(node_id, str) or not node_id:
            raise ValueError(f"nodes[{index}] id/name must be a non-empty string")
        attrs = dict(raw_node.get("attrs") or {})
        attrs["node_category"] = raw_node.get("category", attrs.get("node_category", "unresolved"))
        attrs["node_type"] = raw_node.get("type", attrs.get("node_type", "unresolved"))
        if "param_search_spaces" in attrs:
            attrs["param_search_spaces"] = normalize_param_search_spaces(
                attrs["param_search_spaces"], f"node {node_id} param_search_spaces"
            )
        display_name = attrs.pop("display_name", raw_node.get("name", node_id))
        if not isinstance(display_name, str) or not display_name:
            display_name = node_id
        nodes.append(
            DagNodeSpec(
                id=node_id,
                display_name=display_name,
                position=raw_node.get("position"),
                op_search_space=normalize_string_list(
                    raw_node.get("op_search_space", []), f"node {node_id} op_search_space"
                ),
                fusion_search_spaces=normalize_string_list(
                    raw_node.get("fusion_search_spaces", []), f"node {node_id} fusion_search_spaces"
                ),
                fixed_attrs=attrs,
            )
        )
    if any((isinstance(node, Mapping) and node.get("inputs") for node in raw_nodes)):
        edges = tuple(
            (
                DagEdgeSpec(source=input_id, target=raw_node.get("id") or raw_node.get("name"))
                for raw_node in raw_nodes
                for input_id in raw_node.get("inputs", [])
            )
        )
    else:
        edges = normalize_edges(data.get("edges", []))
    inputs = data.get("inputs") or ([data["input_node"]] if data.get("input_node") else [])
    outputs = data.get("outputs") or ([data["output_node"]] if data.get("output_node") else [])
    input_node = _single_optional_ref(inputs, "inputs")
    output_node = _single_optional_ref(outputs, "outputs")
    metadata = data.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        raise ValueError("metadata must be an object when provided")
    domain = data.get("domain", "gnn")
    if not isinstance(domain, str) or not domain:
        raise ValueError("domain must be a non-empty string when provided")
    return DagSpec(
        nodes=tuple(nodes),
        edges=edges,
        input_node=input_node,
        output_node=output_node,
        domain=domain,
        metadata=dict(metadata),
    )


def dag_json_to_internal(dag_json: Mapping[str, Any]) -> dict[str, Any]:
    return dag_to_internal_dict(parse_frontend_dag_json(dag_json))


def internal_to_dag_json(data: Mapping[str, Any]) -> dict[str, Any]:
    return dag_to_frontend_json(internal_dict_to_dag(data))


def save_frontend_json(dag: DagSpec, path: str | Path, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dag_to_frontend_json(dag), indent=indent), encoding="utf-8")


def load_frontend_json(path: str | Path) -> DagSpec:
    return parse_frontend_dag_json(json.loads(Path(path).read_text(encoding="utf-8")))


def _frontend_node_dict(node: DagNodeSpec) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": node.id,
        "name": node.display_name,
        "position": dict(node.position) if node.position else None,
        "op_search_space": list(node.op_search_space),
        "fusion_search_spaces": list(node.fusion_search_spaces),
    }
    if (
        "search_role" in node.fixed_attrs
        or "fixed_params" in node.fixed_attrs
        or "common_space_profile" in node.fixed_attrs
    ):
        payload["attrs"] = dict(node.fixed_attrs)
    param_search_spaces = node.fixed_attrs.get("param_search_spaces")
    if param_search_spaces:
        payload["param_search_spaces"] = {name: list(values) for name, values in param_search_spaces.items()}
    return payload


def _internal_attrs(node: DagNodeSpec) -> dict[str, Any]:
    attrs = {key: value for key, value in node.fixed_attrs.items() if key not in {"node_category", "node_type"}}
    param_search_spaces = attrs.get("param_search_spaces")
    if param_search_spaces:
        attrs["param_search_spaces"] = {name: list(values) for name, values in param_search_spaces.items()}
    return attrs


def _single_optional_ref(values: Any, field_name: str) -> str | None:
    if values in (None, []):
        return None
    if not isinstance(values, list):
        raise ValueError(f"{field_name} must be a list")
    if len(values) > 1:
        raise ValueError(f"{field_name} currently supports one node, got {values}")
    value = values[0]
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name}[0] must be a non-empty string")
    return value
