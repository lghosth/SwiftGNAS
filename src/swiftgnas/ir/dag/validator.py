from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from swiftgnas.ir.dag.ir import DagNodeSpec, DagSpec
from swiftgnas.ir.dag.parser import parse_frontend_dag_json
from swiftgnas.ir.registry.schema import OpDef, RegistryData


@dataclass(frozen=True, slots=True)
class TopologyValidationError:
    source: str
    target: str
    message: str


VIRTUAL_INPUT_OUTPUT = {"gnn": "node_feat", "dnn": "sample_feat", "cnn": "image_feat"}


def validate_connection(
    src_op: OpDef | str, dst_op: OpDef | str, registry: RegistryData, *, domain: str = "gnn"
) -> bool:
    src = registry.get_by_name(src_op, domain=domain) if isinstance(src_op, str) else src_op
    dst = registry.get_by_name(dst_op, domain=domain) if isinstance(dst_op, str) else dst_op
    return src.io_signature["output"] in (dst.io_signature.get("inputs") or {}).values()


def validate_dag_topology(
    dag_json_or_spec: Mapping[str, Any] | DagSpec, registry: RegistryData, *, domain: str | None = None
) -> list[TopologyValidationError]:
    dag = parse_frontend_dag_json(dag_json_or_spec) if isinstance(dag_json_or_spec, Mapping) else dag_json_or_spec
    if not isinstance(dag, DagSpec):
        raise TypeError(f"expected DAG mapping or DagSpec, got {type(dag).__name__}")
    active_domain = domain or dag.domain
    errors: list[TopologyValidationError] = []
    candidate_cache: dict[str, list[OpDef]] = {}
    for node in dag.nodes:
        try:
            candidate_cache[node.id] = _resolve_candidate_ops(node, dag, registry, active_domain)
        except ValueError as exc:
            errors.append(TopologyValidationError(source=node.id, target=node.id, message=str(exc)))
    for edge in dag.edges:
        src_candidates = candidate_cache.get(edge.source, [])
        dst_candidates = candidate_cache.get(edge.target, [])
        if not src_candidates or not dst_candidates:
            continue
        if any(
            (
                validate_connection(src_op, dst_op, registry, domain=active_domain)
                for src_op in src_candidates
                for dst_op in dst_candidates
            )
        ):
            continue
        errors.append(
            TopologyValidationError(
                source=edge.source,
                target=edge.target,
                message=f"no compatible io_signature pair for {edge.source} -> {edge.target}: src={[op.name for op in src_candidates]}, dst={[op.name for op in dst_candidates]}",
            )
        )
    return errors


def _resolve_candidate_ops(node: DagNodeSpec, dag: DagSpec, registry: RegistryData, domain: str) -> list[OpDef]:
    node_type = node.fixed_attrs.get("node_type")
    if node.id == dag.input_node or node_type == "input":
        return [_virtual_input(domain)]
    if isinstance(node_type, str) and node_type and (node_type != "unresolved"):
        return [registry.get_by_name(node_type, domain=domain)]
    if node.op_search_space:
        return [registry.get_by_name(op_name, domain=domain) for op_name in node.op_search_space]
    raise ValueError(f"node {node.id} has neither node_type nor op_search_space for IO validation")


def _virtual_input(domain: str) -> OpDef:
    try:
        output = VIRTUAL_INPUT_OUTPUT[domain]
    except KeyError as exc:
        raise ValueError(f"unsupported DAG domain for virtual input: {domain}") from exc
    return OpDef(
        name="__dag_input__",
        tags=("structural",),
        builtin=True,
        supported_domains=(domain,),
        description="virtual DAG input",
        io_signature={"inputs": {}, "runtime_inputs": {}, "output": output},
        params={},
    )
