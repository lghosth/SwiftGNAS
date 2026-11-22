from __future__ import annotations
import hashlib
import json
from collections.abc import Mapping
from swiftgnas.ir.dag import ResolvedDag

COMMUTATIVE_MERGES = frozenset({"sum"})


def new_proposal_id(controller_name: str, counter: int) -> str:
    normalized = controller_name.strip().lower().replace("_", "-")
    if not normalized:
        raise ValueError("controller_name must be non-empty")
    if counter < 1:
        raise ValueError("counter must be positive")
    return f"{normalized}-proposal-{counter:08d}"


def structure_fingerprint(resolved_dag: ResolvedDag) -> str:
    payload = {
        "domain": resolved_dag.domain,
        "nodes": [
            {"id": node.id, "op": node.op_name, "params": _jsonable(node.params), "merge": node.merge}
            for node in sorted(resolved_dag.nodes, key=lambda item: item.id)
        ],
        "edges": [
            {"source": edge.source, "target": edge.target}
            for edge in sorted(resolved_dag.template.edges, key=lambda item: (item.source, item.target))
        ],
        "input_node": resolved_dag.template.input_node,
        "output_node": resolved_dag.template.output_node,
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _jsonable(value):
    if isinstance(value, Mapping):
        return {str(key): _jsonable(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _node_signature_payload(op_name: str, params, merge) -> str:
    payload = {"op": op_name, "params": _jsonable(dict(params)), "merge": merge}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def subdag_fingerprints(resolved_dag: ResolvedDag) -> dict[str, str]:
    template = resolved_dag.template
    by_id = {node.id: node for node in resolved_dag.nodes}
    fingerprints: dict[str, str] = {}

    def resolve(node_id: str) -> str:
        if node_id in fingerprints:
            return fingerprints[node_id]
        node = by_id.get(node_id)
        parent_fps = [resolve(parent) for parent in template.predecessors(node_id)]
        if node is not None and getattr(node, "merge", None) in COMMUTATIVE_MERGES:
            parent_fps = sorted(parent_fps)
        if node is not None:
            signature = _node_signature_payload(node.op_name, node.params, getattr(node, "merge", None))
        else:
            signature = f"__{node_id}"
        fingerprint = hashlib.sha256((signature + "|" + "|".join(parent_fps)).encode("utf-8")).hexdigest()[:16]
        fingerprints[node_id] = fingerprint
        return fingerprint

    for node_id in template.topological_order():
        resolve(node_id)
    return fingerprints
