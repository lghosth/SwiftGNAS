from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from swiftgnas.controllers.param_search import param_candidates_for_node
from swiftgnas.ir.dag import ALLOWED_FUSIONS, DagSpec
from swiftgnas.ir.dag.ir import ResolvedDagNode
from swiftgnas.ir.dag.regularization import fixed_params, validate_template_registry
from swiftgnas.ir.registry import RegistryData


@dataclass(frozen=True, slots=True)
class DAGActionSpaces:
    op_vocab: tuple[str, ...]
    node_ops: dict[str, tuple[str, ...]]
    param_slots: dict[tuple[str, str], tuple[Any, ...]]
    node_param_values: dict[tuple[str, str, str], tuple[Any, ...]]
    node_merges: dict[str, tuple[str, ...]]
    fixed_nodes: dict[str, dict[str, Any]] = field(default_factory=dict)

    def with_prefix_override(
        self, prefix_nodes: Mapping[str, ResolvedDagNode], *, template: DagSpec | None = None
    ) -> DAGActionSpaces:
        new_node_ops: dict[str, tuple[str, ...]] = dict(self.node_ops)
        new_node_param_values: dict[tuple[str, str, str], tuple[Any, ...]] = dict(self.node_param_values)
        new_node_merges: dict[str, tuple[str, ...]] = dict(self.node_merges)
        for nid, bank_node in prefix_nodes.items():
            if nid in self.fixed_nodes:
                if bank_node.op_name != "dropout" or dict(bank_node.params) != self.fixed_nodes[nid]:
                    raise ValueError("bank fixed dropout differs from effective template")
                continue
            op_name = bank_node.op_name
            if op_name not in self.op_to_idx:
                raise ValueError(
                    f"with_prefix_override: bank node {nid!r} op {op_name!r} not in op_vocab (size {len(self.op_vocab)}); policy op_head would index out of range. Bank must be built from the same template's op_search_space."
                )
            new_node_ops[nid] = (op_name,)
            params = bank_node.params or {}
            if template is not None:
                from swiftgnas.ir.dag.per_head import action_params

                params = action_params(template.node_by_id(nid), op_name, params)
            for param_name, value in params.items():
                new_node_param_values[nid, op_name, param_name] = (value,)
            if nid in new_node_merges:
                merge = bank_node.merge
                if merge is None:
                    raise ValueError(
                        f"with_prefix_override: bank node {nid!r} is multi-parent (has node_merges entry) but bank entry provides no merge; bank construction must include merge."
                    )
                if merge not in ALLOWED_FUSIONS:
                    raise ValueError(
                        f"with_prefix_override: bank node {nid!r} merge {merge!r} not in ALLOWED_FUSIONS {ALLOWED_FUSIONS}"
                    )
                new_node_merges[nid] = (merge,)
        return DAGActionSpaces(
            op_vocab=self.op_vocab,
            node_ops=new_node_ops,
            param_slots=self.param_slots,
            node_param_values=new_node_param_values,
            node_merges=new_node_merges,
            fixed_nodes=self.fixed_nodes,
        )

    @property
    def op_to_idx(self) -> dict[str, int]:
        return {op: idx for idx, op in enumerate(self.op_vocab)}


def build_action_spaces(template: DagSpec, registry: RegistryData, *, domain: str | None = None) -> DAGActionSpaces:
    validate_template_registry(template, registry)
    active_domain = domain or template.domain
    node_ops: dict[str, tuple[str, ...]] = {}
    node_merges: dict[str, tuple[str, ...]] = {}
    node_param_values: dict[tuple[str, str, str], tuple[Any, ...]] = {}
    active_ops: set[str] = set()
    for node in template.nodes:
        if node.id == template.input_node or fixed_params(node) is not None:
            continue
        node_type = node.fixed_attrs.get("node_type")
        if isinstance(node_type, str) and node_type and (node_type not in {"input", "unresolved"}):
            op_name = registry.get_by_name(node_type, domain=active_domain).name
            candidates = (op_name,)
        else:
            if not node.op_search_space:
                raise ValueError(f"node {node.id} is missing op_search_space")
            candidates = tuple((registry.get_by_name(name, domain=active_domain).name for name in node.op_search_space))
        node_ops[node.id] = candidates
        active_ops.update(candidates)
        for op_name in candidates:
            op_def = registry.get_by_name(op_name, domain=active_domain)
            for param_name, values in param_candidates_for_node(op_def, node=node).items():
                node_param_values[node.id, op_name, param_name] = values
        if len(template.predecessors(node.id)) > 1:
            merges = tuple(node.fusion_search_spaces or ("sum",))
            invalid = [merge for merge in merges if merge not in ALLOWED_FUSIONS]
            if invalid:
                raise ValueError(f"node {node.id} fusion_search_spaces contains unsupported merges: {invalid}")
            node_merges[node.id] = merges
    if not active_ops:
        raise ValueError("DAG RL requires at least one active operator")
    param_slots: dict[tuple[str, str], tuple[Any, ...]] = {}
    for op_name in sorted(active_ops):
        op_def = registry.get_by_name(op_name, domain=active_domain)
        for param_name, param_def in op_def.searchable_params().items():
            param_slots[op_name, param_name] = tuple(param_def.values)
    return DAGActionSpaces(
        op_vocab=tuple(sorted(active_ops)),
        node_ops=node_ops,
        param_slots=param_slots,
        node_param_values=node_param_values,
        node_merges=node_merges,
        fixed_nodes={n.id: p for n in template.nodes if (p := fixed_params(n)) is not None},
    )
