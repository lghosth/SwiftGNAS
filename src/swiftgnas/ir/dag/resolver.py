from __future__ import annotations
from collections.abc import Mapping
from typing import Any
from swiftgnas.ir.dag.ir import ALLOWED_FUSIONS, DagNodeSpec, ResolvedDagNode
from swiftgnas.ir.registry import OpDef, RegistryData


class DAGNodeResolver:
    def __init__(self, registry: RegistryData):
        self.registry = registry

    def resolve_node(
        self,
        template_node: DagNodeSpec,
        *,
        op_name: str,
        config: Mapping[str, Any] | None = None,
        merge: str | None = None,
        input_count: int = 1,
        domain: str = "gnn",
    ) -> ResolvedDagNode:
        op_def = self.registry.get_by_name(op_name, domain=domain)
        params = self.resolve_params(op_def, config or {})
        from swiftgnas.ir.dag.per_head import resolve_width

        params = resolve_width(template_node, op_name, params)
        resolved_merge = self.resolve_merge(template_node, merge=merge, input_count=input_count)
        return ResolvedDagNode(id=template_node.id, op_name=op_def.name, params=params, merge=resolved_merge)

    def resolve_params(self, op_def: OpDef, config: Mapping[str, Any]) -> dict[str, Any]:
        params: dict[str, Any] = {}
        unknown = set(config) - set(op_def.params)
        if unknown:
            raise ValueError(f"operator {op_def.name} received unknown params: {sorted(unknown)}")
        for param_name, param_def in op_def.params.items():
            if param_def.searchable:
                value = config.get(param_name, param_def.default)
                if param_def.values and value not in param_def.values:
                    raise ValueError(
                        f"operator {op_def.name} param {param_name} value {value!r} is not in candidates {list(param_def.values)}"
                    )
                params[param_name] = value
                continue
            if param_name in config and config[param_name] != param_def.default:
                raise ValueError(
                    f"operator {op_def.name} fixed param {param_name} cannot override default {param_def.default!r}"
                )
            params[param_name] = param_def.default
        return params

    def resolve_merge(self, template_node: DagNodeSpec, *, merge: str | None, input_count: int) -> str | None:
        if input_count <= 1:
            return None
        chosen_merge = merge or (template_node.fusion_search_spaces[0] if template_node.fusion_search_spaces else "sum")
        if chosen_merge not in ALLOWED_FUSIONS:
            raise ValueError(
                f"node {template_node.id} merge={chosen_merge!r} is unsupported; supported={sorted(ALLOWED_FUSIONS)}"
            )
        if template_node.fusion_search_spaces and chosen_merge not in template_node.fusion_search_spaces:
            raise ValueError(
                f"node {template_node.id} merge={chosen_merge!r} is not in fusion_search_spaces {list(template_node.fusion_search_spaces)}"
            )
        return chosen_merge

    def sampleable_params(self, op_name: str, *, domain: str = "gnn") -> dict[str, tuple[Any, ...]]:
        op_def = self.registry.get_by_name(op_name, domain=domain)
        return {name: param.values for name, param in op_def.searchable_params().items()}
