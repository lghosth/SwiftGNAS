from __future__ import annotations
from collections.abc import Mapping
from typing import Any
from swiftgnas.ir.dag import DagNodeSpec
from swiftgnas.ir.dag.regularization import fixed_params
from swiftgnas.ir.registry import OpDef


def param_candidates_for_node(op_def: OpDef, *, node: DagNodeSpec) -> dict[str, tuple[Any, ...]]:
    fixed = fixed_params(node)
    if fixed is not None:
        if op_def.name != "dropout":
            raise ValueError("fixed dropout cannot resolve to another operator")
        return {}
    raw_overrides = node.fixed_attrs.get("param_search_spaces") or {}
    if not isinstance(raw_overrides, Mapping):
        raise ValueError(f"node {node.id} param_search_spaces must be an object")
    overrides = dict(raw_overrides)
    candidates: dict[str, tuple[Any, ...]] = {}
    for name, param in op_def.searchable_params().items():
        values = tuple(overrides.pop(name, param.values))
        if not values:
            raise ValueError(f"node {node.id} param_search_spaces.{name} must not be empty")
        invalid = [value for value in values if value not in param.values]
        if invalid:
            raise ValueError(
                f"node {node.id} param_search_spaces.{name} contains values {invalid} outside registry candidates {list(param.values)} for op {op_def.name}"
            )
        candidates[name] = values
    return candidates


def conditional_param_candidates(
    op_def: OpDef, *, param_name: str, values: tuple[Any, ...], sampled_params: Mapping[str, Any]
) -> tuple[Any, ...]:
    if param_name != "num_heads" or "hidden_dims" not in sampled_params:
        return values
    width = sampled_params["hidden_dims"]
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError(f"conditional head mask requires a positive integer width, got {width!r}")
    legal = tuple(
        (value for value in values if isinstance(value, int) and (not isinstance(value, bool)) and (value <= width))
    )
    if not legal:
        raise ValueError(
            f"op {op_def.name} has no legal num_heads candidate for width {width} (candidates={list(values)})"
        )
    return legal


def sample_params_for_node(op_def: OpDef, *, node: DagNodeSpec, rng: Any) -> dict[str, Any]:
    fixed = fixed_params(node)
    if fixed is not None:
        if op_def.name != "dropout":
            raise ValueError("fixed dropout cannot resolve to another operator")
        return fixed
    candidates = param_candidates_for_node(op_def, node=node)
    ordered_names = list(candidates)
    if "hidden_dims" in candidates and "num_heads" in candidates:
        ordered_names.remove("num_heads")
        ordered_names.insert(ordered_names.index("hidden_dims") + 1, "num_heads")
    sampled: dict[str, Any] = {}
    for name in ordered_names:
        values = conditional_param_candidates(op_def, param_name=name, values=candidates[name], sampled_params=sampled)
        sampled[name] = rng.choice(list(values))
    return sampled
