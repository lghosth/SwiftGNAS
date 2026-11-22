from __future__ import annotations
from collections.abc import Mapping
from typing import Any

PROFILE = "common_gat_per_head_core_v1"
FULL_PROFILE = "common_gat_per_head_full_axes_v1"
PROFILES = (PROFILE, FULL_PROFILE)
META = "common_space_profile"
BANK_SOURCE = "common_gat_per_head_core_bank_v1"
PRESET = "runtime_budget_common_gat_per_head_core_v1"
OPS = ("gcn", "gat", "sage")
WIDTHS = (64, 128)
HEADS = (1, 2, 4)
ACTIVATIONS = ("relu", "elu")
FULL_WIDTHS = (8, 16, 32, 64, 128, 256)
FULL_HEADS = (1, 2, 4, 6, 8)
FULL_ACTIVATIONS = ("relu", "elu", "leaky_relu", "relu6", "sigmoid", "tanh", "softplus", "none")


def axes(profile=PROFILE):
    if profile == PROFILE:
        return (WIDTHS, HEADS, ACTIVATIONS)
    if profile == FULL_PROFILE:
        return (FULL_WIDTHS, FULL_HEADS, FULL_ACTIVATIONS)
    raise ValueError(f"unknown common_space_profile {profile!r}")


def enabled(node: Any) -> bool:
    profile = node.fixed_attrs.get(META)
    if profile is not None and profile not in PROFILES:
        raise ValueError(f"unknown node common_space_profile {profile!r}")
    return profile in PROFILES


def layer_options(profile=PROFILE):
    widths, head_counts, activations = axes(profile)
    return tuple(
        (
            (op, width, heads, act)
            for op in OPS
            for width in widths
            for act in activations
            for heads in (head_counts if op == "gat" else (1,))
        )
    )


def resolve_width(node: Any, op_name: str, params: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(params)
    if not enabled(node):
        return result
    if op_name not in OPS:
        raise ValueError("per-head core node must be gcn/gat/sage")
    width = result.get("hidden_dims")
    heads = result.get("num_heads", 1)
    widths, head_counts, _ = axes(node.fixed_attrs[META])
    if type(width) is not int or width not in widths or type(heads) is not int:
        raise ValueError("invalid per-head core width/heads")
    if heads not in (head_counts if op_name == "gat" else (1,)):
        raise ValueError("heads outside per-head core profile")
    if op_name == "gat":
        if result.get("concat", True) is not True:
            raise ValueError("per-head core requires concat=True")
        result["hidden_dims"] = width * heads
    return result


def action_params(node: Any, op_name: str, params: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(params)
    if not enabled(node):
        return result
    if op_name == "gat":
        total, heads = (result.get("hidden_dims"), result.get("num_heads"))
        _, head_counts, _ = axes(node.fixed_attrs[META])
        if type(total) is not int or type(heads) is not int or heads not in head_counts or total % heads:
            raise ValueError("invalid resolved per-head GAT width/heads")
        result["hidden_dims"] = total // heads
    if resolve_width(node, op_name, result) != dict(params):
        raise ValueError("per-head resolved/action round trip mismatch")
    return result


def validate_profile(template: Any) -> None:
    profile = template.metadata.get(META)
    tagged = {node.id for node in template.nodes if enabled(node)}
    if profile is None:
        if tagged:
            raise ValueError("per-head nodes require explicit template common_space_profile")
        return
    if profile not in PROFILES or tagged != {"gnn1", "gnn2"}:
        raise ValueError("per-head core requires matching gnn1/gnn2 and template profile")
    if any((template.node_by_id(name).fixed_attrs[META] != profile for name in tagged)):
        raise ValueError("node/template common_space_profile mismatch")
