from __future__ import annotations
from pathlib import Path
from typing import Any

BALANCED_BANK_SOURCE: str = "balanced_operator_width_v1"
CANONICAL_BANK_SOURCE: str = "canonical_operator_cover_v1"
BALANCED_BANK_OPERATORS: tuple[str, ...] = ("gcn", "gat", "sage", "gin")
BALANCED_BANK_WIDTHS: tuple[int, ...] = (32, 64, 128, 256)
BALANCED_BANK_GAT_HEADS: int = 1
BALANCED_BANK_ACTIVATION: str = "relu"
BALANCED_SUFFIX_OPERATORS: tuple[str, ...] = ("gcn", "gat", "sym-gat", "sage", "gin", "linear", "skip")
BALANCED_SUFFIX_WIDTHS: tuple[int, ...] = (32, 64, 128, 256)
BALANCED_SUFFIX_HEADS: tuple[int, ...] = (1, 2, 4, 6, 8, 16)
BALANCED_SUFFIX_ACTIVATIONS: tuple[str, ...] = (
    "relu",
    "elu",
    "leaky_relu",
    "relu6",
    "sigmoid",
    "tanh",
    "softplus",
    "none",
)
BANK16_TEMPLATE_NODES: tuple[str, ...] = ("input", "gnn1", "act1", "gnn2", "act2")
BANK16_TEMPLATE_EDGES: tuple[tuple[str, str], ...] = (
    ("input", "gnn1"),
    ("gnn1", "act1"),
    ("act1", "gnn2"),
    ("gnn2", "act2"),
)
BANK16_TEMPLATE_PATH = Path("configs/dag/bank16_suffix7_two_layer.json")


def balanced_recipe_entries() -> tuple[tuple[str, int], ...]:
    return tuple(((operator, width) for width in BALANCED_BANK_WIDTHS for operator in BALANCED_BANK_OPERATORS))


def balanced_recipe_payload() -> dict[str, Any]:
    return {
        "operators": list(BALANCED_BANK_OPERATORS),
        "widths": list(BALANCED_BANK_WIDTHS),
        "layout": "width_outer_operator_inner",
        "gat_heads": BALANCED_BANK_GAT_HEADS,
        "activation": BALANCED_BANK_ACTIVATION,
        "entry_count": len(balanced_recipe_entries()),
    }


def _param_search_spaces(node: Any) -> dict[str, Any]:
    raw = node.fixed_attrs.get("param_search_spaces") or {}
    if not isinstance(raw, dict):
        raise ValueError(f"node {node.id} param_search_spaces must be an object")
    return dict(raw)


def _expect_node_ops(node: Any, expected: tuple[str, ...], *, scope: str) -> None:
    effective = node.fixed_attrs.get("node_type", "unresolved")
    if effective not in (None, "unresolved", ""):
        raise ValueError(
            f"balanced_operator_width_v1 template contract: node {node.id!r} carries an effective fixed node_type {effective!r}; the declared {scope} must be the effective search space (fixed attrs.node_type would silently pin this node)"
        )
    declared = tuple(node.op_search_space)
    if declared != expected:
        raise ValueError(
            f"balanced_operator_width_v1 template contract: node {node.id!r} {scope} must declare exactly {list(expected)}, got {list(declared)}"
        )


def _expect_param_values(node: Any, param: str, expected: tuple[Any, ...]) -> None:
    spaces = _param_search_spaces(node)
    if param not in spaces:
        raise ValueError(
            f"balanced_operator_width_v1 template contract: node {node.id!r} must declare param_search_spaces.{param} = {list(expected)}"
        )
    actual = tuple(spaces[param])
    if actual != expected:
        raise ValueError(
            f"balanced_operator_width_v1 template contract: node {node.id!r} param_search_spaces.{param} must be exactly {list(expected)}, got {list(actual)}"
        )


def _expect_exact_param_keys(node: Any, expected_keys: tuple[str, ...]) -> None:
    spaces = _param_search_spaces(node)
    actual = tuple(sorted(spaces))
    if actual != expected_keys:
        raise ValueError(
            f"balanced_operator_width_v1 template contract: node {node.id!r} param_search_spaces key set must be exactly {list(expected_keys)}, got {list(actual)}; unknown or missing parameter axes are rejected (the bank16 recipe fixes the declared axes)"
        )


def validate_bank16_template_contract(template: Any, registry: Any) -> dict[str, Any]:
    node_ids = tuple((node.id for node in template.nodes))
    if node_ids != BANK16_TEMPLATE_NODES:
        raise ValueError(
            f"balanced_operator_width_v1 template contract: nodes must be exactly {list(BANK16_TEMPLATE_NODES)}, got {list(node_ids)}"
        )
    edges = tuple(((edge.source, edge.target) for edge in template.edges))
    if edges != BANK16_TEMPLATE_EDGES:
        raise ValueError(
            f"balanced_operator_width_v1 template contract: topology must be the single chain {list(BANK16_TEMPLATE_EDGES)}, got {list(edges)}"
        )
    if template.input_node != "input" or template.output_node != "act2":
        raise ValueError(
            f"balanced_operator_width_v1 template contract: input_node/output_node must be ('input', 'act2'), got ({template.input_node!r}, {template.output_node!r})"
        )
    nodes = {node.id: node for node in template.nodes}
    for node_id in BANK16_TEMPLATE_NODES:
        if any((edge.target == node_id for edge in template.edges)) and len(template.predecessors(node_id)) > 1:
            raise ValueError(f"balanced_operator_width_v1 template contract: node {node_id!r} must be single-parent")
    _expect_node_ops(nodes["gnn1"], BALANCED_BANK_OPERATORS, scope="prefix operator order")
    _expect_node_ops(nodes["act1"], (BALANCED_BANK_ACTIVATION,), scope="prefix activation")
    _expect_node_ops(nodes["gnn2"], BALANCED_SUFFIX_OPERATORS, scope="suffix operator order")
    _expect_node_ops(nodes["act2"], BALANCED_SUFFIX_ACTIVATIONS, scope="suffix activation order")
    _expect_exact_param_keys(nodes["gnn1"], ("hidden_dims", "num_heads"))
    _expect_exact_param_keys(nodes["gnn2"], ("hidden_dims", "num_heads"))
    _expect_param_values(nodes["gnn1"], "hidden_dims", BALANCED_BANK_WIDTHS)
    _expect_param_values(nodes["gnn1"], "num_heads", (BALANCED_BANK_GAT_HEADS,))
    _expect_param_values(nodes["gnn2"], "hidden_dims", BALANCED_SUFFIX_WIDTHS)
    _expect_param_values(nodes["gnn2"], "num_heads", BALANCED_SUFFIX_HEADS)
    for node_id in ("act1", "act2"):
        spaces = _param_search_spaces(nodes[node_id])
        if spaces:
            raise ValueError(
                f"balanced_operator_width_v1 template contract: activation node {node_id!r} must not declare param_search_spaces"
            )
    domain = template.domain
    for op_name in (*BALANCED_BANK_OPERATORS, *BALANCED_SUFFIX_OPERATORS, *BALANCED_SUFFIX_ACTIVATIONS):
        try:
            registry.get_by_name(op_name, domain=domain)
        except Exception as exc:
            raise ValueError(
                f"balanced_operator_width_v1 template contract: operator {op_name!r} is not resolvable in domain {domain!r}"
            ) from exc
    for attention_op in ("gat", "sym-gat"):
        op_def = registry.get_by_name(attention_op, domain=domain)
        declared_heads = tuple(op_def.searchable_params()["num_heads"].values)
        missing = [head for head in BALANCED_SUFFIX_HEADS if head not in declared_heads]
        if missing:
            raise ValueError(
                f"balanced_operator_width_v1 template contract: suffix heads {missing} are outside the registry candidates for {attention_op!r}"
            )
    for width_op in BALANCED_SUFFIX_OPERATORS:
        searchable = registry.get_by_name(width_op, domain=domain).searchable_params()
        if "hidden_dims" not in searchable:
            continue
        declared_widths = tuple(searchable["hidden_dims"].values)
        missing = [width for width in BALANCED_SUFFIX_WIDTHS if width not in declared_widths]
        if missing:
            raise ValueError(
                f"balanced_operator_width_v1 template contract: suffix widths {missing} are outside the registry candidates for {width_op!r}"
            )
    return {
        "source": BALANCED_BANK_SOURCE,
        "template_nodes": list(BANK16_TEMPLATE_NODES),
        "recipe": balanced_recipe_payload(),
        "suffix": {
            "operators": list(BALANCED_SUFFIX_OPERATORS),
            "widths": list(BALANCED_SUFFIX_WIDTHS),
            "heads": list(BALANCED_SUFFIX_HEADS),
            "activations": list(BALANCED_SUFFIX_ACTIVATIONS),
        },
    }


def is_bank16_config(config: Any) -> bool:
    bank_source = getattr(config, "prefix_bank_source", None)
    if bank_source is None and isinstance(config, dict):
        bank_source = config.get("prefix_bank_source")
    return bank_source == BALANCED_BANK_SOURCE


def require_bank16_source_contract(
    config: Any, *, template_override: Any = None, base_dir: Path | None = None
) -> dict[str, Any] | None:
    if not is_bank16_config(config):
        return None
    import json
    from swiftgnas.runtime.pipeline.factory import load_dag_template
    from swiftgnas.ir.registry import load_registry

    raw_template = template_override if template_override is not None else getattr(config, "dag_template", None)
    if raw_template is None and isinstance(config, dict):
        raw_template = config.get("dag_template")
    if raw_template is None:
        raise ValueError("balanced_operator_width_v1 requires a dag_template configuration")
    template_path = Path(raw_template)
    if not template_path.is_absolute() and base_dir is not None:
        candidate = base_dir / template_path
        if candidate.exists():
            template_path = candidate
    if not template_path.is_file():
        raise ValueError(f"balanced_operator_width_v1 dag_template {str(raw_template)!r} does not exist")
    try:
        template = load_dag_template(template_path, config=config)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(
            f"balanced_operator_width_v1 dag_template {str(raw_template)!r} failed to parse: {exc}"
        ) from exc
    from swiftgnas.policy.regularization_contract import validate_template

    return validate_template(template, load_registry(), validate_bank16_template_contract)


__all__ = [
    "BALANCED_BANK_ACTIVATION",
    "BALANCED_BANK_GAT_HEADS",
    "BALANCED_BANK_OPERATORS",
    "BALANCED_BANK_SOURCE",
    "BALANCED_BANK_WIDTHS",
    "BALANCED_SUFFIX_ACTIVATIONS",
    "BALANCED_SUFFIX_HEADS",
    "BALANCED_SUFFIX_OPERATORS",
    "BALANCED_SUFFIX_WIDTHS",
    "BANK16_TEMPLATE_EDGES",
    "BANK16_TEMPLATE_NODES",
    "BANK16_TEMPLATE_PATH",
    "balanced_recipe_entries",
    "balanced_recipe_payload",
    "is_bank16_config",
    "require_bank16_source_contract",
    "validate_bank16_template_contract",
]
