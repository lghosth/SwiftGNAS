from __future__ import annotations
from pathlib import Path
from typing import Any
from swiftgnas.policy.bank16_contract import (
    BALANCED_BANK_ACTIVATION,
    BALANCED_BANK_GAT_HEADS,
    BALANCED_BANK_OPERATORS,
    BALANCED_BANK_WIDTHS,
    balanced_recipe_entries,
    balanced_recipe_payload,
)

SEEDED_CATALOG_SOURCE = "seeded_prefix_catalog_v1"
SEEDED_CATALOG_SCHEMA_VERSION = 1
SEEDED_CATALOG_TEMPLATE_PATH = Path("configs/dag/seeded_catalog_suffix7_two_layer.json")
SEEDED_CATALOG_INITIAL_ENTRY_COUNT = 16
SEEDED_CATALOG_ELU_ACTIVATION = "elu"
SEEDED_CATALOG_GAT_HEADS = (2, 4)
SEEDED_SUFFIX_OPERATORS = ("gcn", "gat", "sym-gat", "sage", "gin", "linear", "skip")
SEEDED_SUFFIX_WIDTHS = (8, 16, 32, 64, 128, 256)
SEEDED_SUFFIX_HEADS = (1, 2, 4, 6, 8, 16)
SEEDED_SUFFIX_ACTIVATIONS = ("relu", "elu", "leaky_relu", "relu6", "sigmoid", "tanh", "softplus", "none")
SEEDED_CATALOG_TEMPLATE_NODES = ("input", "gnn1", "act1", "gnn2", "act2")
SEEDED_CATALOG_TEMPLATE_EDGES = (("input", "gnn1"), ("gnn1", "act1"), ("act1", "gnn2"), ("gnn2", "act2"))
SEEDED_PREFIX_HEADS = (1, 2, 4)


def suffix_heads_legal(width: int, heads: int) -> bool:
    if (
        isinstance(width, bool)
        or isinstance(heads, bool)
        or (not isinstance(width, int))
        or (not isinstance(heads, int))
    ):
        raise ValueError("suffix width/heads legality requires integers")
    if width <= 0 or heads <= 0:
        raise ValueError("suffix width/heads must be positive")
    return heads <= width


def legal_suffix_heads(width: int, candidates: tuple[int, ...] = SEEDED_SUFFIX_HEADS) -> tuple[int, ...]:
    return tuple((head for head in candidates if suffix_heads_legal(width, head)))


def seeded_catalog_entries() -> tuple[tuple[str, int, str, int], ...]:
    entries: list[tuple[str, int, str, int]] = []
    for operator, width in balanced_recipe_entries():
        entries.append((operator, width, BALANCED_BANK_ACTIVATION, BALANCED_BANK_GAT_HEADS))
    for operator, width in balanced_recipe_entries():
        entries.append((operator, width, SEEDED_CATALOG_ELU_ACTIVATION, BALANCED_BANK_GAT_HEADS))
    for width in BALANCED_BANK_WIDTHS:
        for heads in SEEDED_CATALOG_GAT_HEADS:
            entries.append(("gat", width, BALANCED_BANK_ACTIVATION, heads))
    if len(entries) != 40:
        raise AssertionError("the seeded catalog must declare exactly 40 entries")
    return tuple(entries)


def seeded_catalog_recipe_payload() -> dict[str, Any]:
    return {
        "initial": balanced_recipe_payload(),
        "elu_block": {"layout": "same_order_elu", "activation": SEEDED_CATALOG_ELU_ACTIVATION, "entry_count": 16},
        "gat_heads_block": {
            "operator": "gat",
            "widths": list(BALANCED_BANK_WIDTHS),
            "heads": list(SEEDED_CATALOG_GAT_HEADS),
            "layout": "width_outer_heads_inner",
            "activation": BALANCED_BANK_ACTIVATION,
            "entry_count": 8,
        },
        "initial_entry_count": SEEDED_CATALOG_INITIAL_ENTRY_COUNT,
        "entry_count": len(seeded_catalog_entries()),
        "suffix": {
            "operators": list(SEEDED_SUFFIX_OPERATORS),
            "widths": list(SEEDED_SUFFIX_WIDTHS),
            "heads": list(SEEDED_SUFFIX_HEADS),
            "activations": list(SEEDED_SUFFIX_ACTIVATIONS),
            "heads_legality": "heads_leq_width_v1",
        },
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
            f"seeded_prefix_catalog_v1 template contract: node {node.id!r} carries an effective fixed node_type {effective!r}; the declared {scope} must be the effective search space"
        )
    declared = tuple(node.op_search_space)
    if declared != expected:
        raise ValueError(
            f"seeded_prefix_catalog_v1 template contract: node {node.id!r} {scope} must declare exactly {list(expected)}, got {list(declared)}"
        )


def _expect_param_values(node: Any, param: str, expected: tuple[Any, ...]) -> None:
    spaces = _param_search_spaces(node)
    if param not in spaces:
        raise ValueError(
            f"seeded_prefix_catalog_v1 template contract: node {node.id!r} must declare param_search_spaces.{param} = {list(expected)}"
        )
    actual = tuple(spaces[param])
    if actual != expected:
        raise ValueError(
            f"seeded_prefix_catalog_v1 template contract: node {node.id!r} param_search_spaces.{param} must be exactly {list(expected)}, got {list(actual)}"
        )


def _expect_exact_param_keys(node: Any, expected_keys: tuple[str, ...]) -> None:
    spaces = _param_search_spaces(node)
    actual = tuple(sorted(spaces))
    if actual != expected_keys:
        raise ValueError(
            f"seeded_prefix_catalog_v1 template contract: node {node.id!r} param_search_spaces key set must be exactly {list(expected_keys)}, got {list(actual)}"
        )


def validate_seeded_catalog_template_contract(template: Any, registry: Any) -> dict[str, Any]:
    node_ids = tuple((node.id for node in template.nodes))
    if node_ids != SEEDED_CATALOG_TEMPLATE_NODES:
        raise ValueError(
            f"seeded_prefix_catalog_v1 template contract: nodes must be exactly {list(SEEDED_CATALOG_TEMPLATE_NODES)}, got {list(node_ids)}"
        )
    edges = tuple(((edge.source, edge.target) for edge in template.edges))
    if edges != SEEDED_CATALOG_TEMPLATE_EDGES:
        raise ValueError(
            f"seeded_prefix_catalog_v1 template contract: topology must be the single chain {list(SEEDED_CATALOG_TEMPLATE_EDGES)}, got {list(edges)}"
        )
    if template.input_node != "input" or template.output_node != "act2":
        raise ValueError(
            f"seeded_prefix_catalog_v1 template contract: input_node/output_node must be ('input', 'act2'), got ({template.input_node!r}, {template.output_node!r})"
        )
    nodes = {node.id: node for node in template.nodes}
    _expect_node_ops(nodes["gnn1"], BALANCED_BANK_OPERATORS, scope="prefix operator order")
    _expect_node_ops(
        nodes["act1"], (BALANCED_BANK_ACTIVATION, SEEDED_CATALOG_ELU_ACTIVATION), scope="prefix activation"
    )
    _expect_node_ops(nodes["gnn2"], SEEDED_SUFFIX_OPERATORS, scope="suffix operator order")
    _expect_node_ops(nodes["act2"], SEEDED_SUFFIX_ACTIVATIONS, scope="suffix activation order")
    _expect_exact_param_keys(nodes["gnn1"], ("hidden_dims", "num_heads"))
    _expect_exact_param_keys(nodes["gnn2"], ("hidden_dims", "num_heads"))
    _expect_param_values(nodes["gnn1"], "hidden_dims", BALANCED_BANK_WIDTHS)
    _expect_param_values(nodes["gnn1"], "num_heads", SEEDED_PREFIX_HEADS)
    _expect_param_values(nodes["gnn2"], "hidden_dims", SEEDED_SUFFIX_WIDTHS)
    _expect_param_values(nodes["gnn2"], "num_heads", SEEDED_SUFFIX_HEADS)
    for node_id in ("act1", "act2"):
        if _param_search_spaces(nodes[node_id]):
            raise ValueError(
                f"seeded_prefix_catalog_v1 template contract: activation node {node_id!r} must not declare param_search_spaces"
            )
    domain = template.domain
    for op_name in (*BALANCED_BANK_OPERATORS, *SEEDED_SUFFIX_OPERATORS, *SEEDED_SUFFIX_ACTIVATIONS):
        try:
            registry.get_by_name(op_name, domain=domain)
        except Exception as exc:
            raise ValueError(
                f"seeded_prefix_catalog_v1 template contract: operator {op_name!r} is not resolvable in domain {domain!r}"
            ) from exc
    for attention_op in ("gat", "sym-gat"):
        op_def = registry.get_by_name(attention_op, domain=domain)
        declared_heads = tuple(op_def.searchable_params()["num_heads"].values)
        missing = [head for head in SEEDED_SUFFIX_HEADS if head not in declared_heads]
        if missing:
            raise ValueError(
                f"seeded_prefix_catalog_v1 template contract: suffix heads {missing} are outside the registry candidates for {attention_op!r}"
            )
    for width_op in SEEDED_SUFFIX_OPERATORS:
        searchable = registry.get_by_name(width_op, domain=domain).searchable_params()
        if "hidden_dims" not in searchable:
            continue
        declared_widths = tuple(searchable["hidden_dims"].values)
        missing = [width for width in SEEDED_SUFFIX_WIDTHS if width not in declared_widths]
        if missing:
            raise ValueError(
                f"seeded_prefix_catalog_v1 template contract: suffix widths {missing} are outside the registry candidates for {width_op!r}"
            )
    return {
        "source": SEEDED_CATALOG_SOURCE,
        "template_nodes": list(SEEDED_CATALOG_TEMPLATE_NODES),
        "recipe": seeded_catalog_recipe_payload(),
    }


def is_seeded_catalog_config(config: Any) -> bool:
    bank_source = getattr(config, "prefix_bank_source", None)
    if bank_source is None and isinstance(config, dict):
        bank_source = config.get("prefix_bank_source")
    return bank_source == SEEDED_CATALOG_SOURCE


def require_seeded_catalog_source_contract(
    config: Any, *, template_override: Any = None, base_dir: Path | None = None
) -> dict[str, Any] | None:
    if not is_seeded_catalog_config(config):
        return None
    import json
    from swiftgnas.runtime.pipeline.factory import load_dag_template
    from swiftgnas.ir.registry import load_registry

    raw_template = template_override if template_override is not None else getattr(config, "dag_template", None)
    if raw_template is None and isinstance(config, dict):
        raw_template = config.get("dag_template")
    if raw_template is None:
        raise ValueError("seeded_prefix_catalog_v1 requires a dag_template configuration")
    template_path = Path(raw_template)
    if not template_path.is_absolute() and base_dir is not None:
        candidate = base_dir / template_path
        if candidate.exists():
            template_path = candidate
    if not template_path.is_file():
        raise ValueError(f"seeded_prefix_catalog_v1 dag_template {str(raw_template)!r} does not exist")
    try:
        template = load_dag_template(template_path, config=config)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"seeded_prefix_catalog_v1 dag_template {str(raw_template)!r} failed to parse: {exc}") from exc
    from swiftgnas.policy.regularization_contract import validate_template

    return validate_template(template, load_registry(), validate_seeded_catalog_template_contract)


__all__ = [
    "SEEDED_CATALOG_ELU_ACTIVATION",
    "SEEDED_CATALOG_GAT_HEADS",
    "SEEDED_CATALOG_INITIAL_ENTRY_COUNT",
    "SEEDED_CATALOG_SCHEMA_VERSION",
    "SEEDED_CATALOG_SOURCE",
    "SEEDED_CATALOG_TEMPLATE_EDGES",
    "SEEDED_CATALOG_TEMPLATE_NODES",
    "SEEDED_CATALOG_TEMPLATE_PATH",
    "SEEDED_PREFIX_HEADS",
    "SEEDED_SUFFIX_ACTIVATIONS",
    "SEEDED_SUFFIX_HEADS",
    "SEEDED_SUFFIX_OPERATORS",
    "SEEDED_SUFFIX_WIDTHS",
    "is_seeded_catalog_config",
    "legal_suffix_heads",
    "require_seeded_catalog_source_contract",
    "seeded_catalog_entries",
    "seeded_catalog_recipe_payload",
    "suffix_heads_legal",
    "validate_seeded_catalog_template_contract",
]
