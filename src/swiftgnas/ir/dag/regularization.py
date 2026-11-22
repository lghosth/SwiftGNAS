from __future__ import annotations
from collections.abc import Mapping
from dataclasses import replace
from typing import Any
from swiftgnas.ir.dag.ir import DagEdgeSpec, DagNodeSpec, DagSpec
from swiftgnas.policy.regularization import validate_recipe

ROLE = "fixed_regularization"
META = "regularization_recipe"
BASE_IDS = ("input", "gnn1", "act1", "gnn2", "act2")
FIXED_IDS = ("input", "gnn1", "act1", "drop1", "gnn2", "act2", "drop2")


def fixed_params(node: DagNodeSpec) -> dict[str, Any] | None:
    role = node.fixed_attrs.get("search_role")
    values = node.fixed_attrs.get("fixed_params")
    if role is None and values is None:
        return None
    if role != ROLE or node.op_search_space != ("dropout",) or node.fusion_search_spaces:
        raise ValueError(f"invalid fixed regularization node {node.id!r}")
    if node.fixed_attrs.get("node_type") != "dropout" or node.fixed_attrs.get("param_search_spaces"):
        raise ValueError("fixed dropout cannot carry a searchable parameter space")
    if not isinstance(values, Mapping) or set(values) != {"p", "frozen_prefix_mode"}:
        raise ValueError("fixed dropout requires exactly p and frozen_prefix_mode")
    p = values["p"]
    if type(p) not in (int, float) or p not in (0.2, 0.5) or values["frozen_prefix_mode"] != "eval":
        raise ValueError("invalid fixed dropout probability or prefix mode")
    return dict(values)


def _chain(template: DagSpec, ids: tuple[str, ...]) -> None:
    edges = tuple(((e.source, e.target) for e in template.edges))
    if (
        template.domain != "gnn"
        or tuple((n.id for n in template.nodes)) != ids
        or edges != tuple(zip(ids[:-1], ids[1:]))
        or (template.input_node != ids[0])
        or (template.output_node != ids[-1])
    ):
        raise ValueError("fixed hidden dropout requires the declared two-hidden-block chain")
    if ids == BASE_IDS:
        for name in ("act1", "act2"):
            node = template.node_by_id(name)
            allowed = {"relu", "elu", "leaky_relu", "relu6", "sigmoid", "tanh", "softplus", "none"}
            if not node.op_search_space or not set(node.op_search_space).issubset(allowed):
                raise ValueError("regularization boundary must follow an activation node")
            pinned = node.fixed_attrs.get("node_type", "unresolved")
            if pinned not in {"unresolved", *node.op_search_space}:
                raise ValueError("activation node_type conflicts with its declared operators")


def apply_fixed_dropout(template: DagSpec, recipe: Mapping[str, Any] | None) -> DagSpec:
    if recipe is None:
        if META in template.metadata or any((fixed_params(n) is not None for n in template.nodes)):
            raise ValueError("fixed dropout template requires its regularization profile")
        return template
    recipe = validate_recipe(recipe)
    if META in template.metadata:
        _, recorded = strip_fixed_dropout(template)
        if recorded != recipe:
            raise ValueError("effective template regularization recipe mismatch")
        return template
    _chain(template, BASE_IDS)
    if any((fixed_params(n) is not None or "dropout" in n.op_search_space for n in template.nodes)):
        raise ValueError("cannot inject regularization over existing dropout nodes")
    for name in ("act1", "act2"):
        if not set(template.node_by_id(name).op_search_space).issubset(
            {"relu", "elu", "leaky_relu", "relu6", "sigmoid", "tanh", "softplus", "none"}
        ):
            raise ValueError("regularization activation boundary is not an activation node")
    nodes = []
    for node in template.nodes:
        nodes.append(node)
        if node.id in ("act1", "act2"):
            name = "drop" + node.id[-1]
            nodes.append(
                DagNodeSpec(
                    id=name,
                    display_name=name,
                    op_search_space=("dropout",),
                    fixed_attrs={
                        "node_type": "dropout",
                        "search_role": ROLE,
                        "fixed_params": {"p": recipe["hidden_dropout"], "frozen_prefix_mode": "eval"},
                    },
                )
            )
    return replace(
        template,
        nodes=tuple(nodes),
        output_node="drop2",
        edges=tuple((DagEdgeSpec(source=a, target=b) for a, b in zip(FIXED_IDS[:-1], FIXED_IDS[1:]))),
        metadata={**template.metadata, META: recipe},
    )


def strip_fixed_dropout(template: DagSpec) -> tuple[DagSpec, dict[str, Any] | None]:
    if META not in template.metadata:
        if any((fixed_params(n) is not None for n in template.nodes)):
            raise ValueError("fixed dropout is missing its recipe identity")
        return (template, None)
    recipe = validate_recipe(template.metadata[META])
    _chain(template, FIXED_IDS)
    for name in ("drop1", "drop2"):
        if fixed_params(template.node_by_id(name)) != {"p": recipe["hidden_dropout"], "frozen_prefix_mode": "eval"}:
            raise ValueError("fixed dropout node/recipe mismatch")
    for node in template.nodes:
        if node.id not in ("drop1", "drop2") and fixed_params(node) is not None:
            raise ValueError("unexpected fixed node")
    metadata = dict(template.metadata)
    del metadata[META]
    base = replace(
        template,
        nodes=tuple((n for n in template.nodes if n.id in BASE_IDS)),
        output_node="act2",
        edges=tuple((DagEdgeSpec(source=a, target=b) for a, b in zip(BASE_IDS[:-1], BASE_IDS[1:]))),
        metadata=metadata,
    )
    _chain(base, BASE_IDS)
    return (base, recipe)


def validate_template_registry(template: DagSpec, registry: Any) -> None:
    _, recipe = strip_fixed_dropout(template)
    if recipe is None:
        return
    for node in template.nodes:
        if node.id == template.input_node or fixed_params(node) is not None:
            continue
        for name in node.op_search_space:
            op = registry.get_by_name(name, domain=template.domain)
            dropout = op.params.get("dropout")
            if dropout is not None and (dropout.searchable or dropout.default != 0.0):
                raise ValueError("fixed regularization requires fixed zero operator attention dropout")


def validate_resolved_regularization(dag: Any, registry: Any) -> None:
    validate_template_registry(dag.template, registry)
    if META not in dag.template.metadata:
        return
    from swiftgnas.ir.dag.resolver import DAGNodeResolver

    resolver = DAGNodeResolver(registry)
    for node in dag.nodes:
        fixed = resolve_fixed_node(dag.template, dag.template.node_by_id(node.id), resolver)
        if fixed is not None and node != fixed:
            raise ValueError("resolved fixed dropout differs from the profile")
        if fixed is None:
            spec = dag.template.node_by_id(node.id)
            allowed = {registry.get_by_name(name, domain=dag.domain).name for name in spec.op_search_space}
            if node.op_name not in allowed:
                raise ValueError("resolved operator is outside the fixed profile's template")
            if node.params.get("dropout", 0.0) != 0.0:
                raise ValueError("fixed regularization forbids nonzero attention dropout")


def resolve_fixed_node(template: DagSpec, node: DagNodeSpec, resolver: Any):
    params = fixed_params(node)
    if params is None:
        return None
    if len(template.predecessors(node.id)) != 1:
        raise ValueError("fixed dropout must have exactly one parent")
    return resolver.resolve_node(node, op_name="dropout", config=params, input_count=1, domain=template.domain)
