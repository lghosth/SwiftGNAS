from __future__ import annotations
from typing import Any
from swiftgnas.ir.dag.regularization import strip_fixed_dropout, validate_template_registry
from swiftgnas.policy.regularization import validate_recipe


def validate_template(template: Any, registry: Any, legacy_validator: Any) -> dict[str, Any]:
    validate_template_registry(template, registry)
    base, recipe = strip_fixed_dropout(template)
    legacy = legacy_validator(base, registry)
    if recipe is None:
        return legacy
    return {
        **legacy,
        "contract": "fixed_regularization_template_contract_v1",
        "regularization_recipe": recipe,
        "template_nodes": [n.id for n in template.nodes],
    }


def validate_entry(node_ids: tuple[str, ...], nodes: Any, recipe: Any) -> None:
    expected = ("gnn1", "act1")
    if recipe is not None:
        validated = validate_recipe(recipe)
        expected += ("drop1",)
        drop = nodes.get("drop1")
        if (
            drop is None
            or drop.op_name != "dropout"
            or drop.merge is not None
            or (dict(drop.params) != {"p": validated["hidden_dropout"], "frozen_prefix_mode": "eval"})
        ):
            raise ValueError("bank regularization node/recipe mismatch")
    if node_ids != expected:
        raise ValueError(f"bank entries must cover exactly the {expected} prefix node set")
