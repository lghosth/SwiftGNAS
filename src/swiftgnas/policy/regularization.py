from __future__ import annotations
from collections.abc import Mapping
from typing import Any

FIXED_HIDDEN_DROPOUT = "fixed_hidden_dropout_v1"
FG_MAIN_HIDDEN_DROPOUT = "fixed_hidden_dropout_fg_main_v1"
_RATES = {
    "flickr": 0.2,
    "reddit": 0.5,
    "ogbn-arxiv": 0.5,
    "ogbn-products": 0.5,
    "coauthor-cs": 0.5,
    "coauthor-physics": 0.5,
}


def recipe_for(profile: str, dataset: str) -> dict[str, Any] | None:
    if profile == "disabled":
        return None
    if profile not in (FIXED_HIDDEN_DROPOUT, FG_MAIN_HIDDEN_DROPOUT):
        raise ValueError(f"unknown regularization profile: {profile!r}")
    if not isinstance(dataset, str) or dataset not in _RATES:
        raise ValueError(f"{profile} has no recipe for dataset {dataset!r}")
    return dict(
        profile=profile,
        dataset=dataset,
        input_dropout=0.0,
        hidden_dropout=0.5 if profile == FG_MAIN_HIDDEN_DROPOUT else _RATES[dataset],
        attention_dropout=0.0,
        placement="post_hidden_activation",
        frozen_prefix_mode="eval",
    )


def validate_recipe(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("regularization recipe must be a mapping")
    expected = recipe_for(value.get("profile", ""), value.get("dataset", ""))
    if expected is None or dict(value) != expected:
        raise ValueError("regularization recipe differs from the fixed versioned profile")
    for key in ("input_dropout", "hidden_dropout", "attention_dropout"):
        if type(value[key]) not in (int, float):
            raise ValueError(f"regularization {key} must be numeric, not bool")
    return expected


def configured_recipe(config: Any) -> dict[str, Any] | None:
    get = config.get if isinstance(config, Mapping) else lambda k, d=None: getattr(config, k, d)
    profile, dataset = (get("regularization_profile", "disabled"), get("dataset", ""))
    if not isinstance(profile, str) or not isinstance(dataset, str):
        raise ValueError("regularization profile and dataset must be strings")
    expected = recipe_for(profile, dataset)
    supplied = get("regularization_recipe")
    if isinstance(config, Mapping) and expected is not None and (supplied is None):
        raise ValueError("worker configuration is missing its resolved regularization recipe")
    if supplied is not None and validate_recipe(supplied) != expected:
        raise ValueError("regularization recipe/config mismatch")
    return expected
