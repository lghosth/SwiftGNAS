from __future__ import annotations
import math
from numbers import Real
from typing import Self
from torch import nn


def dropout_probability(value: float, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite probability in [0, 1]")
    probability = float(value)
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError(f"{name} must be a finite probability in [0, 1]")
    return probability


def resolve_input_dropout(dropout: float, input_dropout: float | None) -> float:
    legacy = dropout_probability(dropout, name="dropout")
    if input_dropout is None:
        return legacy
    explicit = dropout_probability(input_dropout, name="input_dropout")
    if legacy != 0.0 and legacy != explicit:
        raise ValueError("dropout and input_dropout specify conflicting input dropout probabilities")
    return explicit


class FeatureDropout(nn.Dropout):
    def __init__(self, p: float = 0.0):
        super().__init__(p=dropout_probability(p, name="dropout.p"))
        self._prefix_frozen = False

    @property
    def prefix_frozen(self) -> bool:
        return self._prefix_frozen

    def freeze_for_prefix(self) -> None:
        self._prefix_frozen = True
        super().train(False)

    def train(self, mode: bool = True) -> Self:
        if not isinstance(mode, bool):
            raise ValueError("training mode is expected to be boolean")
        return super().train(False if self._prefix_frozen else mode)


def freeze_feature_dropout(module: nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, FeatureDropout):
            child.freeze_for_prefix()
