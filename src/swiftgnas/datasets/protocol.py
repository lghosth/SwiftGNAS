from __future__ import annotations
from typing import Any, Protocol, runtime_checkable
import torch
from swiftgnas.execution.runtime.shape import Shape


@runtime_checkable
class SearchDataset(Protocol):
    domain: str
    input_shape: Shape
    num_classes: int
    x: torch.Tensor
    labels: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor

    def to(self, device: torch.device | str) -> SearchDataset: ...

    def runtime_context(self) -> dict[str, Any]: ...
