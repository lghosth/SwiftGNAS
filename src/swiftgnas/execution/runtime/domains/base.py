from __future__ import annotations
from collections.abc import Mapping
from typing import Any, Protocol

try:
    import torch.nn as nn
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "swiftgnas.execution.runtime requires torch. Install the runtime environment before using it."
    ) from exc
from swiftgnas.execution.runtime.shape import Shape
from swiftgnas.ir.registry import RegistryData


class RuntimeDomain(Protocol):
    name: str

    def register_factories(self) -> None: ...

    def validate_registry(self, registry: RegistryData) -> None: ...

    def infer_output_shape(
        self, op_name: str, params: Mapping[str, Any], input_shape: Shape, registry: RegistryData
    ) -> Shape: ...

    def build_merge(self, merge_type: str, input_shapes: list[Shape]) -> tuple[nn.Module, Shape]: ...

    def build_task_head(self, output_shape: Shape, num_classes: int, task: str = "classification") -> nn.Module: ...

    def representative_dim(self, shape: Shape) -> int: ...
