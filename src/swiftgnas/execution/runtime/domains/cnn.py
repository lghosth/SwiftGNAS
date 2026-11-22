from __future__ import annotations
from collections.abc import Mapping
from typing import Any
import torch.nn as nn
import torch.nn.functional as F
from swiftgnas.execution.runtime.node_op import (
    NodeRuntimeSpec,
    assert_registry_runtime_support,
    register_op_factory_once,
)
from swiftgnas.execution.runtime.shape import Shape, channel_dim, ensure_shape_arity, spatial_dims
from swiftgnas.ir.registry import RegistryData


class CNNActivation(nn.Module):
    def __init__(self, activation_type: str):
        super().__init__()
        self.activation_type = activation_type

    def forward(self, x):
        if self.activation_type == "relu":
            return F.relu(x)
        if self.activation_type == "gelu":
            return F.gelu(x)
        raise ValueError(f"unsupported cnn activation: {self.activation_type}")


class CNNConcatMerge(nn.Module):
    def forward(self, inputs):
        import torch

        return torch.cat(inputs, dim=1)


class CNNSumMerge(nn.Module):
    def forward(self, inputs):
        result = inputs[0]
        for tensor in inputs[1:]:
            result = result + tensor
        return result


class CNNProjectAndSum(nn.Module):
    def __init__(self, input_channels: list[int], target_channels: int):
        super().__init__()
        self.projections = nn.ModuleList(
            [
                nn.Conv2d(channels, target_channels, kernel_size=1) if channels != target_channels else nn.Identity()
                for channels in input_channels
            ]
        )

    def forward(self, inputs):
        projected = [projection(value) for projection, value in zip(self.projections, inputs)]
        result = projected[0]
        for tensor in projected[1:]:
            result = result + tensor
        return result


class CNNClassificationHead(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(in_channels, num_classes)

    def forward(self, x):
        return self.classifier(self.flatten(self.pool(x)))


class CNNRuntimeDomain:
    name = "cnn"

    def register_factories(self) -> None:
        register_op_factory_once(self.name, "conv3x3", _factory_conv3x3)
        register_op_factory_once(self.name, "conv1x1", _factory_conv1x1)
        register_op_factory_once(self.name, "depthwise_conv3x3", _factory_depthwise_conv3x3)
        register_op_factory_once(self.name, "batchnorm2d", _factory_batchnorm2d)
        register_op_factory_once(self.name, "identity", lambda spec, input_shape, output_shape: nn.Identity())
        for activation in ("relu", "gelu"):
            register_op_factory_once(
                self.name, activation, lambda spec, input_shape, output_shape, act=activation: CNNActivation(act)
            )

    def validate_registry(self, registry: RegistryData) -> None:
        assert_registry_runtime_support(registry, self.name)

    def infer_output_shape(
        self, op_name: str, params: Mapping[str, Any], input_shape: Shape, registry: RegistryData
    ) -> Shape:
        input_shape = _ensure_image(input_shape)
        op_def = registry.get_by_name(op_name, domain=self.name)
        if op_def.io_signature.get("output") != "image_feat":
            raise ValueError(f"operator {op_name} output type must be image_feat")
        channels = channel_dim(input_shape)
        if op_name in {"conv3x3", "conv1x1"} and params.get("out_channels") is not None:
            channels = int(params["out_channels"])
        if op_name == "depthwise_conv3x3":
            channels = channel_dim(input_shape)
        return (channels, *spatial_dims(input_shape))

    def build_merge(self, merge_type: str, input_shapes: list[Shape]) -> tuple[nn.Module, Shape]:
        input_shapes = [_ensure_image(shape) for shape in input_shapes]
        spatial = spatial_dims(input_shapes[0])
        for shape in input_shapes[1:]:
            if spatial_dims(shape) != spatial:
                raise ValueError(f"cnn merge requires equal spatial dims, got {input_shapes}")
        channels = [channel_dim(shape) for shape in input_shapes]
        if merge_type == "concat":
            return (CNNConcatMerge(), (sum(channels), *spatial))
        if merge_type == "sum":
            if len(set(channels)) > 1:
                target_channels = max(channels)
                return (CNNProjectAndSum(channels, target_channels), (target_channels, *spatial))
            return (CNNSumMerge(), (channels[0], *spatial))
        raise ValueError(f"unsupported merge type for cnn domain: {merge_type}")

    def build_task_head(self, output_shape: Shape, num_classes: int, task: str = "classification") -> nn.Module:
        if task != "classification":
            raise ValueError(f"unsupported cnn task: {task}")
        return CNNClassificationHead(channel_dim(_ensure_image(output_shape)), num_classes)

    def representative_dim(self, shape: Shape) -> int:
        return channel_dim(shape)


def _factory_conv3x3(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    return nn.Conv2d(
        channel_dim(input_shape),
        channel_dim(output_shape),
        kernel_size=3,
        padding=1,
        bias=bool(spec.params.get("bias", True)),
    )


def _factory_conv1x1(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    return nn.Conv2d(
        channel_dim(input_shape), channel_dim(output_shape), kernel_size=1, bias=bool(spec.params.get("bias", True))
    )


def _factory_depthwise_conv3x3(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    channels = channel_dim(input_shape)
    return nn.Conv2d(
        channels, channels, kernel_size=3, padding=1, groups=channels, bias=bool(spec.params.get("bias", True))
    )


def _factory_batchnorm2d(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    return nn.BatchNorm2d(channel_dim(input_shape))


def _ensure_image(shape: Shape) -> Shape:
    return ensure_shape_arity(shape, 3, domain="cnn")
