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
from swiftgnas.execution.runtime.shape import Shape, ensure_shape_arity, feature_dim
from swiftgnas.ir.registry import RegistryData


class DNNActivation(nn.Module):
    def __init__(self, activation_type: str):
        super().__init__()
        self.activation_type = activation_type

    def forward(self, x):
        if self.activation_type == "relu":
            return F.relu(x)
        if self.activation_type == "gelu":
            return F.gelu(x)
        if self.activation_type == "tanh":
            return x.tanh()
        if self.activation_type == "sigmoid":
            return x.sigmoid()
        raise ValueError(f"unsupported dnn activation: {self.activation_type}")


class DNNConcatMerge(nn.Module):
    def forward(self, inputs):
        import torch

        return torch.cat(inputs, dim=-1)


class DNNSumMerge(nn.Module):
    def forward(self, inputs):
        result = inputs[0]
        for tensor in inputs[1:]:
            result = result + tensor
        return result


class DNNProjectAndSum(nn.Module):
    def __init__(self, input_dims: list[int], target_dim: int):
        super().__init__()
        self.projections = nn.ModuleList(
            [nn.Linear(dim, target_dim) if dim != target_dim else nn.Identity() for dim in input_dims]
        )

    def forward(self, inputs):
        projected = [projection(value) for projection, value in zip(self.projections, inputs)]
        result = projected[0]
        for tensor in projected[1:]:
            result = result + tensor
        return result


class DNNRuntimeDomain:
    name = "dnn"

    def register_factories(self) -> None:
        register_op_factory_once(self.name, "linear", _factory_linear)
        register_op_factory_once(self.name, "dropout", _factory_dropout)
        register_op_factory_once(self.name, "batchnorm1d", _factory_batchnorm1d)
        register_op_factory_once(self.name, "layernorm", _factory_layernorm)
        register_op_factory_once(self.name, "identity", lambda spec, input_shape, output_shape: nn.Identity())
        for activation in ("relu", "gelu", "tanh", "sigmoid"):
            register_op_factory_once(
                self.name, activation, lambda spec, input_shape, output_shape, act=activation: DNNActivation(act)
            )

    def validate_registry(self, registry: RegistryData) -> None:
        assert_registry_runtime_support(registry, self.name)

    def infer_output_shape(
        self, op_name: str, params: Mapping[str, Any], input_shape: Shape, registry: RegistryData
    ) -> Shape:
        input_shape = _ensure_vector(input_shape)
        op_def = registry.get_by_name(op_name, domain=self.name)
        if op_def.io_signature.get("output") != "sample_feat":
            raise ValueError(f"operator {op_name} output type must be sample_feat")
        if op_name == "linear" and params.get("out_features") is not None:
            return (int(params["out_features"]),)
        return input_shape

    def build_merge(self, merge_type: str, input_shapes: list[Shape]) -> tuple[nn.Module, Shape]:
        input_shapes = [_ensure_vector(shape) for shape in input_shapes]
        input_dims = [feature_dim(shape) for shape in input_shapes]
        if merge_type == "concat":
            return (DNNConcatMerge(), (sum(input_dims),))
        if merge_type == "sum":
            if len(set(input_dims)) > 1:
                target_dim = max(input_dims)
                return (DNNProjectAndSum(input_dims, target_dim), (target_dim,))
            return (DNNSumMerge(), (input_dims[0],))
        raise ValueError(f"unsupported merge type for dnn domain: {merge_type}")

    def build_task_head(self, output_shape: Shape, num_classes: int, task: str = "classification") -> nn.Module:
        if task != "classification":
            raise ValueError(f"unsupported dnn task: {task}")
        return nn.Linear(feature_dim(_ensure_vector(output_shape)), num_classes)

    def representative_dim(self, shape: Shape) -> int:
        return feature_dim(shape)


def _factory_linear(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    return nn.Linear(feature_dim(input_shape), feature_dim(output_shape), bias=bool(spec.params.get("bias", True)))


def _factory_dropout(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    return nn.Dropout(p=float(spec.params.get("p", 0.1)))


def _factory_batchnorm1d(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    return nn.BatchNorm1d(feature_dim(input_shape))


def _factory_layernorm(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    return nn.LayerNorm(feature_dim(input_shape))


def _ensure_vector(shape: Shape) -> Shape:
    return ensure_shape_arity(shape, 1, domain="dnn")
