from __future__ import annotations
from collections.abc import Mapping
from typing import Any
import torch
import torch.nn as nn
from swiftgnas.execution.runtime.node_op import (
    ConstantModule,
    CosineProjection,
    NodeRuntimeSpec,
    assert_registry_runtime_support,
    register_op_factory_once,
)
from swiftgnas.execution.runtime.regularization import FeatureDropout
from swiftgnas.execution.runtime.shape import Shape, feature_dim
from swiftgnas.execution.runtime.task_head import NodeClassificationHead
from swiftgnas.ir.registry import RegistryData


class ActivationModule(nn.Module):
    def __init__(self, activation_type: str, params: dict[str, Any]):
        super().__init__()
        self.activation_type = activation_type
        self.params = params

    def forward(self, x):
        if self.activation_type == "none":
            return x
        if self.activation_type == "relu":
            return nn.functional.relu(x)
        if self.activation_type == "elu":
            return nn.functional.elu(x, alpha=float(self.params.get("alpha", 1.0)))
        if self.activation_type == "leaky_relu":
            return nn.functional.leaky_relu(x, negative_slope=float(self.params.get("negative_slope", 0.01)))
        if self.activation_type == "relu6":
            return nn.functional.relu6(x)
        if self.activation_type == "sigmoid":
            return x.sigmoid()
        if self.activation_type == "tanh":
            return x.tanh()
        if self.activation_type == "softplus":
            return nn.functional.softplus(x)
        raise ValueError(f"unsupported activation: {self.activation_type}")


class ConcatMerge(nn.Module):
    def forward(self, inputs):
        return torch.cat(inputs, dim=-1)


class SumMerge(nn.Module):
    def forward(self, inputs):
        result = inputs[0]
        for tensor in inputs[1:]:
            result = result + tensor
        return result


class ProjectAndSum(nn.Module):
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


class GNNRuntimeDomain:
    name = "gnn"

    def register_factories(self) -> None:
        register_op_factory_once(self.name, "linear", _factory_linear)
        register_op_factory_once(self.name, "gene-linear", _factory_gene_linear)
        register_op_factory_once(self.name, "cos", _factory_cos)
        register_op_factory_once(self.name, "const", _factory_const)
        register_op_factory_once(self.name, "gcn", _factory_gcn)
        register_op_factory_once(self.name, "gat", _factory_gat_like)
        register_op_factory_once(self.name, "sym-gat", _factory_gat_like)
        register_op_factory_once(self.name, "transformer-conv", _factory_transformer_conv)
        register_op_factory_once(self.name, "sage", _factory_sage)
        register_op_factory_once(self.name, "gin", _factory_gin)
        register_op_factory_once(self.name, "cheb", _factory_cheb)
        register_op_factory_once(self.name, "appnp", _factory_appnp)
        register_op_factory_once(self.name, "gcn2", _factory_gcn2)
        register_op_factory_once(self.name, "skip", _factory_skip)
        register_op_factory_once(self.name, "dropout", _factory_dropout)
        for activation in ("relu", "elu", "leaky_relu", "relu6", "sigmoid", "tanh", "softplus", "none"):
            register_op_factory_once(
                self.name,
                activation,
                lambda spec, input_shape, output_shape, act=activation: ActivationModule(act, dict(spec.params)),
            )

    def validate_registry(self, registry: RegistryData) -> None:
        assert_registry_runtime_support(registry, self.name)

    def infer_output_shape(
        self, op_name: str, params: Mapping[str, Any], input_shape: Shape, registry: RegistryData
    ) -> Shape:
        op_def = registry.get_by_name(op_name, domain=self.name)
        if op_def.io_signature.get("output") != "node_feat":
            raise ValueError(f"operator {op_name} output type must be node_feat")
        if "hidden_dims" not in op_def.params:
            return input_shape
        hidden_dims = params.get("hidden_dims")
        if hidden_dims is None:
            hidden_dims = op_def.params["hidden_dims"].default
        if isinstance(hidden_dims, list):
            requested = int(hidden_dims[0]) if hidden_dims else feature_dim(input_shape)
        else:
            requested = int(hidden_dims)
        return (_actual_gnn_output_dim(op_name, params, requested),)

    def build_merge(self, merge_type: str, input_shapes: list[Shape]) -> tuple[nn.Module, Shape]:
        input_dims = [feature_dim(shape) for shape in input_shapes]
        if merge_type == "concat":
            return (ConcatMerge(), (sum(input_dims),))
        if merge_type == "sum":
            if len(set(input_dims)) > 1:
                target_dim = max(input_dims)
                return (ProjectAndSum(input_dims, target_dim), (target_dim,))
            return (SumMerge(), (input_dims[0],))
        raise ValueError(f"unsupported merge type for gnn domain: {merge_type}")

    def build_task_head(self, output_shape: Shape, num_classes: int, task: str = "classification") -> nn.Module:
        if task != "classification":
            raise ValueError(f"unsupported gnn task: {task}")
        return NodeClassificationHead(feature_dim(output_shape), num_classes)

    def representative_dim(self, shape: Shape) -> int:
        return feature_dim(shape)


def _factory_dropout(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    if spec.params.get("frozen_prefix_mode", "eval") != "eval":
        raise ValueError("GNN dropout only supports frozen_prefix_mode='eval'")
    return FeatureDropout(p=spec.params.get("p", 0.0))


def _factory_linear(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    return nn.Linear(feature_dim(input_shape), feature_dim(output_shape), bias=bool(spec.params.get("bias", True)))


def _factory_gene_linear(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    return nn.Linear(feature_dim(input_shape), feature_dim(output_shape))


def _factory_cos(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    return CosineProjection(
        feature_dim(input_shape),
        feature_dim(output_shape),
        dim=int(spec.params.get("dim", 1)),
        eps=float(spec.params.get("eps", 1e-08)),
    )


def _factory_const(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    return ConstantModule(feature_dim(output_shape), value=float(spec.params.get("value", 0.0)))


def _factory_gcn(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    try:
        from torch_geometric.nn import GCNConv
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("gcn runtime requires torch_geometric") from exc
    return GCNConv(
        feature_dim(input_shape), feature_dim(output_shape), normalize=bool(spec.params.get("normalize", True))
    )


def _factory_gat_like(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    try:
        from torch_geometric.nn import GATConv
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(f"{spec.op_name} runtime requires torch_geometric") from exc
    num_heads = int(spec.params.get("num_heads", 1))
    concat = bool(spec.params.get("concat", True))
    dropout = float(spec.params.get("dropout", 0.0))
    out_features = feature_dim(output_shape)
    head_out_features = max(1, out_features // num_heads) if concat else out_features
    return GATConv(feature_dim(input_shape), head_out_features, heads=num_heads, concat=concat, dropout=dropout)


def _factory_transformer_conv(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    try:
        from torch_geometric.nn import TransformerConv
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("transformer-conv runtime requires torch_geometric") from exc
    num_heads = int(spec.params.get("num_heads", 1))
    concat = bool(spec.params.get("concat", True))
    dropout = float(spec.params.get("dropout", 0.0))
    root_weight = bool(spec.params.get("root_weight", True))
    out_features = feature_dim(output_shape)
    head_out_features = max(1, out_features // num_heads) if concat else out_features
    return TransformerConv(
        feature_dim(input_shape),
        head_out_features,
        heads=num_heads,
        concat=concat,
        dropout=dropout,
        root_weight=root_weight,
    )


def _factory_sage(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    try:
        from torch_geometric.nn import SAGEConv
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("sage runtime requires torch_geometric") from exc
    return SAGEConv(feature_dim(input_shape), feature_dim(output_shape))


def _factory_gin(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    try:
        from torch_geometric.nn import GINConv
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("gin runtime requires torch_geometric") from exc
    in_dim = feature_dim(input_shape)
    out_dim = feature_dim(output_shape)
    mlp = nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))
    return GINConv(mlp)


def _factory_cheb(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    try:
        from torch_geometric.nn import ChebConv
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("cheb runtime requires torch_geometric") from exc
    K = int(spec.params.get("K", 2))
    return ChebConv(feature_dim(input_shape), feature_dim(output_shape), K=K)


def _factory_appnp(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    try:
        from torch_geometric.nn import APPNP as PyGAPPNP
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("appnp runtime requires torch_geometric") from exc
    K = int(spec.params.get("K", 10))
    alpha = float(spec.params.get("alpha", 0.1))
    return PyGAPPNP(K=K, alpha=alpha)


def _factory_gcn2(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    try:
        from torch_geometric.nn import GCN2Conv
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("gcn2 runtime requires torch_geometric") from exc
    channels = feature_dim(output_shape)
    alpha = float(spec.params.get("alpha", 0.1))
    theta = float(spec.params.get("theta", 0.5))
    layer = int(spec.params.get("layer", 0))
    layer = max(1, layer)

    class GCN2Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = GCN2Conv(channels, alpha=alpha, theta=theta, layer=layer)

        def forward(self, x, edge_index):
            return self.conv(x, x, edge_index)

    return GCN2Wrapper()


def _factory_skip(spec: NodeRuntimeSpec, input_shape: Shape, output_shape: Shape) -> nn.Module:
    return nn.Identity()


def _actual_gnn_output_dim(op_name: str, params: Mapping[str, Any], requested_dim: int) -> int:
    if op_name in {"gat", "sym-gat", "transformer-conv"} and params.get("concat", True):
        num_heads = int(params.get("num_heads", 1))
        head_out = max(1, requested_dim // num_heads)
        return head_out * num_heads
    return requested_dim
