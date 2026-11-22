from __future__ import annotations
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "swiftgnas.execution.runtime requires torch. Install the runtime environment before using it."
    ) from exc
from swiftgnas.execution.runtime.shape import Shape
from swiftgnas.ir.registry import RegistryData

OpFactory = Callable[["NodeRuntimeSpec", Shape, Shape], nn.Module]
_OP_FACTORIES: dict[tuple[str, str], OpFactory] = {}
_FUSED_SPARSE_GNN_OPS = frozenset({"sage", "gin"})


@dataclass(frozen=True, slots=True)
class NodeRuntimeSpec:
    id: str
    op_name: str
    params: Mapping[str, Any]


def register_op_factory(domain: str, name: str, factory: OpFactory) -> None:
    key = (domain, name)
    if key in _OP_FACTORIES:
        raise ValueError(f"duplicate runtime factory for domain/operator: {key}")
    _OP_FACTORIES[key] = factory


def register_op_factory_once(domain: str, name: str, factory: OpFactory) -> None:
    if (domain, name) not in _OP_FACTORIES:
        _OP_FACTORIES[domain, name] = factory


def has_op_factory(domain: str, name: str) -> bool:
    return (domain, name) in _OP_FACTORIES


def get_op_factory(domain: str, name: str) -> OpFactory:
    key = (domain, name)
    try:
        return _OP_FACTORIES[key]
    except KeyError as exc:
        raise ValueError(f"runtime factory is not registered for domain/operator: {key}") from exc


def assert_registry_runtime_support(registry: RegistryData, domain: str = "gnn") -> None:
    missing = [op.name for op in registry.get_by_domain(domain) if (domain, op.name) not in _OP_FACTORIES]
    if missing:
        raise ValueError(f"registry contains operators without runtime factories for domain {domain}: {missing}")


class CosineProjection(nn.Module):
    def __init__(self, in_features: int, out_features: int, dim: int = 1, eps: float = 1e-08):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.dim = dim
        self.eps = eps

    def forward(self, x):
        norm_dim = self.dim if -x.dim() <= self.dim < x.dim() else -1
        x_norm = F.normalize(x, p=2, dim=norm_dim, eps=self.eps)
        w_norm = F.normalize(self.weight, p=2, dim=1, eps=self.eps)
        return x_norm @ w_norm.t()


class ConstantModule(nn.Module):
    def __init__(self, out_features: int, value: float = 0.0):
        super().__init__()
        self.out_features = out_features
        self.value = value

    def forward(self, x):
        return torch.full((x.size(0), self.out_features), self.value, dtype=x.dtype, device=x.device)


class RuntimeNodeOp(nn.Module):
    def __init__(
        self, spec: NodeRuntimeSpec, domain: str, input_shape: Shape, output_shape: Shape, registry: RegistryData
    ):
        super().__init__()
        self.spec = spec
        self.domain = domain
        self.op_def = registry.get_by_name(spec.op_name, domain=domain)
        self.runtime_inputs = dict(self.op_def.io_signature.get("runtime_inputs") or {})
        self.op = get_op_factory(domain, spec.op_name)(spec, input_shape, output_shape)
        self._fused_sparse_cache_key: tuple[Any, ...] | None = None
        self._fused_sparse_adj_t: Any | None = None

    def _fused_sparse_edge_input(self, x: torch.Tensor, edge_index: Any) -> Any:
        if self.domain != "gnn" or self.spec.op_name not in _FUSED_SPARSE_GNN_OPS:
            return edge_index
        if not isinstance(edge_index, torch.Tensor) or edge_index.layout != torch.strided:
            return edge_index
        if edge_index.ndim != 2 or edge_index.size(0) != 2:
            raise ValueError(
                f"operator {self.spec.op_name} requires edge_index with shape [2, E], got {tuple(edge_index.shape)}"
            )
        if edge_index.dtype != torch.long:
            raise ValueError(f"operator {self.spec.op_name} requires torch.long edge_index")
        if edge_index.device != x.device:
            raise ValueError(
                f"operator {self.spec.op_name} requires edge_index and x on the same device, got {edge_index.device} and {x.device}"
            )
        num_nodes = int(x.size(0))
        cache_key = (
            id(edge_index),
            edge_index.data_ptr(),
            edge_index._version,
            tuple(edge_index.shape),
            edge_index.device.type,
            edge_index.device.index,
            num_nodes,
        )
        if cache_key == self._fused_sparse_cache_key:
            return self._fused_sparse_adj_t
        try:
            from torch_sparse import SparseTensor
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                f"operator {self.spec.op_name} fused full-graph execution requires torch_sparse"
            ) from exc
        adj_t = SparseTensor(row=edge_index[1], col=edge_index[0], sparse_sizes=(num_nodes, num_nodes))
        self._fused_sparse_cache_key = cache_key
        self._fused_sparse_adj_t = adj_t
        return adj_t

    def forward(self, x, **runtime_context):
        inputs = {}
        for name in self.runtime_inputs:
            if name not in runtime_context or runtime_context[name] is None:
                raise ValueError(f"operator {self.spec.op_name} requires runtime input {name}")
            value = runtime_context[name]
            if name == "edge_index":
                value = self._fused_sparse_edge_input(x, value)
            inputs[name] = value
        return self.op(x, **inputs) if inputs else self.op(x)
