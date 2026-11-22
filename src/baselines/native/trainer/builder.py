from __future__ import annotations
from typing import Any, Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from baselines.native.baseline.pipegcn.components.v2_common_space import (
    LOCKED_GAT_PARAMS,
    LOCKED_GCN_PARAMS,
    LOCKED_SAGE_PARAMS,
    CommonSpaceError,
    validate_arch_spec,
    effective_output_dim,
)

_ACTIVATION_FNS = {
    "relu": F.relu,
    "elu": F.elu,
    "leaky_relu": F.leaky_relu,
    "relu6": F.relu6,
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "softplus": F.softplus,
    "none": lambda x: x,
}


def _activation_fn(name: str):
    try:
        return _ACTIVATION_FNS[name]
    except KeyError:
        raise CommonSpaceError(f"未知 activation: {name!r}（共同空间仅 {sorted(_ACTIVATION_FNS)}）") from None


def _make_layer(encoding: str, in_dim: int, out_dim: int, num_heads: int = 1) -> nn.Module:
    if encoding == "gcn":
        from torch_geometric.nn import GCNConv

        return GCNConv(in_dim, out_dim, **LOCKED_GCN_PARAMS)
    if encoding == "gat":
        from torch_geometric.nn import GATConv

        params = dict(LOCKED_GAT_PARAMS)
        params["heads"] = int(num_heads)
        return GATConv(in_dim, max(1, out_dim // int(num_heads)), **params)
    if encoding == "sage":
        return _SageLayer(in_dim, out_dim)
    raise CommonSpaceError(f"未知 encoding: {encoding!r}（共同空间仅 {{gcn, gat, sage}}，无别名回退）")


class _SageLayer(SAGEConv):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__(in_dim, out_dim, **LOCKED_SAGE_PARAMS)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if isinstance(edge_index, torch.Tensor) and edge_index.layout == torch.strided:
            if edge_index.ndim != 2 or edge_index.size(0) != 2:
                raise CommonSpaceError(f"sage requires edge_index with shape [2, E], got {tuple(edge_index.shape)}")
            try:
                from torch_sparse import SparseTensor
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "sage fused execution requires torch_sparse (U-side alignment, 0924E)"
                ) from exc
            num_nodes = int(x.size(0))
            edge_index = SparseTensor(row=edge_index[1], col=edge_index[0], sparse_sizes=(num_nodes, num_nodes))
        return super().forward(x, edge_index)


class CommonGNNModel(nn.Module):
    def __init__(self, normalized_spec: Dict[str, Any], input_dim: int, num_classes: int, hidden_dropout: float = 0.5):
        super().__init__()
        layers = normalized_spec["layers"]
        self.spec = normalized_spec
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden1 = effective_output_dim(layers[0], schema_version=normalized_spec.get("schema"))
        self.hidden2 = effective_output_dim(layers[1], schema_version=normalized_spec.get("schema"))
        if not 0.0 <= float(hidden_dropout) < 1.0:
            raise CommonSpaceError(f"hidden_dropout 必须在 [0,1)，得到 {hidden_dropout}")
        self.hidden_dropout = float(hidden_dropout)
        self.layer1 = _make_layer(layers[0]["encoding"], self.input_dim, self.hidden1, layers[0].get("num_heads", 1))
        self.layer2 = _make_layer(layers[1]["encoding"], self.hidden1, self.hidden2, layers[1].get("num_heads", 1))
        self.head = nn.Linear(self.hidden2, self.num_classes, bias=True)
        self.activation1 = _activation_fn(layers[0]["activation"])
        self.activation2 = _activation_fn(layers[1]["activation"])

    def encode_layer1(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.activation1(self.layer1(x, edge_index))

    def decode_layer2(self, h1: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.dropout(h1, p=self.hidden_dropout, training=self.training)
        z = self.activation2(self.layer2(h, edge_index))
        z = F.dropout(z, p=self.hidden_dropout, training=self.training)
        return self.head(z)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.decode_layer2(self.encode_layer1(x, edge_index), edge_index)

    @property
    def layers(self) -> tuple:
        return (self.layer1, self.layer2)

    @property
    def activations(self) -> tuple:
        return (self.activation1, self.activation2)

    def state_dict_neutral(self) -> Dict[str, torch.Tensor]:
        return {key: value.detach().cpu().clone() for key, value in self.state_dict().items()}

    def load_state_dict_neutral(self, neutral: Dict[str, torch.Tensor]) -> None:
        self.load_state_dict(neutral, strict=True)


class ModelBuilder:
    @staticmethod
    def build_model(
        arch_spec: Dict[str, Any], input_dim: int, output_dim: int, config: Optional[Dict[str, Any]] = None
    ) -> CommonGNNModel:
        config = config or {}
        normalized = validate_arch_spec(arch_spec)
        if int(input_dim) <= 0 or int(output_dim) < 2:
            raise CommonSpaceError(f"input_dim/output_dim 非法: {input_dim}/{output_dim}")
        hidden_dropout = config.get("hidden_dropout", config.get("dropout", 0.5))
        return CommonGNNModel(normalized, input_dim, output_dim, hidden_dropout=hidden_dropout)
