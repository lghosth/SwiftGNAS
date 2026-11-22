from __future__ import annotations
from collections.abc import Sequence
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from .streaming_gat_eval import _positive, streaming_gat_eval


def _check(layer: nn.Module, x: torch.Tensor, edge: torch.Tensor, edge_chunk: int, node_chunk: int):
    _positive(edge_chunk, "edge_chunk")
    _positive(node_chunk, "node_chunk")
    if layer.training:
        raise ValueError("eval mode required")
    if x.ndim != 2 or not len(x) or x.device.type != "cpu" or (x.dtype != torch.float32) or (x.layout != torch.strided):
        raise ValueError("nonempty CPU FP32 matrix required")
    if (
        edge.ndim != 2
        or edge.shape[0] != 2
        or edge.device.type != "cpu"
        or (edge.dtype != torch.long)
        or (edge.layout != torch.strided)
    ):
        raise ValueError("CPU int64 COO required")
    if edge.numel() and (int(edge.min()) < 0 or int(edge.max()) >= len(x)):
        raise ValueError("edge endpoint outside graph")
    for p in layer.parameters():
        if p.device.type != "cpu" or p.dtype != torch.float32 or (not bool(torch.isfinite(p).all())):
            raise ValueError("finite CPU FP32 parameters required")
    _finite(x, node_chunk)


def _finite(x, node_chunk):
    for start in range(0, len(x), node_chunk):
        if not bool(torch.isfinite(x[start : start + node_chunk]).all()):
            raise ValueError("nonfinite features/output")


@torch.no_grad()
def streaming_gcn_eval(layer: GCNConv, x: torch.Tensor, edge: torch.Tensor, *, edge_chunk: int, node_chunk: int):
    _check(layer, x, edge, edge_chunk, node_chunk)
    if (
        type(layer) is not GCNConv
        or layer.cached
        or (not layer.normalize)
        or (not layer.add_self_loops)
        or layer.improved
        or (layer.flow != "source_to_target")
        or (layer.aggr != "add")
    ):
        raise ValueError("unsupported GCN configuration")
    with torch.autocast("cpu", enabled=False):
        normalized_edge, weight = gcn_norm(
            edge, num_nodes=len(x), improved=False, add_self_loops=True, flow=layer.flow, dtype=x.dtype
        )
        projected = x.new_empty((len(x), layer.out_channels))
        for start in range(0, len(x), node_chunk):
            projected[start : start + node_chunk] = layer.lin(x[start : start + node_chunk])
        out = torch.zeros_like(projected)
        for start in range(0, normalized_edge.shape[1], edge_chunk):
            src, dst = normalized_edge[:, start : start + edge_chunk]
            message = projected[src] * weight[start : start + edge_chunk, None]
            out.index_add_(0, dst, message)
            del message
        if layer.bias is not None:
            out.add_(layer.bias)
    _finite(out, node_chunk)
    return out


@torch.no_grad()
def streaming_sage_eval(
    layer: SAGEConv,
    x: torch.Tensor,
    edge: torch.Tensor,
    *,
    edge_chunk: int,
    node_chunk: int,
    feature_chunk: int,
    sage_type: type[SAGEConv] = SAGEConv,
):
    _check(layer, x, edge, edge_chunk, node_chunk)
    _positive(feature_chunk, "feature_chunk")
    if (
        type(layer) not in (SAGEConv, sage_type)
        or not issubclass(sage_type, SAGEConv)
        or layer.aggr != "mean"
        or layer.normalize
        or layer.project
        or (not layer.root_weight)
        or (layer.flow != "source_to_target")
    ):
        raise ValueError("unsupported SAGE configuration")
    with torch.autocast("cpu", enabled=False):
        n = len(x)
        degree = torch.bincount(edge[1], minlength=n)
        if int(degree.max()) > 2**24:
            raise ValueError("degree exceeds exact FP32 counting range")
        denominator = degree.clamp_min(1).to(torch.float32)
        out = x.new_zeros((n, layer.out_channels))
        for lo in range(0, x.shape[1], feature_chunk):
            hi = min(x.shape[1], lo + feature_chunk)
            aggregate = x.new_zeros((n, hi - lo))
            for start in range(0, edge.shape[1], edge_chunk):
                src, dst = edge[:, start : start + edge_chunk]
                message = x[src, lo:hi]
                aggregate.index_add_(0, dst, message)
                del message
            aggregate.div_(denominator[:, None])
            for start in range(0, n, node_chunk):
                out[start : start + node_chunk].add_(
                    F.linear(aggregate[start : start + node_chunk], layer.lin_l.weight[:, lo:hi])
                )
            del aggregate
        for start in range(0, n, node_chunk):
            block = out[start : start + node_chunk]
            if layer.lin_l.bias is not None:
                block.add_(layer.lin_l.bias)
            block.add_(layer.lin_r(x[start : start + node_chunk]))
    _finite(out, node_chunk)
    return out


_ACTIVATIONS = {
    "relu": F.relu,
    "elu": F.elu,
    "leaky_relu": F.leaky_relu,
    "relu6": F.relu6,
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "softplus": F.softplus,
    "none": lambda x: x,
}


@torch.no_grad()
def streaming_chain_eval(
    layers: Sequence[nn.Module],
    activations: Sequence[str],
    head: nn.Linear,
    x: torch.Tensor,
    edge: torch.Tensor,
    *,
    edge_chunk: int,
    node_chunk: int,
    feature_chunk: int,
    sage_type: type[SAGEConv] = SAGEConv,
) -> torch.Tensor:
    _positive(feature_chunk, "feature_chunk")
    if len(layers) != 2 or len(activations) != 2 or any((a not in _ACTIVATIONS for a in activations)):
        raise ValueError("requires a two-layer common-space chain with known activations")
    if not issubclass(sage_type, SAGEConv):
        raise ValueError("invalid reviewed SAGE type")
    if any((type(layer) not in (GCNConv, SAGEConv, GATConv, sage_type) for layer in layers)):
        raise ValueError("unsupported layer type; no automatic subclass rewriting")
    if type(head) is not nn.Linear:
        raise ValueError("vanilla Linear head required")
    for layer in (*layers, head):
        _check(layer, x, edge, edge_chunk, node_chunk)
    value = x
    with torch.autocast("cpu", enabled=False):
        for layer, activation in zip(layers, activations, strict=True):
            if type(layer) is GATConv:
                new = streaming_gat_eval(layer, value, edge, edge_chunk=edge_chunk, node_chunk=node_chunk)
            elif type(layer) is GCNConv:
                new = streaming_gcn_eval(layer, value, edge, edge_chunk=edge_chunk, node_chunk=node_chunk)
            elif isinstance(layer, SAGEConv):
                new = streaming_sage_eval(
                    layer,
                    value,
                    edge,
                    edge_chunk=edge_chunk,
                    node_chunk=node_chunk,
                    feature_chunk=feature_chunk,
                    sage_type=sage_type,
                )
            else:
                raise ValueError("unsupported layer type")
            value = new
            del new
            for start in range(0, len(value), node_chunk):
                value[start : start + node_chunk].copy_(_ACTIVATIONS[activation](value[start : start + node_chunk]))
        logits = x.new_empty((len(x), head.out_features))
        for start in range(0, len(x), node_chunk):
            logits[start : start + node_chunk] = head(value[start : start + node_chunk])
    _finite(logits, node_chunk)
    return logits
