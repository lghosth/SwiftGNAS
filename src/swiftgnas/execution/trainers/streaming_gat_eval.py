from __future__ import annotations
from collections.abc import Iterator
from typing import cast
import torch
from torch.nn import functional as F
from torch_geometric.nn import GATConv


def _positive(value: int, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def planned_tensor_bytes(
    n: int, edges: int, input_dim: int, heads: int, channels: int, *, edge_chunk: int, node_chunk: int
) -> dict[str, int]:
    for name, value in locals().copy().items():
        if name == "edges" and type(value) is int and (value == 0):
            continue
        _positive(value, name)
    e = min(edge_chunk, max(edges, n))
    buffers = {
        "input": 4 * n * input_dim,
        "edge_index": 16 * edges,
        "output": 4 * n * heads * channels,
        "one_projected_head": 4 * n * channels,
        "node_attention_and_softmax": 16 * n,
        "node_projection_block": 4 * min(n, node_chunk) * channels,
        "edge_temporaries_reserve": e * (64 + 16 * channels),
    }
    return {**buffers, "planned_bytes": sum(buffers.values())}


def _edges(
    edge_index: torch.Tensor, n: int, chunk: int, self_loops: bool
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    for start in range(0, edge_index.shape[1], chunk):
        src, dst = edge_index[:, start : start + chunk]
        if self_loops:
            keep = src != dst
            src, dst = (src[keep], dst[keep])
        if src.numel():
            yield (src, dst)
    if self_loops:
        for start in range(0, n, chunk):
            nodes = torch.arange(start, min(n, start + chunk), device="cpu", dtype=torch.long)
            yield (nodes, nodes)


@torch.no_grad()
def streaming_gat_eval(
    conv: GATConv,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    *,
    edge_chunk: int,
    node_chunk: int,
    stats: dict[str, int] | None = None,
) -> torch.Tensor:
    edge_chunk = _positive(edge_chunk, "edge_chunk")
    node_chunk = _positive(node_chunk, "node_chunk")
    if type(conv) is not GATConv or conv.training:
        raise ValueError("requires an eval-mode vanilla GATConv")
    if (
        conv.edge_dim is not None
        or getattr(cast(object, conv), "res", None) is not None
        or (not conv.concat)
        or (conv.flow != "source_to_target")
        or (conv.lin is None)
        or (getattr(cast(object, conv.lin), "bias", None) is not None)
        or (conv.aggr != "add")
    ):
        raise ValueError("unsupported GAT configuration")
    if (
        x.ndim != 2
        or x.shape[0] == 0
        or x.layout != torch.strided
        or (x.device.type != "cpu")
        or (x.dtype != torch.float32)
    ):
        raise ValueError("requires nonempty CPU FP32 node features")
    if (
        edge_index.ndim != 2
        or edge_index.shape[0] != 2
        or edge_index.dtype != torch.long
        or (edge_index.layout != torch.strided)
        or (edge_index.device.type != "cpu")
    ):
        raise ValueError("requires CPU int64 COO edge_index")
    n, d = x.shape
    if edge_index.numel() and (int(edge_index.min()) < 0 or int(edge_index.max()) >= n):
        raise ValueError("edge endpoint outside node range")
    if d != conv.lin.weight.shape[1]:
        raise ValueError("input width mismatch")
    if any(
        (
            p.device.type != "cpu" or p.dtype != torch.float32 or (not bool(torch.isfinite(p).all()))
            for p in conv.parameters()
        )
    ):
        raise ValueError("requires finite CPU FP32 parameters")
    for start in range(0, n, node_chunk):
        if not bool(torch.isfinite(x[start : start + node_chunk]).all()):
            raise ValueError("nonfinite input features")
    observation = {
        "max_edge_chunk": 0,
        "max_message_elements": 0,
        "edge_visits": 0,
        "heads": conv.heads,
        "nodes": n,
        "max_projection_rows": min(node_chunk, n),
    }

    def chunks():
        for src, dst in _edges(edge_index, n, edge_chunk, conv.add_self_loops):
            size = src.numel()
            observation["max_edge_chunk"] = max(observation["max_edge_chunk"], size)
            observation["edge_visits"] += size
            yield (src, dst)

    with torch.autocast(device_type="cpu", enabled=False):
        c = conv.out_channels
        output = torch.empty((n, conv.heads * c), dtype=torch.float32, device="cpu")
        for head in range(conv.heads):
            projected = torch.empty((n, c), dtype=torch.float32, device="cpu")
            weight = conv.lin.weight[head * c : (head + 1) * c]
            for start in range(0, n, node_chunk):
                projected[start : start + node_chunk] = F.linear(x[start : start + node_chunk], weight)
            a_src = torch.mv(projected, conv.att_src[0, head])
            a_dst = torch.mv(projected, conv.att_dst[0, head])
            if not bool(torch.isfinite(a_src).all() and torch.isfinite(a_dst).all()):
                raise ValueError("nonfinite projected attention")
            maximum = torch.full((n,), -torch.inf, dtype=torch.float32, device="cpu")
            for src, dst in chunks():
                score = F.leaky_relu(a_src[src] + a_dst[dst], conv.negative_slope)
                maximum.scatter_reduce_(0, dst, score, reduce="amax", include_self=True)
            denominator = torch.zeros(n, dtype=torch.float32, device="cpu")
            for src, dst in chunks():
                score = F.leaky_relu(a_src[src] + a_dst[dst], conv.negative_slope)
                denominator.index_add_(0, dst, (score - maximum[dst]).exp())
            target = output[:, head * c : (head + 1) * c]
            target.zero_()
            for src, dst in chunks():
                score = F.leaky_relu(a_src[src] + a_dst[dst], conv.negative_slope)
                alpha = (score - maximum[dst]).exp() / (denominator[dst] + 1e-16)
                message = projected[src] * alpha[:, None]
                observation["max_message_elements"] = max(observation["max_message_elements"], message.numel())
                target.index_add_(0, dst, message)
                del message
            if conv.bias is not None:
                target.add_(conv.bias[head * c : (head + 1) * c])
            del projected, a_src, a_dst, maximum, denominator, target
    for start in range(0, n, node_chunk):
        if not bool(torch.isfinite(output[start : start + node_chunk]).all()):
            raise ValueError("nonfinite GAT output")
    if stats is not None:
        stats.update(observation)
    return output
