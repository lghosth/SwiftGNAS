"""Trim sampled suffix layers and reuse aggregation of frozen prefix activations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

LAYER_TRIM_KEY = "layer_trim"
PER_LAYER_TRIM_OFF = "off"
PER_LAYER_TRIM_ON = "on"
PER_LAYER_TRIM_SHARED_AGG = "on_shared_agg"
PER_LAYER_TRIM_VALUES = (
    PER_LAYER_TRIM_OFF,
    PER_LAYER_TRIM_ON,
    PER_LAYER_TRIM_SHARED_AGG,
)
TRIMMABLE_OPS = frozenset({"gcn", "gat", "sage"})


def normalize_per_layer_trim(value: Any) -> str:
    value = "off" if value is None else value
    if value not in PER_LAYER_TRIM_VALUES:
        raise ValueError(
            f"per_layer_trim must be one of {PER_LAYER_TRIM_VALUES}, got {value!r}"
        )
    return value


def layer_trim_context(
    batch: Any, edge_index: torch.Tensor, mode: str
) -> LayerTrimContextV1 | None:
    """Per-batch context for an enabled ``per_layer_trim`` mode, else None."""

    mode = normalize_per_layer_trim(mode)
    if mode == PER_LAYER_TRIM_OFF:
        return None
    return LayerTrimContextV1.from_batch(
        batch, edge_index, shared_aggregation=mode == PER_LAYER_TRIM_SHARED_AGG
    )


def _cumulative(values: Sequence[int]) -> tuple[int, ...]:
    total, out = 0, [0]
    for value in values:
        total += int(value)
        out.append(total)
    return tuple(out)


class LayerTrimContextV1:
    """Per-batch hop bounds plus trimmed edge sets, shared by every candidate of a group."""

    __slots__ = (
        "edge_index",
        "rows",
        "edges",
        "shared_aggregation",
        "_hop_edges",
        "_gcn_full",
        "_gcn_cache",
        "_agg_cache",
    )

    def __init__(
        self,
        edge_index: torch.Tensor,
        num_sampled_nodes: Sequence[int],
        num_sampled_edges: Sequence[int],
        *,
        shared_aggregation: bool = False,
    ):
        self.edge_index = edge_index
        self.shared_aggregation = bool(shared_aggregation)
        self.rows = _cumulative(num_sampled_nodes)[1:]
        self.edges = _cumulative(num_sampled_edges)
        self._hop_edges = tuple(
            edge_index[:, : self.edges[m + 1]] for m in range(self.hops)
        )
        self._gcn_full: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        self._gcn_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        self._agg_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}

    @classmethod
    def from_batch(
        cls, batch: Any, edge_index: torch.Tensor, *, shared_aggregation: bool = False
    ) -> LayerTrimContextV1:
        return cls(
            edge_index,
            batch.num_sampled_nodes,
            batch.num_sampled_edges,
            shared_aggregation=shared_aggregation,
        )

    @property
    def hops(self) -> int:
        return len(self.edges) - 1

    @property
    def seed_rows(self) -> int:
        return self.rows[0]

    def hop_edges(self, m: int) -> torch.Tensor:
        """Edges whose destination lies in rows ``[0, N_m)``."""

        return self._hop_edges[m]

    def gcn_edges(
        self, m: int, conv: Any, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Untrimmed-subgraph GCN normalisation restricted to destinations ``< N_m``."""

        from torch_geometric.nn.conv.gcn_conv import gcn_norm

        norm_key = (bool(conv.improved), bool(conv.add_self_loops), conv.flow, dtype)
        key = (m, *norm_key)
        cached = self._gcn_cache.get(key)
        if cached is not None:
            return cached
        full = self._gcn_full.get(norm_key)
        if full is None:
            full = gcn_norm(self.edge_index, None, self.rows[-1], *norm_key)
            self._gcn_full[norm_key] = full
        index, weight = full
        keep = index[1] < self.rows[m]
        cached = (index[:, keep], weight[keep])
        self._gcn_cache[key] = cached
        return cached

    def shared_aggregate(
        self, kind: str, conv: Any, h: torch.Tensor, m: int
    ) -> torch.Tensor:
        """Once-per-batch aggregation of a frozen input onto rows ``[0, N_m)``.

        ``gcn``: ``Â_{[0,N_m),·} h`` with the untrimmed-subgraph normalisation;
        ``sage``: mean over the in-neighbours of each row (0 for isolated rows).
        Uses the conv's own ``propagate`` with the same edge representation as
        the non-sharing path (edge list for GCN, fused ``adj_t`` SpMM for SAGE).
        """

        if kind == "gcn":
            norm_key: tuple[Any, ...] = (
                bool(conv.improved),
                bool(conv.add_self_loops),
                conv.flow,
                h.dtype,
            )
        else:
            norm_key = (str(conv.aggr), conv.flow, h.dtype)
        key = (kind, m, id(h), h._version, *norm_key)
        cached = self._agg_cache.get(key)
        if cached is not None and cached[0] is h:
            return cached[1]
        rows_in, rows_out = self.rows[m + 1], self.rows[m]
        source = h[:rows_in]
        with torch.no_grad():
            if kind == "gcn":
                index, weight = self.gcn_edges(m, conv, h.dtype)
                out = conv.propagate(
                    index, x=source, edge_weight=weight, size=(rows_in, rows_out)
                )
            else:
                from torch_sparse import SparseTensor

                edges = self.hop_edges(m)
                adj_t = SparseTensor(
                    row=edges[1], col=edges[0], sparse_sizes=(rows_out, rows_in)
                )
                out = conv.propagate(adj_t, x=(source, source[:rows_out]))
        self._agg_cache[key] = (h, out)
        return out


def trim_plan(executor: Any) -> dict[str, int] | None:
    """Chain-wide message-passing ordinal (1-based) per node, or None if not trimmable.

    Prefix message-passing nodes are counted but never trimmed, so only the
    non-prefix ones must be GCN/GAT/SAGE.
    """

    template = executor.resolved_dag.template
    if executor.merge_ops:
        return None
    prefix = set(executor.prefix_node_ids)
    ordinals: dict[str, int] = {}
    for node_id in executor.exec_order:
        if node_id == executor.input_name:
            continue
        if len(template.predecessors(node_id)) != 1:
            return None
        if node_id != executor.output_name and len(template.successors(node_id)) != 1:
            return None
        node_op = executor.node_ops[node_id]
        if "edge_index" in node_op.runtime_inputs:
            if node_id not in prefix and node_op.spec.op_name not in TRIMMABLE_OPS:
                return None
            ordinals[node_id] = len(ordinals) + 1
    return ordinals


def frozen_boundary_nodes(executor: Any, ordinals: Mapping[str, int]) -> frozenset[str]:
    """Trimmed (non-prefix) message-passing nodes whose sole input is a prefix node."""

    template = executor.resolved_dag.template
    prefix = set(executor.prefix_node_ids) - {executor.input_name}
    return frozenset(
        node_id
        for node_id in ordinals
        if node_id not in prefix
        and len(template.predecessors(node_id)) == 1
        and template.predecessors(node_id)[0] in prefix
    )


def shared_aggregation_kind(node_op: Any) -> str | None:
    """``"gcn"``/``"sage"`` if the node's conv is the linear, parameter-free aggregation case."""

    conv = node_op.op
    name = node_op.spec.op_name
    if name == "gcn":
        lin = getattr(conv, "lin", None)
        if (
            conv.normalize
            and not conv.cached
            and lin is not None
            and getattr(lin, "bias", None) is None
            and not getattr(conv, "explain", False)
        ):
            return "gcn"
    elif name == "sage":
        if (
            str(conv.aggr) == "mean"
            and not conv.project
            and not conv.normalize
            and conv.root_weight
            and hasattr(conv, "lin_r")
            and not getattr(conv, "explain", False)
        ):
            return "sage"
    return None


def trimmed_message_passing(
    node_op: Any,
    h: torch.Tensor,
    context: LayerTrimContextV1,
    m: int,
    *,
    frozen_boundary: bool = False,
) -> torch.Tensor:
    """Run one message-passing node so that rows ``[0, N_m)`` are exact; returns those rows.

    With ``frozen_boundary`` (the node's sole input is a frozen prefix
    activation) and a shared-aggregation context, eligible GCN/SAGE nodes reuse
    the group's once-per-batch aggregation and only run their dense weights.
    """

    conv = node_op.op
    if frozen_boundary and context.shared_aggregation and not h.requires_grad:
        kind = shared_aggregation_kind(node_op)
        if kind is not None:
            aggregated = context.shared_aggregate(kind, conv, h, m)
            if kind == "gcn":
                out = conv.lin(aggregated)
                if conv.bias is not None:
                    out = out + conv.bias
            else:
                out = conv.lin_l(aggregated) + conv.lin_r(h[: context.rows[m]])
            return out
    h = h[: context.rows[m + 1]]
    if node_op.spec.op_name == "gcn" and conv.normalize:
        index, weight = context.gcn_edges(m, conv, h.dtype)
        out = conv.propagate(index, x=conv.lin(h), edge_weight=weight)
        if conv.bias is not None:
            out = out + conv.bias
    else:
        out = node_op(h, edge_index=context.hop_edges(m))
    return out[: context.rows[m]]
