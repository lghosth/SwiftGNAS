from __future__ import annotations
from collections.abc import Mapping, Sequence
import torch
from torch import nn
from .executor import DAGRuntimeModel
from .layer_trim import LAYER_TRIM_KEY


def is_single_chain(runtime_model: DAGRuntimeModel) -> bool:
    executor = runtime_model.executor
    template = executor.resolved_dag.template
    all_nids = [nid for nid in template.topological_order() if nid != executor.input_name]
    for nid in all_nids:
        preds = template.predecessors(nid)
        if len(preds) > 1:
            return False
        succs = template.successors(nid)
        if nid != executor.output_name and len(succs) > 1:
            return False
    return True


class StaticChainModel(DAGRuntimeModel):
    def __init__(
        self, resolved_dag, registry, input_shape, num_classes: int, *, prefix_node_ids: Sequence[str] | None = None
    ):
        super().__init__(resolved_dag, registry, input_shape, num_classes, prefix_node_ids=prefix_node_ids)
        executor = self.executor
        template = executor.resolved_dag.template
        all_nids = [nid for nid in template.topological_order() if nid != executor.input_name]
        self._op_nids: list[str] = []
        self._ops_flat: nn.ModuleList = nn.ModuleList()
        self._needs_edge_index: list[bool] = []
        self._prefix_end: int = 0
        prefix_set = set(executor.prefix_node_ids)
        for nid in all_nids:
            node_op = executor.node_ops[nid]
            self._ops_flat.append(node_op.op)
            self._op_nids.append(nid)
            self._needs_edge_index.append(bool(node_op.runtime_inputs) and "edge_index" in node_op.runtime_inputs)
            if nid in prefix_set:
                self._prefix_end = len(self._ops_flat)
        if not is_single_chain(self):
            raise ValueError(
                "StaticChainModel only supports single-chain DAGs (no fork/merge). Use DAGRuntimeModel for multi-branch DAGs."
            )

    def forward(self, x: torch.Tensor, **runtime_context) -> torch.Tensor:
        edge_index = runtime_context.get("edge_index")
        h = x
        for i in range(len(self._ops_flat)):
            if self._needs_edge_index[i]:
                h = self._ops_flat[i](h, edge_index)
            else:
                h = self._ops_flat[i](h)
        return self.head(h)

    def forward_prefix(
        self,
        x: torch.Tensor,
        *,
        halo_embeddings: Mapping[str, torch.Tensor] | None = None,
        halo_row_ids=None,
        **runtime_context,
    ) -> dict[str, torch.Tensor]:
        if halo_embeddings:
            return super().forward_prefix(
                x, halo_embeddings=halo_embeddings, halo_row_ids=halo_row_ids, **runtime_context
            )
        edge_index = runtime_context.get("edge_index")
        h = x
        cache: dict[str, torch.Tensor] = {self.executor.input_name: x}
        for i in range(self._prefix_end):
            if self._needs_edge_index[i]:
                h = self._ops_flat[i](h, edge_index)
            else:
                h = self._ops_flat[i](h)
            cache[self._op_nids[i]] = h
        return cache

    def forward_suffix(
        self,
        prefix_activations: Mapping[str, torch.Tensor],
        *,
        halo_embeddings: Mapping[str, torch.Tensor] | None = None,
        halo_row_ids=None,
        **runtime_context,
    ) -> torch.Tensor:
        if halo_embeddings or LAYER_TRIM_KEY in runtime_context:
            return super().forward_suffix(
                prefix_activations, halo_embeddings=halo_embeddings, halo_row_ids=halo_row_ids, **runtime_context
            )
        if self._prefix_end == 0:
            raise ValueError("forward_suffix requires prefix_node_ids to be configured on the executor")
        edge_index = runtime_context.get("edge_index")
        last_prefix_nid = self._op_nids[self._prefix_end - 1]
        if isinstance(prefix_activations, dict):
            h = prefix_activations[last_prefix_nid]
        else:
            h = prefix_activations
        for i in range(self._prefix_end, len(self._ops_flat)):
            if self._needs_edge_index[i]:
                h = self._ops_flat[i](h, edge_index)
            else:
                h = self._ops_flat[i](h)
        return self.head(h)
