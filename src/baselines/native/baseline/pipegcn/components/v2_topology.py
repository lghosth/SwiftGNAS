from __future__ import annotations
from typing import Dict, List
import torch


class V2Topology:
    def __init__(
        self, worker_id: int, num_workers: int, full_edge_index: torch.Tensor, partition_assignment: torch.Tensor
    ):
        self.worker_id = int(worker_id)
        self.num_workers = int(num_workers)
        self.full_edge_index = full_edge_index.cpu()
        self.partition_assignment = partition_assignment.cpu()
        self.num_global_nodes = int(partition_assignment.numel())
        if int(partition_assignment.min()) < 0 or int(partition_assignment.max()) >= self.num_workers:
            raise ValueError(
                f"partition_assignment 取值范围 [{int(partition_assignment.min())}, {int(partition_assignment.max())}] 与 num_workers={self.num_workers} 不符"
            )
        owned = self.partition_assignment == self.worker_id
        self.owned_global_ids = torch.nonzero(owned, as_tuple=False).view(-1)
        src_owner = self.partition_assignment[self.full_edge_index[0]]
        dst_owner = self.partition_assignment[self.full_edge_index[1]]
        cross = src_owner != dst_owner
        src_ids = self.full_edge_index[0]
        dst_ids = self.full_edge_index[1]
        self._outgoing: Dict[int, torch.Tensor] = {}
        self._incoming: Dict[int, torch.Tensor] = {}
        for other in range(self.num_workers):
            if other == self.worker_id:
                continue
            out_mask = cross & (src_owner == self.worker_id) & (dst_owner == other)
            self._outgoing[other] = (
                torch.unique(src_ids[out_mask]) if out_mask.any() else torch.empty(0, dtype=torch.long)
            )
            in_mask = cross & (src_owner == other) & (dst_owner == self.worker_id)
            self._incoming[other] = (
                torch.unique(src_ids[in_mask]) if in_mask.any() else torch.empty(0, dtype=torch.long)
            )
        self.cross_edge_index = self.full_edge_index[:, cross] if cross.any() else torch.empty(2, 0, dtype=torch.long)

    @property
    def sources(self) -> List[int]:
        return [w for w in range(self.num_workers) if w != self.worker_id and self._incoming[w].numel() > 0]

    def outgoing_boundary(self, target_worker: int) -> torch.Tensor:
        return self._outgoing.get(target_worker, torch.empty(0, dtype=torch.long))

    def incoming_boundary(self, source_worker: int) -> torch.Tensor:
        return self._incoming.get(source_worker, torch.empty(0, dtype=torch.long))

    def all_outgoing_ids(self) -> torch.Tensor:
        parts = [self._outgoing[w] for w in range(self.num_workers) if w != self.worker_id]
        parts = [p for p in parts if p.numel() > 0]
        if not parts:
            return torch.empty(0, dtype=torch.long)
        return torch.unique(torch.cat(parts))

    def outgoing_row_index(self, target_worker: int) -> torch.Tensor:
        all_ids = self.all_outgoing_ids()
        wanted = self.outgoing_boundary(target_worker)
        if wanted.numel() == 0:
            return torch.empty(0, dtype=torch.long)
        lookup = torch.full((int(all_ids.max().item()) + 1,), -1, dtype=torch.long)
        lookup[all_ids] = torch.arange(all_ids.numel(), dtype=torch.long)
        rows = lookup[wanted]
        if int(rows.min().item()) < 0:
            raise RuntimeError("outgoing_boundary 与 all_outgoing_ids 不一致（内部错误）")
        return rows

    def stats(self) -> dict:
        return {
            "worker_id": self.worker_id,
            "num_global_nodes": self.num_global_nodes,
            "owned_nodes": int(self.owned_global_ids.numel()),
            "outgoing_counts": {
                w: int(self._outgoing[w].numel()) for w in range(self.num_workers) if w != self.worker_id
            },
            "incoming_counts": {
                w: int(self._incoming[w].numel()) for w in range(self.num_workers) if w != self.worker_id
            },
            "cross_edges": int(self.cross_edge_index.size(1)),
        }


def v2_partition(num_nodes: int, train_seed_global_ids: torch.Tensor, num_workers: int) -> torch.Tensor:
    if num_workers < 1:
        raise ValueError("num_workers 必须 ≥1")
    assignment = torch.full((num_nodes,), -1, dtype=torch.long)
    seeds = torch.as_tensor(train_seed_global_ids, dtype=torch.long).cpu().unique()
    seeds = seeds[(seeds >= 0) & (seeds < num_nodes)]
    assignment[seeds] = torch.arange(seeds.numel(), dtype=torch.long) % num_workers
    rest = torch.nonzero(assignment < 0, as_tuple=False).view(-1)
    assignment[rest] = torch.arange(rest.numel(), dtype=torch.long) % num_workers
    if int(assignment.min().item()) < 0:
        raise RuntimeError("v2_partition 存在未分配节点（内部错误）")
    return assignment
