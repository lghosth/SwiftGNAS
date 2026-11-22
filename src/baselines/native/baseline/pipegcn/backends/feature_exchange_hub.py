from typing import Dict, List, Optional, Tuple
import torch
import ray


@ray.remote
class FeatureExchangeHub:
    def __init__(self, num_workers: int):
        self.num_workers = num_workers
        self._workers: Dict[int, ray.actor.ActorHandle] = {}
        self._pending_features: Dict[int, List[Tuple[int, torch.Tensor, torch.Tensor]]] = {
            i: [] for i in range(num_workers)
        }
        self._sync_count = 0

    def register_worker(self, worker_id: int, worker_ref: ray.actor.ActorHandle) -> bool:
        if worker_id < 0 or worker_id >= self.num_workers:
            return False
        self._workers[worker_id] = worker_ref
        return True

    def is_all_workers_registered(self) -> bool:
        return len(self._workers) == self.num_workers

    def get_registered_workers(self) -> List[int]:
        return list(self._workers.keys())

    def receive_and_forward(
        self, sender_id: int, receiver_id: int, global_ids: torch.Tensor, features: torch.Tensor
    ) -> bool:
        if receiver_id not in self._workers:
            self._pending_features[receiver_id].append((sender_id, global_ids, features))
            return False
        worker = self._workers[receiver_id]
        worker.receive_boundary_features.remote(sender_id, global_ids, features)
        self._sync_count += 1
        return True

    def broadcast_features(self, sender_id: int, target_features: Dict[int, Tuple[torch.Tensor, torch.Tensor]]) -> int:
        success_count = 0
        for receiver_id, (global_ids, features) in target_features.items():
            if receiver_id == sender_id:
                continue
            if self.receive_and_forward(sender_id, receiver_id, global_ids, features):
                success_count += 1
        return success_count

    def flush_pending(self, worker_id: int) -> int:
        if worker_id not in self._workers:
            return 0
        pending = self._pending_features.get(worker_id, [])
        if not pending:
            return 0
        worker = self._workers[worker_id]
        count = 0
        for sender_id, global_ids, features in pending:
            worker.receive_boundary_features.remote(sender_id, global_ids, features)
            count += 1
        self._pending_features[worker_id] = []
        return count

    def get_stats(self) -> Dict[str, any]:
        pending_counts = {k: len(v) for k, v in self._pending_features.items()}
        return {
            "num_workers": self.num_workers,
            "registered_workers": len(self._workers),
            "total_syncs": self._sync_count,
            "pending_counts": pending_counts,
        }

    def reset_stats(self) -> None:
        self._sync_count = 0
