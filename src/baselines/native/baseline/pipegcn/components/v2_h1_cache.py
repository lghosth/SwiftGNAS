from __future__ import annotations
from typing import List
from typing import Dict, Optional, Tuple
import torch


class H1CacheContractError(RuntimeError):
    pass


class H1BoundaryCache:
    def __init__(
        self, worker_id: int, incoming_boundary: Dict[int, torch.Tensor], hidden_dim: int, ema_alpha: float = 0.5
    ):
        self.worker_id = int(worker_id)
        self.hidden_dim = int(hidden_dim)
        if not 0.0 < float(ema_alpha) <= 1.0:
            raise ValueError(f"ema_alpha 必须在 (0,1]，得到 {ema_alpha}")
        self.ema_alpha = float(ema_alpha)
        self._expected: Dict[int, torch.Tensor] = {}
        self._index: Dict[int, Dict[int, int]] = {}
        self._global_index: Dict[int, Tuple[int, int]] = {}
        self._rows: Dict[int, Optional[torch.Tensor]] = {}
        self._valid: Dict[int, bool] = {}
        self._generation: Dict[int, int] = {}
        self._source_step: Dict[int, int] = {}
        self._terminal: Dict[int, bool] = {}
        self._ema_applications: Dict[int, int] = {}
        self._skipped_generations: Dict[int, int] = {}
        for source, ids in incoming_boundary.items():
            ids = torch.as_tensor(ids, dtype=torch.long).cpu().clone()
            source = int(source)
            self._expected[source] = ids
            self._index[source] = {int(gid): row for row, gid in enumerate(ids.tolist())}
            for gid, row in self._index[source].items():
                if gid in self._global_index:
                    raise H1CacheContractError(f"入边界全局 id {gid} 同时出现在多个源（节点 owner 不唯一）")
                self._global_index[gid] = (source, row)
            self._rows[int(source)] = None
            self._valid[int(source)] = False
            self._generation[int(source)] = -1
            self._source_step[int(source)] = -1
            self._terminal[int(source)] = False
            self._ema_applications[int(source)] = 0
            self._skipped_generations[int(source)] = 0

    def apply_snapshot(
        self,
        source: int,
        global_ids: torch.Tensor,
        h1: torch.Tensor,
        generation: int,
        source_step: int,
        terminal: bool,
        *,
        validate_finite=False,
    ) -> Tuple[bool, str]:
        source = int(source)
        if source not in self._expected:
            return (False, f"unknown-source-{source}")
        expected = self._expected[source]
        received = torch.as_tensor(global_ids, dtype=torch.long).cpu()
        if received.numel() != expected.numel() or not torch.equal(torch.sort(received).values, expected):
            raise H1CacheContractError(
                f"worker {self.worker_id} 收到源 {source} 的快照覆盖不完整: 期望 {expected.numel()} 行、实收 {received.numel()} 行（缺行/多行均拒绝，不静默填零）"
            )
        h1 = torch.as_tensor(h1).detach().cpu().float()
        if h1.dim() != 2 or h1.shape != (expected.numel(), self.hidden_dim):
            raise H1CacheContractError(
                f"worker {self.worker_id} 收到源 {source} 的 h1 形状 {tuple(h1.shape)} 与期望 {(expected.numel(), self.hidden_dim)} 不符"
            )
        if validate_finite and (not bool(torch.isfinite(h1).all())):
            raise H1CacheContractError("nonfinite h1 snapshot")
        if generation <= self._generation[source]:
            return (False, f"stale-generation-{generation}<={self._generation[source]}")
        if int(source_step) < self._source_step[source]:
            raise H1CacheContractError(
                f"worker {self.worker_id} 收到源 {source} 的代 {generation} 携带回退的源步号 {source_step} < {self._source_step[source]}（版本校验失败，不静默接受）"
            )
        send_position = {int(gid): pos for pos, gid in enumerate(received.tolist())}
        order = torch.tensor([send_position[int(gid)] for gid in expected.tolist()], dtype=torch.long)
        ordered = h1[order]
        current = self._rows[source]
        if current is None:
            self._rows[source] = ordered.clone()
        else:
            self._rows[source] = self.ema_alpha * current + (1.0 - self.ema_alpha) * ordered
            self._ema_applications[source] += 1
        self._skipped_generations[source] += max(0, generation - self._generation[source] - 1)
        self._generation[source] = int(generation)
        self._source_step[source] = int(source_step)
        self._terminal[source] = bool(terminal)
        self._valid[source] = True
        return (True, f"applied-generation-{generation}")

    def gather(self, global_ids: torch.Tensor) -> Tuple[torch.Tensor, Dict[int, int]]:
        ids = torch.as_tensor(global_ids, dtype=torch.long).cpu()
        rows = torch.empty((ids.numel(), self.hidden_dim), dtype=torch.float32)
        owner_of_row = torch.full((ids.numel(),), -1, dtype=torch.long)
        by_source: Dict[int, list] = {}
        for pos, gid in enumerate(ids.tolist()):
            entry = self._global_index.get(int(gid))
            if entry is None:
                raise H1CacheContractError(f"worker {self.worker_id} 消费了缓存缺失的远端节点 {gid}（冷启动未覆盖）")
            source, row = entry
            by_source.setdefault(source, []).append((pos, row))
            owner_of_row[pos] = source
        for source, entries in by_source.items():
            if not self._valid.get(source, False):
                raise H1CacheContractError(f"worker {self.worker_id} 消费源 {source} 的缓存尚未有效（冷启动未完成）")
            positions = torch.tensor([p for p, _ in entries], dtype=torch.long)
            row_idx = torch.tensor([r for _, r in entries], dtype=torch.long)
            rows[positions] = self._rows[source][row_idx]
        return (rows, owner_of_row)

    def expected_sources(self) -> List[int]:
        return list(self._expected)

    def is_valid(self, source: int) -> bool:
        return self._valid.get(int(source), False)

    def generation(self, source: int) -> int:
        return self._generation.get(int(source), -1)

    def source_step(self, source: int) -> int:
        return self._source_step.get(int(source), -1)

    def is_terminal(self, source: int) -> bool:
        return self._terminal.get(int(source), False)

    def all_sources_valid(self) -> bool:
        return bool(self._expected) and all((self._valid[s] for s in self._expected))

    def has_sources(self) -> bool:
        return bool(self._expected)

    def matches_topology(self, incoming_boundary, hidden_dim, ema_alpha):
        return (
            self.hidden_dim == int(hidden_dim)
            and self.ema_alpha == float(ema_alpha)
            and (self._expected.keys() == incoming_boundary.keys())
            and all(
                (
                    torch.equal(expected, torch.as_tensor(incoming_boundary[source], dtype=torch.long).cpu())
                    for source, expected in self._expected.items()
                )
            )
        )

    def reset_for_new_epoch(self, incoming_boundary: Dict[int, torch.Tensor] | None = None) -> None:
        if incoming_boundary is not None:
            self.__init__(self.worker_id, incoming_boundary, self.hidden_dim, self.ema_alpha)
            return
        for source in self._expected:
            self._rows[source] = None
            self._valid[source] = False
            self._generation[source] = -1
            self._source_step[source] = -1
            self._terminal[source] = False
            self._ema_applications[source] = 0
            self._skipped_generations[source] = 0

    def stats(self) -> dict:
        return {
            "worker_id": self.worker_id,
            "hidden_dim": self.hidden_dim,
            "ema_alpha": self.ema_alpha,
            "expected_counts": {s: int(v.numel()) for s, v in self._expected.items()},
            "valid": dict(self._valid),
            "generation": dict(self._generation),
            "source_step": dict(self._source_step),
            "terminal": dict(self._terminal),
            "ema_applications": dict(self._ema_applications),
            "skipped_generations": dict(self._skipped_generations),
        }
