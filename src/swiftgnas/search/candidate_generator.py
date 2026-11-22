from __future__ import annotations
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    pass
__all__ = [
    "CandidateGenerator",
    "GenContext",
    "RandomGenerator",
    "BankGenerator",
    "make_generator",
    "build_prefix_bank_from_template",
    "template_file_hash",
]


@dataclass(frozen=True, slots=True)
class GenContext:
    template: Any
    registry: Any
    graph_stats: Any
    input_dim: int
    prefix_depth: int
    pool_size: int
    group_size: int
    seed: int
    strategy: str = "static_khop"
    calibration: Any | None = None
    worker_count: int = 1
    cohort_count: int = 1
    replay_pool_size: int | None = None
    bytes_per_element: int = 4

    def to_generate_kwargs(
        self,
        *,
        arm: str = "prefix_lock_random",
        prefix_bank: list[dict[str, Any]] | None = None,
        group_count_override: int | None = None,
        oversample_m_override: int | None = None,
    ) -> dict[str, Any]:
        group_count = (
            group_count_override
            if group_count_override is not None
            else max(1, self.pool_size // max(1, self.group_size))
        )
        oversample_m = oversample_m_override if oversample_m_override is not None else self.group_size
        replay = self.replay_pool_size if self.replay_pool_size is not None else group_count
        return {
            "arm": arm,
            "template": self.template,
            "registry": self.registry,
            "group_count": group_count,
            "oversample_m": oversample_m,
            "prefix_depth": self.prefix_depth,
            "worker_count": self.worker_count,
            "cohort_count": self.cohort_count,
            "graph_stats": self.graph_stats,
            "input_dim": self.input_dim,
            "strategy": self.strategy,
            "calibration": self.calibration,
            "seed": self.seed,
            "replay_pool_size": replay,
            "prefix_bank": prefix_bank,
        }


@runtime_checkable
class CandidateGenerator(Protocol):
    def generate(self, ctx: GenContext) -> list[Any]: ...


class RandomGenerator:
    def generate(self, ctx: GenContext) -> list[Any]:
        from swiftgnas.search.probe import generate_candidates

        return generate_candidates(**ctx.to_generate_kwargs())


class BankGenerator:
    def __init__(self, bank: list[dict[str, Any]]):
        if not bank:
            raise ValueError("BankGenerator requires a non-empty bank")
        self._bank = bank

    @property
    def bank(self) -> list[dict[str, Any]]:
        return self._bank

    def generate(self, ctx: GenContext) -> list[Any]:
        from swiftgnas.search.probe import generate_candidates

        bank_size = len(self._bank)
        oversample_m = math.ceil(ctx.pool_size / bank_size)
        kwargs = ctx.to_generate_kwargs(
            prefix_bank=self._bank, group_count_override=bank_size, oversample_m_override=oversample_m
        )
        candidates = generate_candidates(**kwargs)
        return candidates[: ctx.pool_size]


def build_prefix_bank_from_template(
    *,
    template: Any,
    registry: Any,
    prefix_depth: int,
    graph_stats: Any,
    input_dim: int,
    strategy: str,
    calibration: Any | None,
    seed: int = 0,
    prefix_ops: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    from swiftgnas.search.probe import build_prefix_bank

    if prefix_ops is None:
        prefix_ops = _derive_prefix_ops_from_template(template, prefix_depth)
    if not prefix_ops:
        raise ValueError("build_prefix_bank_from_template: derived empty prefix_ops; pass prefix_ops explicitly")
    return build_prefix_bank(
        template=template,
        registry=registry,
        prefix_ops=list(prefix_ops),
        prefix_depth=prefix_depth,
        graph_stats=graph_stats,
        input_dim=input_dim,
        strategy=strategy,
        calibration=calibration,
        seed=seed,
    )


def template_file_hash(template_path: Any) -> str:
    import hashlib
    from pathlib import Path

    path = Path(template_path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _derive_prefix_ops_from_template(template: Any, prefix_depth: int) -> list[str]:
    from swiftgnas.search.probe import COMPUTE_BEARING_OPS

    seen: set[str] = set()
    ops: list[str] = []
    gnn_count = 0
    for node in getattr(template, "nodes", []):
        search_space = getattr(node, "op_search_space", None)
        if not search_space:
            continue
        gnn_ops_in_node = [op for op in search_space if op in COMPUTE_BEARING_OPS and op not in {"skip", "none"}]
        if not gnn_ops_in_node:
            continue
        gnn_count += 1
        for op in gnn_ops_in_node:
            if op not in seen:
                seen.add(op)
                ops.append(op)
        if gnn_count >= prefix_depth:
            break
    return ops


def make_generator(
    config: Any, *, template: Any, registry: Any, graph_stats: Any, input_dim: int
) -> CandidateGenerator:
    kind = getattr(config, "candidate_generator", "random")
    if kind == "random":
        return RandomGenerator()
    if kind == "bank":
        bank = build_prefix_bank_from_template(
            template=template,
            registry=registry,
            prefix_depth=config.prefix_depth,
            graph_stats=graph_stats,
            input_dim=input_dim,
            strategy=getattr(config, "strategy", "static_khop"),
            calibration=getattr(config, "calibration", None),
            seed=config.seed,
        )
        return BankGenerator(bank)
    raise ValueError(f"make_generator: unknown candidate_generator={kind!r}; expected 'random' or 'bank'")
