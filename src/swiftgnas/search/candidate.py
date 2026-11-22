from __future__ import annotations
from dataclasses import dataclass
from swiftgnas.controllers.base import Proposal


@dataclass(frozen=True)
class PrefixSpec:
    fingerprint: str
    node_ids: tuple[str, ...]
    compute_depth: int
    cost_seconds: float
    boundary_output_dims: tuple[int, ...]


@dataclass(frozen=True)
class Candidate:
    proposal: Proposal
    round_id: int
    cohort_id: int
    worker_id: int
    arm: str
    prefix: PrefixSpec
    suffix_signature: str
    suffix_ops: tuple[str, ...]
    total_seconds: float


@dataclass(frozen=True)
class Profile:
    total_seconds: float
    node_seconds: dict[str, float]
    output_dims: dict[str, int]
    strict_hashes: dict[str, str]
