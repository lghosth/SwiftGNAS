from __future__ import annotations
from dataclasses import dataclass
from swiftgnas.search.candidate import Candidate


@dataclass(frozen=True, slots=True)
class EvalRecord:
    idx: int
    candidate: Candidate
    context: tuple[str, ...]
    flops: float
    prefix_node_ids: tuple[str, ...]
    seed_offset: int | None = None


@dataclass
class CandidateScores:
    standalone_val: float | None = None
    standalone_test: float | None = None
    warmup_val: float | None = None
    proxy_val: float | None = None
    zcp_score: float | None = None
    final_val: float | None = None
    final_test: float | None = None
