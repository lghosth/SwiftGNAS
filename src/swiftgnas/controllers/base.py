from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Protocol
from swiftgnas.ir.dag import ResolvedDag


@dataclass(frozen=True, slots=True)
class Proposal:
    dag: ResolvedDag
    proposal_id: str
    fingerprint: str
    metadata: dict[str, Any] = field(default_factory=dict)


class Controller(Protocol):
    def propose(self, count: int = 1, bank_plan: list[int] | None = None) -> list[Proposal]: ...

    def observe(self, results: list[Any]) -> None: ...

    def forget(self, proposal_ids: list[str]) -> None: ...
