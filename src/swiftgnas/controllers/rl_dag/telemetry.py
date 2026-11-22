from __future__ import annotations
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class RLActionTelemetry:
    node_id: str
    kind: str
    name: str
    value: str
    log_prob: float
    entropy: float


@dataclass(frozen=True, slots=True)
class RLTelemetryEvent:
    proposal_id: str
    reward: float
    baseline_before: float
    baseline_after: float
    advantage: float
    loss: float
    entropy: float
    log_prob_sum: float
    num_sampled_actions: int
    actions: tuple[RLActionTelemetry, ...]


class RLTelemetry:
    def __init__(self, *, max_events: int | None = None) -> None:
        if max_events is not None and max_events < 1:
            raise ValueError("max_events must be positive or None")
        self.max_events = max_events
        self.events: list[RLTelemetryEvent] = []

    def record(self, event: RLTelemetryEvent) -> None:
        self.events.append(event)
        if self.max_events is not None and len(self.events) > self.max_events:
            del self.events[: len(self.events) - self.max_events]

    @property
    def latest(self) -> RLTelemetryEvent | None:
        return self.events[-1] if self.events else None


def telemetry_event_to_dict(event: RLTelemetryEvent) -> dict[str, Any]:
    return {
        "kind": "rl",
        "proposal_id": event.proposal_id,
        "reward": event.reward,
        "baseline_before": event.baseline_before,
        "baseline_after": event.baseline_after,
        "advantage": event.advantage,
        "loss": event.loss,
        "entropy": event.entropy,
        "log_prob_sum": event.log_prob_sum,
        "num_sampled_actions": event.num_sampled_actions,
        "actions": [
            {
                "node_id": action.node_id,
                "kind": action.kind,
                "name": action.name,
                "value": action.value,
                "log_prob": action.log_prob,
                "entropy": action.entropy,
            }
            for action in event.actions
        ],
    }


def normalize_action_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return format(value, ".6g")
    if isinstance(value, str):
        return value
    raise TypeError(f"unsupported RL action value type: {type(value).__name__}")
