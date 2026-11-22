from __future__ import annotations
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

ScopeName = Literal["run", "baseline", "arm", "stage", "candidate", "round"]


@dataclass(frozen=True, slots=True)
class TimingEvent:
    scope: ScopeName
    name: str
    arm_name: str | None = None
    candidate_idx: int | None = None
    started_at: str = ""
    elapsed_seconds: float = 0.0
    train_wall_seconds: float | None = None
    train_accumulated_seconds: float | None = None
    eval_seconds: float | None = None
    sync_seconds: float | None = None
    logging_seconds: float | None = None
    counts: Mapping[str, int] = field(default_factory=dict)
    breakdown: Mapping[str, float] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PipelineTimingSummary:
    total_search_seconds: float = 0.0
    total_train_wall_seconds: float = 0.0
    total_train_accumulated_seconds: float | None = None
    total_eval_seconds: float = 0.0
    total_sync_seconds: float = 0.0
    total_logging_seconds: float = 0.0
    residual_seconds: float = 0.0
    num_candidates_sampled: int = 0
    num_candidates_evaluated: int = 0
    avg_time_per_candidate: float = 0.0
    events: tuple[TimingEvent, ...] = ()


@dataclass(slots=True)
class TimingScopeHandle:
    _counts: dict[str, int] = field(default_factory=dict)
    _breakdown: dict[str, float] = field(default_factory=dict)

    def add_count(self, key: str, value: int = 1) -> None:
        self._counts[key] = self._counts.get(key, 0) + value

    def add_breakdown(self, key: str, seconds: float) -> None:
        self._breakdown[key] = self._breakdown.get(key, 0.0) + seconds


class PipelineTimer:
    def __init__(self) -> None:
        self._events: list[TimingEvent] = []

    @contextmanager
    def scope(
        self,
        scope: ScopeName,
        name: str,
        *,
        arm_name: str | None = None,
        candidate_idx: int | None = None,
        **labels: Any,
    ) -> Iterator[TimingScopeHandle]:
        t0 = time.perf_counter()
        handle = TimingScopeHandle()
        try:
            yield handle
        finally:
            elapsed = time.perf_counter() - t0
            self._events.append(
                TimingEvent(
                    scope=scope,
                    name=name,
                    arm_name=arm_name,
                    candidate_idx=candidate_idx,
                    started_at="",
                    elapsed_seconds=elapsed,
                    counts=dict(handle._counts),
                    breakdown=dict(handle._breakdown),
                    extra=dict(labels),
                )
            )

    def add_training_breakdown(
        self,
        *,
        train_wall_seconds: float,
        train_accumulated_seconds: float | None = None,
        eval_seconds: float | None = None,
        sync_breakdown: Mapping[str, float] | None = None,
    ) -> None:
        if not self._events:
            return
        last = self._events[-1]
        sync_breakdown = sync_breakdown or {}
        sync_seconds = sum(sync_breakdown.values()) if sync_breakdown else None
        breakdown = {**dict(last.breakdown), **sync_breakdown}
        self._events[-1] = TimingEvent(
            scope=last.scope,
            name=last.name,
            arm_name=last.arm_name,
            candidate_idx=last.candidate_idx,
            started_at=last.started_at,
            elapsed_seconds=last.elapsed_seconds,
            train_wall_seconds=train_wall_seconds,
            train_accumulated_seconds=train_accumulated_seconds,
            eval_seconds=eval_seconds,
            sync_seconds=sync_seconds,
            logging_seconds=last.logging_seconds,
            counts=dict(last.counts),
            breakdown=breakdown,
            extra=dict(last.extra),
        )

    @property
    def events(self) -> tuple[TimingEvent, ...]:
        return tuple(self._events)

    def summarize(self) -> PipelineTimingSummary:
        events = self._events
        total_search = sum((e.elapsed_seconds for e in events))
        total_train_wall = sum((e.train_wall_seconds or 0.0 for e in events))
        if any((e.train_accumulated_seconds is not None for e in events)):
            total_train_acc: float | None = sum((e.train_accumulated_seconds or 0.0 for e in events))
        else:
            total_train_acc = None
        total_eval = sum((e.eval_seconds or 0.0 for e in events))
        total_sync = sum((e.sync_seconds or 0.0 for e in events))
        total_logging = sum((e.logging_seconds or 0.0 for e in events))
        known_parts = total_train_wall + total_eval + total_sync + total_logging
        residual = max(0.0, total_search - known_parts)
        n_sampled = sum((e.counts.get("sampled", 0) for e in events))
        n_evaluated = sum((e.counts.get("evaluated", 0) for e in events))
        avg = total_search / n_evaluated if n_evaluated else 0.0
        return PipelineTimingSummary(
            total_search_seconds=total_search,
            total_train_wall_seconds=total_train_wall,
            total_train_accumulated_seconds=total_train_acc,
            total_eval_seconds=total_eval,
            total_sync_seconds=total_sync,
            total_logging_seconds=total_logging,
            residual_seconds=residual,
            num_candidates_sampled=n_sampled,
            num_candidates_evaluated=n_evaluated,
            avg_time_per_candidate=avg,
            events=tuple(events),
        )
