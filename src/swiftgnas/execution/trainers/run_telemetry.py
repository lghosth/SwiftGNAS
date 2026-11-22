from __future__ import annotations
import hashlib
import json
import math
import socket
import time
from contextlib import nullcontext
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any

SCHEMA = "unisearch.task_observation.v2"
SCHEMA_V1 = "unisearch.task_observation.v1"
SCHEMAS = frozenset({SCHEMA, SCHEMA_V1})
TIME_SEMANTICS = "host_visible_boundary_v1"
MODEL_VERSION_PROTOCOL = "instance_milestone_training_event_v1"
_ACTIVE: ContextVar[TaskObservation | None] = ContextVar("swiftgnas_run_telemetry_scope", default=None)


def current_observation(stage: str) -> TaskObservation | None:
    observation = _ACTIVE.get()
    return observation if observation is not None and observation.stage == stage else None


@lru_cache(maxsize=1)
def clock_id() -> str:
    return f"{socket.gethostname()}:{Path('/proc/sys/kernel/random/boot_id').read_text().strip()}:monotonic_ns"


def state_sha256(model: Any) -> str:
    import torch

    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
            raise ValueError("telemetry state digest requires dense tensor state_dict entries")
        cpu = tensor.detach().cpu().contiguous()
        header = json.dumps([name, str(cpu.dtype), list(cpu.shape)], separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        raw = cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def collection_scope(enabled: bool, **kwargs):
    if type(enabled) is not bool:
        raise ValueError("run_telemetry_v1 must be boolean")
    return TaskObservation(**kwargs) if enabled else nullcontext(None)


class TaskObservation:
    def __init__(
        self,
        *,
        instance_ids,
        scope_id: str,
        stage: str,
        worker_id: int,
        device: str,
        fidelity: str,
        includes_model_construction: bool = False,
        journal_dir: str | None = None,
        metadata: dict | None = None,
        timing_profile: str | None = None,
    ):
        self.instance_ids = tuple(instance_ids)
        if not self.instance_ids or len(set(self.instance_ids)) != len(self.instance_ids):
            raise ValueError("telemetry scope requires unique instances")
        self.scope_id, self.stage, self.worker_id = (str(scope_id), str(stage), int(worker_id))
        self.device, self.fidelity = (str(device), str(fidelity))
        self.includes_model_construction = includes_model_construction
        self.events = {key: [] for key in self.instance_ids}
        self.last_training: dict[tuple[str, int], str] = {}
        self.terminals: set[str] = set()
        self.closed = False
        self.token = None
        self.journal_dir = journal_dir
        self.metadata = dict(metadata or {})
        self.journal = None
        if timing_profile not in (None, "sync_breakdown_v1"):
            raise ValueError("unsupported timing profile")
        self.profile_name = timing_profile
        self.profiler = None
        self.profile_token = None
        self.allocator_enabled = timing_profile is not None and self.device.startswith("cuda")

    def __enter__(self):
        if _ACTIVE.get():
            raise ValueError("nested telemetry scopes would invalidate allocator peaks")
        self.token = _ACTIVE.set(self)
        try:
            self.clock_id = clock_id()
            self.started_monotonic_ns = time.monotonic_ns()
            self.started_unix_ns = time.time_ns()
            if self.allocator_enabled:
                import torch

                torch.cuda.reset_peak_memory_stats(self.device)
            from swiftgnas.execution.trainers.telemetry_journal import ScopeJournal, journal_directory

            directory = self.journal_dir or journal_directory()
            if directory is not None:
                self.journal = ScopeJournal(
                    directory,
                    {
                        "scope_id": self.scope_id,
                        "stage": self.stage,
                        **({"metadata": self.metadata} if self.metadata else {}),
                        "instance_ids": list(self.instance_ids),
                        "worker_id": self.worker_id,
                        "device": self.device,
                        "clock_id": self.clock_id,
                        "started_monotonic_ns": self.started_monotonic_ns,
                        "started_unix_ns": self.started_unix_ns,
                    },
                )
            if self.profile_name is not None:
                from swiftgnas.execution.trainers.timing_profile import _CURRENT, EpochProfile

                self.profiler = EpochProfile(device=self.device, worker_id=self.worker_id, scope_id=self.scope_id)
                self.profile_token = _CURRENT.set(self.profiler)
            return self
        except BaseException:
            _ACTIVE.reset(self.token)
            raise

    def _event(self, instance_id: str, kind: str, epoch: int, **fields) -> dict:
        if self.closed or instance_id not in self.events:
            raise ValueError("unknown or closed telemetry instance")
        event_id = hashlib.sha256(
            json.dumps([self.scope_id, instance_id, kind, epoch], separators=(",", ":")).encode()
        ).hexdigest()
        row = {
            "event_id": event_id,
            "instance_id": instance_id,
            "event_kind": kind,
            "stage": self.stage,
            "milestone": f"E{epoch}",
            "monotonic_ns": time.monotonic_ns(),
            "granularity": "group" if len(self.instance_ids) > 1 else "candidate",
            **fields,
        }
        if any((e["event_id"] == event_id for e in self.events[instance_id])):
            raise ValueError("duplicate telemetry event")
        self.events[instance_id].append(row)
        if self.journal is not None:
            self.journal.append(row)
        return row

    def trained(self, instance_id: str, epoch: int, *, workload=None) -> None:
        row = self._event(
            instance_id, "train_completed", epoch, observed_workload=dict(workload or {}), time_semantics=TIME_SEMANTICS
        )
        self.last_training[instance_id, epoch] = row["event_id"]

    def scored(self, instance_id: str, epoch: int, model: Any, value: float) -> None:
        if (instance_id, epoch) not in self.last_training:
            raise ValueError("score requires the corresponding training boundary")
        if not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
            raise ValueError("invalid telemetry accuracy")
        training_event_id = self.last_training[instance_id, epoch]
        self._event(
            instance_id,
            "score_available",
            epoch,
            training_event_id=training_event_id,
            value=float(value),
            metric="accuracy",
            split="validation",
            score_protocol="full_graph_val_v1",
            score_fidelity="full" if self.fidelity == "full" else f"proxy_e{epoch}",
            model_version=f"{instance_id}@E{epoch}#{training_event_id[:16]}",
            model_version_protocol=MODEL_VERSION_PROTOCOL,
            time_semantics=TIME_SEMANTICS,
        )

    def terminal(self, instance_id: str, *, status: str, epoch: int, reason: str | None = None, workload=None) -> None:
        if instance_id in self.terminals:
            raise ValueError("duplicate telemetry terminal")
        if status not in {"completed", "pruned", "numerical_failure", "failed"}:
            raise ValueError("invalid telemetry terminal status")
        self._event(
            instance_id,
            "terminal",
            epoch,
            status=status,
            **{"reason": reason} if reason else {},
            **{"observed_workload": dict(workload)} if workload is not None else {},
        )
        self.terminals.add(instance_id)

    def __exit__(self, exc_type, exc, _tb):
        try:
            for instance in self.instance_ids:
                if instance not in self.terminals:
                    epochs = [e for name, e in self.last_training if name == instance]
                    from swiftgnas.execution.numerical_failure import NumericalFailureError

                    numerical = isinstance(exc, NumericalFailureError)
                    self.terminal(
                        instance,
                        status="numerical_failure" if numerical else "failed" if exc_type is not None else "completed",
                        epoch=int(exc.detail.get("completed_epochs", 0)) if numerical else max(epochs, default=0),
                        reason=exc_type.__name__ if exc_type is not None else None,
                        workload={
                            key: exc.detail[key]
                            for key in (
                                "completed_epochs",
                                "completed_batches",
                                "completed_steps",
                                "seed_exposures",
                                "elapsed_seconds",
                            )
                            if key in exc.detail
                        }
                        if numerical
                        else None,
                    )
            if self.profiler is not None:
                self.profiler.flush(partial=exc_type is not None)
            self.allocator = {
                "allocated_bytes": None,
                "reserved_bytes": None,
                "reason": "cpu_device" if not self.device.startswith("cuda") else "not_collected_basic_path",
            }
            if self.allocator_enabled:
                import torch

                self.allocator = {
                    "allocated_bytes": int(torch.cuda.max_memory_allocated(self.device)),
                    "reserved_bytes": int(torch.cuda.max_memory_reserved(self.device)),
                    "reason": None,
                }
            self.ended_monotonic_ns = time.monotonic_ns()
            self.closed = True
            if self.journal is not None:
                self.journal.close([self.for_instance(instance) for instance in self.instance_ids])
        except Exception as failure:
            if exc is None:
                raise
            exc.add_note(f"task observation finalization also failed: {type(failure).__name__}: {failure}")
        finally:
            if self.journal is not None and (not self.journal.stream.closed):
                try:
                    self.journal.stream.close()
                except OSError:
                    pass
            if self.profile_token is not None:
                from swiftgnas.execution.trainers.timing_profile import _CURRENT

                _CURRENT.reset(self.profile_token)
            if self.token is not None:
                _ACTIVE.reset(self.token)
        return False

    def for_instance(self, instance_id: str) -> dict:
        if not self.closed:
            raise ValueError("telemetry scope must close before export")
        return {
            "schema_version": SCHEMA,
            **({"metadata": self.metadata} if self.metadata else {}),
            "scope_id": self.scope_id,
            "instance_id": instance_id,
            "worker_id": self.worker_id,
            "device": self.device,
            "clock_id": self.clock_id,
            "started_monotonic_ns": self.started_monotonic_ns,
            "started_unix_ns": self.started_unix_ns,
            "ended_monotonic_ns": self.ended_monotonic_ns,
            "scope_wall_seconds": (self.ended_monotonic_ns - self.started_monotonic_ns) / 1000000000.0,
            "allocator": dict(self.allocator),
            "allocator_scope": "shared_group" if len(self.instance_ids) > 1 else "candidate",
            "time_semantics": TIME_SEMANTICS,
            "persistence": "flush_per_event_fsync_at_scope_close_v1",
            "scope_member_count": len(self.instance_ids),
            "includes_model_construction": self.includes_model_construction,
            "events": list(self.events[instance_id]),
            **({"timing_profile": self.profiler.payload()} if self.profiler is not None else {}),
        }


def validate_observation(payload: Any, *, instance_id: str, worker_id: int) -> dict:
    if not isinstance(payload, dict) or payload.get("schema_version") not in SCHEMAS:
        raise ValueError("unknown task observation schema")
    legacy = payload["schema_version"] == SCHEMA_V1
    if payload.get("instance_id") != instance_id or payload.get("worker_id") != worker_id:
        raise ValueError("task observation owner/instance mismatch")
    start, end = (payload.get("started_monotonic_ns"), payload.get("ended_monotonic_ns"))
    if type(start) is not int or type(end) is not int or (not 0 <= start <= end):
        raise ValueError("invalid observation scope timestamps")
    events = payload.get("events")
    if not isinstance(events, list) or not events:
        raise ValueError("task observation requires events")
    ids = set()
    terminals = []
    training = {}
    for event in events:
        event_id = event.get("event_id")
        if not isinstance(event_id, str) or not event_id or event_id in ids:
            raise ValueError("missing or duplicate task event ID")
        ids.add(event_id)
        timestamp = event.get("monotonic_ns")
        if type(timestamp) is not int or not start <= timestamp <= end or event.get("instance_id") != instance_id:
            raise ValueError("task event outside scope or wrong instance")
        if event.get("event_kind") == "train_completed":
            training[event_id] = event
        elif event.get("event_kind") == "terminal":
            terminals.append(event)
        elif event.get("event_kind") != "score_available":
            raise ValueError("unknown task event kind")
    if len(terminals) != 1 or any((t["monotonic_ns"] > terminals[0]["monotonic_ns"] for t in training.values())):
        raise ValueError("task requires one terminal after all training")
    for event in events:
        if event.get("event_kind") == "score_available":
            train = training.get(event.get("training_event_id"))
            if (
                train is None
                or train["monotonic_ns"] > event["monotonic_ns"]
                or train["milestone"] != event["milestone"]
            ):
                raise ValueError("score observation has no valid causal training link")
            if event.get("split") != "validation":
                raise ValueError("task observation must not carry test scores")
            if legacy:
                digest = event.get("state_sha256")
                if not isinstance(digest, str) or len(digest) != 64:
                    raise ValueError("v1 score observation must bind a live-state digest")
            elif event.get("model_version_protocol") != MODEL_VERSION_PROTOCOL or not isinstance(
                event.get("model_version"), str
            ):
                raise ValueError("v2 score observation must bind an explicit model version")
    return dict(payload)


def observations_from_rows(rows) -> list[dict]:
    return [
        validate_observation(dict(row.run_telemetry), instance_id=row.proposal_id, worker_id=row.worker_id)
        for row in rows
        if getattr(row, "run_telemetry", None) is not None
    ]
