from __future__ import annotations
import logging
import math
import os
import socket
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from swiftgnas.execution.eval_streaming import training_streaming_kwargs, validate_training_streaming
from baselines.ap.executor import (
    ONLINE_FULL_TRAIN_ACTOR_CONFIG_SCHEMA,
    ONLINE_FULL_TRAIN_RAY_SESSION_KIND,
    FullTrainRowV1,
    FullTrainWorkerBatchV1,
    LocalFullTrainWorkerV1,
)

logger = logging.getLogger(__name__)
RAY_FULL_TRAIN_ACTOR_CLASS = "RayFullTrainWorkerV1"
ONLINE_FULL_TRAIN_ACTOR_DEVICE_REPORT_SCHEMA = "OnlineFullTrainActorDeviceReportV1"
ONLINE_FULL_TRAIN_RAY_LIFECYCLE_OWNERSHIP = "arm_scoped_online_full_train_actors_v1"
DEFAULT_PROBE_TIMEOUT_SECONDS = 120.0
DEFAULT_RELEASE_TIMEOUT_SECONDS = 30.0
_ACTOR_CONFIG_REQUIRED_KEYS = (
    "schema",
    "schema_version",
    "expected_device",
    "worker_count",
    "full_train_epochs",
    "lr",
    "weight_decay",
    "batch_size",
    "fan_out",
    "eval_device",
    "retain_champion",
    "execution_determinism_mode",
)


def _import_ray() -> Any:
    try:
        import ray
    except ImportError as exc:
        raise RuntimeError("online full-train multi-GPU execution requires the `ray` package") from exc
    return ray


def validate_online_full_train_actor_config(config_snapshot: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config_snapshot, Mapping):
        raise TypeError("online full-train actor config must be a mapping")
    snapshot = dict(config_snapshot)
    missing = [key for key in _ACTOR_CONFIG_REQUIRED_KEYS if key not in snapshot]
    if missing:
        raise ValueError(f"online full-train actor config lacks {missing!r}")
    if snapshot["schema"] != ONLINE_FULL_TRAIN_ACTOR_CONFIG_SCHEMA or int(snapshot["schema_version"]) != 1:
        raise ValueError("online full-train actor config has an unsupported schema")
    if snapshot["expected_device"] not in {"cuda", "cpu"}:
        raise ValueError("online full-train actor config expected_device must be 'cuda' or 'cpu'")
    worker_count = snapshot["worker_count"]
    if isinstance(worker_count, bool) or not isinstance(worker_count, int) or worker_count < 1:
        raise ValueError("online full-train actor config worker_count must be a positive integer")
    epochs = snapshot["full_train_epochs"]
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("online full-train actor config full_train_epochs must be a positive integer")
    for key in ("lr", "weight_decay"):
        value = snapshot[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or (not math.isfinite(float(value))):
            raise ValueError(f"online full-train actor config {key} must be a finite number")
    if not isinstance(snapshot["retain_champion"], bool):
        raise ValueError("online full-train actor config retain_champion must be boolean")
    from swiftgnas.execution.numerical_failure import normalize_numerical_failure_protocol

    normalize_numerical_failure_protocol(snapshot.get("numerical_failure_protocol"))
    validate_training_streaming(snapshot.get("eval_streaming"), snapshot.get("eval_device"))
    if type(snapshot.get("run_telemetry_v1", False)) is not bool:
        raise ValueError("run_telemetry_v1 must be boolean")
    return snapshot


class RayFullTrainWorkerV1:
    def __init__(self, worker_id: int, dataset: Any, config_snapshot: Mapping[str, Any]) -> None:
        import torch

        if isinstance(worker_id, bool) or not isinstance(worker_id, int) or worker_id < 0:
            raise ValueError("online full-train actor requires a non-negative integer worker_id")
        snapshot = validate_online_full_train_actor_config(config_snapshot)
        from swiftgnas.execution.runtime.canonical_reference import enable_execution_determinism_v1

        self._execution_determinism_mode = enable_execution_determinism_v1(snapshot["execution_determinism_mode"])
        expected_device = str(snapshot["expected_device"])
        cuda_available = bool(torch.cuda.is_available())
        if expected_device == "cuda":
            if not cuda_available:
                raise RuntimeError(
                    f"online full-train Ray actor was scheduled with num_gpus=1 but torch.cuda.is_available() is False inside the actor process (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})"
                )
            device = "cuda:0"
        else:
            device = "cpu"
        dataset = _resolve_object_ref(dataset)
        self.dataset = dataset.to(device) if hasattr(dataset, "to") else dataset
        from swiftgnas.execution.runtime.domains import ensure_domain_registered
        from swiftgnas.ir.registry import load_registry

        ensure_domain_registered(getattr(self.dataset, "domain", "gnn"))
        self.worker_id = int(worker_id)
        self.device = device
        self.config_snapshot = snapshot
        self._worker = LocalFullTrainWorkerV1(
            self.worker_id,
            dataset=self.dataset,
            registry=load_registry(),
            device=device,
            lr=float(snapshot["lr"]),
            weight_decay=float(snapshot["weight_decay"]),
            batch_size=snapshot["batch_size"],
            fan_out=snapshot["fan_out"],
            eval_device=snapshot["eval_device"],
            **training_streaming_kwargs(snapshot.get("eval_streaming")),
            retain_champion=bool(snapshot["retain_champion"]),
            numerical_failure_protocol=snapshot.get("numerical_failure_protocol"),
            run_telemetry_v1=snapshot.get("run_telemetry_v1", False),
            run_telemetry_journal_dir=snapshot.get("run_telemetry_journal_dir"),
            timing_profile=snapshot.get("timing_profile"),
        )

    def train_candidates(self, proposals: Sequence[Any], epochs: int) -> FullTrainWorkerBatchV1:
        from swiftgnas.execution.trainers.eval_timing import eval_timer

        started = time.perf_counter()
        timer = eval_timer()
        with timer:
            rows = self._worker.train_candidates(list(proposals), epochs=int(epochs))
        busy = time.perf_counter() - started
        eval_seconds = min(max(0.0, float(timer.seconds)), busy)
        return FullTrainWorkerBatchV1(
            worker_id=self.worker_id,
            rows=tuple(rows),
            busy_seconds=busy,
            eval_seconds=eval_seconds,
            eval_timing=timer.observation,
        )

    def retained_champion(self) -> dict[str, Any] | None:
        retained = self._worker.retained_champion()
        return None if retained is None else dict(retained)

    def evaluate_retained_champion(
        self, proposal_id: str, checkpoint_identity: str, eval_device: str | None = None
    ) -> dict[str, Any]:
        return dict(self._worker.evaluate_retained_champion(str(proposal_id), str(checkpoint_identity), eval_device))

    def clear_retained_champion(self) -> None:
        self._worker.clear_retained_champion()
        import torch

        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def device_report(self) -> dict[str, Any]:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        device_name = None
        device_uuid = None
        if cuda_available and self.device.startswith("cuda"):
            device_name = str(torch.cuda.get_device_name(0))
            raw_uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
            if raw_uuid is not None:
                device_uuid = raw_uuid.decode("ascii") if isinstance(raw_uuid, bytes) else str(raw_uuid)
        return {
            "schema": ONLINE_FULL_TRAIN_ACTOR_DEVICE_REPORT_SCHEMA,
            "schema_version": 1,
            "actor_class": RAY_FULL_TRAIN_ACTOR_CLASS,
            "worker_id": self.worker_id,
            "hostname": socket.gethostname(),
            "pid": int(os.getpid()),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "torch_cuda_available": cuda_available,
            "torch_cuda_device_count": int(torch.cuda.device_count()) if cuda_available else 0,
            "device": self.device,
            "device_name": device_name,
            "device_uuid": device_uuid,
            "execution_determinism_mode": self._execution_determinism_mode,
            "retain_champion": bool(self._worker.retain),
            "full_train_epochs": int(self.config_snapshot["full_train_epochs"]),
        }


def _resolve_object_ref(dataset: Any) -> Any:
    try:
        import ray
    except ImportError:
        return dataset
    object_ref = getattr(ray, "ObjectRef", None)
    if object_ref is not None and isinstance(dataset, object_ref):
        return ray.get(dataset)
    return dataset


class RayFullTrainWorkerHandleV1:
    def __init__(
        self,
        worker_id: int,
        actor: Any,
        *,
        ray_api: Any,
        release_timeout_seconds: float = DEFAULT_RELEASE_TIMEOUT_SECONDS,
    ) -> None:
        if isinstance(worker_id, bool) or not isinstance(worker_id, int) or worker_id < 0:
            raise ValueError("online full-train Ray worker handle requires a non-negative integer worker_id")
        if (
            isinstance(release_timeout_seconds, bool)
            or not isinstance(release_timeout_seconds, (int, float))
            or (not math.isfinite(float(release_timeout_seconds)))
            or (float(release_timeout_seconds) <= 0.0)
        ):
            raise ValueError("release_timeout_seconds must be positive")
        self.worker_id = int(worker_id)
        self._actor = actor
        self._ray = ray_api
        self._released = False
        self.release_timeout_seconds = float(release_timeout_seconds)

    @property
    def released(self) -> bool:
        return self._released

    def _require_live(self) -> None:
        if self._released:
            raise RuntimeError(f"online full-train Ray worker {self.worker_id} handle is released (session closed)")

    def submit_train_candidates(self, proposals: Sequence[Any], *, epochs: int) -> Any:
        self._require_live()
        return self._actor.train_candidates.remote(list(proposals), int(epochs))

    def collect_train_candidates(self, future: Any) -> Any:
        self._require_live()
        return self._ray.get(future)

    def cancel_train_candidates(self, future: Any) -> None:
        cancel = getattr(self._ray, "cancel", None)
        if not callable(cancel):
            return
        try:
            cancel(future, force=False)
        except Exception:
            logger.warning("RayFullTrainWorkerHandleV1: ray.cancel failed for worker %d", self.worker_id, exc_info=True)

    def train_candidates(self, proposals: Sequence[Any], *, epochs: int) -> tuple[FullTrainRowV1, ...]:
        payload = self.collect_train_candidates(self.submit_train_candidates(proposals, epochs=epochs))
        return FullTrainWorkerBatchV1.from_payload(payload, worker_id=self.worker_id).rows

    def retained_champion(self) -> Mapping[str, Any] | None:
        self._require_live()
        value = self._ray.get(self._actor.retained_champion.remote())
        return None if value is None else dict(value)

    def evaluate_retained_champion(
        self, proposal_id: str, checkpoint_identity: str, eval_device: str | None = None
    ) -> dict[str, Any]:
        self._require_live()
        return dict(
            self._ray.get(
                self._actor.evaluate_retained_champion.remote(str(proposal_id), str(checkpoint_identity), eval_device)
            )
        )

    def clear_retained_champion(self) -> None:
        if self._released:
            return
        future = self._actor.clear_retained_champion.remote()
        try:
            self._ray.get(future, timeout=self.release_timeout_seconds)
        except Exception:
            logger.warning(
                "RayFullTrainWorkerHandleV1: retained-champion release on worker %d did not complete within %.0fs",
                self.worker_id,
                self.release_timeout_seconds,
                exc_info=True,
            )

    def device_report(self) -> dict[str, Any]:
        self._require_live()
        return dict(self._ray.get(self._actor.device_report.remote()))

    def mark_released(self) -> None:
        self._released = True


def kill_actors(ray_api: Any, actors: Sequence[Any]) -> None:
    for actor in actors:
        try:
            ray_api.kill(actor)
        except Exception:
            logger.warning("OnlineFullTrainRaySessionV1: ray.kill failed", exc_info=True)


@dataclass(slots=True)
class OnlineFullTrainRaySessionV1:
    workers: tuple[RayFullTrainWorkerHandleV1, ...]
    worker_count: int
    actor_config: Mapping[str, Any]
    device_reports: tuple[dict[str, Any], ...]
    started_at_ns: int
    setup_seconds: float
    _ray: Any
    _actors: list[Any]
    _dataset_ref: Any
    _started_perf: float
    _ray_init_by_session: bool = False
    _closed: bool = False
    _telemetry: Mapping[str, Any] | None = None
    session_kind = ONLINE_FULL_TRAIN_RAY_SESSION_KIND

    @classmethod
    def start(
        cls,
        *,
        dataset: Any,
        worker_count: int,
        config_snapshot: Mapping[str, Any],
        num_cpus_per_worker: float = 1.0,
        ray_api: Any = None,
        probe_timeout_seconds: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
        release_timeout_seconds: float = DEFAULT_RELEASE_TIMEOUT_SECONDS,
    ) -> OnlineFullTrainRaySessionV1:
        if isinstance(worker_count, bool) or not isinstance(worker_count, int) or worker_count < 2:
            raise ValueError("online full-train Ray session requires worker_count >= 2")
        positive_args = (("num_cpus_per_worker", num_cpus_per_worker), ("probe_timeout_seconds", probe_timeout_seconds))
        for label, value in positive_args:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or (not math.isfinite(float(value)))
                or (float(value) <= 0.0)
            ):
                raise ValueError(f"{label} must be positive")
        snapshot = validate_online_full_train_actor_config(config_snapshot)
        if int(snapshot["worker_count"]) != int(worker_count):
            raise ValueError("online full-train actor config worker_count differs from the session worker_count")
        ray = _import_ray() if ray_api is None else ray_api
        started_at_ns = time.time_ns()
        started_perf = time.perf_counter()
        ray_init_by_session = False
        if not bool(ray.is_initialized()):
            ray.init(address="local", include_dashboard=False)
            ray_init_by_session = True
        if snapshot["expected_device"] == "cuda":
            try:
                available_gpus = float((ray.cluster_resources() or {}).get("GPU", 0.0))
            except Exception as exc:
                raise RuntimeError("online full-train Ray session could not read the cluster GPU resources") from exc
            if available_gpus < float(worker_count):
                raise RuntimeError(
                    f"online full-train Ray session needs {worker_count} schedulable GPUs (num_gpus=1 per actor) but the Ray runtime reports {available_gpus:g}; check CUDA_VISIBLE_DEVICES / gpu_count"
                )
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ds_cpu = dataset.to("cpu") if hasattr(dataset, "to") else dataset
        dataset_ref = ray.put(ds_cpu)
        actor_class = ray.remote(num_gpus=1, num_cpus=float(num_cpus_per_worker))(RayFullTrainWorkerV1)
        actors: list[Any] = []
        try:
            for worker_id in range(worker_count):
                actors.append(actor_class.remote(worker_id, dataset_ref, dict(snapshot)))
            probe_timeout = float(probe_timeout_seconds)
            try:
                reports = ray.get([actor.device_report.remote() for actor in actors], timeout=probe_timeout)
            except Exception as exc:
                raise RuntimeError(
                    f"online full-train Ray actors did not answer the device probe within {probe_timeout:g}s (actors PENDING for a GPU, or actor construction failed)"
                ) from exc
            device_reports = _validate_device_reports(reports, worker_count=worker_count, snapshot=snapshot)
            for report in device_reports:
                logger.info(
                    "baseline_actor_ready worker=%s pid=%s gpu_uuid=%s cvd=%s host=%s",
                    report.get("worker_id"),
                    report.get("pid"),
                    report.get("device_uuid"),
                    report.get("cuda_visible_devices"),
                    report.get("hostname"),
                )
        except Exception:
            kill_actors(ray, actors)
            raise
        handles = tuple(
            (
                RayFullTrainWorkerHandleV1(index, actor, ray_api=ray, release_timeout_seconds=release_timeout_seconds)
                for index, actor in enumerate(actors)
            )
        )
        return cls(
            workers=handles,
            worker_count=int(worker_count),
            actor_config=snapshot,
            device_reports=device_reports,
            started_at_ns=started_at_ns,
            setup_seconds=time.perf_counter() - started_perf,
            _ray=ray,
            _actors=actors,
            _dataset_ref=dataset_ref,
            _started_perf=started_perf,
            _ray_init_by_session=ray_init_by_session,
        )

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> Mapping[str, Any]:
        if self._closed:
            assert self._telemetry is not None
            return self._telemetry
        teardown_started = time.perf_counter()
        for handle in self.workers:
            handle.mark_released()
        kill_actors(self._ray, self._actors)
        self._actors = []
        self._dataset_ref = None
        try:
            ray_was_up = bool(self._ray.is_initialized())
        except Exception:
            ray_was_up = False
        if ray_was_up:
            try:
                self._ray.shutdown()
            except Exception:
                logger.warning("OnlineFullTrainRaySessionV1: ray.shutdown failed", exc_info=True)
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            logger.warning("OnlineFullTrainRaySessionV1: driver cuda empty_cache failed", exc_info=True)
        teardown_seconds = time.perf_counter() - teardown_started
        allocated_wall_seconds = time.perf_counter() - self._started_perf
        self._closed = True
        self._telemetry = {
            "schema_version": 1,
            "ownership": ONLINE_FULL_TRAIN_RAY_LIFECYCLE_OWNERSHIP,
            "session_kind": ONLINE_FULL_TRAIN_RAY_SESSION_KIND,
            "actor_class": RAY_FULL_TRAIN_ACTOR_CLASS,
            "ray_lifecycle_count": 1,
            "setup_count": 1,
            "shutdown_count": 1,
            "ray_shutdown_executed": ray_was_up,
            "ray_init_by_session": bool(self._ray_init_by_session),
            "worker_count": self.worker_count,
            "started_at_ns": self.started_at_ns,
            "finished_at_ns": time.time_ns(),
            "setup_seconds": self.setup_seconds,
            "teardown_seconds": teardown_seconds,
            "allocated_wall_seconds": allocated_wall_seconds,
            "allocated_gpu_seconds": self.worker_count * allocated_wall_seconds,
            "baseline_included": False,
            "reused_for": ["hierarchical_search", "retained_champion_endpoint"],
            "device_reports": [dict(report) for report in self.device_reports],
            "complete": True,
        }
        return self._telemetry


def _validate_device_reports(
    reports: Any, *, worker_count: int, snapshot: Mapping[str, Any]
) -> tuple[dict[str, Any], ...]:
    if not isinstance(reports, (list, tuple)) or len(reports) != int(worker_count):
        raise RuntimeError("online full-train Ray actors did not all answer the device probe")
    out: list[dict[str, Any]] = []
    for worker_id, report in enumerate(reports):
        if not isinstance(report, Mapping) or report.get("schema") != ONLINE_FULL_TRAIN_ACTOR_DEVICE_REPORT_SCHEMA:
            raise RuntimeError(f"online full-train Ray actor {worker_id} returned an invalid device report")
        if int(report.get("worker_id", -1)) != worker_id:
            raise RuntimeError(f"online full-train Ray actor {worker_id} reports worker_id={report.get('worker_id')!r}")
        device = str(report.get("device", ""))
        if snapshot["expected_device"] == "cuda" and (
            not bool(report.get("torch_cuda_available")) or not device.startswith("cuda")
        ):
            raise RuntimeError(f"online full-train Ray actor {worker_id} did not land on a CUDA device ({device!r})")
        if bool(report.get("retain_champion")) != bool(snapshot["retain_champion"]):
            raise RuntimeError(f"online full-train Ray actor {worker_id} retain_champion differs from the actor config")
        out.append(dict(report))
    if snapshot["expected_device"] == "cuda":
        uuids = [str(report["device_uuid"]) for report in out if report.get("device_uuid")]
        if len(set(uuids)) != len(uuids):
            raise RuntimeError(
                "online full-train Ray actors report duplicate GPU UUIDs (actors must occupy distinct physical GPUs): "
                + ", ".join(uuids)
            )
    return tuple(out)


__all__ = [
    "ONLINE_FULL_TRAIN_ACTOR_DEVICE_REPORT_SCHEMA",
    "ONLINE_FULL_TRAIN_RAY_LIFECYCLE_OWNERSHIP",
    "ONLINE_FULL_TRAIN_RAY_SESSION_KIND",
    "RAY_FULL_TRAIN_ACTOR_CLASS",
    "OnlineFullTrainRaySessionV1",
    "RayFullTrainWorkerHandleV1",
    "RayFullTrainWorkerV1",
    "kill_actors",
    "validate_online_full_train_actor_config",
]
