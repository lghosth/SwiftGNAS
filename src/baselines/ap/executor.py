from __future__ import annotations
import logging
import math
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from swiftgnas.execution.eval_streaming import (
    evaluation_streaming_kwargs,
    streaming_inference_receipt,
    training_streaming_kwargs,
)
from swiftgnas.execution.trainers.eval_timing import build_eval_timing_by_worker
from swiftgnas.runtime.method.fidelity_budget import BUDGET_STAGE_FULL_TRAIN_ONLINE, FULL_TRAIN_ONLINE_V1
from swiftgnas.runtime.method.prefix_policy_feedback import HierarchicalOutcome, OutcomeKind

logger = logging.getLogger(__name__)
ONLINE_FULL_TRAIN_PROVIDER_NAME = "online_full_train_hierarchical_v1"
ONLINE_FULL_TRAIN_PROTOCOL = "online_full_train_fresh_v1"
ONLINE_FULL_TRAIN_ROUND_SCHEMA = "OnlineFullTrainRoundV1"
ONLINE_FULL_TRAIN_SUMMARY_SCHEMA = "OnlineFullTrainSearchSummaryV1"
ONLINE_FULL_TRAIN_ENDPOINT_PROTOCOL = "retained_search_champion_same_model_eval_v1"


@dataclass(frozen=True, slots=True)
class FullTrainCandidateResultV1:
    proposal_id: str
    worker_id: int
    validation_accuracy: float
    trained_epochs: int
    wall_seconds: float
    eval_seconds: float
    checkpoint_identity: str
    model_seed: int
    run_telemetry: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.proposal_id or not self.checkpoint_identity:
            raise ValueError("full-train candidate result requires proposal and checkpoint identities")
        if self.worker_id < 0 or self.trained_epochs < 1 or self.model_seed < 0:
            raise ValueError("full-train candidate result has invalid worker/depth/seed")
        if not 0.0 <= float(self.validation_accuracy) <= 1.0:
            raise ValueError("full-train candidate validation_accuracy must be in [0, 1]")
        if self.wall_seconds < 0.0 or self.eval_seconds < 0.0 or self.eval_seconds > self.wall_seconds + 1e-06:
            raise ValueError("full-train candidate timing is invalid")


@dataclass(frozen=True, slots=True)
class FullTrainCandidateFailureV1:
    proposal_id: str
    worker_id: int
    model_seed: int
    trained_epochs: int
    wall_seconds: float
    numerical_failure: Mapping[str, Any]
    eval_seconds: float = 0.0
    run_telemetry: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.proposal_id:
            raise ValueError("full-train candidate failure requires proposal_id")
        if self.worker_id < 0 or self.model_seed < 0:
            raise ValueError("full-train candidate failure has invalid worker/seed")
        if isinstance(self.trained_epochs, bool) or not isinstance(self.trained_epochs, int) or self.trained_epochs < 0:
            raise ValueError("full-train candidate failure trained_epochs must be a non-negative integer")
        if not math.isfinite(float(self.wall_seconds)) or float(self.wall_seconds) < 0.0:
            raise ValueError("full-train candidate failure wall_seconds must be finite and non-negative")
        if not isinstance(self.numerical_failure, Mapping) or not self.numerical_failure:
            raise ValueError("full-train candidate failure requires the audit envelope")
        object.__setattr__(self, "numerical_failure", dict(self.numerical_failure))


FullTrainRowV1 = FullTrainCandidateResultV1 | FullTrainCandidateFailureV1


class FullTrainWorkerV1(Protocol):
    worker_id: int

    def train_candidates(self, proposals: Sequence[Any], *, epochs: int) -> tuple[FullTrainRowV1, ...]: ...

    def retained_champion(self) -> Mapping[str, Any] | None: ...

    def evaluate_retained_champion(
        self, proposal_id: str, checkpoint_identity: str, eval_device: str | None = None
    ) -> dict[str, Any]: ...

    def clear_retained_champion(self) -> None: ...


def full_train_checkpoint_identity_v1(*, proposal_id: str, model_seed: int, epochs: int) -> str:
    from swiftgnas.evidence.prefix_policy_artifacts import digest_json

    return digest_json(
        {
            "protocol": ONLINE_FULL_TRAIN_PROTOCOL,
            "proposal_id": proposal_id,
            "seed_contract": "proposal_model_seed_v1",
            "model_init_seed": int(model_seed),
            "training_seed": int(model_seed),
            "trained_epochs": int(epochs),
        }
    )


class LocalFullTrainWorkerV1:
    def __init__(
        self,
        worker_id: int,
        *,
        dataset: Any,
        registry: Any,
        device: str,
        lr: float,
        weight_decay: float,
        batch_size: int | None,
        fan_out: Sequence[int] | None,
        eval_device: str | None,
        retain_champion: bool,
        eval_streaming: Any = None,
        numerical_failure_protocol: str | None = None,
        run_telemetry_v1: bool = False,
        run_telemetry_journal_dir: str | None = None,
        timing_profile: str | None = None,
    ) -> None:
        self.worker_id = int(worker_id)
        self.dataset = dataset
        self.registry = registry
        self.device = str(device)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = batch_size
        self.fan_out = fan_out
        from swiftgnas.execution.eval_streaming import validate_training_streaming

        self.eval_device = eval_device
        self.eval_streaming = validate_training_streaming(eval_streaming, eval_device)
        self.retain = bool(retain_champion)
        from swiftgnas.execution.numerical_failure import normalize_numerical_failure_protocol

        self.numerical_failure_protocol = normalize_numerical_failure_protocol(numerical_failure_protocol)
        if type(run_telemetry_v1) is not bool:
            raise ValueError("run_telemetry_v1 must be boolean")
        self.run_telemetry_v1 = run_telemetry_v1
        self.run_telemetry_journal_dir = run_telemetry_journal_dir
        self.timing_profile = timing_profile
        self._retained: dict[str, Any] | None = None

    def train_candidates(
        self, proposals: Sequence[Any], *, epochs: int
    ) -> tuple[FullTrainCandidateResultV1 | FullTrainCandidateFailureV1, ...]:
        import torch
        from swiftgnas.execution.numerical_failure import (
            CandidateNumericalFailure,
            normalize_failure_detail,
            numerical_failure_detail,
        )
        from swiftgnas.execution.runtime import DAGRuntimeModel
        from swiftgnas.execution.trainers.eval_timing import eval_timer, merge_eval_timer
        from swiftgnas.execution.trainers.kernels import train_standalone
        from swiftgnas.execution.trainers.run_telemetry import collection_scope

        cuda_devices: list[int] = []
        if self.device.startswith("cuda") and torch.cuda.is_available():
            parsed = torch.device(self.device)
            cuda_devices = [torch.cuda.current_device() if parsed.index is None else int(parsed.index)]
        rows: list[FullTrainCandidateResultV1 | FullTrainCandidateFailureV1] = []
        for item in proposals:
            proposal_id = str(item.proposal_id)
            seed = int(item.model_seed)
            started = time.perf_counter()
            model: Any = None
            with (
                collection_scope(
                    self.run_telemetry_v1,
                    journal_dir=self.run_telemetry_journal_dir,
                    timing_profile=self.timing_profile,
                    instance_ids=[proposal_id],
                    scope_id=f"ap:{proposal_id}",
                    stage="search",
                    worker_id=self.worker_id,
                    device=self.device,
                    fidelity="full",
                    includes_model_construction=True,
                ) as trace,
                torch.random.fork_rng(devices=cuda_devices),
            ):
                torch.manual_seed(seed)
                model = DAGRuntimeModel(
                    resolved_dag=item.proposal.dag,
                    registry=self.registry,
                    input_shape=self.dataset.input_shape,
                    num_classes=self.dataset.num_classes,
                ).to(self.device)
                timer = eval_timer()
                failure: dict[str, Any] | None = None
                try:
                    with timer:
                        val_acc, test_acc = train_standalone(
                            model,
                            self.dataset,
                            num_epochs=int(epochs),
                            lr=self.lr,
                            weight_decay=self.weight_decay,
                            batch_size=self.batch_size,
                            fan_out=self.fan_out,
                            seed=seed,
                            device=self.device,
                            evaluation_roles="val_only",
                            eval_device=self.eval_device,
                            **training_streaming_kwargs(self.eval_streaming),
                            **{"run_telemetry": trace} if trace is not None else {},
                        )
                except CandidateNumericalFailure as error:
                    if self.numerical_failure_protocol is None:
                        raise
                    detail = numerical_failure_detail(error) or {}
                    if trace is not None:
                        trace.terminal(
                            proposal_id,
                            status="numerical_failure",
                            epoch=int(detail.get("completed_epochs", 0)),
                            reason=str(error),
                        )
                    failure = normalize_failure_detail(
                        {
                            **detail,
                            "instance": proposal_id,
                            "phase": "search",
                            "worker_id": self.worker_id,
                            "location": "online_full_train_standalone",
                            "fidelity_mode": FULL_TRAIN_ONLINE_V1,
                            "elapsed_seconds": time.perf_counter() - started,
                        }
                    )
            wall = time.perf_counter() - started
            if failure is not None:
                merge_eval_timer(timer)
                rows.append(
                    FullTrainCandidateFailureV1(
                        proposal_id=proposal_id,
                        worker_id=self.worker_id,
                        model_seed=seed,
                        trained_epochs=int(failure.get("completed_epochs", 0)),
                        wall_seconds=wall,
                        numerical_failure=dict(failure),
                        eval_seconds=min(max(0.0, float(timer.seconds)), wall),
                        run_telemetry=trace.for_instance(proposal_id) if trace is not None else None,
                    )
                )
                if cuda_devices:
                    del model
                    torch.cuda.empty_cache()
                continue
            if test_acc is not None:
                raise RuntimeError("online full-train baseline must stay validation-only during search")
            eval_seconds = min(max(0.0, float(timer.seconds)), wall)
            merge_eval_timer(timer)
            identity = full_train_checkpoint_identity_v1(proposal_id=proposal_id, model_seed=seed, epochs=int(epochs))
            if self.retain:
                retained = self._retained
                if retained is None or (-float(val_acc), proposal_id) < (
                    -float(retained["validation_accuracy"]),
                    str(retained["proposal_id"]),
                ):
                    self._retained = {
                        "proposal_id": proposal_id,
                        "checkpoint_identity": identity,
                        "validation_accuracy": float(val_acc),
                        "model": model,
                        **training_streaming_kwargs(self.eval_streaming),
                    }
                elif cuda_devices:
                    del model
                    torch.cuda.empty_cache()
            elif cuda_devices:
                del model
                torch.cuda.empty_cache()
            rows.append(
                FullTrainCandidateResultV1(
                    proposal_id=proposal_id,
                    worker_id=self.worker_id,
                    validation_accuracy=float(val_acc),
                    trained_epochs=int(epochs),
                    wall_seconds=wall,
                    eval_seconds=eval_seconds,
                    checkpoint_identity=identity,
                    model_seed=seed,
                    run_telemetry=trace.for_instance(proposal_id) if trace is not None else None,
                )
            )
        return tuple(rows)

    def retained_champion(self) -> Mapping[str, Any] | None:
        if self._retained is None:
            return None
        return {key: value for key, value in self._retained.items() if key != "model"}

    def evaluate_retained_champion(
        self, proposal_id: str, checkpoint_identity: str, eval_device: str | None = None
    ) -> dict[str, Any]:
        from swiftgnas.execution.trainers.eval_timing import eval_timer
        from swiftgnas.execution.trainers.kernels import _eval_val_test

        retained = self._retained
        try:
            if retained is None:
                raise RuntimeError("no retained search champion on this worker")
            if retained["proposal_id"] != proposal_id or retained["checkpoint_identity"] != checkpoint_identity:
                raise ValueError("retained search champion identity mismatch")
            with eval_timer() as endpoint_timer:
                val_acc, test_acc = _eval_val_test(
                    retained["model"],
                    self.dataset,
                    evaluation_roles="val_and_test",
                    eval_device=eval_device,
                    **evaluation_streaming_kwargs(retained.get("eval_streaming")),
                )
            if test_acc is None:
                raise RuntimeError("retained search champion did not produce test accuracy")
            row: dict[str, Any] = {
                **streaming_inference_receipt(retained.get("eval_streaming")),
                "schema": "RetainedSearchChampionEvaluationV1",
                "proposal_id": proposal_id,
                "checkpoint_identity": checkpoint_identity,
                "validation_accuracy": float(val_acc),
                "test_accuracy": float(test_acc),
                "eval_seconds": float(endpoint_timer.seconds),
            }
            if endpoint_timer.observation is not None:
                row["eval_timing"] = dict(endpoint_timer.observation)
            return row
        finally:
            self._retained = None

    def clear_retained_champion(self) -> None:
        self._retained = None


@dataclass(frozen=True, slots=True)
class OnlineFullTrainExecutionV1:
    round_id: int
    attempt_id: str
    results: tuple[FullTrainRowV1, ...]
    telemetry: Mapping[str, Any]


EXECUTION_SEQUENTIAL_WORKERS = "sequential_workers"
EXECUTION_PARALLEL_RAY_ACTORS = "parallel_ray_actors"
EVAL_ACCOUNTING_IN_PROCESS_V1 = "in_process_worker_eval_propagated_to_stage_timer_v1"
EVAL_ACCOUNTING_RAY_ACTOR_CRITICAL_PATH_V1 = "ray_actor_critical_path_eval_v1"
ONLINE_FULL_TRAIN_RAY_SESSION_KIND = "online_full_train_ray_actors_v1"
ONLINE_FULL_TRAIN_ACTOR_CONFIG_SCHEMA = "OnlineFullTrainActorConfigV1"
AuthenticateWorkerRows = Callable[[int, Sequence[Any], Sequence[FullTrainRowV1]], None]


def _finite_non_negative(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"remote full-train worker {name} must be a number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"remote full-train worker {name} must be finite and non-negative")
    return result


@dataclass(frozen=True, slots=True)
class FullTrainWorkerBatchV1:
    worker_id: int
    rows: tuple[FullTrainCandidateResultV1 | FullTrainCandidateFailureV1, ...]
    busy_seconds: float
    eval_seconds: float
    eval_timing: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.worker_id, bool) or not isinstance(self.worker_id, int) or self.worker_id < 0:
            raise ValueError("remote full-train worker batch requires a non-negative integer worker_id")
        if not isinstance(self.rows, tuple) or any(
            (not isinstance(row, (FullTrainCandidateResultV1, FullTrainCandidateFailureV1)) for row in self.rows)
        ):
            raise TypeError(
                "remote full-train worker batch rows must be a tuple of FullTrainCandidateResultV1 or FullTrainCandidateFailureV1"
            )
        busy = _finite_non_negative(self.busy_seconds, "busy_seconds")
        eval_seconds = _finite_non_negative(self.eval_seconds, "eval_seconds")
        if eval_seconds > busy + 1e-06:
            raise ValueError("remote full-train worker eval_seconds exceeds its busy_seconds")
        if self.eval_timing is not None and (not isinstance(self.eval_timing, Mapping)):
            raise TypeError("remote full-train worker eval_timing must be a mapping or None")
        object.__setattr__(self, "busy_seconds", busy)
        object.__setattr__(self, "eval_seconds", min(eval_seconds, busy))

    @classmethod
    def from_payload(cls, payload: Any, *, worker_id: int) -> FullTrainWorkerBatchV1:
        if isinstance(payload, FullTrainWorkerBatchV1):
            if payload.worker_id != int(worker_id):
                raise ValueError("remote full-train worker batch carries a wrong worker identity")
            return payload
        if not isinstance(payload, (tuple, list)) or len(payload) != 3:
            raise TypeError("remote full-train worker must return (rows, busy_seconds, eval_seconds)")
        rows, busy, eval_seconds = payload
        if not isinstance(rows, (tuple, list)):
            raise TypeError("remote full-train worker rows must be a sequence")
        return cls(worker_id=int(worker_id), rows=tuple(rows), busy_seconds=busy, eval_seconds=eval_seconds)


@dataclass(frozen=True, slots=True)
class FullTrainAssignmentsExecutionV1:
    rows_by_worker: Mapping[int, tuple[FullTrainRowV1, ...]]
    per_worker_busy_seconds: Mapping[int, float]
    per_worker_eval_seconds: Mapping[int, float]
    dispatch_seconds: float
    inclusive_seconds: float
    per_worker_eval_timing: Mapping[int, Mapping[str, Any] | None] | None = None


class FullTrainWorkerExecutorV1(Protocol):
    execution: str
    execution_note: str
    eval_accounting: str

    def run(
        self,
        workers: Sequence[Any],
        assignments: Mapping[int, Sequence[Any]],
        *,
        epochs: int,
        authenticate: AuthenticateWorkerRows,
    ) -> FullTrainAssignmentsExecutionV1: ...


class SequentialWorkerExecutorV1:
    execution = EXECUTION_SEQUENTIAL_WORKERS
    execution_note = "workers execute one after another in the driver process; inclusive wall is the SUM of worker busy seconds (single worker = the single-GPU baseline; several workers = CPU/mock data-path verification, not a parallel wall-clock measurement)"
    eval_accounting = EVAL_ACCOUNTING_IN_PROCESS_V1

    def run(
        self,
        workers: Sequence[Any],
        assignments: Mapping[int, Sequence[Any]],
        *,
        epochs: int,
        authenticate: AuthenticateWorkerRows,
    ) -> FullTrainAssignmentsExecutionV1:
        from swiftgnas.execution.trainers.eval_timing import eval_timer, merge_eval_timer

        inclusive_started = time.perf_counter()
        rows_by_worker: dict[int, tuple[FullTrainRowV1, ...]] = {}
        per_worker_busy: dict[int, float] = {}
        per_worker_eval: dict[int, float] = {}
        per_worker_timing: dict[int, Mapping[str, Any] | None] = {}
        for worker_id in sorted(assignments):
            items = list(assignments[worker_id])
            if not items:
                continue
            worker_started = time.perf_counter()
            worker_timer = eval_timer()
            with worker_timer:
                worker_rows = workers[worker_id].train_candidates(items, epochs=int(epochs))
            merge_eval_timer(worker_timer)
            per_worker_timing[worker_id] = worker_timer.observation
            per_worker_busy[worker_id] = time.perf_counter() - worker_started
            per_worker_eval[worker_id] = sum((float(getattr(row, "eval_seconds", 0.0)) for row in worker_rows))
            authenticate(worker_id, items, worker_rows)
            rows_by_worker[worker_id] = tuple(worker_rows)
        return FullTrainAssignmentsExecutionV1(
            rows_by_worker=rows_by_worker,
            per_worker_busy_seconds=per_worker_busy,
            per_worker_eval_seconds=per_worker_eval,
            dispatch_seconds=0.0,
            inclusive_seconds=time.perf_counter() - inclusive_started,
            per_worker_eval_timing=per_worker_timing,
        )


class RemoteFullTrainWorkerV1(Protocol):
    worker_id: int

    def submit_train_candidates(self, proposals: Sequence[Any], *, epochs: int) -> Any: ...

    def collect_train_candidates(self, future: Any) -> Any: ...


class ParallelRemoteWorkerExecutorV1:
    execution = EXECUTION_PARALLEL_RAY_ACTORS
    execution_note = "every worker's assignment is submitted to its remote actor up-front and the results are gathered afterwards; inclusive wall is the driver-side submit-to-last-result span (about the slowest actor plus transport, not the sum of worker busy seconds); per-worker busy/eval seconds are measured inside the actors"
    eval_accounting = EVAL_ACCOUNTING_RAY_ACTOR_CRITICAL_PATH_V1

    def run(
        self,
        workers: Sequence[Any],
        assignments: Mapping[int, Sequence[Any]],
        *,
        epochs: int,
        authenticate: AuthenticateWorkerRows,
    ) -> FullTrainAssignmentsExecutionV1:
        for worker in workers:
            if not callable(getattr(worker, "submit_train_candidates", None)) or not callable(
                getattr(worker, "collect_train_candidates", None)
            ):
                raise TypeError("parallel full-train execution requires remote workers with submit/collect methods")
        inclusive_started = time.perf_counter()
        pending: list[tuple[int, list[Any], Any]] = []
        for worker_id in sorted(assignments):
            items = list(assignments[worker_id])
            if not items:
                continue
            pending.append((worker_id, items, workers[worker_id].submit_train_candidates(items, epochs=int(epochs))))
        dispatch_seconds = time.perf_counter() - inclusive_started
        rows_by_worker: dict[int, tuple[FullTrainRowV1, ...]] = {}
        per_worker_busy: dict[int, float] = {}
        per_worker_eval: dict[int, float] = {}
        per_worker_timing: dict[int, Mapping[str, Any] | None] = {}
        collected = 0
        try:
            for worker_id, items, future in pending:
                payload = workers[worker_id].collect_train_candidates(future)
                collected += 1
                batch = FullTrainWorkerBatchV1.from_payload(payload, worker_id=worker_id)
                authenticate(worker_id, items, batch.rows)
                rows_by_worker[worker_id] = batch.rows
                per_worker_busy[worker_id] = batch.busy_seconds
                per_worker_eval[worker_id] = batch.eval_seconds
                per_worker_timing[worker_id] = batch.eval_timing
                logger.info(
                    "baseline_worker_collected worker=%d round=%s candidates=%d busy_s=%.3f eval_s=%.3f",
                    worker_id,
                    getattr(items[0], "round_id", None),
                    len(batch.rows),
                    batch.busy_seconds,
                    batch.eval_seconds,
                )
        except BaseException:
            for worker_id, _items, future in pending[collected:]:
                cancel = getattr(workers[worker_id], "cancel_train_candidates", None)
                if callable(cancel):
                    cancel(future)
            raise
        return FullTrainAssignmentsExecutionV1(
            rows_by_worker=rows_by_worker,
            per_worker_busy_seconds=per_worker_busy,
            per_worker_eval_seconds=per_worker_eval,
            dispatch_seconds=dispatch_seconds,
            inclusive_seconds=time.perf_counter() - inclusive_started,
            per_worker_eval_timing=per_worker_timing,
        )


class _ExecutorContract:
    def __init__(
        self,
        *,
        workers: Sequence[FullTrainWorkerV1],
        arm_identity: str,
        placement_schema_version: int,
        placement_estimator_context_digest: str | None,
        placement_contract_digest: str | None,
        runtime_effective_digest: str | None,
        cost_contract_digest: str | None,
    ) -> None:
        self.fidelity_mode = FULL_TRAIN_ONLINE_V1
        self.workers = tuple(workers)
        self.arm_identity = str(arm_identity)
        self.placement_schema_version = int(placement_schema_version)
        self.placement_estimator_context_digest = placement_estimator_context_digest
        self.placement_contract_digest = placement_contract_digest
        self.runtime_effective_digest = runtime_effective_digest
        self.cost_contract_digest = cost_contract_digest
        self.c3 = None


class OnlineFullTrainProviderV1:
    fidelity = FULL_TRAIN_ONLINE_V1
    provider_name = ONLINE_FULL_TRAIN_PROVIDER_NAME
    registered_production = True
    test_only = False

    def __init__(
        self,
        *,
        workers: Sequence[FullTrainWorkerV1],
        epochs: int,
        arm_identity: str,
        placement_schema_version: int = 2,
        placement_estimator_context_digest: str | None = None,
        placement_contract_digest: str | None = None,
        runtime_effective_digest: str | None = None,
        cost_contract_digest: str | None = None,
        eval_device: str | None = None,
        worker_executor: FullTrainWorkerExecutorV1 | None = None,
    ) -> None:
        if not workers:
            raise ValueError("online full-train provider requires at least one worker")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("online full-train provider requires a positive integer epochs")
        ids = [int(worker.worker_id) for worker in workers]
        if ids != list(range(len(workers))):
            raise ValueError("online full-train workers must be numbered 0..W-1 in order")
        executor = SequentialWorkerExecutorV1() if worker_executor is None else worker_executor
        if not callable(getattr(executor, "run", None)) or not all(
            (
                isinstance(getattr(executor, name, None), str) and getattr(executor, name)
                for name in ("execution", "execution_note", "eval_accounting")
            )
        ):
            raise TypeError(
                "online full-train worker executor must expose run/execution/execution_note/eval_accounting"
            )
        self.workers = tuple(workers)
        self.epochs = int(epochs)
        self.eval_device = eval_device
        self.worker_executor = executor
        self.executor = _ExecutorContract(
            workers=self.workers,
            arm_identity=arm_identity,
            placement_schema_version=placement_schema_version,
            placement_estimator_context_digest=placement_estimator_context_digest,
            placement_contract_digest=placement_contract_digest,
            runtime_effective_digest=runtime_effective_digest,
            cost_contract_digest=cost_contract_digest,
        )
        self.executions: list[OnlineFullTrainExecutionV1] = []
        self.last_execution: OnlineFullTrainExecutionV1 | None = None

    def _run_assignments(
        self,
        assignments: Mapping[int, Sequence[Any]],
        *,
        round_id: int,
        attempt_id: str,
        placement_digest: str | None,
        placement_evidence: Mapping[str, Any] | None = None,
    ) -> tuple[HierarchicalOutcome, ...]:
        by_id: dict[str, Any] = {}
        pending: dict[int, list[Any]] = {}
        for worker_id in sorted(assignments):
            items = list(assignments[worker_id])
            if not items:
                continue
            for item in items:
                by_id[str(item.proposal_id)] = item
            pending[worker_id] = items
        authenticated: set[int] = set()

        def authenticate(worker_id: int, items: Sequence[Any], worker_rows: Sequence[Any]) -> None:
            authenticated.add(int(worker_id))
            expected = [str(item.proposal_id) for item in items]
            actual = [row.proposal_id for row in worker_rows]
            if sorted(actual) != sorted(expected) or len(set(actual)) != len(actual):
                raise RuntimeError("online full-train worker returned a missing, duplicate or unknown result vector")
            if any((row.worker_id != worker_id for row in worker_rows)):
                raise RuntimeError("online full-train worker result carries a wrong worker identity")
            if any(
                (
                    not isinstance(row, FullTrainCandidateFailureV1) and row.trained_epochs != self.epochs
                    for row in worker_rows
                )
            ):
                raise RuntimeError("online full-train worker trained a different depth than configured")
            for row in worker_rows:
                item = by_id[row.proposal_id]
                if int(row.model_seed) != int(item.model_seed):
                    raise RuntimeError(
                        f"online full-train worker returned model_seed={row.model_seed} for proposal {row.proposal_id!r} whose proposal.model_seed={item.model_seed}"
                    )
                if isinstance(row, FullTrainCandidateFailureV1):
                    from swiftgnas.execution.numerical_failure import normalize_failure_detail

                    detail = normalize_failure_detail(row.numerical_failure)
                    if (
                        detail["instance"] != row.proposal_id
                        or detail["worker_id"] != row.worker_id
                        or detail["completed_epochs"] != row.trained_epochs
                        or (row.trained_epochs > self.epochs)
                    ):
                        raise RuntimeError("online full-train failure identity/workload mismatch")
                    continue
                canonical_identity = full_train_checkpoint_identity_v1(
                    proposal_id=row.proposal_id, model_seed=int(item.model_seed), epochs=self.epochs
                )
                if row.checkpoint_identity != canonical_identity:
                    raise RuntimeError(
                        f"online full-train worker returned a non-canonical checkpoint identity for proposal {row.proposal_id!r} (expected the proposal/seed/E_F execution-contract identity)"
                    )

        logger.info(
            "baseline_round_start round=%d attempt=%s candidates=%d workers=%s epochs=%d",
            round_id,
            attempt_id,
            len(by_id),
            sorted(pending),
            self.epochs,
        )
        from swiftgnas.execution.trainers.dispatch_telemetry import declare_dispatch

        declare_dispatch(
            stage="search",
            instance_ids=[str(item.proposal_id) for items in pending.values() for item in items],
            owners={str(item.proposal_id): worker for worker, items in pending.items() for item in items},
            metadata={
                "attempt_id": attempt_id,
                "round_id": round_id,
                "producer": "AP",
                "placement_digest": placement_digest,
            },
        )
        executed = self.worker_executor.run(self.workers, pending, epochs=self.epochs, authenticate=authenticate)
        if sorted(executed.rows_by_worker) != sorted(pending) or authenticated != set(pending):
            raise RuntimeError(
                "online full-train executor did not return an authenticated result vector for every assigned worker"
            )
        rows: list[FullTrainRowV1] = []
        for worker_id in sorted(executed.rows_by_worker):
            rows.extend(executed.rows_by_worker[worker_id])
        per_worker_busy = {int(key): float(value) for key, value in executed.per_worker_busy_seconds.items()}
        per_worker_eval = {int(key): float(value) for key, value in executed.per_worker_eval_seconds.items()}
        inclusive = float(executed.inclusive_seconds)
        busy_max = max(per_worker_busy.values(), default=0.0)
        non_eval_max = max(
            (max(0.0, busy - per_worker_eval.get(worker_id, 0.0)) for worker_id, busy in per_worker_busy.items()),
            default=0.0,
        )
        eval_critical = min(busy_max, max(0.0, busy_max - non_eval_max))
        rows.sort(key=lambda row: row.proposal_id)
        per_worker_timing = {
            int(worker_id): observation for worker_id, observation in (executed.per_worker_eval_timing or {}).items()
        }
        eval_timing_payload = (
            build_eval_timing_by_worker(per_worker_timing, eval_seconds=per_worker_eval) if per_worker_timing else None
        )
        outcomes: list[HierarchicalOutcome] = []
        for row in rows:
            item = by_id[row.proposal_id]
            if isinstance(row, FullTrainCandidateFailureV1):
                failure = dict(row.numerical_failure)
                outcomes.append(
                    HierarchicalOutcome(
                        proposal_id=row.proposal_id,
                        round_id=int(item.round_id),
                        attempt_id=attempt_id,
                        planned_slot=int(item.planned_slot),
                        bank_id=str(item.bank_id),
                        bank_idx=int(item.bank_idx),
                        runtime_prefix_fingerprint=str(item.runtime_prefix_fingerprint),
                        structure_digest=str(item.structure_digest),
                        action_digest=str(item.action_digest),
                        policy_seed=int(item.policy_seed),
                        model_seed=int(item.model_seed),
                        data_seed=int(item.data_seed),
                        kind=OutcomeKind.NUMERICAL_FAILURE,
                        phase_a_completed=False,
                        fidelity=FULL_TRAIN_ONLINE_V1,
                        trained_epochs=int(row.trained_epochs),
                        budget_stage=BUDGET_STAGE_FULL_TRAIN_ONLINE,
                        failure_detail=str(
                            str(failure.get("kind", "numerical_failure"))
                            + "@"
                            + str(failure.get("location", "online_full_train_standalone"))
                        ),
                        metadata={
                            "numerical_failure_protocol": str(
                                failure.get("numerical_failure_protocol", "numerical_failure_v1")
                            ),
                            "fidelity_mode": FULL_TRAIN_ONLINE_V1,
                            "kind": str(failure.get("kind", "non_finite_loss")),
                            "instance": row.proposal_id,
                            "phase": str(failure.get("phase", "search")),
                            "worker_id": int(row.worker_id),
                            "location": str(failure.get("location", "online_full_train_standalone")),
                            "completed_batches": int(failure.get("completed_batches", 0)),
                            "seed_exposures": int(failure.get("seed_exposures", 0)),
                            "completed_epochs": int(row.trained_epochs),
                            "elapsed_seconds": float(failure.get("elapsed_seconds", row.wall_seconds)),
                        },
                    )
                )
                continue
            outcomes.append(
                HierarchicalOutcome(
                    proposal_id=row.proposal_id,
                    round_id=int(item.round_id),
                    attempt_id=attempt_id,
                    planned_slot=int(item.planned_slot),
                    bank_id=str(item.bank_id),
                    bank_idx=int(item.bank_idx),
                    runtime_prefix_fingerprint=str(item.runtime_prefix_fingerprint),
                    structure_digest=str(item.structure_digest),
                    action_digest=str(item.action_digest),
                    policy_seed=int(item.policy_seed),
                    model_seed=int(item.model_seed),
                    data_seed=int(item.data_seed),
                    kind=OutcomeKind.COMPLETE_SUCCESS,
                    phase_a_completed=False,
                    fidelity=FULL_TRAIN_ONLINE_V1,
                    validation_accuracy=float(row.validation_accuracy),
                    score_epochs=self.epochs,
                    trained_epochs=self.epochs,
                    budget_stage=BUDGET_STAGE_FULL_TRAIN_ONLINE,
                    metadata={
                        "fidelity_mode": FULL_TRAIN_ONLINE_V1,
                        "budget_stage": BUDGET_STAGE_FULL_TRAIN_ONLINE,
                        "trained_epochs": self.epochs,
                        "score_epochs": self.epochs,
                        "worker_id": int(row.worker_id),
                        "wall_seconds": float(row.wall_seconds),
                        "eval_seconds": float(row.eval_seconds),
                        "checkpoint_identity": row.checkpoint_identity,
                    },
                )
            )
        worker_count = len(self.workers)
        telemetry: dict[str, Any] = {
            "schema_version": 1,
            "fidelity_mode": FULL_TRAIN_ONLINE_V1,
            "provider": ONLINE_FULL_TRAIN_PROVIDER_NAME,
            "execution": str(self.worker_executor.execution),
            "execution_note": str(self.worker_executor.execution_note),
            "worker_count": worker_count,
            "full_train_count": len(rows),
            "full_train_epochs": self.epochs,
            "attempt_setup_seconds": 0.0,
            "attempt_cleanup_seconds": 0.0,
            "full_train_dispatch_seconds": float(executed.dispatch_seconds),
            "full_train_inclusive_seconds": inclusive,
            "full_train_per_worker_busy_seconds": {
                worker_id: per_worker_busy.get(worker_id, 0.0) for worker_id in range(worker_count)
            },
            "full_train_per_worker_eval_seconds": {
                worker_id: per_worker_eval.get(worker_id, 0.0) for worker_id in range(worker_count)
            },
            "worker_busy_max_seconds": busy_max,
            "worker_seconds": {
                "busy": sum(per_worker_busy.values()),
                "eval": sum(per_worker_eval.values()),
                "non_eval": sum(per_worker_busy.values()) - sum(per_worker_eval.values()),
            },
            "eval_critical_path_seconds": eval_critical,
            "eval_critical_path_source": "worker_busy_minus_non_eval_max_critical_path_v1",
            "search_total_busy_max_seconds": busy_max,
            "search_non_eval_wall_seconds": busy_max - eval_critical,
            "placement_digest": placement_digest,
            "full_train_round": {
                "schema": ONLINE_FULL_TRAIN_ROUND_SCHEMA,
                "schema_version": 1,
                "round_id": int(round_id),
                "attempt_id": attempt_id,
                "trained_epochs": self.epochs,
                "results": [
                    {
                        "proposal_id": row.proposal_id,
                        "worker_id": row.worker_id,
                        "numerical_failure": dict(row.numerical_failure),
                        "trained_epochs": row.trained_epochs,
                        "wall_seconds": row.wall_seconds,
                        "model_seed": row.model_seed,
                    }
                    if isinstance(row, FullTrainCandidateFailureV1)
                    else {
                        "proposal_id": row.proposal_id,
                        "worker_id": row.worker_id,
                        "validation_accuracy": row.validation_accuracy,
                        "trained_epochs": row.trained_epochs,
                        "wall_seconds": row.wall_seconds,
                        "eval_seconds": row.eval_seconds,
                        "checkpoint_identity": row.checkpoint_identity,
                        "model_seed": row.model_seed,
                    }
                    for row in rows
                ],
            },
        }
        if placement_evidence is not None:
            telemetry["full_train_placement_v1"] = dict(placement_evidence)
        execution = OnlineFullTrainExecutionV1(
            round_id=int(round_id), attempt_id=attempt_id, results=tuple(rows), telemetry=telemetry
        )
        if eval_timing_payload is not None:
            telemetry["eval_timing_by_worker"] = eval_timing_payload
        from swiftgnas.execution.trainers.run_telemetry import observations_from_rows

        observations = observations_from_rows(rows)
        if observations:
            telemetry["run_telemetry_v1"] = observations
        self.executions.append(execution)
        self.last_execution = execution
        logger.info(
            "baseline_round_evaluated round=%d attempt=%s candidates=%d inclusive_s=%.3f commit=pending",
            round_id,
            attempt_id,
            len(rows),
            inclusive,
        )
        return tuple(outcomes)

    def evaluate(self, proposals: Sequence[Any], *, round_id: int, attempt_id: str) -> Sequence[Any]:
        return self._run_assignments(
            {0: list(proposals)}, round_id=int(round_id), attempt_id=attempt_id, placement_digest=None
        )

    def dispatch(
        self,
        proposals: Sequence[Any],
        *,
        attempt_id: str,
        placement: Any,
        expected_owner_claims: Mapping[str, Mapping[str, Any]],
    ) -> tuple[HierarchicalOutcome, ...]:
        from swiftgnas.runtime.method.paper_runtime import validate_owner_claim_vector_v1
        from swiftgnas.plan.prefix_chunk_planner import validate_chunk_partition, verify_placement_plan_for_dispatch

        verify_placement_plan_for_dispatch(
            placement,
            proposals=proposals,
            attempt_id=attempt_id,
            expected_schema_version=self.executor.placement_schema_version,
            expected_estimator_context_digest=self.executor.placement_estimator_context_digest,
            expected_placement_contract_digest=self.executor.placement_contract_digest,
            expected_runtime_effective_digest=self.executor.runtime_effective_digest,
            expected_cost_contract_digest=self.executor.cost_contract_digest,
        )
        by_id = {str(item.proposal_id): item for item in proposals}
        if len(by_id) != len(proposals):
            raise ValueError("online full-train dispatch proposals contain duplicates")
        if set(expected_owner_claims) != set(by_id):
            raise ValueError("online full-train dispatch owner claims do not cover the proposal vector")
        validate_owner_claim_vector_v1(
            proposals_by_id=by_id, attempt_id=attempt_id, placement=placement, owner_claims=expected_owner_claims
        )
        prefix_proposals: dict[str, list[str]] = defaultdict(list)
        for item in proposals:
            prefix_proposals[str(item.runtime_prefix_fingerprint)].append(str(item.proposal_id))
        for proposal_ids in prefix_proposals.values():
            proposal_ids.sort()
        validate_chunk_partition(placement.tasks, prefix_proposals)
        if placement.placements[0].worker_count != len(self.workers):
            raise ValueError("online full-train dispatch worker count differs from placement")
        assignments: dict[int, list[Any]] = defaultdict(list)
        for task, slot in zip(placement.tasks, placement.placements, strict=True):
            for proposal_id in task.ordered_proposal_ids:
                assignments[int(slot.assigned_worker_id)].append(by_id[proposal_id])
        round_ids = {int(item.round_id) for item in proposals}
        if len(round_ids) != 1:
            raise ValueError("online full-train dispatch proposals span several rounds")
        from swiftgnas.plan.prefix_chunk_planner import BASELINE_PLACEMENT_POLICY_FULL_TRAIN_EQUAL_COUNT

        evidence_kwargs = {}
        if (
            getattr(getattr(placement, "cost_contract", None), "baseline_placement_policy", None)
            == BASELINE_PLACEMENT_POLICY_FULL_TRAIN_EQUAL_COUNT
        ):
            evidence_kwargs["placement_evidence"] = placement.to_dict()
        return self._run_assignments(
            assignments,
            round_id=round_ids.pop(),
            attempt_id=attempt_id,
            placement_digest=str(getattr(placement, "placement_digest", "")) or None,
            **evidence_kwargs,
        )

    def retained_champions(self) -> dict[int, Mapping[str, Any]]:
        out: dict[int, Mapping[str, Any]] = {}
        for worker in self.workers:
            retained = worker.retained_champion()
            if retained is not None:
                out[int(worker.worker_id)] = retained
        return out

    def evaluate_retained_champion(
        self, *, worker_id: int, proposal_id: str, checkpoint_identity: str, eval_device: str | None = None
    ) -> dict[str, Any]:
        if worker_id < 0 or worker_id >= len(self.workers):
            raise ValueError("retained search champion has an invalid worker identity")
        try:
            return self.workers[worker_id].evaluate_retained_champion(proposal_id, checkpoint_identity, eval_device)
        finally:
            for worker in self.workers:
                worker.clear_retained_champion()

    def clear_retained_champions(self) -> None:
        for worker in self.workers:
            worker.clear_retained_champion()

    def close(self) -> None:
        return None


__all__ = [
    "EVAL_ACCOUNTING_IN_PROCESS_V1",
    "EVAL_ACCOUNTING_RAY_ACTOR_CRITICAL_PATH_V1",
    "EXECUTION_PARALLEL_RAY_ACTORS",
    "EXECUTION_SEQUENTIAL_WORKERS",
    "FullTrainAssignmentsExecutionV1",
    "FullTrainCandidateResultV1",
    "FullTrainWorkerBatchV1",
    "FullTrainWorkerExecutorV1",
    "FullTrainWorkerV1",
    "LocalFullTrainWorkerV1",
    "ONLINE_FULL_TRAIN_ACTOR_CONFIG_SCHEMA",
    "ONLINE_FULL_TRAIN_ENDPOINT_PROTOCOL",
    "ONLINE_FULL_TRAIN_PROTOCOL",
    "ONLINE_FULL_TRAIN_PROVIDER_NAME",
    "ONLINE_FULL_TRAIN_RAY_SESSION_KIND",
    "ONLINE_FULL_TRAIN_ROUND_SCHEMA",
    "ONLINE_FULL_TRAIN_SUMMARY_SCHEMA",
    "OnlineFullTrainExecutionV1",
    "OnlineFullTrainProviderV1",
    "ParallelRemoteWorkerExecutorV1",
    "RemoteFullTrainWorkerV1",
    "SequentialWorkerExecutorV1",
    "full_train_checkpoint_identity_v1",
]
