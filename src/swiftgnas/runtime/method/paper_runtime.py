from __future__ import annotations
import hashlib
import math
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol
import torch
from swiftgnas.c3.post_phase_a_c3 import C3RoundDecisionV1, PhaseAObservationV1, PostPhaseAC3V1
from swiftgnas.evidence.prefix_policy_artifacts import canonical_json, digest_json
from swiftgnas.execution.runtime.candidate_state import (
    CandidateStateIdentityV1,
    InMemoryCandidateStateStoreV1,
    semantic_digest,
)
from swiftgnas.execution.runtime.canonical_reference import (
    CanonicalReferenceRegistryV1,
    MaterializedReferenceV1,
    ReferenceRequestV1,
    ReferenceTrainingResultV1,
    build_reference_request_v1,
    enable_execution_determinism_v1,
    materialize_reference_v1,
)
from swiftgnas.execution.trainers.eval_timing import (
    build_eval_timing_by_worker,
    combine_eval_timing_observations,
    eval_timer,
    merge_eval_timer,
)
from swiftgnas.execution.trainers.stateful_frozen import (
    DirectFrozenCoexecCandidateV1,
    PhaseACoexecCandidateV1,
    PhaseBCoexecCandidateV1,
    StatefulFrozenConfigV1,
    continue_frozen_coexec_v1,
    continue_frozen_v1,
    run_direct_frozen_coexec_3_v1,
    run_phase_a_coexec_v1,
)
from swiftgnas.plan.prefix_chunk_planner import (
    WEIGHTED_PLACEMENT_SCHEMA_VERSION,
    CandidateOwnerTokenV1,
    ChunkPlacementV1,
    ChunkPlacementV2,
    ChunkTaskV1,
    WeightedPlacementPlanV2,
    placement_runtime_metadata,
    validate_chunk_partition,
    verify_placement_plan_for_dispatch,
)

PAPER_RUNTIME_SCHEMA_VERSION = 1
PAPER_RUNTIME_PROVIDER_NAME = "s3_paper_runtime_v1"
POST_PHASE_A_STATEFUL_COEXEC_1_PLUS_2_V1 = "post_phase_a_stateful_coexec_1_plus_2_v1"
DIRECT_FROZEN_COEXEC_3_V1 = "direct_frozen_coexec_3_v1"
SEQUENTIAL_FULL_1_PLUS_2_V1 = "sequential_full_1_plus_2_v1"
RUNTIME_CALIBRATED_FROZEN_V1 = "runtime_calibrated_frozen_v1"
STAGED_EXIT_FROZEN_V1 = "staged_exit_frozen_v1"
BUDGET_FIDELITY_MODES = frozenset({RUNTIME_CALIBRATED_FROZEN_V1, STAGED_EXIT_FROZEN_V1})
FIDELITY_ALIGNMENT_TRACE_DIGEST_OFF_V1 = "off_v1"
FIDELITY_ALIGNMENT_TRACE_DIGEST_FULL_V1 = "full_v1"
FIDELITY_ALIGNMENT_TRACE_DIGEST_MODES = frozenset(
    {FIDELITY_ALIGNMENT_TRACE_DIGEST_OFF_V1, FIDELITY_ALIGNMENT_TRACE_DIGEST_FULL_V1}
)
PAPER_RUNTIME_FIDELITY_MODES = frozenset(
    {
        POST_PHASE_A_STATEFUL_COEXEC_1_PLUS_2_V1,
        DIRECT_FROZEN_COEXEC_3_V1,
        SEQUENTIAL_FULL_1_PLUS_2_V1,
        RUNTIME_CALIBRATED_FROZEN_V1,
        STAGED_EXIT_FROZEN_V1,
    }
)


@dataclass(frozen=True, slots=True)
class TimedWorkerBatchV1:
    phase: str
    worker_id: int
    rows: tuple[Any, ...]
    wall_seconds: float
    eval_seconds: float | None = 0.0
    eval_timing: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.phase not in {"phase_a", "prune", "phase_b", "phase_b_cleanup", "direct3", "budget", "final"}:
            raise ValueError(f"unknown timed paper worker phase {self.phase!r}")
        if isinstance(self.worker_id, bool) or not isinstance(self.worker_id, int) or self.worker_id < 0:
            raise ValueError("timed paper worker_id must be a non-negative integer")
        if not isinstance(self.rows, tuple):
            raise TypeError("timed paper worker rows must be a tuple")
        if (
            isinstance(self.wall_seconds, bool)
            or not isinstance(self.wall_seconds, (int, float))
            or (not math.isfinite(float(self.wall_seconds)))
            or (float(self.wall_seconds) < 0.0)
        ):
            raise ValueError("timed paper worker wall_seconds must be finite and non-negative")
        object.__setattr__(self, "wall_seconds", float(self.wall_seconds))
        if self.eval_seconds is not None:
            if (
                isinstance(self.eval_seconds, bool)
                or not isinstance(self.eval_seconds, (int, float))
                or (not math.isfinite(float(self.eval_seconds)))
                or (float(self.eval_seconds) < 0.0)
                or (float(self.eval_seconds) > float(self.wall_seconds))
            ):
                raise ValueError("timed paper worker eval_seconds must be finite and within worker wall")
            object.__setattr__(self, "eval_seconds", float(self.eval_seconds))
        if self.eval_timing is not None and (not isinstance(self.eval_timing, Mapping)):
            raise TypeError("timed paper worker eval_timing must be a mapping or None")


@dataclass(slots=True)
class PaperRuntimeBackendSessionV1:
    backend: Any
    worker_count: int
    started_at_ns: int
    setup_seconds: float
    _started_perf: float
    _closed: bool = False
    _telemetry: Mapping[str, Any] | None = None

    @classmethod
    def start(
        cls, *, dataset: Any, worker_count: int, config_snapshot: Mapping[str, Any]
    ) -> PaperRuntimeBackendSessionV1:
        if isinstance(worker_count, bool) or not isinstance(worker_count, int) or worker_count < 2:
            raise ValueError("shared paper Ray session requires worker_count >= 2")
        from swiftgnas.drivers.ray.arch_proxy_backend import ArchProxyBackend

        started_at_ns = time.time_ns()
        started_perf = time.perf_counter()
        backend = ArchProxyBackend()
        setup_started = time.perf_counter()
        try:
            setup_options: dict[str, Any] = {}
            configured_cpus = config_snapshot.get("paper_runtime_num_cpus_per_worker")
            if configured_cpus is not None:
                setup_options["num_cpus_per_worker"] = float(configured_cpus)
            backend.setup(
                dataset=dataset, num_workers=worker_count, config_snapshot=dict(config_snapshot), **setup_options
            )
        except Exception:
            backend.shutdown()
            raise
        return cls(
            backend=backend,
            worker_count=worker_count,
            started_at_ns=started_at_ns,
            setup_seconds=time.perf_counter() - setup_started,
            _started_perf=started_perf,
        )

    def close(self) -> Mapping[str, Any]:
        if self._closed:
            assert self._telemetry is not None
            return self._telemetry
        teardown_started = time.perf_counter()
        self.backend.shutdown()
        teardown_seconds = time.perf_counter() - teardown_started
        allocated_wall_seconds = time.perf_counter() - self._started_perf
        finished_at_ns = time.time_ns()
        self._closed = True
        self._telemetry = {
            "schema_version": PAPER_RUNTIME_SCHEMA_VERSION,
            "ownership": "arm_scoped_search_final_shared_v1",
            "ray_lifecycle_count": 1,
            "setup_count": 1,
            "shutdown_count": 1,
            "worker_count": self.worker_count,
            "started_at_ns": self.started_at_ns,
            "finished_at_ns": finished_at_ns,
            "setup_seconds": self.setup_seconds,
            "teardown_seconds": teardown_seconds,
            "allocated_wall_seconds": allocated_wall_seconds,
            "allocated_gpu_seconds": self.worker_count * allocated_wall_seconds,
            "baseline_included": False,
            "reused_for": ["hierarchical_search", "independent_final"],
            "complete": True,
        }
        return self._telemetry

    @property
    def closed(self) -> bool:
        return self._closed

    def close_for_mps_final(self) -> Mapping[str, Any]:
        telemetry = dict(self.close())
        telemetry.update(ownership="arm_scoped_search_only_before_mps_v1", reused_for=["hierarchical_search"])
        self._telemetry = telemetry
        return telemetry


def _get(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _proposal_id(value: Any) -> str:
    result = str(_get(value, "proposal_id", ""))
    if not result:
        raise ValueError("paper runtime proposal requires proposal_id")
    return result


def _trace_epochs(trace: Any) -> set[int]:
    if not isinstance(trace, (list, tuple)):
        return set()
    epochs: set[int] = set()
    for item in trace:
        if (
            not isinstance(item, Mapping)
            or isinstance(item.get("epoch"), bool)
            or (not isinstance(item.get("epoch"), int))
        ):
            return set()
        epochs.add(int(item["epoch"]))
    return epochs


def _finite_score(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return result


@dataclass(frozen=True, slots=True)
class PhaseAExecutionV1:
    proposal_id: str
    prefix_fingerprint: str
    context: tuple[str, ...]
    proxy_score: float
    c1_cost: float
    state_handle_digest: str
    worker_id: int
    task_digest: str
    placement_digest: str
    fidelity_evidence: Mapping[str, Any] | None = None
    fallback: bool = False

    def __post_init__(self) -> None:
        if not self.proposal_id or not self.prefix_fingerprint or (not self.state_handle_digest):
            raise ValueError("Phase-A execution requires proposal/prefix/state identities")
        if not self.context or self.context[0] != self.prefix_fingerprint:
            raise ValueError("Phase-A execution context must start with prefix identity")
        object.__setattr__(self, "proxy_score", _finite_score(self.proxy_score, "proxy_score"))
        if not math.isfinite(float(self.c1_cost)) or float(self.c1_cost) < 0.0:
            raise ValueError("c1_cost must be finite and non-negative")
        if self.fidelity_evidence is not None:
            evidence = dict(self.fidelity_evidence)
            digest = evidence.pop("evidence_digest", None)
            if (
                set(self.fidelity_evidence)
                != {
                    "schema",
                    "schema_version",
                    "proposal_id",
                    "completed_epochs",
                    "losses",
                    "losses_digest",
                    "batch_trace",
                    "batch_trace_mode",
                    "batch_trace_digest",
                    "evidence_digest",
                }
                or evidence.get("schema") != "PhaseAFidelitySegmentV1"
                or evidence.get("schema_version") != 2
                or (evidence.get("proposal_id") != self.proposal_id)
                or (evidence.get("completed_epochs") != 1)
                or (not isinstance(evidence.get("losses"), list))
                or (not evidence["losses"])
                or (
                    not all(
                        (isinstance(item, (int, float)) and math.isfinite(float(item)) for item in evidence["losses"])
                    )
                )
                or (
                    evidence.get("batch_trace_mode")
                    != ("minibatch_epoch_indexed_v1" if evidence.get("batch_trace") else "full_batch_empty_v1")
                )
                or (bool(evidence.get("batch_trace")) and _trace_epochs(evidence["batch_trace"]) != {0})
                or (semantic_digest(evidence.get("losses", ())) != evidence.get("losses_digest"))
                or (semantic_digest(evidence.get("batch_trace", ())) != evidence.get("batch_trace_digest"))
                or (semantic_digest(_evidence_digest_payload(evidence)) != digest)
            ):
                raise ValueError("Phase-A fidelity evidence mismatch")
            object.__setattr__(self, "fidelity_evidence", dict(self.fidelity_evidence))
        if self.fallback:
            raise ValueError("paper Phase-A execution forbids fallback")

    def observation(self) -> PhaseAObservationV1:
        return PhaseAObservationV1(
            proposal_id=self.proposal_id,
            prefix_fingerprint=self.prefix_fingerprint,
            context=self.context,
            proxy_score=self.proxy_score,
            c1_cost=float(self.c1_cost),
            state_handle_digest=self.state_handle_digest,
        )


@dataclass(frozen=True, slots=True)
class PhaseBExecutionV1:
    proposal_id: str
    validation_accuracy: float
    worker_id: int
    state_handle_digest: str
    fidelity_evidence: Mapping[str, Any] | None = None
    fallback: bool = False

    def __post_init__(self) -> None:
        if not self.proposal_id or not self.state_handle_digest:
            raise ValueError("Phase-B execution requires proposal/state identities")
        object.__setattr__(self, "validation_accuracy", _finite_score(self.validation_accuracy, "validation_accuracy"))
        if self.fidelity_evidence is not None:
            evidence = dict(self.fidelity_evidence)
            expected_keys = {
                "schema",
                "schema_version",
                "proposal_id",
                "fidelity_mode",
                "completed_epochs",
                "recorded_training_segment",
                "semantic_state_contract",
                "validation_accuracy",
                "losses",
                "losses_digest",
                "batch_trace",
                "batch_trace_mode",
                "batch_trace_digest",
                "evidence_digest",
            }
            evidence_digest = evidence.pop("evidence_digest", None)
            fidelity_mode = evidence.get("fidelity_mode")
            expected_segment = "epochs_0_to_3" if fidelity_mode == DIRECT_FROZEN_COEXEC_3_V1 else "epochs_1_to_3"
            digest_fields = ("losses_digest", "batch_trace_digest")
            if (
                set(self.fidelity_evidence) != expected_keys
                or evidence.get("schema") != "FidelityResultEvidenceV1"
                or evidence.get("schema_version") != 2
                or (evidence.get("proposal_id") != self.proposal_id)
                or (evidence.get("completed_epochs") != 3)
                or (evidence.get("recorded_training_segment") != expected_segment)
                or (
                    evidence.get("semantic_state_contract")
                    != {
                        "model_state": "parameter_and_buffer_state_dict_v1",
                        "optimizer_state": "named_adam_state_v1",
                        "loader_generator_state": "torch_generator_state_v1",
                        "rng_state": "python_torch_cpu_cuda_rng_state_v1",
                        "batch_trace": "ordered_training_batch_trace_v1",
                    }
                )
                or (evidence.get("validation_accuracy") != self.validation_accuracy)
                or (not isinstance(evidence.get("losses"), list))
                or (not evidence["losses"])
                or (
                    not all(
                        (isinstance(item, (int, float)) and math.isfinite(float(item)) for item in evidence["losses"])
                    )
                )
                or (
                    evidence.get("batch_trace_mode")
                    != ("minibatch_epoch_indexed_v1" if evidence.get("batch_trace") else "full_batch_empty_v1")
                )
                or (
                    bool(evidence.get("batch_trace"))
                    and _trace_epochs(evidence["batch_trace"])
                    != ({0, 1, 2} if fidelity_mode == DIRECT_FROZEN_COEXEC_3_V1 else {1, 2})
                )
                or (semantic_digest(evidence.get("losses", ())) != evidence.get("losses_digest"))
                or (semantic_digest(evidence.get("batch_trace", ())) != evidence.get("batch_trace_digest"))
                or any((not isinstance(evidence.get(name), str) or len(evidence[name]) != 64 for name in digest_fields))
                or (semantic_digest(_evidence_digest_payload(evidence)) != evidence_digest)
            ):
                raise ValueError("Phase-B fidelity evidence mismatch")
            object.__setattr__(self, "fidelity_evidence", dict(self.fidelity_evidence))
        if self.fallback:
            raise ValueError("paper Phase-B execution forbids fallback")


_EVIDENCE_DIGEST_EXCLUDED_FIELDS = ("losses", "batch_trace")


def _evidence_digest_payload(evidence: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in evidence.items() if k not in _EVIDENCE_DIGEST_EXCLUDED_FIELDS}


def _phase_a_fidelity_evidence(
    *, proposal_id: str, losses: Sequence[float], batch_trace: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    payload = {
        "schema": "PhaseAFidelitySegmentV1",
        "schema_version": 2,
        "proposal_id": proposal_id,
        "completed_epochs": 1,
        "losses": list(losses),
        "losses_digest": semantic_digest(tuple(losses)),
        "batch_trace": [dict(item) for item in batch_trace],
        "batch_trace_mode": "minibatch_epoch_indexed_v1" if batch_trace else "full_batch_empty_v1",
        "batch_trace_digest": semantic_digest(tuple(batch_trace)),
    }
    return {**payload, "evidence_digest": semantic_digest(_evidence_digest_payload(payload))}


def _fidelity_result_evidence(result: Any, *, proposal_id: str, fidelity_mode: str) -> dict[str, Any]:
    payload = {
        "schema": "FidelityResultEvidenceV1",
        "schema_version": 2,
        "proposal_id": proposal_id,
        "fidelity_mode": fidelity_mode,
        "completed_epochs": int(result.completed_epochs),
        "recorded_training_segment": "epochs_0_to_3" if fidelity_mode == DIRECT_FROZEN_COEXEC_3_V1 else "epochs_1_to_3",
        "semantic_state_contract": {
            "model_state": "parameter_and_buffer_state_dict_v1",
            "optimizer_state": "named_adam_state_v1",
            "loader_generator_state": "torch_generator_state_v1",
            "rng_state": "python_torch_cpu_cuda_rng_state_v1",
            "batch_trace": "ordered_training_batch_trace_v1",
        },
        "validation_accuracy": float(result.validation_accuracy),
        "losses": list(result.losses),
        "losses_digest": semantic_digest(tuple(result.losses)),
        "batch_trace": [dict(item) for item in result.batch_trace],
        "batch_trace_mode": "minibatch_epoch_indexed_v1" if result.batch_trace else "full_batch_empty_v1",
        "batch_trace_digest": semantic_digest(tuple(result.batch_trace)),
    }
    return {**payload, "evidence_digest": semantic_digest(_evidence_digest_payload(payload))}


def _phase_b_task_payload(task: PhaseBCoexecTaskV1) -> dict[str, Any]:
    return {**dict(task.digest_payload()), "task_digest": task.task_digest}


def _phase_a_pre_c3_certification(
    phase_a: Sequence[PhaseAExecutionV1], *, expected_proposal_ids: Sequence[str]
) -> dict[str, Any]:
    ordered = sorted(phase_a, key=lambda item: item.proposal_id)
    expected_ids = sorted((str(item) for item in expected_proposal_ids))
    observed_ids = [item.proposal_id for item in ordered]
    if observed_ids != expected_ids or len(observed_ids) != len(set(observed_ids)):
        raise ValueError("Phase-A pre-C3 vector is incomplete")
    vector = [
        {
            "proposal_id": item.proposal_id,
            "worker_id": item.worker_id,
            "state_handle_digest": item.state_handle_digest,
            "observation": item.observation().to_dict(),
            "fidelity_evidence": _evidence_digest_payload(item.fidelity_evidence or {}),
        }
        for item in ordered
    ]
    return _digested_artifact(
        "PhaseAPreC3CertificationV1",
        {
            "expected_proposal_ids": expected_ids,
            "observed_proposal_ids": observed_ids,
            "phase_a_vector": vector,
            "missing_count": 0,
            "duplicate_count": 0,
            "unknown_count": 0,
            "partial_count": 0,
            "certified_before_c3_decision": True,
        },
    )


def _phase_b_pre_dispatch_certification(
    tasks: Sequence[PhaseBCoexecTaskV1], *, survivor_ids: Sequence[str]
) -> dict[str, Any]:
    for task in tasks:
        task.verify()
    task_vector = [_phase_b_task_payload(task) for task in tasks]
    observed_ids = sorted((proposal_id for task in tasks for proposal_id in task.ordered_proposal_ids))
    expected_ids = sorted((str(item) for item in survivor_ids))
    if observed_ids != expected_ids or len(observed_ids) != len(set(observed_ids)):
        raise ValueError("Phase-B pre-dispatch task vector is incomplete")
    return _digested_artifact(
        "PhaseBPreDispatchCertificationV1",
        {
            "task_count": len(task_vector),
            "task_vector": task_vector,
            "expected_survivor_ids": expected_ids,
            "observed_task_proposal_ids": observed_ids,
            "missing_count": 0,
            "duplicate_count": 0,
            "unknown_count": 0,
            "partial_count": 0,
            "certified_before_phase_b_dispatch": True,
        },
    )


def _digested_artifact(schema: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    record = {"schema": schema, "schema_version": 1, **dict(payload)}
    return {**record, "artifact_digest": semantic_digest(record)}


def _budget_state_handle_digest(proposal_id: str, owner_token: CandidateOwnerTokenV1, budget_task: Any) -> str:
    payload: dict[str, Any] = {
        "schema": "BudgetRowIdentityV1",
        "fidelity_mode": STAGED_EXIT_FROZEN_V1
        if getattr(budget_task, "is_staged_exit", False)
        else RUNTIME_CALIBRATED_FROZEN_V1,
        "proposal_id": proposal_id,
        "owner_token": owner_token.to_dict(),
        "target_epoch": int(budget_task.target_epoch),
        "score_epoch": int(budget_task.score_epoch),
    }
    if getattr(budget_task, "is_staged_exit", False):
        survivor_count = budget_task.survivor_count
        if isinstance(survivor_count, bool) or not isinstance(survivor_count, int) or survivor_count < 1:
            raise ValueError("staged budget state identity requires a resolved positive survivor count")
        payload["screen_epoch"] = int(budget_task.screen_epoch)
        payload["survivor_count"] = int(survivor_count)
    return semantic_digest(payload)


def _fidelity_result_vector(
    phase_b: Sequence[PhaseBExecutionV1], *, fidelity_mode: str, required: bool
) -> list[dict[str, Any]]:
    vector: list[dict[str, Any]] = []
    for row in phase_b:
        if row.fidelity_evidence is None:
            if required:
                raise ValueError("weighted paper execution requires complete fidelity evidence")
            vector.append({})
            continue
        evidence = dict(row.fidelity_evidence)
        if evidence["fidelity_mode"] != fidelity_mode:
            raise ValueError("Phase-B evidence fidelity differs from executor fidelity")
        vector.append(evidence)
    if required and len(vector) != len(phase_b):
        raise ValueError("weighted fidelity evidence vector is incomplete")
    return vector


def _warm_state_tensor_manifest(materialized: MaterializedReferenceV1) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    for module_name in sorted(materialized.warm_state.warm_state.state_dicts):
        state_dict = materialized.warm_state.warm_state.state_dicts[module_name]
        for tensor_name in sorted(state_dict):
            tensor = state_dict[tensor_name].detach().cpu().contiguous()
            raw = tensor.view(torch.uint8).numpy().tobytes()
            manifest.append(
                {
                    "module": module_name,
                    "name": tensor_name,
                    "dtype": str(tensor.dtype),
                    "shape": list(tensor.shape),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
    if not manifest:
        raise ValueError("canonical WarmState tensor manifest must not be empty")
    return manifest


def _replica_receipt(*, worker_id: int, reference_identity_digest: str, warm_state_digest: str) -> dict[str, Any]:
    return _digested_artifact(
        "ReferenceReplicaReceiptV1",
        {
            "worker_id": worker_id,
            "reference_identity_digest": reference_identity_digest,
            "warm_state_digest": warm_state_digest,
            "issuer": "paper_install_reference_worker_return_v1",
            "install_outcome": "exact",
        },
    )


def _event_sequence_artifact(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ordered = [dict(item) for item in events]
    if [item.get("sequence") for item in ordered] != list(range(len(ordered))):
        raise ValueError("paper mutation event sequence is not contiguous")
    return _digested_artifact("MutationBoundarySequenceV1", {"events": ordered})


@dataclass(frozen=True, slots=True)
class PhaseBCoexecTaskV1:
    round_id: int
    attempt_id: str
    owner_worker_id: int
    owner_tokens: tuple[CandidateOwnerTokenV1, ...]
    placement_digest: str
    prefix_fingerprint: str
    reference_identity_digest: str
    warm_state_digest: str
    ordered_proposal_ids: tuple[str, ...]
    ordered_state_handle_digests: tuple[str, ...]
    chunk_ordinal: int
    chunk_count: int
    continue_epochs: int
    task_digest: str
    schema: str = "PhaseBCoexecTaskV1"
    schema_version: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "owner_tokens", tuple(self.owner_tokens))
        object.__setattr__(self, "ordered_proposal_ids", tuple(self.ordered_proposal_ids))
        object.__setattr__(self, "ordered_state_handle_digests", tuple(self.ordered_state_handle_digests))
        self.verify()

    def verify(self) -> None:
        if (
            self.schema != "PhaseBCoexecTaskV1"
            or isinstance(self.schema_version, bool)
            or (not isinstance(self.schema_version, int))
            or (self.schema_version != 1)
        ):
            raise ValueError("unsupported Phase-B coexec task schema")
        if any(
            (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in (self.round_id, self.owner_worker_id)
            )
        ):
            raise ValueError("Phase-B coexec task round/worker must be non-negative integers")
        if not self.attempt_id or not self.prefix_fingerprint:
            raise ValueError("Phase-B coexec task requires attempt/prefix identity")
        if any(
            (
                not isinstance(value, str) or len(value) != 64
                for value in (
                    self.placement_digest,
                    self.reference_identity_digest,
                    self.warm_state_digest,
                    self.task_digest,
                )
            )
        ):
            raise ValueError("Phase-B coexec task requires SHA-256 identities")
        if (
            not self.ordered_proposal_ids
            or any((not isinstance(value, str) or not value for value in self.ordered_proposal_ids))
            or tuple(sorted(self.ordered_proposal_ids)) != self.ordered_proposal_ids
        ):
            raise ValueError("Phase-B coexec proposal ids must be non-empty, unique, and canonical")
        if len(set(self.ordered_proposal_ids)) != len(self.ordered_proposal_ids):
            raise ValueError("Phase-B coexec proposal ids must be unique")
        if len(self.ordered_state_handle_digests) != len(self.ordered_proposal_ids) or any(
            (not isinstance(value, str) or len(value) != 64 for value in self.ordered_state_handle_digests)
        ):
            raise ValueError("Phase-B coexec state-handle vector is incomplete")
        if len(self.owner_tokens) != len(self.ordered_proposal_ids) or any(
            (not isinstance(token, CandidateOwnerTokenV1) for token in self.owner_tokens)
        ):
            raise ValueError("Phase-B coexec owner-token vector is incomplete")
        for proposal_id, token in zip(self.ordered_proposal_ids, self.owner_tokens, strict=True):
            if (
                token.proposal_id != proposal_id
                or token.round_id != self.round_id
                or token.attempt_id != self.attempt_id
                or (token.worker_id != self.owner_worker_id)
                or (token.placement_digest != self.placement_digest)
            ):
                raise ValueError("Phase-B coexec owner-token vector mismatch")
        if (
            any(
                (
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in (self.chunk_ordinal, self.chunk_count, self.continue_epochs)
                )
            )
            or self.chunk_count < 1
            or (not 0 <= self.chunk_ordinal < self.chunk_count)
        ):
            raise ValueError("Phase-B coexec chunk ordinal/count mismatch")
        if self.continue_epochs != 2:
            raise ValueError("Phase-B coexec requires exactly two continuation epochs")
        if semantic_digest(self.digest_payload()) != self.task_digest:
            raise ValueError("Phase-B coexec task digest mismatch")

    def digest_payload(self) -> Mapping[str, Any]:
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "round_id": self.round_id,
            "attempt_id": self.attempt_id,
            "owner_worker_id": self.owner_worker_id,
            "owner_tokens": [token.to_dict() for token in self.owner_tokens],
            "placement_digest": self.placement_digest,
            "prefix_fingerprint": self.prefix_fingerprint,
            "reference_identity_digest": self.reference_identity_digest,
            "warm_state_digest": self.warm_state_digest,
            "ordered_proposal_ids": list(self.ordered_proposal_ids),
            "ordered_state_handle_digests": list(self.ordered_state_handle_digests),
            "chunk_ordinal": self.chunk_ordinal,
            "chunk_count": self.chunk_count,
            "continue_epochs": self.continue_epochs,
        }


def build_phase_b_coexec_task_v1(
    *,
    round_id: int,
    attempt_id: str,
    owner_worker_id: int,
    owner_tokens: Sequence[CandidateOwnerTokenV1],
    placement_digest: str,
    prefix_fingerprint: str,
    reference_identity_digest: str,
    warm_state_digest: str,
    ordered_proposal_ids: Sequence[str],
    ordered_state_handle_digests: Sequence[str],
    chunk_ordinal: int,
    chunk_count: int,
) -> PhaseBCoexecTaskV1:
    values = {
        "round_id": round_id,
        "attempt_id": attempt_id,
        "owner_worker_id": owner_worker_id,
        "owner_tokens": tuple(owner_tokens),
        "placement_digest": placement_digest,
        "prefix_fingerprint": prefix_fingerprint,
        "reference_identity_digest": reference_identity_digest,
        "warm_state_digest": warm_state_digest,
        "ordered_proposal_ids": tuple(ordered_proposal_ids),
        "ordered_state_handle_digests": tuple(ordered_state_handle_digests),
        "chunk_ordinal": chunk_ordinal,
        "chunk_count": chunk_count,
        "continue_epochs": 2,
    }
    digest_payload = {
        "schema": "PhaseBCoexecTaskV1",
        "schema_version": 1,
        "round_id": round_id,
        "attempt_id": attempt_id,
        "owner_worker_id": owner_worker_id,
        "owner_tokens": [token.to_dict() for token in owner_tokens],
        "placement_digest": placement_digest,
        "prefix_fingerprint": prefix_fingerprint,
        "reference_identity_digest": reference_identity_digest,
        "warm_state_digest": warm_state_digest,
        "ordered_proposal_ids": list(ordered_proposal_ids),
        "ordered_state_handle_digests": list(ordered_state_handle_digests),
        "chunk_ordinal": chunk_ordinal,
        "chunk_count": chunk_count,
        "continue_epochs": 2,
    }
    return PhaseBCoexecTaskV1(**values, task_digest=semantic_digest(digest_payload))


@dataclass(frozen=True, slots=True)
class BudgetGroupTaskV1:
    round_id: int
    attempt_id: str
    owner_worker_id: int
    owner_tokens: tuple[CandidateOwnerTokenV1, ...]
    placement_digest: str
    prefix_fingerprint: str
    reference_identity_digest: str
    warm_state_digest: str
    ordered_proposal_ids: tuple[str, ...]
    target_epoch: int
    score_epoch: int
    eval_depths: tuple[int, ...]
    chunk_ordinal: int
    chunk_count: int
    task_digest: str
    screen_epoch: int | None = None
    survivor_count: int | None = None
    schema: str = "BudgetGroupTaskV1"
    schema_version: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "owner_tokens", tuple(self.owner_tokens))
        object.__setattr__(self, "ordered_proposal_ids", tuple(self.ordered_proposal_ids))
        object.__setattr__(self, "eval_depths", tuple(sorted(set((int(value) for value in self.eval_depths)))))
        self.verify()

    @property
    def is_staged_exit(self) -> bool:
        return self.screen_epoch is not None

    def verify(self) -> None:
        if (
            self.schema != "BudgetGroupTaskV1"
            or isinstance(self.schema_version, bool)
            or (not isinstance(self.schema_version, int))
            or (self.schema_version != 1)
        ):
            raise ValueError("unsupported budget group task schema")
        if any(
            (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in (self.round_id, self.owner_worker_id)
            )
        ):
            raise ValueError("budget group task round/worker must be non-negative integers")
        if not self.attempt_id or not self.prefix_fingerprint:
            raise ValueError("budget group task requires attempt/prefix identity")
        if any(
            (
                not isinstance(value, str) or len(value) != 64
                for value in (
                    self.placement_digest,
                    self.reference_identity_digest,
                    self.warm_state_digest,
                    self.task_digest,
                )
            )
        ):
            raise ValueError("budget group task requires SHA-256 identities")
        if (
            not self.ordered_proposal_ids
            or any((not isinstance(value, str) or not value for value in self.ordered_proposal_ids))
            or tuple(sorted(self.ordered_proposal_ids)) != self.ordered_proposal_ids
        ):
            raise ValueError("budget group proposal ids must be non-empty, unique, and canonical")
        if len(set(self.ordered_proposal_ids)) != len(self.ordered_proposal_ids):
            raise ValueError("budget group proposal ids must be unique")
        if len(self.owner_tokens) != len(self.ordered_proposal_ids) or any(
            (not isinstance(token, CandidateOwnerTokenV1) for token in self.owner_tokens)
        ):
            raise ValueError("budget group owner-token vector is incomplete")
        for proposal_id, token in zip(self.ordered_proposal_ids, self.owner_tokens, strict=True):
            if (
                token.proposal_id != proposal_id
                or token.round_id != self.round_id
                or token.attempt_id != self.attempt_id
                or (token.worker_id != self.owner_worker_id)
                or (token.placement_digest != self.placement_digest)
            ):
                raise ValueError("budget group owner-token vector mismatch")
        for name in ("target_epoch", "score_epoch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"budget group task {name} must be a positive integer")
        if self.score_epoch > self.target_epoch:
            raise ValueError("budget group task score_epoch cannot exceed target_epoch")
        if (
            not self.eval_depths
            or any(
                (
                    isinstance(value, bool) or not isinstance(value, int) or value < 1 or (value > self.target_epoch)
                    for value in self.eval_depths
                )
            )
            or self.score_epoch not in self.eval_depths
        ):
            raise ValueError("budget group task eval_depths must include score_epoch within [1, target_epoch]")
        staged = self.screen_epoch is not None or self.survivor_count is not None
        if staged:
            if self.screen_epoch is None or self.survivor_count is None:
                raise ValueError("staged budget group task requires both screen_epoch and survivor_count")
            if (
                isinstance(self.screen_epoch, bool)
                or not isinstance(self.screen_epoch, int)
                or (not 1 <= self.screen_epoch < self.target_epoch)
            ):
                raise ValueError("staged budget group task screen_epoch must satisfy 1 <= screen < target")
            if (
                isinstance(self.survivor_count, bool)
                or not isinstance(self.survivor_count, int)
                or (not 1 <= self.survivor_count <= len(self.ordered_proposal_ids))
            ):
                raise ValueError("staged budget group task survivor_count must not exceed the group size")
            if self.eval_depths != (self.screen_epoch, self.target_epoch):
                raise ValueError("staged budget group task eval_depths must be exactly (screen_epoch, target_epoch)")
        if (
            any(
                (
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in (self.chunk_ordinal, self.chunk_count)
                )
            )
            or self.chunk_count < 1
            or (not 0 <= self.chunk_ordinal < self.chunk_count)
        ):
            raise ValueError("budget group chunk ordinal/count mismatch")
        if semantic_digest(self.digest_payload()) != self.task_digest:
            raise ValueError("budget group task digest mismatch")

    def digest_payload(self) -> Mapping[str, Any]:
        payload: dict[str, Any] = {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "round_id": self.round_id,
            "attempt_id": self.attempt_id,
            "owner_worker_id": self.owner_worker_id,
            "owner_tokens": [token.to_dict() for token in self.owner_tokens],
            "placement_digest": self.placement_digest,
            "prefix_fingerprint": self.prefix_fingerprint,
            "reference_identity_digest": self.reference_identity_digest,
            "warm_state_digest": self.warm_state_digest,
            "ordered_proposal_ids": list(self.ordered_proposal_ids),
            "target_epoch": self.target_epoch,
            "score_epoch": self.score_epoch,
            "eval_depths": list(self.eval_depths),
            "chunk_ordinal": self.chunk_ordinal,
            "chunk_count": self.chunk_count,
        }
        if self.screen_epoch is not None:
            payload["screen_epoch"] = int(self.screen_epoch)
        if self.survivor_count is not None:
            payload["survivor_count"] = int(self.survivor_count)
        return payload


def build_budget_group_task_v1(
    *,
    round_id: int,
    attempt_id: str,
    owner_worker_id: int,
    owner_tokens: Sequence[CandidateOwnerTokenV1],
    placement_digest: str,
    prefix_fingerprint: str,
    reference_identity_digest: str,
    warm_state_digest: str,
    ordered_proposal_ids: Sequence[str],
    target_epoch: int,
    score_epoch: int,
    eval_depths: Sequence[int],
    chunk_ordinal: int,
    chunk_count: int,
    screen_epoch: int | None = None,
    survivor_count: int | str | None = None,
) -> BudgetGroupTaskV1:
    from swiftgnas.runtime.method.fidelity_budget import SURVIVOR_COUNT_ALL

    ordered_ids = tuple(ordered_proposal_ids)
    if survivor_count == SURVIVOR_COUNT_ALL:
        survivor_count = len(ordered_ids)
    elif survivor_count is not None and (
        isinstance(survivor_count, bool) or not isinstance(survivor_count, int) or survivor_count < 1
    ):
        raise ValueError("budget group task survivor_count must be a positive integer or 'all'")
    values = {
        "round_id": round_id,
        "attempt_id": attempt_id,
        "owner_worker_id": owner_worker_id,
        "owner_tokens": tuple(owner_tokens),
        "placement_digest": placement_digest,
        "prefix_fingerprint": prefix_fingerprint,
        "reference_identity_digest": reference_identity_digest,
        "warm_state_digest": warm_state_digest,
        "ordered_proposal_ids": ordered_ids,
        "target_epoch": int(target_epoch),
        "score_epoch": int(score_epoch),
        "eval_depths": tuple(sorted(set((int(value) for value in eval_depths)))),
        "chunk_ordinal": chunk_ordinal,
        "chunk_count": chunk_count,
        "screen_epoch": None if screen_epoch is None else int(screen_epoch),
        "survivor_count": None if survivor_count is None else int(survivor_count),
    }
    digest_payload = {
        "schema": "BudgetGroupTaskV1",
        "schema_version": 1,
        "round_id": round_id,
        "attempt_id": attempt_id,
        "owner_worker_id": owner_worker_id,
        "owner_tokens": [token.to_dict() for token in owner_tokens],
        "placement_digest": placement_digest,
        "prefix_fingerprint": prefix_fingerprint,
        "reference_identity_digest": reference_identity_digest,
        "warm_state_digest": warm_state_digest,
        "ordered_proposal_ids": list(ordered_proposal_ids),
        "target_epoch": int(target_epoch),
        "score_epoch": int(score_epoch),
        "eval_depths": list(sorted(set((int(value) for value in eval_depths)))),
        "chunk_ordinal": chunk_ordinal,
        "chunk_count": chunk_count,
    }
    if screen_epoch is not None:
        digest_payload["screen_epoch"] = int(screen_epoch)
    if survivor_count is not None:
        digest_payload["survivor_count"] = int(survivor_count)
    return BudgetGroupTaskV1(**values, task_digest=semantic_digest(digest_payload))


@dataclass(frozen=True, slots=True)
class BudgetExecutionV1:
    proposal_id: str
    worker_id: int
    trained_epochs: int
    scores_by_epoch: Mapping[int, float]
    state_handle_digest: str
    pruned: bool = False
    numerical_failure: Mapping[str, Any] | None = None
    run_telemetry: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.proposal_id or not self.state_handle_digest:
            raise ValueError("budget execution requires proposal/state identity")
        if isinstance(self.worker_id, bool) or not isinstance(self.worker_id, int) or self.worker_id < 0:
            raise ValueError("budget execution worker_id must be a non-negative integer")
        if isinstance(self.trained_epochs, bool) or not isinstance(self.trained_epochs, int) or self.trained_epochs < 0:
            raise ValueError("budget execution trained_epochs must be a non-negative integer")
        scores = {int(epoch): float(score) for epoch, score in dict(self.scores_by_epoch).items()}
        if self.numerical_failure is not None:
            from swiftgnas.execution.numerical_failure import normalize_failure_detail

            failure = normalize_failure_detail(self.numerical_failure)
            if (
                failure["instance"] != self.proposal_id
                or failure["worker_id"] != self.worker_id
                or failure["completed_epochs"] != self.trained_epochs
                or self.pruned
            ):
                raise ValueError("budget failure identity/workload disagrees with its execution row")
        if self.numerical_failure is not None and (not scores):
            object.__setattr__(self, "scores_by_epoch", scores)
            return
        if not scores or any((epoch < 1 or epoch > self.trained_epochs for epoch in scores)):
            raise ValueError("budget execution scores must sit on epochs within [1, trained_epochs]")
        if any((not math.isfinite(score) for score in scores.values())):
            raise ValueError("budget execution scores must be finite")
        object.__setattr__(self, "scores_by_epoch", scores)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "proposal_id": self.proposal_id,
            "worker_id": self.worker_id,
            "trained_epochs": self.trained_epochs,
            "scores_by_epoch": {str(epoch): score for epoch, score in sorted(self.scores_by_epoch.items())},
            "state_handle_digest": self.state_handle_digest,
        }
        if self.pruned:
            payload["pruned"] = True
        if self.numerical_failure is not None:
            payload["numerical_failure"] = dict(self.numerical_failure)
        if self.run_telemetry is not None:
            from swiftgnas.execution.trainers.run_telemetry import validate_observation

            payload["run_telemetry_v1"] = validate_observation(
                dict(self.run_telemetry), instance_id=self.proposal_id, worker_id=self.worker_id
            )
        return payload


class PaperRuntimeWorkerV1(Protocol):
    worker_id: int

    def begin_attempt(self, attempt_id: str) -> None: ...

    def materialize_reference(self, request: ReferenceRequestV1, anchor_proposal: Any) -> MaterializedReferenceV1: ...

    def install_reference(self, materialized: MaterializedReferenceV1) -> str: ...

    def run_phase_a_chunk(
        self,
        task: ChunkTaskV1,
        placement: ChunkPlacementV1,
        proposals: Sequence[Any],
        owner_tokens: Mapping[str, CandidateOwnerTokenV1],
    ) -> Sequence[PhaseAExecutionV1]: ...

    def prune(self, proposal_id: str, state_handle_digest: str) -> None: ...

    def continue_phase_b(
        self, proposal_id: str, state_handle_digest: str, owner_token: CandidateOwnerTokenV1
    ) -> PhaseBExecutionV1: ...

    def continue_phase_b_group(self, task: PhaseBCoexecTaskV1) -> Sequence[PhaseBExecutionV1]: ...

    def cleanup_phase_b(self, task: PhaseBCoexecTaskV1) -> None: ...

    def run_direct_chunk(
        self, proposals: Sequence[Any], owner_tokens: Mapping[str, CandidateOwnerTokenV1]
    ) -> Sequence[PhaseBExecutionV1]: ...

    def run_budget_group(self, task: BudgetGroupTaskV1, proposals: Sequence[Any]) -> Sequence[BudgetExecutionV1]: ...

    def close_attempt(self) -> None: ...


@dataclass(frozen=True, slots=True)
class PaperRuntimeExecutionV1:
    phase_a: tuple[PhaseAExecutionV1, ...]
    c3_decision: C3RoundDecisionV1 | None
    phase_b: tuple[PhaseBExecutionV1, ...]
    owner_tokens: Mapping[str, CandidateOwnerTokenV1]
    telemetry: Mapping[str, Any]
    budget_results: tuple[Any, ...] = ()


def validate_owner_claim_vector_v1(
    *,
    proposals_by_id: Mapping[str, Any],
    attempt_id: str,
    placement: WeightedPlacementPlanV2,
    owner_claims: Mapping[str, Mapping[str, Any]],
) -> dict[str, CandidateOwnerTokenV1]:
    claim_ids = set(owner_claims)
    if claim_ids != set(proposals_by_id):
        raise ValueError(
            f"owner claim coverage mismatch: missing={sorted(set(proposals_by_id) - claim_ids)!r}, unknown={sorted(claim_ids - set(proposals_by_id))!r}"
        )
    expected: dict[str, CandidateOwnerTokenV1] = {}
    for task, assigned in zip(placement.tasks, placement.placements, strict=True):
        if task.attempt_id != attempt_id:
            raise ValueError("placement task uses a different attempt id")
        for proposal_id in task.ordered_proposal_ids:
            if proposal_id not in proposals_by_id:
                raise ValueError("placement task contains an unknown proposal")
            if int(_get(proposals_by_id[proposal_id], "round_id")) != task.round_id:
                raise ValueError("placement task round differs from proposal round")
            expected[proposal_id] = CandidateOwnerTokenV1(
                round_id=task.round_id,
                attempt_id=task.attempt_id,
                proposal_id=proposal_id,
                worker_id=assigned.assigned_worker_id,
                placement_digest=assigned.placement_digest,
            )
    if set(expected) != set(proposals_by_id):
        raise ValueError("placement owner vector is incomplete")
    actual = {
        proposal_id: CandidateOwnerTokenV1(
            round_id=int(claim["round_id"]),
            attempt_id=str(claim["attempt_id"]),
            proposal_id=str(claim["proposal_id"]),
            worker_id=int(claim["assigned_worker_id"]),
            placement_digest=str(claim["placement_digest"]),
        )
        for proposal_id, claim in owner_claims.items()
    }
    if actual != expected:
        raise ValueError("owner claim vector differs from canonical placement binding")
    return actual


def _placement_execution_interpretation(plan: WeightedPlacementPlanV2, *, fidelity_mode: str) -> dict[str, Any]:
    direct3 = fidelity_mode == DIRECT_FROZEN_COEXEC_3_V1
    return _digested_artifact(
        "PlacementExecutionInterpretationV1",
        {
            "plan_schema": "WeightedPlacementPlanV2",
            "fidelity_mode": fidelity_mode,
            "estimator_relation": "counterfactual_split_shaped_alignment_estimator_v1"
            if direct3
            else "execution_fidelity_estimator_v1",
            "actual_phase_a_epochs": 0 if direct3 else 1,
            "actual_candidate_training_epochs": 3,
            "c3_execution": "disabled_by_preset" if direct3 else "post_phase_a",
            "estimator_is_execution_timing_claim": not direct3,
            "assignment_is_authoritative": True,
        },
    )


def _placement_plan_payload(plan: WeightedPlacementPlanV2) -> dict[str, Any]:
    return plan.to_dict()


def enforce_round_reference_expectation(
    registry: CanonicalReferenceRegistryV1,
    requests: Sequence[tuple[ReferenceRequestV1, Any]],
    expectation: Mapping[str, Any] | None,
) -> None:
    if expectation is None:
        return
    if expectation.get("schema") != "RoundReferenceExpectationV1":
        raise ValueError("unknown round reference expectation")
    requested = sorted((request.reference_identity.prefix_identity for request, _ in requests))
    if requested != sorted(expectation["prefix_fingerprints"]):
        raise ValueError("round reference expectation differs from the dispatched prefix set")
    lifecycles = {prefix: registry.lifecycle(prefix) for prefix in requested}
    if expectation["requirement"] == "all_new":
        bad = {k: v for k, v in lifecycles.items() if v != "unbound"}
        if bad:
            raise RuntimeError(f"exploration round requires new references, found {bad}")
    elif expectation["requirement"] == "all_published":
        bad = {k: v for k, v in lifecycles.items() if v != "published"}
        if bad:
            raise RuntimeError(
                f"reuse round requires published reference assets (no silent retrain), missing/failed: {bad}"
            )
    else:
        raise ValueError(f"unknown round reference requirement {expectation['requirement']!r}")


def _reuse_declared_reference_requests(
    registry: CanonicalReferenceRegistryV1, *, arm_identity: str, requests: Sequence[tuple[ReferenceRequestV1, Any]]
) -> list[tuple[ReferenceRequestV1, Any]]:
    normalized: list[tuple[ReferenceRequestV1, Any]] = []
    for request, anchor_proposal in requests:
        prefix = request.reference_identity.prefix_identity
        if registry.lifecycle(prefix) != "published":
            normalized.append((request, anchor_proposal))
            continue
        existing = registry.get(arm_identity, prefix).request
        current_identity = request.reference_identity
        existing_identity = existing.reference_identity
        if (
            current_identity.arm_identity != existing_identity.arm_identity
            or current_identity.profile != existing_identity.profile
            or current_identity.dataset_identity != existing_identity.dataset_identity
            or (current_identity.model_config_identity != existing_identity.model_config_identity)
            or (current_identity.prefix_identity != existing_identity.prefix_identity)
            or (current_identity.data_seed != existing_identity.data_seed)
            or (current_identity.initialization_seed != existing_identity.initialization_seed)
            or (current_identity.reference_epochs != existing_identity.reference_epochs)
            or (dict(current_identity.optimizer_contract) != dict(existing_identity.optimizer_contract))
            or (dict(current_identity.loader_contract) != dict(existing_identity.loader_contract))
            or (request.reference_contract_digest != existing.reference_contract_digest)
        ):
            raise ValueError("cross-round canonical reference contract drift")
        normalized.append((existing, anchor_proposal))
    return normalized


def _pre_mutation_certification(
    *,
    proposals: Sequence[Any],
    attempt_id: str,
    placement: WeightedPlacementPlanV2,
    owner_tokens: Mapping[str, CandidateOwnerTokenV1],
    reference_requests: Sequence[tuple[ReferenceRequestV1, Any]],
) -> dict[str, Any]:
    proposal_vector = [
        {
            "proposal_id": _proposal_id(item),
            "round_id": int(_get(item, "round_id", 0)),
            "planned_slot": int(_get(item, "planned_slot", 0)),
            "prefix_fingerprint": str(_get(item, "runtime_prefix_fingerprint")),
            "structure_digest": str(_get(item, "structure_digest")),
            "action_digest": str(_get(item, "action_digest")),
            "model_seed": int(_get(item, "model_seed")),
            "data_seed": int(_get(item, "data_seed")),
        }
        for item in sorted(proposals, key=_proposal_id)
    ]
    owner_vector = [owner_tokens[item["proposal_id"]].to_dict() for item in proposal_vector]
    prefix_workers: dict[str, set[int]] = defaultdict(set)
    for task, assigned in zip(placement.tasks, placement.placements, strict=True):
        prefix_workers[task.prefix_fingerprint].add(assigned.assigned_worker_id)
    reference_vector = [
        {
            "request": request.to_dict(),
            "producer_token": "paper-worker-0-v1",
            "target_worker_ids": sorted(prefix_workers[request.reference_identity.prefix_identity]),
        }
        for request, _ in reference_requests
    ]
    plan_payload = _placement_plan_payload(placement)
    return _digested_artifact(
        "PreMutationCertificationV1",
        {
            "attempt_id": attempt_id,
            "status": "passed",
            "certification_sequence": 0,
            "certified_before_worker_begin": True,
            "proposal_count": len(proposal_vector),
            "proposal_vector": proposal_vector,
            "proposal_vector_digest": semantic_digest(proposal_vector),
            "placement_plan": plan_payload,
            "owner_vector": owner_vector,
            "reference_vector": reference_vector,
            "source_task_cost_assignment_complete": isinstance(placement, WeightedPlacementPlanV2),
            "reference_vector_complete": len(reference_vector)
            == len({item["request"]["reference_identity"]["prefix_identity"] for item in reference_vector}),
        },
    )


def _reference_alignment_artifact(
    *,
    attempt_id: str,
    materialization_count_before: int,
    registry: CanonicalReferenceRegistryV1,
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    ordered = sorted((dict(item) for item in records), key=lambda item: item["prefix_identity"])
    for item in ordered:
        receipt = dict(item["materialization_receipt"])
        if digest_json(receipt) != item["materialization_receipt_digest"]:
            raise ValueError("persisted materialization receipt digest mismatch")
        training = dict(item["training_evidence"])
        warm_state = dict(item["warm_state"])
        tensor_manifest = list(warm_state["tensor_manifest"])
        expected_schema = [
            {key: entry[key] for key in ("module", "name", "dtype", "shape")} for entry in tensor_manifest
        ]
        if (
            receipt["snapshot_digest"] != warm_state["snapshot_digest"]
            or warm_state["snapshot_digest"]
            != digest_json(
                {
                    "schema": "CanonicalWarmStateV1",
                    "prefix_identity": warm_state["prefix_identity"],
                    "tensors": tensor_manifest,
                }
            )
            or receipt["snapshot_manifest_digest"] != digest_json(tensor_manifest)
            or (receipt["snapshot_manifest_digest"] != warm_state["snapshot_manifest_digest"])
            or (receipt["snapshot_schema_digest"] != digest_json(expected_schema))
            or (expected_schema != warm_state["snapshot_schema"])
            or (training["snapshot_manifest_digest"] != warm_state["snapshot_manifest_digest"])
        ):
            raise ValueError("persisted canonical WarmState evidence mismatch")
        for replica in item["replicas"]:
            payload = dict(replica)
            artifact_digest = payload.pop("artifact_digest", None)
            if (
                payload.get("schema") != "ReferenceReplicaReceiptV1"
                or payload.get("install_outcome") != "exact"
                or payload.get("warm_state_digest") != warm_state["snapshot_digest"]
                or (semantic_digest(payload) != artifact_digest)
            ):
                raise ValueError("persisted reference replica receipt mismatch")
    return _digested_artifact(
        "ReferenceAlignmentArtifactV1",
        {
            "attempt_id": attempt_id,
            "materialization_count_before": materialization_count_before,
            "materialization_count_after": registry.materialization_count,
            "prefix_count": len(ordered),
            "prefixes": ordered,
        },
    )


def _fidelity_alignment_artifact(
    *,
    proposals: Sequence[Any],
    phase_a: Sequence[PhaseAExecutionV1],
    phase_b: Sequence[PhaseBExecutionV1],
    reference_alignment: Mapping[str, Any],
    fidelity_mode: str,
    trace_digest_mode: str = FIDELITY_ALIGNMENT_TRACE_DIGEST_OFF_V1,
) -> dict[str, Any]:
    if trace_digest_mode not in FIDELITY_ALIGNMENT_TRACE_DIGEST_MODES:
        raise ValueError("unsupported fidelity alignment trace digest mode")
    full_trace_digest = trace_digest_mode == FIDELITY_ALIGNMENT_TRACE_DIGEST_FULL_V1
    proposal_by_id = {_proposal_id(item): item for item in proposals}
    phase_a_by_id = {item.proposal_id: item for item in phase_a}
    reference_by_prefix = {item["prefix_identity"]: item for item in reference_alignment["prefixes"]}
    vector = []
    for row in sorted(phase_b, key=lambda item: item.proposal_id):
        proposal = proposal_by_id[row.proposal_id]
        prefix = str(_get(proposal, "runtime_prefix_fingerprint"))
        reference = reference_by_prefix[prefix]
        result_evidence = dict(row.fidelity_evidence or {})
        phase_a_evidence = dict(phase_a_by_id.get(row.proposal_id).fidelity_evidence or {}) if phase_a else {}
        if fidelity_mode != DIRECT_FROZEN_COEXEC_3_V1 and result_evidence and (not phase_a_evidence):
            raise ValueError("split fidelity alignment requires Phase-A trace evidence")
        complete_losses = (
            list(result_evidence.get("losses", ()))
            if fidelity_mode == DIRECT_FROZEN_COEXEC_3_V1
            else list(phase_a_evidence.get("losses", ())) + list(result_evidence.get("losses", ()))
        )
        trace_segments = (
            (list(result_evidence.get("batch_trace", ())),)
            if fidelity_mode == DIRECT_FROZEN_COEXEC_3_V1
            else (list(phase_a_evidence.get("batch_trace", ())), list(result_evidence.get("batch_trace", ())))
        )
        complete_batch_trace = [item for segment in trace_segments for item in segment] if full_trace_digest else None
        batch_count = sum((len(segment) for segment in trace_segments))
        trace_epochs: set[int] = set()
        for segment in trace_segments:
            segment_epochs = _trace_epochs(segment)
            if segment and (not segment_epochs):
                trace_epochs = set()
                break
            trace_epochs |= segment_epochs
        loader_contract = reference["request"]["reference_identity"]["loader_contract"]
        minibatch_expected = loader_contract.get("batch_size") is not None
        if (
            len(complete_losses) < 3
            or (minibatch_expected and (not batch_count))
            or (not minibatch_expected and bool(batch_count))
            or (batch_count and trace_epochs != {0, 1, 2})
        ):
            raise ValueError("fidelity alignment training trace is incomplete or differs from loader contract")
        pairing_payload = {
            "round_id": int(_get(proposal, "round_id", 0)),
            "planned_slot": int(_get(proposal, "planned_slot", 0)),
            "prefix_fingerprint": prefix,
            "structure_digest": str(_get(proposal, "structure_digest")),
            "model_seed": int(_get(proposal, "model_seed")),
            "data_seed": int(_get(proposal, "data_seed")),
            "reference_train_seed": int(reference["request"]["reference_identity"]["reference_train_seed"]),
        }
        if full_trace_digest:
            complete_training_trace: dict[str, Any] = {
                "completed_epochs": 3,
                "losses": complete_losses,
                "losses_digest": semantic_digest(complete_losses),
                "batch_trace": complete_batch_trace,
                "batch_trace_digest": semantic_digest(complete_batch_trace),
            }
        else:
            complete_training_trace = {
                "completed_epochs": 3,
                "losses": complete_losses,
                "losses_digest": semantic_digest(complete_losses),
                "batch_count": batch_count,
                "segment_batch_trace_digests": {
                    "phase_a": phase_a_evidence.get("batch_trace_digest"),
                    "result": result_evidence.get("batch_trace_digest"),
                },
                "trace_digest_mode": trace_digest_mode,
            }
        vector.append(
            {
                "proposal_id": row.proposal_id,
                "pairing_payload": pairing_payload,
                "pairing_digest": semantic_digest(pairing_payload),
                "action_digest": str(_get(proposal, "action_digest")),
                "reference_request": reference["request"],
                "reference_identity_digest": reference["reference_identity_digest"],
                "warm_state_digest": reference["canonical_warm_state_digest"],
                "phase_a_evidence": phase_a_evidence,
                "result_evidence": result_evidence,
                "complete_training_trace": complete_training_trace,
            }
        )
    return _digested_artifact(
        "FidelityAlignmentArtifactV1", {"fidelity_mode": fidelity_mode, "result_count": len(vector), "results": vector}
    )


def _candidate_migration_count(
    owner_tokens: Mapping[str, CandidateOwnerTokenV1],
    phase_a: Sequence[PhaseAExecutionV1],
    phase_b: Sequence[PhaseBExecutionV1],
) -> int:
    return sum(
        (int(row.worker_id != owner_tokens[row.proposal_id].worker_id) for row in (*tuple(phase_a), *tuple(phase_b)))
    )


def _execution_vector_artifact(
    *,
    proposals: Sequence[Any],
    phase_a: Sequence[PhaseAExecutionV1],
    phase_b: Sequence[PhaseBExecutionV1],
    survivor_ids: Sequence[str],
) -> dict[str, Any]:
    expected = sorted((_proposal_id(item) for item in proposals))
    phase_a_ids = sorted((item.proposal_id for item in phase_a))
    phase_b_ids = sorted((item.proposal_id for item in phase_b))
    survivors = sorted((str(item) for item in survivor_ids))
    return _digested_artifact(
        "CompleteVectorCertificationV1",
        {
            "expected_proposal_ids": expected,
            "expected_digest": semantic_digest(expected),
            "phase_a_proposal_ids": phase_a_ids,
            "survivor_proposal_ids": survivors,
            "phase_b_proposal_ids": phase_b_ids,
            "missing_count": len(set(expected) - set(phase_a_ids or expected)),
            "duplicate_count": len(phase_a_ids) - len(set(phase_a_ids)) + (len(phase_b_ids) - len(set(phase_b_ids))),
            "unknown_count": len((set(phase_a_ids) | set(phase_b_ids)) - set(expected)),
            "partial": phase_b_ids != survivors,
            "complete": phase_b_ids == survivors,
        },
    )


class ArbitraryGPaperExecutorV1:
    def __init__(
        self,
        workers: Sequence[PaperRuntimeWorkerV1],
        c3: PostPhaseAC3V1 | None = None,
        *,
        arm_identity: str = "paper-arm-v1",
        profile: str = "u_paper_e2e_v1",
        dataset_identity: str = "paper-dataset-v1",
        model_config_identity: str = "paper-model-v1",
        reference_epochs: int = 1,
        optimizer_contract: Mapping[str, Any] | None = None,
        loader_contract: Mapping[str, Any] | None = None,
        expected_model_seed: int = 1,
        expected_data_seed: int = 2,
        fidelity_mode: str = POST_PHASE_A_STATEFUL_COEXEC_1_PLUS_2_V1,
        fidelity_alignment_trace_digest_mode: str = FIDELITY_ALIGNMENT_TRACE_DIGEST_OFF_V1,
        max_phase_b_coexec_size: int = 8,
        placement_schema_version: int = WEIGHTED_PLACEMENT_SCHEMA_VERSION,
        logical_effective_strategy_digest: str | None = None,
        placement_estimator_context_digest: str | None = None,
        placement_contract_digest: str | None = None,
        runtime_effective_digest: str | None = None,
        cost_contract_digest: str | None = None,
        budget_emax_upper_bound: int | None = None,
    ) -> None:
        if not workers:
            raise ValueError("paper executor requires at least one worker")
        ids = [worker.worker_id for worker in workers]
        if ids != list(range(len(workers))):
            raise ValueError("paper executor workers must be ordered contiguous ids starting at zero")
        self.workers = tuple(workers)
        self.c3 = c3 or PostPhaseAC3V1()
        self.arm_identity = arm_identity
        self.profile = profile
        self.dataset_identity = dataset_identity
        self.model_config_identity = model_config_identity
        self.reference_epochs = reference_epochs
        self.optimizer_contract = dict(optimizer_contract or {})
        self.loader_contract = dict(loader_contract or {})
        self.expected_model_seed = expected_model_seed
        self.expected_data_seed = expected_data_seed
        if fidelity_mode not in PAPER_RUNTIME_FIDELITY_MODES:
            raise ValueError(f"unsupported paper runtime fidelity mode {fidelity_mode!r}")
        self.budget_emax_upper_bound = budget_emax_upper_bound
        if fidelity_mode in BUDGET_FIDELITY_MODES:
            if (
                isinstance(budget_emax_upper_bound, bool)
                or not isinstance(budget_emax_upper_bound, int)
                or budget_emax_upper_bound < 1
            ):
                raise ValueError("runtime-budget executor requires an Emax upper bound >= 1")
        elif budget_emax_upper_bound is not None:
            raise ValueError("budget_emax_upper_bound is legal only for the runtime-budget fidelity mode")
        if fidelity_alignment_trace_digest_mode not in FIDELITY_ALIGNMENT_TRACE_DIGEST_MODES:
            raise ValueError(
                f"fidelity_alignment_trace_digest_mode must be 'off_v1' or 'full_v1', got {fidelity_alignment_trace_digest_mode!r}"
            )
        if (
            isinstance(max_phase_b_coexec_size, bool)
            or not isinstance(max_phase_b_coexec_size, int)
            or max_phase_b_coexec_size < 1
        ):
            raise ValueError("max_phase_b_coexec_size must be a positive integer")
        if placement_schema_version != WEIGHTED_PLACEMENT_SCHEMA_VERSION:
            raise ValueError("paper executor requires weighted placement schema version 2")
        self.fidelity_mode = fidelity_mode
        self.fidelity_alignment_trace_digest_mode = fidelity_alignment_trace_digest_mode
        self.max_phase_b_coexec_size = max_phase_b_coexec_size
        if not isinstance(logical_effective_strategy_digest, str) or len(logical_effective_strategy_digest) != 64:
            raise ValueError("weighted paper executor requires the logical effective strategy digest")
        if not isinstance(placement_estimator_context_digest, str) or len(placement_estimator_context_digest) != 64:
            raise ValueError("weighted paper executor requires the placement estimator context digest")
        if any(
            (
                not isinstance(value, str) or len(value) != 64
                for value in (placement_contract_digest, runtime_effective_digest, cost_contract_digest)
            )
        ):
            raise ValueError("weighted paper executor requires placement/runtime/cost-contract digests")
        self.placement_schema_version = placement_schema_version
        self.logical_effective_strategy_digest = logical_effective_strategy_digest
        self.placement_estimator_context_digest = placement_estimator_context_digest
        self.placement_contract_digest = placement_contract_digest
        self.runtime_effective_digest = runtime_effective_digest
        self.cost_contract_digest = cost_contract_digest
        self.reference_registry = CanonicalReferenceRegistryV1(arm_identity)
        self._round_reference_expectation: Mapping[str, Any] | None = None

    def set_round_reference_expectation(self, expectation: Mapping[str, Any] | None) -> None:
        self._round_reference_expectation = None if expectation is None else dict(expectation)

    def execute(
        self,
        *,
        proposals: Sequence[Any],
        attempt_id: str,
        placement: WeightedPlacementPlanV2,
        expected_owner_claims: Mapping[str, Mapping[str, Any]],
        round_budget: Any = None,
    ) -> PaperRuntimeExecutionV1:
        _sub: dict[str, float] = {}

        def _mark(key: str, started: float) -> None:
            _sub[key] = _sub.get(key, 0.0) + (time.perf_counter() - started)

        _entry_verify_started = time.perf_counter()
        by_id = {_proposal_id(item): item for item in proposals}
        if len(by_id) != len(proposals):
            raise ValueError("paper executor proposals contain duplicates")
        verify_placement_plan_for_dispatch(
            placement,
            proposals=proposals,
            attempt_id=attempt_id,
            expected_schema_version=self.placement_schema_version,
            expected_estimator_context_digest=self.placement_estimator_context_digest,
            expected_placement_contract_digest=self.placement_contract_digest,
            expected_runtime_effective_digest=self.runtime_effective_digest,
            expected_cost_contract_digest=self.cost_contract_digest,
        )
        plan_metadata = placement_runtime_metadata(placement)
        plan_metadata["logical_effective_strategy_digest"] = self.logical_effective_strategy_digest
        if len(self.workers) != placement.placements[0].worker_count:
            raise ValueError("paper executor worker count differs from placement")
        prefix_proposals: dict[str, list[str]] = defaultdict(list)
        for item in proposals:
            prefix_proposals[str(_get(item, "runtime_prefix_fingerprint"))].append(_proposal_id(item))
        for proposal_ids in prefix_proposals.values():
            proposal_ids.sort()
        validate_chunk_partition(placement.tasks, prefix_proposals)
        _mark("entry_verify_seconds", _entry_verify_started)
        _entry_owner_claims_started = time.perf_counter()
        owner_tokens = validate_owner_claim_vector_v1(
            proposals_by_id=by_id, attempt_id=attempt_id, placement=placement, owner_claims=expected_owner_claims
        )
        _mark("entry_owner_claims_seconds", _entry_owner_claims_started)
        _entry_reference_requests_started = time.perf_counter()
        requests: list[tuple[ReferenceRequestV1, Any]] = []
        for prefix in sorted(prefix_proposals):
            prefix_items = [by_id[proposal_id] for proposal_id in prefix_proposals[prefix]]
            requests.append(
                build_reference_request_v1(
                    proposals=prefix_items,
                    arm_identity=self.arm_identity,
                    profile=self.profile,
                    dataset_identity=self.dataset_identity,
                    model_config_identity=self.model_config_identity,
                    reference_epochs=self.reference_epochs,
                    optimizer_contract=self.optimizer_contract,
                    loader_contract=self.loader_contract,
                    expected_model_seed=self.expected_model_seed,
                    expected_data_seed=self.expected_data_seed,
                )
            )
        requests = _reuse_declared_reference_requests(
            self.reference_registry, arm_identity=self.arm_identity, requests=requests
        )
        enforce_round_reference_expectation(self.reference_registry, requests, self._round_reference_expectation)
        _mark("entry_reference_requests_seconds", _entry_reference_requests_started)
        _entry_pre_mutation_started = time.perf_counter()
        pre_mutation = _pre_mutation_certification(
            proposals=proposals,
            attempt_id=attempt_id,
            placement=placement,
            owner_tokens=owner_tokens,
            reference_requests=requests,
        )
        events: list[dict[str, Any]] = [
            {"sequence": 0, "event": "pre_mutation_certified", "artifact_digest": pre_mutation["artifact_digest"]}
        ]
        _mark("entry_pre_mutation_seconds", _entry_pre_mutation_started)
        _entry_c3_prepare_started = time.perf_counter()
        prepare_c3 = getattr(self.c3, "prepare_attempt", None)
        if callable(prepare_c3) and getattr(self.c3, "artifact_sink", None) is not None:
            prepare_c3(
                proposals,
                attempt_id=attempt_id,
                arm_identity=self.arm_identity,
                profile_identity=self.profile,
                fidelity_mode=self.fidelity_mode,
            )
            events.append({"sequence": len(events), "event": "c3_attempt_prepared"})
            if self.fidelity_mode == DIRECT_FROZEN_COEXEC_3_V1:
                disabled_artifact = self.c3.publish_disabled_by_preset()
                if disabled_artifact is not None:
                    events.append(
                        {
                            "sequence": len(events),
                            "event": "c3_disabled_artifact_published",
                            "artifact_digest": disabled_artifact["artifact_digest"],
                        }
                    )
        materialization_count_before = self.reference_registry.materialization_count
        telemetry: dict[str, Any] | None = None
        _mark("entry_c3_prepare_seconds", _entry_c3_prepare_started)
        attempt_setup_started = time.perf_counter()
        for worker in self.workers:
            worker.begin_attempt(attempt_id)
        events.append({"sequence": len(events), "event": "worker_attempt_begin_complete"})
        try:
            producer_token = "paper-worker-0-v1"
            self.reference_registry.declare_round_requirements([(request, producer_token) for request, _ in requests])
            prefix_workers: dict[str, set[int]] = defaultdict(set)
            for task, assigned in zip(placement.tasks, placement.placements, strict=True):
                prefix_workers[task.prefix_fingerprint].add(assigned.assigned_worker_id)
            reference_records: list[dict[str, Any]] = []
            events.append({"sequence": len(events), "event": "reference_materialization_start"})
            for request, anchor_proposal in requests:
                producer_worker = self.workers[0]
                prefix_identity = request.reference_identity.prefix_identity
                lifecycle_before = self.reference_registry.lifecycle(prefix_identity)
                count_before = self.reference_registry.materialization_count
                materialized = self.reference_registry.acquire(
                    request,
                    producer_token=producer_token,
                    producer=lambda request=request, anchor_proposal=anchor_proposal, producer_worker=producer_worker: (
                        producer_worker.materialize_reference(request, anchor_proposal)
                    ),
                )
                replica_receipts = []
                for worker_id in sorted(prefix_workers[prefix_identity]):
                    installed_digest = self.workers[worker_id].install_reference(materialized)
                    if installed_digest != materialized.warm_state.snapshot_digest:
                        raise ValueError("paper worker installed a non-canonical reference replica")
                    replica_receipts.append(
                        _replica_receipt(
                            worker_id=worker_id,
                            reference_identity_digest=materialized.receipt.reference_identity_digest,
                            warm_state_digest=installed_digest,
                        )
                    )
                binding = self.reference_registry.binding(prefix_identity)
                reference_records.append(
                    {
                        "prefix_identity": prefix_identity,
                        "lifecycle_before": lifecycle_before,
                        "lifecycle_after": self.reference_registry.lifecycle(prefix_identity),
                        "cache_status": "hit" if lifecycle_before == "published" else "materialized",
                        "materialization_delta": self.reference_registry.materialization_count - count_before,
                        "request": request.to_dict(),
                        "request_digest": binding.request_digest,
                        "reference_identity_digest": binding.reference_identity_digest,
                        "canonical_anchor_identity": binding.canonical_anchor_identity,
                        "producer_token": binding.producer_token,
                        "canonical_warm_state_digest": binding.canonical_warm_state_digest,
                        "warm_state": {
                            "schema": materialized.warm_state.schema,
                            "prefix_identity": materialized.warm_state.prefix_identity,
                            "snapshot_digest": materialized.warm_state.snapshot_digest,
                            "snapshot_schema": [dict(item) for item in materialized.training_evidence.snapshot_schema],
                            "tensor_manifest": _warm_state_tensor_manifest(materialized),
                            "snapshot_manifest_digest": materialized.training_evidence.snapshot_manifest_digest,
                        },
                        "training_evidence": materialized.training_evidence.to_dict(),
                        "materialization_receipt": materialized.receipt.to_dict(),
                        "materialization_receipt_digest": binding.materialization_receipt_digest,
                        "replicas": replica_receipts,
                        "replica_vector_digest": semantic_digest(replica_receipts),
                    }
                )
            reference_alignment = _reference_alignment_artifact(
                attempt_id=attempt_id,
                materialization_count_before=materialization_count_before,
                registry=self.reference_registry,
                records=reference_records,
            )
            events.append(
                {
                    "sequence": len(events),
                    "event": "reference_vector_installed",
                    "artifact_digest": reference_alignment["artifact_digest"],
                }
            )
            attempt_setup_seconds = time.perf_counter() - attempt_setup_started
            if self.fidelity_mode in BUDGET_FIDELITY_MODES:
                from swiftgnas.runtime.method.fidelity_budget import RoundBudgetRequestV1

                if not isinstance(round_budget, RoundBudgetRequestV1):
                    raise ValueError("runtime-budget execution requires a frozen round budget request")
                budget_round_ids = {int(_get(item, "round_id")) for item in proposals}
                if budget_round_ids != {round_budget.round_id}:
                    raise ValueError("runtime-budget round budget differs from the proposal round")
                if round_budget.target_epoch > self.budget_emax_upper_bound:
                    raise ValueError("runtime-budget target exceeds the configured Emax upper bound")
                staged_round = bool(getattr(round_budget, "is_staged_exit", False))
                if staged_round and self.fidelity_mode != STAGED_EXIT_FROZEN_V1:
                    raise ValueError("staged-exit round request requires the staged-exit fidelity mode")
                if not staged_round and self.fidelity_mode == STAGED_EXIT_FROZEN_V1:
                    raise ValueError("staged-exit fidelity mode requires staged-exit round requests")
                events.append({"sequence": len(events), "event": "budget_mutation_start"})
                budget_started = time.perf_counter()
                budget_per_worker_busy: dict[int, float] = defaultdict(float)
                budget_per_worker_timing: dict[int, list[Mapping[str, Any] | None]] = defaultdict(list)
                budget_rows: list[BudgetExecutionV1] = []
                budget_tasks: list[BudgetGroupTaskV1] = []
                for task, assigned in sorted(
                    zip(placement.tasks, placement.placements, strict=True), key=lambda pair: pair[1].assignment_order
                ):
                    proposal_ids = tuple(task.ordered_proposal_ids)
                    group_budget_task = build_budget_group_task_v1(
                        round_id=round_budget.round_id,
                        attempt_id=attempt_id,
                        owner_worker_id=assigned.assigned_worker_id,
                        owner_tokens=tuple((owner_tokens[proposal_id] for proposal_id in proposal_ids)),
                        placement_digest=placement.placements[0].placement_digest,
                        prefix_fingerprint=task.prefix_fingerprint,
                        reference_identity_digest=self.reference_registry.get(
                            self.arm_identity, task.prefix_fingerprint
                        ).receipt.reference_identity_digest,
                        warm_state_digest=self.reference_registry.get(
                            self.arm_identity, task.prefix_fingerprint
                        ).warm_state.snapshot_digest,
                        ordered_proposal_ids=proposal_ids,
                        target_epoch=round_budget.target_epoch,
                        score_epoch=round_budget.score_epoch,
                        eval_depths=round_budget.eval_depths,
                        chunk_ordinal=task.chunk_ordinal,
                        chunk_count=task.chunk_count,
                        **{"screen_epoch": round_budget.screen_epoch, "survivor_count": round_budget.survivor_count}
                        if staged_round
                        else {},
                    )
                    budget_tasks.append(group_budget_task)
                    worker_started = time.perf_counter()
                    with eval_timer() as budget_chunk_timer:
                        rows = tuple(
                            self.workers[assigned.assigned_worker_id].run_budget_group(
                                group_budget_task, [by_id[proposal_id] for proposal_id in proposal_ids]
                            )
                        )
                    merge_eval_timer(budget_chunk_timer)
                    budget_per_worker_timing[assigned.assigned_worker_id].append(budget_chunk_timer.observation)
                    budget_per_worker_busy[assigned.assigned_worker_id] += time.perf_counter() - worker_started
                    actual_ids = [row.proposal_id for row in rows]
                    if len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != set(proposal_ids):
                        raise ValueError("budget group result is missing, duplicate, unknown, or partial")
                    for row in rows:
                        if row.worker_id != assigned.assigned_worker_id:
                            raise ValueError("budget group result violates same-owner binding")
                        if row.state_handle_digest != _budget_state_handle_digest(
                            row.proposal_id, owner_tokens[row.proposal_id], group_budget_task
                        ):
                            raise ValueError("budget group result state identity mismatch")
                        if row.numerical_failure is not None:
                            from swiftgnas.execution.numerical_failure import normalize_failure_detail

                            normalize_failure_detail(row.numerical_failure)
                            if row.pruned:
                                raise ValueError("budget failure row cannot also be pruned")
                            continue
                        if staged_round:
                            if row.pruned:
                                if row.trained_epochs != round_budget.screen_epoch:
                                    raise ValueError(
                                        "staged-exit pruned row trained_epochs differs from the screen depth"
                                    )
                                if set(row.scores_by_epoch) != {round_budget.screen_epoch}:
                                    raise ValueError("staged-exit pruned row must carry only the screen score")
                            else:
                                if row.trained_epochs != round_budget.target_epoch:
                                    raise ValueError(
                                        "staged-exit survivor trained_epochs differs from the request target"
                                    )
                                if set(row.scores_by_epoch) != set(round_budget.eval_depths):
                                    raise ValueError("staged-exit survivor must carry both schedule scores")
                        elif row.trained_epochs != round_budget.target_epoch:
                            raise ValueError("budget group result trained_epochs differs from the request target")
                        if row.state_handle_digest != _budget_state_handle_digest(
                            row.proposal_id, owner_tokens[row.proposal_id], group_budget_task
                        ):
                            raise ValueError("budget group result state identity mismatch")
                        if round_budget.score_epoch not in row.scores_by_epoch and (not (staged_round and row.pruned)):
                            raise ValueError("budget group result misses the requested score epoch")
                    if staged_round:
                        alive_rows = [item_row for item_row in rows if item_row.numerical_failure is None]
                        late_failures = sum(
                            (
                                bool(row.numerical_failure and row.numerical_failure.get("screen_survivor"))
                                for row in rows
                            )
                        )
                        group_survivor_count = group_budget_task.survivor_count
                        if group_survivor_count is None:
                            raise ValueError("staged-exit group task is missing its resolved survivor count")
                        expected_survivors = min(group_survivor_count, len(alive_rows) + late_failures) - late_failures
                        if sum((not item_row.pruned for item_row in alive_rows)) != expected_survivors:
                            raise ValueError(
                                "staged-exit group survivor count differs from the request q (0927A §16.2: failed candidates are never refilled)"
                            )
                    budget_rows.extend(rows)
                if len(budget_rows) != len(by_id) or {row.proposal_id for row in budget_rows} != set(by_id):
                    raise ValueError("runtime-budget result vector is missing, duplicate, unknown, or partial")
                ordered_budget = tuple(sorted(budget_rows, key=lambda item: item.proposal_id))
                budget_round_payload = {
                    "schema": "BudgetRoundExecutionV1",
                    "round_id": round_budget.round_id,
                    "budget_stage": round_budget.budget_stage,
                    "target_epoch": round_budget.target_epoch,
                    "score_epoch": round_budget.score_epoch,
                    "eval_depths": list(round_budget.eval_depths),
                    "results": [row.to_dict() for row in ordered_budget],
                }
                if staged_round:
                    budget_round_payload["screen_epoch"] = round_budget.screen_epoch
                    budget_round_payload["survivor_count"] = round_budget.survivor_count
                    budget_round_payload["feedback_mode"] = round_budget.feedback_mode
                    budget_round_payload["pruned_proposal_ids"] = sorted(
                        (row.proposal_id for row in ordered_budget if row.pruned)
                    )
                telemetry = {
                    "schema_version": PAPER_RUNTIME_SCHEMA_VERSION,
                    **plan_metadata,
                    "placement_plan": _placement_plan_payload(placement),
                    "pre_mutation_certification": pre_mutation,
                    "reference_alignment": reference_alignment,
                    "mutation_boundary_sequence": _event_sequence_artifact(events),
                    "fidelity_mode": self.fidelity_mode,
                    "budget_count": len(ordered_budget),
                    "budget_round": budget_round_payload,
                    "budget_task_digests": [task.task_digest for task in budget_tasks],
                    "worker_count": len(self.workers),
                    "effective_worker_count": placement.effective_worker_count,
                    "idle_worker_reasons": dict(placement.idle_worker_reasons),
                    "chunk_count": len(placement.tasks),
                    "candidate_migration_count": _candidate_migration_count(owner_tokens, (), ()),
                    "attempt_setup_seconds": attempt_setup_seconds,
                    "budget_inclusive_seconds": time.perf_counter() - budget_started,
                    "budget_per_worker_busy_seconds": {
                        worker_id: budget_per_worker_busy.get(worker_id, 0.0) for worker_id in range(len(self.workers))
                    },
                    "budget_worker_busy_max_seconds": max(budget_per_worker_busy.values(), default=0.0),
                    "fallback_count": 0,
                    "complete": True,
                }
                budget_eval_timing = build_eval_timing_by_worker(
                    {
                        worker_id: combine_eval_timing_observations(budget_per_worker_timing.get(worker_id, ()))
                        for worker_id in sorted(budget_per_worker_timing)
                    }
                )
                if budget_eval_timing is not None:
                    telemetry["eval_timing_by_worker"] = budget_eval_timing
                telemetry["execute_internal_subspans"] = dict(_sub)
                return PaperRuntimeExecutionV1(
                    phase_a=(),
                    c3_decision=None,
                    phase_b=(),
                    owner_tokens=owner_tokens,
                    telemetry=telemetry,
                    budget_results=ordered_budget,
                )
            if self.fidelity_mode == DIRECT_FROZEN_COEXEC_3_V1:
                events.append({"sequence": len(events), "event": "direct3_mutation_start"})
                phase_b_started = time.perf_counter()
                phase_b_per_worker_busy: dict[int, float] = defaultdict(float)
                phase_b: list[PhaseBExecutionV1] = []
                for task, assigned in sorted(
                    zip(placement.tasks, placement.placements, strict=True), key=lambda pair: pair[1].assignment_order
                ):
                    proposal_ids = tuple(task.ordered_proposal_ids)
                    worker_started = time.perf_counter()
                    rows = tuple(
                        self.workers[assigned.assigned_worker_id].run_direct_chunk(
                            [by_id[proposal_id] for proposal_id in proposal_ids],
                            {proposal_id: owner_tokens[proposal_id] for proposal_id in proposal_ids},
                        )
                    )
                    phase_b_per_worker_busy[assigned.assigned_worker_id] += time.perf_counter() - worker_started
                    self._validate_phase_b_group(proposal_ids, assigned.assigned_worker_id, rows, expected_handles=None)
                    phase_b.extend(rows)
                if len(phase_b) != len(by_id) or {row.proposal_id for row in phase_b} != set(by_id):
                    raise ValueError("direct3 result vector is missing, duplicate, unknown, or partial")
                ordered_phase_b = tuple(sorted(phase_b, key=lambda item: item.proposal_id))
                fidelity_vector = _fidelity_result_vector(
                    ordered_phase_b,
                    fidelity_mode=DIRECT_FROZEN_COEXEC_3_V1,
                    required=isinstance(placement, WeightedPlacementPlanV2),
                )
                complete_vector = _execution_vector_artifact(
                    proposals=proposals, phase_a=(), phase_b=ordered_phase_b, survivor_ids=tuple(by_id)
                )
                fidelity_alignment = _fidelity_alignment_artifact(
                    proposals=proposals,
                    phase_a=(),
                    phase_b=ordered_phase_b,
                    reference_alignment=reference_alignment,
                    fidelity_mode=DIRECT_FROZEN_COEXEC_3_V1,
                    trace_digest_mode=self.fidelity_alignment_trace_digest_mode,
                )
                telemetry = {
                    "schema_version": PAPER_RUNTIME_SCHEMA_VERSION,
                    **plan_metadata,
                    "placement_plan": _placement_plan_payload(placement),
                    "placement_execution_interpretation": _placement_execution_interpretation(
                        placement, fidelity_mode=DIRECT_FROZEN_COEXEC_3_V1
                    ),
                    "pre_mutation_certification": pre_mutation,
                    "reference_alignment": reference_alignment,
                    "mutation_boundary_sequence": _event_sequence_artifact(events),
                    "fidelity_mode": DIRECT_FROZEN_COEXEC_3_V1,
                    "fidelity_result_vector": fidelity_vector,
                    "fidelity_evidence_complete": all((bool(item) for item in fidelity_vector)),
                    "fidelity_alignment": fidelity_alignment,
                    "complete_vector_certification": complete_vector,
                    "worker_count": len(self.workers),
                    "phase_a_count": 0,
                    "phase_b_count": len(phase_b),
                    "pruned_count": 0,
                    "chunk_count": len(placement.tasks),
                    "phase_b_tasks": [],
                    "c3_called": False,
                    "state_store_used": False,
                    "candidate_migration_count": _candidate_migration_count(owner_tokens, (), ordered_phase_b),
                    "attempt_setup_seconds": attempt_setup_seconds,
                    "phase_b_dispatch_seconds": 0.0,
                    "phase_b_inclusive_seconds": time.perf_counter() - phase_b_started,
                    "phase_b_per_worker_busy_seconds": {
                        worker_id: phase_b_per_worker_busy.get(worker_id, 0.0) for worker_id in range(len(self.workers))
                    },
                    "phase_b_worker_busy_max_seconds": max(phase_b_per_worker_busy.values(), default=0.0),
                    "fallback_count": 0,
                    "complete": True,
                }
                telemetry["execute_internal_subspans"] = dict(_sub)
                return PaperRuntimeExecutionV1(
                    phase_a=(),
                    c3_decision=None,
                    phase_b=ordered_phase_b,
                    owner_tokens=owner_tokens,
                    telemetry=telemetry,
                )
            events.append({"sequence": len(events), "event": "phase_a_mutation_start"})
            phase_a_started = time.perf_counter()
            phase_a_per_worker_busy: dict[int, float] = defaultdict(float)
            phase_a_per_worker_timing: dict[int, list[Mapping[str, Any] | None]] = defaultdict(list)
            task_rows = sorted(
                zip(placement.tasks, placement.placements, strict=True), key=lambda pair: pair[1].assignment_order
            )
            phase_a: list[PhaseAExecutionV1] = []
            for task, assigned in task_rows:
                worker = self.workers[assigned.assigned_worker_id]
                task_proposals = [by_id[proposal_id] for proposal_id in task.ordered_proposal_ids]
                worker_started = time.perf_counter()
                with eval_timer() as phase_a_chunk_timer:
                    rows = tuple(
                        worker.run_phase_a_chunk(
                            task,
                            assigned,
                            task_proposals,
                            {proposal_id: owner_tokens[proposal_id] for proposal_id in task.ordered_proposal_ids},
                        )
                    )
                merge_eval_timer(phase_a_chunk_timer)
                phase_a_per_worker_timing[assigned.assigned_worker_id].append(phase_a_chunk_timer.observation)
                phase_a_per_worker_busy[assigned.assigned_worker_id] += time.perf_counter() - worker_started
                self._validate_phase_a_chunk(task, assigned, rows)
                phase_a.extend(rows)
            phase_a_by_id = {item.proposal_id: item for item in phase_a}
            if len(phase_a_by_id) != len(phase_a) or set(phase_a_by_id) != set(by_id):
                raise ValueError("Phase-A worker results are missing, duplicate, or unknown")
            phase_a_certification = _phase_a_pre_c3_certification(phase_a, expected_proposal_ids=tuple(by_id))
            events.append(
                {
                    "sequence": len(events),
                    "event": "phase_a_vector_certified",
                    "artifact_digest": phase_a_certification["artifact_digest"],
                }
            )
            phase_a_inclusive_seconds = time.perf_counter() - phase_a_started
            _mid_started = time.perf_counter()
            planned_counts = Counter((str(_get(item, "runtime_prefix_fingerprint")) for item in proposals))
            _mark("mid_planned_counts_seconds", _mid_started)
            c3_started = time.perf_counter()
            decision = self.c3.decide(
                [item.observation() for item in phase_a],
                expected_proposal_ids=tuple(by_id),
                planned_count_by_prefix=planned_counts,
            )
            c3_decision_seconds = time.perf_counter() - c3_started
            _mid_post_c3_started = time.perf_counter()
            c3_artifact = self.c3.last_artifact
            if c3_artifact is not None and c3_artifact.get("publication_status") == "published":
                events.append(
                    {
                        "sequence": len(events),
                        "event": "c3_artifact_published",
                        "artifact_digest": c3_artifact["artifact_digest"],
                    }
                )
            decision_by_id = {item.proposal_id: item for item in decision.decisions}
            if set(decision_by_id) != set(by_id):
                raise ValueError("C3 decision is not a complete proposal vector")
            phase_b: list[PhaseBExecutionV1] = []
            survivors: dict[tuple[int, str], list[str]] = defaultdict(list)
            pruned_states: list[tuple[int, str, str]] = []
            for proposal_id in sorted(by_id):
                phase_a_row = phase_a_by_id[proposal_id]
                token = owner_tokens[proposal_id]
                if decision_by_id[proposal_id].keep:
                    survivors[token.worker_id, phase_a_row.prefix_fingerprint].append(proposal_id)
                else:
                    pruned_states.append((token.worker_id, proposal_id, phase_a_row.state_handle_digest))
            phase_b_tasks: list[PhaseBCoexecTaskV1] = []
            for (worker_id, prefix), proposal_ids in sorted(survivors.items()):
                proposal_ids.sort()
                chunk_count = math.ceil(len(proposal_ids) / self.max_phase_b_coexec_size)
                materialized = self.reference_registry.get(self.arm_identity, prefix)
                for chunk_ordinal, start in enumerate(range(0, len(proposal_ids), self.max_phase_b_coexec_size)):
                    chunk_ids = tuple(proposal_ids[start : start + self.max_phase_b_coexec_size])
                    phase_b_tasks.append(
                        build_phase_b_coexec_task_v1(
                            round_id=owner_tokens[chunk_ids[0]].round_id,
                            attempt_id=attempt_id,
                            owner_worker_id=worker_id,
                            owner_tokens=tuple((owner_tokens[proposal_id] for proposal_id in chunk_ids)),
                            placement_digest=placement.placements[0].placement_digest,
                            prefix_fingerprint=prefix,
                            reference_identity_digest=materialized.receipt.reference_identity_digest,
                            warm_state_digest=materialized.warm_state.snapshot_digest,
                            ordered_proposal_ids=chunk_ids,
                            ordered_state_handle_digests=tuple(
                                (phase_a_by_id[proposal_id].state_handle_digest for proposal_id in chunk_ids)
                            ),
                            chunk_ordinal=chunk_ordinal,
                            chunk_count=chunk_count,
                        )
                    )
            phase_b_certification = _phase_b_pre_dispatch_certification(
                phase_b_tasks, survivor_ids=decision.kept_proposal_ids
            )
            events.append(
                {
                    "sequence": len(events),
                    "event": "phase_b_vector_certified",
                    "artifact_digest": phase_b_certification["artifact_digest"],
                }
            )
            _mark("mid_post_c3_seconds", _mid_post_c3_started)
            phase_b_started = time.perf_counter()
            phase_b_per_worker_busy: dict[int, float] = defaultdict(float)
            phase_b_per_worker_timing: dict[int, list[Mapping[str, Any] | None]] = defaultdict(list)
            if pruned_states:
                events.append({"sequence": len(events), "event": "pruned_state_cleanup_start"})
                for worker_id, proposal_id, state_handle_digest in pruned_states:
                    worker_started = time.perf_counter()
                    self.workers[worker_id].prune(proposal_id, state_handle_digest)
                    phase_b_per_worker_busy[worker_id] += time.perf_counter() - worker_started
            events.append({"sequence": len(events), "event": "phase_b_mutation_start"})
            for task in phase_b_tasks:
                worker = self.workers[task.owner_worker_id]
                worker_started = time.perf_counter()
                with eval_timer() as phase_b_chunk_timer:
                    if self.fidelity_mode == SEQUENTIAL_FULL_1_PLUS_2_V1:
                        if len(task.ordered_proposal_ids) != 1:
                            raise ValueError("sequential Phase-B requires singleton tasks")
                        proposal_id = task.ordered_proposal_ids[0]
                        rows = (
                            worker.continue_phase_b(
                                proposal_id, task.ordered_state_handle_digests[0], task.owner_tokens[0]
                            ),
                        )
                    else:
                        grouped = getattr(worker, "continue_phase_b_group", None)
                        if not callable(grouped):
                            raise TypeError("paper Phase-B requires grouped owner-prefix coexecution support")
                        rows = tuple(grouped(task))
                merge_eval_timer(phase_b_chunk_timer)
                phase_b_per_worker_timing[task.owner_worker_id].append(phase_b_chunk_timer.observation)
                phase_b_per_worker_busy[task.owner_worker_id] += time.perf_counter() - worker_started
                self._validate_phase_b_group(
                    task.ordered_proposal_ids,
                    task.owner_worker_id,
                    rows,
                    expected_handles=dict(
                        zip(task.ordered_proposal_ids, task.ordered_state_handle_digests, strict=True)
                    ),
                )
                phase_b.extend(rows)
            expected_survivors = set(decision.kept_proposal_ids)
            if {item.proposal_id for item in phase_b} != expected_survivors or len(phase_b) != len(expected_survivors):
                raise ValueError("Phase-B results are missing, duplicate, unknown, or partial")
            if self.fidelity_mode != SEQUENTIAL_FULL_1_PLUS_2_V1:
                for task in phase_b_tasks:
                    worker_started = time.perf_counter()
                    self.workers[task.owner_worker_id].cleanup_phase_b(task)
                    phase_b_per_worker_busy[task.owner_worker_id] += time.perf_counter() - worker_started
            phase_b_inclusive_seconds = time.perf_counter() - phase_b_started
            _telem_fidelity_vector_started = time.perf_counter()
            per_worker = Counter((item.worker_id for item in phase_a))
            ordered_phase_a = tuple(sorted(phase_a, key=lambda item: item.proposal_id))
            ordered_phase_b = tuple(sorted(phase_b, key=lambda item: item.proposal_id))
            fidelity_vector = _fidelity_result_vector(
                ordered_phase_b,
                fidelity_mode=self.fidelity_mode,
                required=isinstance(placement, WeightedPlacementPlanV2),
            )
            _mark("telem_fidelity_vector_seconds", _telem_fidelity_vector_started)
            _telem_complete_vector_started = time.perf_counter()
            complete_vector = _execution_vector_artifact(
                proposals=proposals,
                phase_a=ordered_phase_a,
                phase_b=ordered_phase_b,
                survivor_ids=decision.kept_proposal_ids,
            )
            _mark("telem_complete_vector_seconds", _telem_complete_vector_started)
            _telem_fidelity_alignment_started = time.perf_counter()
            fidelity_alignment = _fidelity_alignment_artifact(
                proposals=proposals,
                phase_a=ordered_phase_a,
                phase_b=ordered_phase_b,
                reference_alignment=reference_alignment,
                fidelity_mode=self.fidelity_mode,
                trace_digest_mode=self.fidelity_alignment_trace_digest_mode,
            )
            _mark("telem_fidelity_alignment_seconds", _telem_fidelity_alignment_started)
            _telem_payloads_started = time.perf_counter()
            telemetry = {
                "schema_version": PAPER_RUNTIME_SCHEMA_VERSION,
                **plan_metadata,
                "placement_plan": _placement_plan_payload(placement),
                "placement_execution_interpretation": _placement_execution_interpretation(
                    placement, fidelity_mode=self.fidelity_mode
                ),
                "pre_mutation_certification": pre_mutation,
                "reference_alignment": reference_alignment,
                "mutation_boundary_sequence": _event_sequence_artifact(events),
                "fidelity_mode": self.fidelity_mode,
                "fidelity_result_vector": fidelity_vector,
                "fidelity_evidence_complete": all((bool(item) for item in fidelity_vector)),
                "fidelity_alignment": fidelity_alignment,
                "complete_vector_certification": complete_vector,
                "worker_count": len(self.workers),
                "effective_worker_count": placement.effective_worker_count,
                "idle_worker_reasons": dict(placement.idle_worker_reasons),
                "phase_a_count": len(phase_a),
                "phase_b_count": len(phase_b),
                "pruned_count": len(phase_a) - len(phase_b),
                "per_worker_phase_a_count": {
                    worker_id: per_worker.get(worker_id, 0) for worker_id in range(len(self.workers))
                },
                "chunk_count": len(placement.tasks),
                "prefix_replication_count": sum(
                    (
                        max(0, len({row.worker_id for row in phase_a if row.prefix_fingerprint == prefix}) - 1)
                        for prefix in sorted({row.prefix_fingerprint for row in phase_a})
                    )
                ),
                "fallback_count": 0,
                "placement_digest": placement.placements[0].placement_digest,
                "c3_decision_digest": decision.decision_digest,
                "phase_a_pre_c3_certification": phase_a_certification,
                "phase_b_pre_dispatch_certification": phase_b_certification,
                "phase_b_task_digests": [task.task_digest for task in phase_b_tasks],
                "phase_b_tasks": [_phase_b_task_payload(task) for task in phase_b_tasks],
                "candidate_migration_count": _candidate_migration_count(owner_tokens, ordered_phase_a, ordered_phase_b),
                "attempt_setup_seconds": attempt_setup_seconds,
                "phase_a_dispatch_seconds": 0.0,
                "phase_a_inclusive_seconds": phase_a_inclusive_seconds,
                "phase_a_per_worker_busy_seconds": {
                    worker_id: phase_a_per_worker_busy.get(worker_id, 0.0) for worker_id in range(len(self.workers))
                },
                "phase_a_worker_busy_max_seconds": max(phase_a_per_worker_busy.values(), default=0.0),
                "c3_decision_seconds": c3_decision_seconds,
                "phase_b_dispatch_seconds": 0.0,
                "phase_b_inclusive_seconds": phase_b_inclusive_seconds,
                "phase_b_per_worker_busy_seconds": {
                    worker_id: phase_b_per_worker_busy.get(worker_id, 0.0) for worker_id in range(len(self.workers))
                },
                "phase_b_worker_busy_max_seconds": max(phase_b_per_worker_busy.values(), default=0.0),
            }
            phase_a_eval_timing = build_eval_timing_by_worker(
                {
                    worker_id: combine_eval_timing_observations(phase_a_per_worker_timing.get(worker_id, ()))
                    for worker_id in sorted(phase_a_per_worker_timing)
                }
            )
            if phase_a_eval_timing is not None:
                telemetry["phase_a_eval_timing_by_worker"] = phase_a_eval_timing
            phase_b_eval_timing = build_eval_timing_by_worker(
                {
                    worker_id: combine_eval_timing_observations(phase_b_per_worker_timing.get(worker_id, ()))
                    for worker_id in sorted(phase_b_per_worker_timing)
                }
            )
            if phase_b_eval_timing is not None:
                telemetry["phase_b_eval_timing_by_worker"] = phase_b_eval_timing
            _mark("telem_payloads_seconds", _telem_payloads_started)
            telemetry["execute_internal_subspans"] = dict(_sub)
            return PaperRuntimeExecutionV1(
                phase_a=ordered_phase_a,
                c3_decision=decision,
                phase_b=ordered_phase_b,
                owner_tokens=owner_tokens,
                telemetry=telemetry,
            )
        finally:
            cleanup_started = time.perf_counter()
            for worker in self.workers:
                worker.close_attempt()
            if telemetry is not None:
                telemetry["attempt_cleanup_seconds"] = time.perf_counter() - cleanup_started

    def close(self) -> None:
        self.reference_registry.close()

    @staticmethod
    def _validate_phase_b_group(
        proposal_ids: Sequence[str],
        worker_id: int,
        rows: Sequence[PhaseBExecutionV1],
        *,
        expected_handles: Mapping[str, str] | None,
    ) -> None:
        actual = [row.proposal_id for row in rows]
        if len(actual) != len(set(actual)) or set(actual) != set(proposal_ids):
            raise ValueError("Phase-B grouped result is missing, duplicate, unknown, or partial")
        for row in rows:
            if row.worker_id != worker_id:
                raise ValueError("Phase-B grouped result violates same-owner binding")
            if expected_handles is not None and row.state_handle_digest != expected_handles[row.proposal_id]:
                raise ValueError("Phase-B grouped result state handle differs from Phase A")

    @staticmethod
    def _validate_phase_a_chunk(
        task: ChunkTaskV1, placement: ChunkPlacementV1 | ChunkPlacementV2, rows: Sequence[PhaseAExecutionV1]
    ) -> None:
        actual = [row.proposal_id for row in rows]
        if len(actual) != len(set(actual)) or set(actual) != set(task.ordered_proposal_ids):
            raise ValueError("Phase-A chunk result is missing, duplicate, or unknown")
        for row in rows:
            if (
                row.worker_id != placement.assigned_worker_id
                or row.task_digest != task.task_digest
                or row.placement_digest != placement.placement_digest
            ):
                raise ValueError("Phase-A result task/placement/worker identity mismatch")


class LocalStatefulPaperWorkerV1:
    def __init__(
        self,
        *,
        worker_id: int,
        dataset: Any,
        model_factory: Callable[[Any], Any],
        warm_state_factory: Callable[[str, Sequence[Any], ReferenceRequestV1], ReferenceTrainingResultV1],
        config: StatefulFrozenConfigV1,
        fidelity_mode: str = POST_PHASE_A_STATEFUL_COEXEC_1_PLUS_2_V1,
        numerical_failure_protocol: str | None = None,
        run_telemetry_v1: bool = False,
        run_telemetry_journal_dir: str | None = None,
        timing_profile: str | None = None,
    ) -> None:
        if fidelity_mode not in {
            POST_PHASE_A_STATEFUL_COEXEC_1_PLUS_2_V1,
            DIRECT_FROZEN_COEXEC_3_V1,
            SEQUENTIAL_FULL_1_PLUS_2_V1,
            RUNTIME_CALIBRATED_FROZEN_V1,
            STAGED_EXIT_FROZEN_V1,
        }:
            raise ValueError("stateful paper worker received an unsupported split fidelity mode")
        self.worker_id = worker_id
        self.dataset = dataset
        self.model_factory = model_factory
        self.warm_state_factory = warm_state_factory
        self.config = config
        self.fidelity_mode = fidelity_mode
        from swiftgnas.execution.numerical_failure import normalize_numerical_failure_protocol

        self.numerical_failure_protocol = normalize_numerical_failure_protocol(numerical_failure_protocol)
        if type(run_telemetry_v1) is not bool:
            raise ValueError("run_telemetry_v1 must be boolean")
        self.run_telemetry_v1 = run_telemetry_v1
        self.run_telemetry_journal_dir = run_telemetry_journal_dir
        self.timing_profile = timing_profile
        self.store = InMemoryCandidateStateStoreV1()
        self._attempt_id: str | None = None
        self._proposals: dict[str, Any] = {}
        self._warm_states: dict[str, Any] = {}
        self._warm_state_snapshot_digests: dict[str, str] = {}
        self._reference_identity_digests: dict[str, str] = {}
        self._store_active = False

    def begin_attempt(self, attempt_id: str) -> None:
        enable_execution_determinism_v1(self.config.execution_determinism_mode)
        self._attempt_id = attempt_id
        self._proposals = {}
        self._store_active = False

    def materialize_reference(self, request: ReferenceRequestV1, anchor_proposal: Any) -> MaterializedReferenceV1:
        from swiftgnas.execution.trainers.run_telemetry import collection_scope

        with collection_scope(
            self.run_telemetry_v1,
            instance_ids=(request.digest,) if self.run_telemetry_v1 else (),
            scope_id=f"reference:{self._attempt_id}:{request.digest}" if self.run_telemetry_v1 else "",
            metadata={"reference_request": request.to_dict()} if self.run_telemetry_v1 else None,
            stage="reference",
            worker_id=self.worker_id,
            device=self.config.device,
            fidelity="reference",
            includes_model_construction=True,
            journal_dir=self.run_telemetry_journal_dir,
            timing_profile=self.timing_profile,
        ):
            training_result = self.warm_state_factory(
                request.reference_identity.prefix_identity, (anchor_proposal,), request
            )
            if not isinstance(training_result, ReferenceTrainingResultV1):
                raise TypeError("canonical reference factory returned an untyped training result")
            return materialize_reference_v1(request, training_result)

    def install_reference(self, materialized: MaterializedReferenceV1) -> str:
        materialized.verify()
        replica = materialized.warm_state.replica()
        self._warm_states[replica.prefix_identity] = replica.warm_state
        self._warm_state_snapshot_digests[replica.prefix_identity] = replica.snapshot_digest
        self._reference_identity_digests[replica.prefix_identity] = materialized.receipt.reference_identity_digest
        return replica.snapshot_digest

    def install_cached_reference_replica(self, replica: Any, *, reference_identity_digest: str) -> str:
        replica.verify()
        fresh = replica.replica()
        self._warm_states[fresh.prefix_identity] = fresh.warm_state
        self._warm_state_snapshot_digests[fresh.prefix_identity] = fresh.snapshot_digest
        self._reference_identity_digests[fresh.prefix_identity] = str(reference_identity_digest)
        return fresh.snapshot_digest

    def run_phase_a_chunk(
        self,
        task: ChunkTaskV1,
        placement: ChunkPlacementV1,
        proposals: Sequence[Any],
        owner_tokens: Mapping[str, CandidateOwnerTokenV1],
    ) -> Sequence[PhaseAExecutionV1]:
        if placement.assigned_worker_id != self.worker_id:
            raise ValueError("local worker received a chunk owned by another worker")
        if not self._store_active:
            self.store.begin_attempt(str(self._attempt_id))
            self._store_active = True
        prefix = task.prefix_fingerprint
        warm_state = self._warm_states.get(prefix)
        if warm_state is None:
            raise RuntimeError("canonical reference replica must be installed before Phase A")
        coexec_candidates: list[PhaseACoexecCandidateV1] = []
        for proposal in proposals:
            proposal_id = _proposal_id(proposal)
            token = owner_tokens[proposal_id]
            identity = CandidateStateIdentityV1(
                proposal_id=proposal_id,
                round_id=int(_get(proposal, "round_id")),
                attempt_id=str(self._attempt_id),
                prefix_fingerprint=prefix,
                structure_digest=str(_get(proposal, "structure_digest")),
                action_digest=str(_get(proposal, "action_digest")),
                model_seed=int(_get(proposal, "model_seed")),
                data_seed=int(_get(proposal, "data_seed")),
                completed_epochs=1,
                next_epoch=1,
                owner_token=token,
            )
            coexec_candidates.append(PhaseACoexecCandidateV1(model=self.model_factory(proposal), identity=identity))
            self._proposals[proposal_id] = proposal
        states, phase_a_losses = run_phase_a_coexec_v1(
            candidates=coexec_candidates, dataset=self.dataset, warm_state=warm_state, config=self.config
        )
        rows: list[PhaseAExecutionV1] = []
        for proposal, state in zip(proposals, states, strict=True):
            self.store.put(state)
            candidate = _get(proposal, "candidate")
            suffix_ops = tuple((str(value) for value in _get(candidate, "suffix_ops", ()) or ()))
            cost = float(_get(candidate, "total_seconds", _get(_get(candidate, "prefix"), "cost_seconds", 0.0)))
            rows.append(
                PhaseAExecutionV1(
                    proposal_id=state.identity.proposal_id,
                    prefix_fingerprint=prefix,
                    context=(prefix, *suffix_ops),
                    proxy_score=state.phase_a_proxy_score,
                    c1_cost=cost,
                    state_handle_digest=state.state_handle_digest,
                    worker_id=self.worker_id,
                    task_digest=task.task_digest,
                    placement_digest=placement.placement_digest,
                    fidelity_evidence=_phase_a_fidelity_evidence(
                        proposal_id=state.identity.proposal_id,
                        losses=phase_a_losses[state.identity.proposal_id],
                        batch_trace=state.batch_trace,
                    ),
                )
            )
        return tuple(rows)

    def prune(self, proposal_id: str, state_handle_digest: str) -> None:
        state = self.store.get(proposal_id)
        if state.state_handle_digest != state_handle_digest:
            raise ValueError("prune state handle mismatch")
        self.store.delete(proposal_id)

    def continue_phase_b(
        self, proposal_id: str, state_handle_digest: str, owner_token: CandidateOwnerTokenV1
    ) -> PhaseBExecutionV1:
        state = self.store.get(proposal_id)
        if state.state_handle_digest != state_handle_digest:
            raise ValueError("Phase-B state handle mismatch")
        proposal = self._proposals[proposal_id]
        warm_state = self._warm_states[state.identity.prefix_fingerprint]
        result = continue_frozen_v1(
            model=self.model_factory(proposal),
            dataset=self.dataset,
            warm_state=warm_state,
            state=state,
            expected_owner_token=owner_token,
            config=self.config,
        )
        self.store.delete(proposal_id)
        return PhaseBExecutionV1(
            proposal_id=proposal_id,
            validation_accuracy=result.validation_accuracy,
            worker_id=self.worker_id,
            state_handle_digest=state_handle_digest,
            fidelity_evidence=_fidelity_result_evidence(
                result, proposal_id=proposal_id, fidelity_mode=self.fidelity_mode
            ),
        )

    def continue_phase_b_group(self, task: PhaseBCoexecTaskV1) -> Sequence[PhaseBExecutionV1]:
        task.verify()
        if task.owner_worker_id != self.worker_id or task.attempt_id != self._attempt_id:
            raise ValueError("Phase-B coexec task owner/attempt mismatch")
        if set(task.ordered_proposal_ids) - set(self._proposals):
            raise ValueError("Phase-B coexec task contains an unknown proposal")
        warm_state = self._warm_states.get(task.prefix_fingerprint)
        if (
            warm_state is None
            or self._warm_state_snapshot_digests.get(task.prefix_fingerprint) != task.warm_state_digest
        ):
            raise ValueError("Phase-B coexec task WarmState mismatch")
        if self._reference_identity_digests.get(task.prefix_fingerprint) != task.reference_identity_digest:
            raise ValueError("Phase-B coexec task reference identity mismatch")
        states = [self.store.get(proposal_id) for proposal_id in task.ordered_proposal_ids]
        candidates = []
        for proposal_id, state, owner_token, state_handle_digest in zip(
            task.ordered_proposal_ids, states, task.owner_tokens, task.ordered_state_handle_digests, strict=True
        ):
            if state.identity.prefix_fingerprint != task.prefix_fingerprint:
                raise ValueError("Phase-B coexec task prefix/state mismatch")
            candidates.append(
                PhaseBCoexecCandidateV1(
                    model=self.model_factory(self._proposals[proposal_id]),
                    state=state,
                    expected_owner_token=owner_token,
                    expected_state_handle_digest=state_handle_digest,
                )
            )
        results = continue_frozen_coexec_v1(
            candidates=candidates,
            dataset=self.dataset,
            warm_state=warm_state,
            config=self.config,
            additional_epochs=task.continue_epochs,
        )
        if len(results) != len(task.ordered_proposal_ids):
            raise ValueError("Phase-B coexec kernel returned an incomplete vector")
        return tuple(
            (
                PhaseBExecutionV1(
                    proposal_id=proposal_id,
                    validation_accuracy=result.validation_accuracy,
                    worker_id=self.worker_id,
                    state_handle_digest=state_handle_digest,
                    fidelity_evidence=_fidelity_result_evidence(
                        result, proposal_id=proposal_id, fidelity_mode=self.fidelity_mode
                    ),
                )
                for proposal_id, state_handle_digest, result in zip(
                    task.ordered_proposal_ids, task.ordered_state_handle_digests, results, strict=True
                )
            )
        )

    def cleanup_phase_b(self, task: PhaseBCoexecTaskV1) -> None:
        task.verify()
        if task.owner_worker_id != self.worker_id or task.attempt_id != self._attempt_id:
            raise ValueError("Phase-B cleanup task owner/attempt mismatch")
        states = [self.store.get(proposal_id) for proposal_id in task.ordered_proposal_ids]
        if any(
            (
                state.state_handle_digest != expected
                for state, expected in zip(states, task.ordered_state_handle_digests, strict=True)
            )
        ):
            raise ValueError("Phase-B cleanup state-handle vector mismatch")
        for proposal_id in task.ordered_proposal_ids:
            self.store.delete(proposal_id)

    def run_direct_chunk(
        self, proposals: Sequence[Any], owner_tokens: Mapping[str, CandidateOwnerTokenV1]
    ) -> Sequence[PhaseBExecutionV1]:
        if not proposals:
            raise ValueError("direct3 chunk must not be empty")
        proposal_ids = tuple((_proposal_id(proposal) for proposal in proposals))
        if set(owner_tokens) != set(proposal_ids):
            raise ValueError("direct3 owner-token coverage mismatch")
        for proposal in proposals:
            proposal_id = _proposal_id(proposal)
            token = owner_tokens[proposal_id]
            if (
                token.proposal_id != proposal_id
                or token.round_id != int(_get(proposal, "round_id"))
                or token.attempt_id != self._attempt_id
                or (token.worker_id != self.worker_id)
            ):
                raise ValueError("direct3 owner-token identity mismatch")
        if len({owner_tokens[proposal_id].placement_digest for proposal_id in proposal_ids}) != 1:
            raise ValueError("direct3 owner-token placement mismatch")
        prefix = str(_get(proposals[0], "runtime_prefix_fingerprint"))
        if any((str(_get(proposal, "runtime_prefix_fingerprint")) != prefix for proposal in proposals)):
            raise ValueError("direct3 chunk must contain one prefix")
        warm_state = self._warm_states[prefix]
        candidates = tuple(
            (
                DirectFrozenCoexecCandidateV1(
                    proposal_id=_proposal_id(proposal),
                    model=self.model_factory(proposal),
                    model_seed=int(_get(proposal, "model_seed")),
                    data_seed=int(_get(proposal, "data_seed")),
                )
                for proposal in proposals
            )
        )
        results = run_direct_frozen_coexec_3_v1(
            candidates=candidates, dataset=self.dataset, warm_state=warm_state, config=self.config
        )
        return tuple(
            (
                PhaseBExecutionV1(
                    proposal_id=candidate.proposal_id,
                    validation_accuracy=result.validation_accuracy,
                    worker_id=self.worker_id,
                    state_handle_digest=semantic_digest(
                        {
                            "fidelity_mode": DIRECT_FROZEN_COEXEC_3_V1,
                            "proposal_id": candidate.proposal_id,
                            "owner_token": owner_tokens[candidate.proposal_id].to_dict(),
                        }
                    ),
                    fidelity_evidence=_fidelity_result_evidence(
                        result, proposal_id=candidate.proposal_id, fidelity_mode=DIRECT_FROZEN_COEXEC_3_V1
                    ),
                )
                for candidate, result in zip(candidates, results, strict=True)
            )
        )

    def run_budget_group(self, task: BudgetGroupTaskV1, proposals: Sequence[Any]) -> Sequence[BudgetExecutionV1]:
        if self.fidelity_mode not in BUDGET_FIDELITY_MODES:
            raise ValueError("budget group execution requires a runtime-budget fidelity mode")
        task.verify()
        if task.owner_worker_id != self.worker_id or task.attempt_id != self._attempt_id:
            raise ValueError("budget group task owner/attempt mismatch")
        proposal_ids = tuple((_proposal_id(proposal) for proposal in proposals))
        if tuple(sorted(proposal_ids)) != task.ordered_proposal_ids:
            raise ValueError("budget group task membership differs from the dispatched proposals")
        prefix = task.prefix_fingerprint
        if any((str(_get(proposal, "runtime_prefix_fingerprint")) != prefix for proposal in proposals)):
            raise ValueError("budget group task must contain one prefix")
        warm_state = self._warm_states.get(prefix)
        if (
            warm_state is None
            or self._warm_state_snapshot_digests.get(prefix) != task.warm_state_digest
            or self._reference_identity_digests.get(prefix) != task.reference_identity_digest
        ):
            raise ValueError("budget group task WarmState/reference identity mismatch")
        from swiftgnas.execution.trainers.run_telemetry import collection_scope
        from swiftgnas.execution.trainers.stateful_frozen import (
            BudgetFrozenCoexecCandidateV1,
            run_budget_frozen_coexec_v1,
        )

        with collection_scope(
            self.run_telemetry_v1,
            instance_ids=proposal_ids,
            scope_id=f"u:{task.attempt_id}:{task.task_digest}" if self.run_telemetry_v1 else "",
            journal_dir=self.run_telemetry_journal_dir,
            timing_profile=self.timing_profile,
            stage="search",
            worker_id=self.worker_id,
            device=self.config.device,
            fidelity="proxy",
            includes_model_construction=True,
        ) as trace:
            candidates = tuple(
                (
                    BudgetFrozenCoexecCandidateV1(
                        proposal_id=_proposal_id(proposal),
                        model=self.model_factory(proposal),
                        model_seed=int(_get(proposal, "model_seed")),
                        data_seed=int(_get(proposal, "data_seed")),
                    )
                    for proposal in proposals
                )
            )
            results = run_budget_frozen_coexec_v1(
                candidates=candidates,
                dataset=self.dataset,
                warm_state=warm_state,
                config=self.config,
                target_epochs=task.target_epoch,
                eval_epochs=task.eval_depths,
                numerical_failure_protocol=self.numerical_failure_protocol,
                worker_id=self.worker_id,
                **{"run_telemetry": trace} if trace is not None else {},
                **{"screen_epoch": task.screen_epoch, "survivor_count": task.survivor_count}
                if task.screen_epoch is not None
                else {},
            )
        if len(results) != len(task.ordered_proposal_ids):
            raise ValueError("budget kernel returned an incomplete vector")
        return tuple(
            (
                BudgetExecutionV1(
                    proposal_id=proposal_id,
                    worker_id=self.worker_id,
                    trained_epochs=result.trained_epochs,
                    scores_by_epoch=result.scores_by_epoch,
                    state_handle_digest=_budget_state_handle_digest(proposal_id, owner_token, task),
                    pruned=result.pruned,
                    numerical_failure=None if result.numerical_failure is None else dict(result.numerical_failure),
                    run_telemetry=trace.for_instance(proposal_id) if trace is not None else None,
                )
                for proposal_id, owner_token, result in zip(
                    task.ordered_proposal_ids, task.owner_tokens, results, strict=True
                )
            )
        )

    def close_attempt(self) -> None:
        if self._store_active:
            self.store.close_attempt()
        self._store_active = False
        self._attempt_id = None
        self._proposals = {}
        self._warm_states = {}
        self._warm_state_snapshot_digests = {}
        self._reference_identity_digests = {}


def effective_final_seed_v1(base_seed: int, proposal_id: str) -> int:
    if isinstance(base_seed, bool) or not isinstance(base_seed, int) or base_seed < 0:
        raise ValueError("final base seed must be a non-negative integer")
    if not isinstance(proposal_id, str) or not proposal_id:
        raise ValueError("final seed requires proposal_id")
    offset = int(hashlib.sha256(proposal_id.encode()).hexdigest()[:8], 16) % 100000
    return base_seed + offset


def final_checkpoint_identity_v1(*, protocol: str, proposal_id: str, effective_seed: int) -> str:
    return digest_json(
        {
            "protocol": protocol,
            "proposal_id": proposal_id,
            "seed_contract": "proposal_hash_offset_v1",
            "model_init_seed": effective_seed,
            "training_seed": effective_seed,
        }
    )


@dataclass(frozen=True, slots=True)
class FinalTaskV1:
    proposal_id: str
    candidate: Any
    proxy_score: float
    estimated_cost: float

    def __post_init__(self) -> None:
        if not self.proposal_id:
            raise ValueError("final task requires proposal_id")
        object.__setattr__(self, "proxy_score", _finite_score(self.proxy_score, "proxy_score"))
        if not math.isfinite(float(self.estimated_cost)) or float(self.estimated_cost) < 0.0:
            raise ValueError("final estimated_cost must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class FinalResultV1:
    proposal_id: str
    worker_id: int
    validation_accuracy: float
    test_accuracy: float
    checkpoint_identity: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "validation_accuracy", _finite_score(self.validation_accuracy, "validation_accuracy"))
        object.__setattr__(self, "test_accuracy", _finite_score(self.test_accuracy, "test_accuracy"))
        if not self.proposal_id or not self.checkpoint_identity:
            raise ValueError("final result requires proposal/checkpoint identity")


@dataclass(frozen=True, slots=True)
class FinalNumericalFailureV1:
    proposal_id: str
    worker_id: int
    numerical_failure: Mapping[str, Any]
    run_telemetry: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.proposal_id:
            raise ValueError("final numerical failure requires proposal_id")
        if isinstance(self.worker_id, bool) or not isinstance(self.worker_id, int) or self.worker_id < 0:
            raise ValueError("final numerical failure worker_id must be a non-negative integer")
        from swiftgnas.execution.numerical_failure import normalize_failure_detail

        failure = normalize_failure_detail(self.numerical_failure)
        if (
            failure["instance"] != self.proposal_id
            or failure["worker_id"] != self.worker_id
            or failure["phase"] != "final"
        ):
            raise ValueError("final numerical failure identity/phase mismatch")
        object.__setattr__(self, "numerical_failure", failure)


class NoValidFinalCandidateError(RuntimeError):
    terminal = "no_valid_candidate"

    def __init__(self, message: str, *, failures: Sequence[Mapping[str, Any]] = ()) -> None:
        self.failures = tuple((dict(row) for row in failures))
        super().__init__(message + " | numerical_failures=" + canonical_json(self.failures))


class IndependentFinalWorkerV1(Protocol):
    worker_id: int

    def train_final(self, tasks: Sequence[FinalTaskV1], *, final_seed: int) -> Sequence[FinalResultV1]: ...


@dataclass(frozen=True, slots=True)
class IndependentFinalExecutionV1:
    tasks: tuple[FinalTaskV1, ...]
    results: tuple[FinalResultV1, ...]
    assignments: Mapping[int, tuple[str, ...]]
    telemetry: Mapping[str, Any]


def global_archive_top_k(candidates: Sequence[FinalTaskV1], *, k: int) -> tuple[FinalTaskV1, ...]:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("final K must be a positive integer")
    by_id = {item.proposal_id: item for item in candidates}
    if len(by_id) != len(candidates):
        raise ValueError("global archive contains duplicate proposal ids")
    return tuple(sorted(candidates, key=lambda item: (-item.proxy_score, item.proposal_id))[:k])


class IndependentFinalExecutorV1:
    def __init__(self, workers: Sequence[IndependentFinalWorkerV1]) -> None:
        if not workers or [worker.worker_id for worker in workers] != list(range(len(workers))):
            raise ValueError("final workers must be ordered contiguous ids starting at zero")
        self.workers = tuple(workers)

    def execute(self, archive: Sequence[FinalTaskV1], *, k: int, final_seed: int) -> IndependentFinalExecutionV1:
        tasks = global_archive_top_k(archive, k=k)
        effective = min(len(self.workers), len(tasks))
        if effective == 0:
            raise ValueError("independent final requires at least one task")
        loads = [0.0 for _ in range(effective)]
        assignments: dict[int, list[FinalTaskV1]] = {worker_id: [] for worker_id in range(effective)}
        for task in sorted(tasks, key=lambda item: (-item.estimated_cost, item.proposal_id)):
            worker_id = min(range(effective), key=lambda index: (loads[index], index))
            assignments[worker_id].append(task)
            loads[worker_id] += float(task.estimated_cost)
        results: list[FinalResultV1] = []
        for worker_id in range(effective):
            rows = tuple(self.workers[worker_id].train_final(assignments[worker_id], final_seed=final_seed))
            expected = {item.proposal_id for item in assignments[worker_id]}
            actual = [item.proposal_id for item in rows]
            if len(actual) != len(set(actual)) or set(actual) != expected:
                raise ValueError("final worker result is missing, duplicate, unknown, or partial")
            if any((item.worker_id != worker_id for item in rows)):
                raise ValueError("final worker result has wrong worker identity")
            results.extend(rows)
        if {item.proposal_id for item in results} != {item.proposal_id for item in tasks} or len(results) != len(tasks):
            raise ValueError("independent final result vector is incomplete")
        return IndependentFinalExecutionV1(
            tasks=tasks,
            results=tuple(sorted(results, key=lambda item: item.proposal_id)),
            assignments={key: tuple((item.proposal_id for item in value)) for key, value in assignments.items()},
            telemetry={
                "schema_version": PAPER_RUNTIME_SCHEMA_VERSION,
                "protocol": "independent_fresh_v1",
                "requested_k": k,
                "achieved_k": len(tasks),
                "available_worker_count": len(self.workers),
                "effective_worker_count": effective,
                "idle_worker_count": len(self.workers) - effective,
                "assignment_policy": "a_lpt_public_c1_cost_v1",
                "fallback_count": 0,
                "complete": True,
            },
        )


@dataclass(frozen=True, slots=True)
class ValidationOnlyFinalResultV1:
    proposal_id: str
    worker_id: int
    validation_accuracy: float
    checkpoint_identity: str
    schema: str = "ValidationOnlyFinalResultV1"
    result_digest: str = ""
    run_telemetry: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.schema != "ValidationOnlyFinalResultV1":
            raise ValueError("unsupported validation-only final result schema")
        if not self.proposal_id or not self.checkpoint_identity:
            raise ValueError("validation-only final result requires proposal/checkpoint identity")
        object.__setattr__(self, "validation_accuracy", _finite_score(self.validation_accuracy, "validation_accuracy"))
        expected = digest_json(
            {
                "schema": self.schema,
                "proposal_id": self.proposal_id,
                "worker_id": self.worker_id,
                "validation_accuracy": self.validation_accuracy,
                "checkpoint_identity": self.checkpoint_identity,
            }
        )
        if self.result_digest and self.result_digest != expected:
            raise ValueError("validation-only final result digest mismatch")
        object.__setattr__(self, "result_digest", expected)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "proposal_id": self.proposal_id,
            "worker_id": self.worker_id,
            "validation_accuracy": self.validation_accuracy,
            "checkpoint_identity": self.checkpoint_identity,
            "result_digest": self.result_digest,
        }


class ValidationOnlyFinalWorkerV1(Protocol):
    worker_id: int

    def train_final(
        self, tasks: Sequence[FinalTaskV1], *, final_seed: int
    ) -> Sequence[ValidationOnlyFinalResultV1]: ...


@dataclass(frozen=True, slots=True)
class ValidationOnlyFinalExecutionV1:
    tasks: tuple[FinalTaskV1, ...]
    results: tuple[ValidationOnlyFinalResultV1, ...]
    assignments: Mapping[int, tuple[str, ...]]
    telemetry: Mapping[str, Any]


class ValidationOnlyFinalExecutorV1:
    def __init__(
        self, workers: Sequence[ValidationOnlyFinalWorkerV1], *, numerical_failure_protocol: str | None = None
    ) -> None:
        if not workers or [worker.worker_id for worker in workers] != list(range(len(workers))):
            raise ValueError("final workers must be ordered contiguous ids starting at zero")
        self.workers = tuple(workers)
        from swiftgnas.execution.numerical_failure import normalize_numerical_failure_protocol

        self.numerical_failure_protocol = normalize_numerical_failure_protocol(numerical_failure_protocol)

    def execute(self, archive: Sequence[FinalTaskV1], *, k: int, final_seed: int) -> ValidationOnlyFinalExecutionV1:
        tasks = global_archive_top_k(archive, k=k)
        effective = min(len(self.workers), len(tasks))
        if effective == 0:
            raise ValueError("independent final requires at least one task")
        loads = [0.0 for _ in range(effective)]
        assignments: dict[int, list[FinalTaskV1]] = {worker_id: [] for worker_id in range(effective)}
        for task in sorted(tasks, key=lambda item: (-item.estimated_cost, item.proposal_id)):
            worker_id = min(range(effective), key=lambda index: (loads[index], index))
            assignments[worker_id].append(task)
            loads[worker_id] += float(task.estimated_cost)
        results: list[ValidationOnlyFinalResultV1] = []
        for worker_id in range(effective):
            rows = tuple(self.workers[worker_id].train_final(assignments[worker_id], final_seed=final_seed))
            for row in rows:
                if type(row) is not ValidationOnlyFinalResultV1 and (
                    not (self.numerical_failure_protocol is not None and type(row) is FinalNumericalFailureV1)
                ):
                    raise ValueError("validation-only final worker returned a non-ValidationOnlyFinalResultV1 row")
            expected = {item.proposal_id for item in assignments[worker_id]}
            actual = [item.proposal_id for item in rows]
            if len(actual) != len(set(actual)) or set(actual) != expected:
                raise ValueError("final worker result is missing, duplicate, unknown, or partial")
            if any((item.worker_id != worker_id for item in rows)):
                raise ValueError("final worker result has wrong worker identity")
            results.extend(rows)
        if {item.proposal_id for item in results} != {item.proposal_id for item in tasks} or len(results) != len(tasks):
            raise ValueError("independent final result vector is incomplete")
        return ValidationOnlyFinalExecutionV1(
            tasks=tasks,
            results=tuple(sorted(results, key=lambda item: item.proposal_id)),
            assignments={key: tuple((item.proposal_id for item in value)) for key, value in assignments.items()},
            telemetry={
                "schema_version": PAPER_RUNTIME_SCHEMA_VERSION,
                "protocol": "validation_only_fresh_v1",
                "requested_k": k,
                "achieved_k": len(tasks),
                "available_worker_count": len(self.workers),
                "effective_worker_count": effective,
                "idle_worker_count": len(self.workers) - effective,
                "assignment_policy": "a_lpt_public_c1_cost_v1",
                "fallback_count": 0,
                "complete": True,
                "validation_only_seal": True,
            },
        )


class PaperExecutorProtocol(Protocol):
    fidelity_mode: str

    def execute(
        self,
        *,
        proposals: Sequence[Any],
        attempt_id: str,
        placement: WeightedPlacementPlanV2,
        expected_owner_claims: Mapping[str, Mapping[str, Any]],
    ) -> PaperRuntimeExecutionV1: ...

    def close(self) -> None: ...


class S3PaperRuntimeProviderV1:
    fidelity = "cumulative_frozen_3"
    provider_name = PAPER_RUNTIME_PROVIDER_NAME
    registered_production = True
    test_only = False

    def __init__(self, executor: PaperExecutorProtocol, *, require_c3_artifact: bool = False) -> None:
        self.executor = executor
        self.require_c3_artifact = bool(require_c3_artifact)
        self.last_execution: PaperRuntimeExecutionV1 | None = None
        self.executions: list[PaperRuntimeExecutionV1] = []
        self._round_budget: Any = None
        if str(getattr(executor, "fidelity_mode", "")) in BUDGET_FIDELITY_MODES:
            self.fidelity = str(getattr(executor, "fidelity_mode", ""))

    def set_round_budget(self, request: Any) -> None:
        from swiftgnas.runtime.method.fidelity_budget import RoundBudgetRequestV1

        if str(getattr(self.executor, "fidelity_mode", "")) not in BUDGET_FIDELITY_MODES:
            raise ValueError("round budgets are only accepted by the runtime-budget provider")
        if not isinstance(request, RoundBudgetRequestV1):
            raise ValueError("round budget must be a RoundBudgetRequestV1")
        self._round_budget = request

    def set_round_reference_expectation(self, expectation: Mapping[str, Any] | None) -> None:
        setter = getattr(self.executor, "set_round_reference_expectation", None)
        if not callable(setter):
            raise RuntimeError("paper executor cannot enforce a round reference expectation")
        setter(expectation)

    def evaluate(self, proposals: Sequence[Any], *, round_id: int, attempt_id: str) -> Sequence[Any]:
        raise RuntimeError("paper runtime requires the owner-aware dispatch seam")

    def dispatch(
        self,
        proposals: Sequence[Any],
        *,
        attempt_id: str,
        placement: WeightedPlacementPlanV2,
        expected_owner_claims: Mapping[str, Mapping[str, Any]],
    ) -> tuple[dict[str, Any], ...]:
        verify_placement_plan_for_dispatch(
            placement,
            proposals=proposals,
            attempt_id=attempt_id,
            expected_schema_version=int(
                getattr(self.executor, "placement_schema_version", WEIGHTED_PLACEMENT_SCHEMA_VERSION)
            ),
            expected_estimator_context_digest=getattr(self.executor, "placement_estimator_context_digest", None),
            expected_placement_contract_digest=getattr(self.executor, "placement_contract_digest", None),
            expected_runtime_effective_digest=getattr(self.executor, "runtime_effective_digest", None),
            expected_cost_contract_digest=getattr(self.executor, "cost_contract_digest", None),
        )
        by_id = {_proposal_id(item): item for item in proposals}
        if len(by_id) != len(proposals):
            raise ValueError("paper runtime dispatch proposals contain duplicates")
        prefix_proposals: dict[str, list[str]] = defaultdict(list)
        for item in proposals:
            prefix_proposals[str(_get(item, "runtime_prefix_fingerprint"))].append(_proposal_id(item))
        for proposal_ids in prefix_proposals.values():
            proposal_ids.sort()
        validate_chunk_partition(placement.tasks, prefix_proposals)
        executor_workers = getattr(self.executor, "workers", None)
        expected_worker_count = (
            len(executor_workers)
            if executor_workers is not None
            else int(getattr(getattr(self.executor, "backend", None), "_num_workers", 0))
        )
        if expected_worker_count != placement.placements[0].worker_count:
            raise ValueError("paper runtime dispatch worker count differs from placement")
        validate_owner_claim_vector_v1(
            proposals_by_id=by_id, attempt_id=attempt_id, placement=placement, owner_claims=expected_owner_claims
        )
        c3 = getattr(self.executor, "c3", None)
        if self.require_c3_artifact and (c3 is None or getattr(c3, "artifact_sink", None) is None):
            raise RuntimeError("paper runtime dispatch requires the C3 fidelity artifact sink")
        round_budget = getattr(self, "_round_budget", None)
        if str(getattr(self.executor, "fidelity_mode", "")) in BUDGET_FIDELITY_MODES:
            from swiftgnas.runtime.method.fidelity_budget import RoundBudgetRequestV1

            if not isinstance(round_budget, RoundBudgetRequestV1):
                raise RuntimeError("runtime-budget dispatch requires a frozen round budget request")
            observed_rounds = {int(_get(item, "round_id")) for item in proposals}
            if observed_rounds != {round_budget.round_id}:
                raise ValueError("frozen round budget differs from the dispatched proposal round")
        else:
            round_budget = None
        from swiftgnas.execution.trainers.dispatch_telemetry import declare_dispatch

        declare_dispatch(
            stage="search",
            instance_ids=list(by_id),
            owners={key: claim["assigned_worker_id"] for key, claim in expected_owner_claims.items()},
            metadata={"attempt_id": attempt_id, "producer": "U", "owner_claims": dict(expected_owner_claims)},
        )
        try:
            _exec_call_started = time.perf_counter()
            if round_budget is None:
                execution = self.executor.execute(
                    proposals=proposals,
                    attempt_id=attempt_id,
                    placement=placement,
                    expected_owner_claims=expected_owner_claims,
                )
            else:
                execution = self.executor.execute(
                    proposals=proposals,
                    attempt_id=attempt_id,
                    placement=placement,
                    expected_owner_claims=expected_owner_claims,
                    round_budget=round_budget,
                )
            _dispatch_executor_execute_seconds = time.perf_counter() - _exec_call_started
            _dispatch_post_started = time.perf_counter()
        except BaseException as exc:
            is_fi_history_adapter = callable(getattr(c3, "prepare_history_binding", None))
            publish_failure = None if is_fi_history_adapter else getattr(c3, "publish_attempt_failure", None)
            if callable(publish_failure):
                try:
                    publish_failure(exc)
                except BaseException as failure_record_error:
                    exc.add_note(f"C3 failure-record publication also failed: {failure_record_error}")
            raise
        artifact = None if c3 is None else getattr(c3, "last_artifact", None)
        if artifact is not None:
            sequence_artifact = dict(execution.telemetry["mutation_boundary_sequence"])
            event_by_name = {item["event"]: item["sequence"] for item in sequence_artifact["events"]}
            c3_disabled = artifact.get("inactive_or_noop_reason") == "c3_disabled_by_preset"
            publication_sequence = event_by_name.get(
                "c3_disabled_artifact_published" if c3_disabled else "c3_artifact_published"
            )
            first_prune_sequence = event_by_name.get("pruned_state_cleanup_start")
            first_phase_b_sequence = event_by_name.get(
                "phase_b_mutation_start", event_by_name.get("direct3_mutation_start")
            )
            publication_before_prune = (
                True
                if first_prune_sequence is None
                else publication_sequence is not None and publication_sequence < first_prune_sequence
            )
            publication_before_phase_b = (
                publication_sequence is not None
                and first_phase_b_sequence is not None
                and (publication_sequence < first_phase_b_sequence)
            )
            publication_order = _digested_artifact(
                "PublicationBeforeMutationCertificationV1",
                {
                    "attempt_id": attempt_id,
                    "c3_artifact_digest": artifact["artifact_digest"],
                    "publication_status": artifact["publication_status"],
                    "ordering_scope": "disabled_before_executor" if c3_disabled else "active_or_noop_c3",
                    "publication_sequence": publication_sequence,
                    "first_prune_sequence": first_prune_sequence,
                    "first_phase_b_mutation_sequence": first_phase_b_sequence,
                    "published_before_pruned_state_cleanup": publication_before_prune,
                    "published_before_phase_b_mutation": publication_before_phase_b,
                    "phase_b_task_digests": list(execution.telemetry.get("phase_b_task_digests", ())),
                    "passed": artifact["publication_status"] == "published"
                    and publication_before_prune
                    and publication_before_phase_b,
                },
            )
            execution = replace(
                execution,
                telemetry={
                    **dict(execution.telemetry),
                    "publication_before_mutation_certification": publication_order,
                    "c3_artifact_schema": artifact["schema"],
                    "c3_artifact_digest": artifact["artifact_digest"],
                    "c3_artifact_publication_status": artifact["publication_status"],
                    "c3_artifact_path": str(getattr(c3, "artifact_path", "") or ""),
                    "c3_inactive_or_noop_reason": artifact["inactive_or_noop_reason"],
                    "c3_cost_signal_vector_digest": artifact["c3_cost_signal"]["vector_digest"],
                },
            )
        phase_a = {item.proposal_id: item for item in execution.phase_a}
        phase_b = {item.proposal_id: item for item in execution.phase_b}
        decisions = (
            {}
            if execution.c3_decision is None
            else {item.proposal_id: item for item in execution.c3_decision.decisions}
        )
        outcomes: list[dict[str, Any]] = []
        if str(getattr(self.executor, "fidelity_mode", "")) in BUDGET_FIDELITY_MODES:
            staged_round = bool(getattr(round_budget, "is_staged_exit", False))
            fidelity_label = str(getattr(self.executor, "fidelity_mode", ""))
            if staged_round:
                from swiftgnas.runtime.method.fidelity_budget import (
                    BUDGET_STAGE_STAGED_PRUNED,
                    BUDGET_STAGE_STAGED_SURVIVOR,
                    FEEDBACK_SURVIVORS_CENSORED,
                    FEEDBACK_UNIFORM_AT1,
                )
            budget_rows = {row.proposal_id: row for row in execution.budget_results}
            if set(budget_rows) != set(by_id):
                raise ValueError("budget outcome vector is missing, duplicate, unknown, or partial")
            for proposal in sorted(proposals, key=_proposal_id):
                proposal_id = _proposal_id(proposal)
                row = budget_rows[proposal_id]
                identity = {
                    "proposal_id": proposal_id,
                    "round_id": int(_get(proposal, "round_id")),
                    "attempt_id": attempt_id,
                    "planned_slot": int(_get(proposal, "planned_slot")),
                    "bank_id": str(_get(proposal, "bank_id")),
                    "bank_idx": int(_get(proposal, "bank_idx")),
                    "runtime_prefix_fingerprint": str(_get(proposal, "runtime_prefix_fingerprint")),
                    "structure_digest": str(_get(proposal, "structure_digest")),
                    "action_digest": str(_get(proposal, "action_digest")),
                    "policy_seed": int(_get(proposal, "policy_seed")),
                    "model_seed": int(_get(proposal, "model_seed")),
                    "data_seed": int(_get(proposal, "data_seed")),
                    "phase_a_completed": False,
                    "consumed_cost": float(_get(_get(proposal, "candidate"), "total_seconds", 0.0)),
                }
                if row.numerical_failure is not None:
                    failure = dict(row.numerical_failure)
                    outcomes.append(
                        {
                            **identity,
                            "outcome": "numerical_failure",
                            "fidelity": fidelity_label,
                            "validation_accuracy": None,
                            "trained_epochs": int(row.trained_epochs),
                            "budget_stage": str(round_budget.budget_stage),
                            "failure_detail": str(
                                failure.get("kind", "numerical_failure")
                                + "@"
                                + str(failure.get("location", "budget_group_training"))
                            ),
                            "metadata": {
                                "numerical_failure_protocol": str(
                                    failure.get("numerical_failure_protocol", "numerical_failure_v1")
                                ),
                                "fidelity_mode": fidelity_label,
                                "kind": str(failure.get("kind", "non_finite_loss")),
                                "instance": proposal_id,
                                "phase": str(failure.get("phase", "search")),
                                "worker_id": int(failure.get("worker_id", row.worker_id)),
                                "location": str(failure.get("location", "budget_group_training")),
                                "completed_batches": int(failure.get("completed_batches", 0)),
                                "seed_exposures": int(failure.get("seed_exposures", 0)),
                                "completed_epochs": int(row.trained_epochs),
                                "elapsed_seconds": float(failure.get("elapsed_seconds", 0.0)),
                            },
                        }
                    )
                    continue
                if staged_round:
                    screen_epoch = int(round_budget.screen_epoch)
                    feedback_mode = str(round_budget.feedback_mode)
                    common_staged = {
                        "trained_epochs": row.trained_epochs,
                        "feedback_mode": feedback_mode,
                        "budget_exit": "pruned" if row.pruned else "survivor",
                    }
                    if row.pruned:
                        screen_score = row.scores_by_epoch[screen_epoch]
                        if feedback_mode == FEEDBACK_SURVIVORS_CENSORED:
                            outcomes.append(
                                {
                                    **identity,
                                    "outcome": "pruned_censored",
                                    "fidelity": fidelity_label,
                                    "validation_accuracy": None,
                                    "proxy_accuracy": screen_score,
                                    "prune_reason": "staged_exit_screening",
                                    "score_epochs": screen_epoch,
                                    "budget_stage": BUDGET_STAGE_STAGED_PRUNED,
                                    **common_staged,
                                    "metadata": {
                                        "fidelity_mode": fidelity_label,
                                        "state_handle_digest": row.state_handle_digest,
                                        "budget_stage": BUDGET_STAGE_STAGED_PRUNED,
                                        "trained_epochs": row.trained_epochs,
                                        "score_epochs": screen_epoch,
                                        "target_epoch": round_budget.target_epoch,
                                        "eval_depths": list(round_budget.eval_depths),
                                        "screen_epoch": screen_epoch,
                                        "survivor_count": round_budget.survivor_count,
                                        "budget_exit": "pruned",
                                        "feedback_mode": feedback_mode,
                                    },
                                }
                            )
                        else:
                            outcomes.append(
                                {
                                    **identity,
                                    "outcome": "complete_success",
                                    "fidelity": fidelity_label,
                                    "validation_accuracy": screen_score,
                                    "score_epochs": screen_epoch,
                                    "budget_stage": BUDGET_STAGE_STAGED_PRUNED,
                                    **common_staged,
                                    "metadata": {
                                        "fidelity_mode": fidelity_label,
                                        "state_handle_digest": row.state_handle_digest,
                                        "budget_stage": BUDGET_STAGE_STAGED_PRUNED,
                                        "trained_epochs": row.trained_epochs,
                                        "score_epochs": screen_epoch,
                                        "target_epoch": round_budget.target_epoch,
                                        "eval_depths": list(round_budget.eval_depths),
                                        "screen_epoch": screen_epoch,
                                        "survivor_count": round_budget.survivor_count,
                                        "budget_exit": "pruned",
                                        "feedback_mode": feedback_mode,
                                    },
                                }
                            )
                        continue
                    survivor_epoch = (
                        screen_epoch if feedback_mode == FEEDBACK_UNIFORM_AT1 else int(round_budget.target_epoch)
                    )
                    outcomes.append(
                        {
                            **identity,
                            "outcome": "complete_success",
                            "fidelity": fidelity_label,
                            "validation_accuracy": row.scores_by_epoch[survivor_epoch],
                            "score_epochs": survivor_epoch,
                            "budget_stage": BUDGET_STAGE_STAGED_SURVIVOR,
                            **common_staged,
                            "metadata": {
                                "fidelity_mode": fidelity_label,
                                "state_handle_digest": row.state_handle_digest,
                                "budget_stage": BUDGET_STAGE_STAGED_SURVIVOR,
                                "trained_epochs": row.trained_epochs,
                                "score_epochs": survivor_epoch,
                                "target_epoch": round_budget.target_epoch,
                                "eval_depths": list(round_budget.eval_depths),
                                "screen_epoch": screen_epoch,
                                "survivor_count": round_budget.survivor_count,
                                "budget_exit": "survivor",
                                "feedback_mode": feedback_mode,
                            },
                        }
                    )
                    continue
                outcomes.append(
                    {
                        **identity,
                        "outcome": "complete_success",
                        "fidelity": fidelity_label,
                        "validation_accuracy": row.scores_by_epoch[round_budget.score_epoch],
                        "score_epochs": round_budget.score_epoch,
                        "trained_epochs": row.trained_epochs,
                        "budget_stage": round_budget.budget_stage,
                        "metadata": {
                            "fidelity_mode": fidelity_label,
                            "state_handle_digest": row.state_handle_digest,
                            "budget_stage": round_budget.budget_stage,
                            "trained_epochs": row.trained_epochs,
                            "score_epochs": round_budget.score_epoch,
                            "target_epoch": round_budget.target_epoch,
                            "eval_depths": list(round_budget.eval_depths),
                        },
                    }
                )
            self.last_execution = execution
            self.executions.append(execution)
            return tuple(outcomes)
        for proposal in sorted(proposals, key=_proposal_id):
            proposal_id = _proposal_id(proposal)
            if execution.c3_decision is None:
                outcomes.append(
                    {
                        "proposal_id": proposal_id,
                        "round_id": int(_get(proposal, "round_id")),
                        "attempt_id": attempt_id,
                        "planned_slot": int(_get(proposal, "planned_slot")),
                        "bank_id": str(_get(proposal, "bank_id")),
                        "bank_idx": int(_get(proposal, "bank_idx")),
                        "runtime_prefix_fingerprint": str(_get(proposal, "runtime_prefix_fingerprint")),
                        "structure_digest": str(_get(proposal, "structure_digest")),
                        "action_digest": str(_get(proposal, "action_digest")),
                        "policy_seed": int(_get(proposal, "policy_seed")),
                        "model_seed": int(_get(proposal, "model_seed")),
                        "data_seed": int(_get(proposal, "data_seed")),
                        "phase_a_completed": False,
                        "outcome": "complete_success",
                        "fidelity": "cumulative_frozen_3",
                        "validation_accuracy": phase_b[proposal_id].validation_accuracy,
                        "consumed_cost": float(_get(_get(proposal, "candidate"), "total_seconds", 0.0)),
                        "metadata": {
                            "candidate_owner_claim_v1": dict(expected_owner_claims[proposal_id]),
                            "state_handle_digest": phase_b[proposal_id].state_handle_digest,
                            "fidelity_mode": self.executor.fidelity_mode,
                            "c3_artifact_digest": execution.telemetry.get("c3_artifact_digest"),
                            "c3_artifact_publication_status": execution.telemetry.get("c3_artifact_publication_status"),
                            "c3_inactive_or_noop_reason": execution.telemetry.get("c3_inactive_or_noop_reason"),
                            "paper_runtime_schema_version": PAPER_RUNTIME_SCHEMA_VERSION,
                        },
                    }
                )
                continue
            base = {
                "proposal_id": proposal_id,
                "round_id": int(_get(proposal, "round_id")),
                "attempt_id": attempt_id,
                "planned_slot": int(_get(proposal, "planned_slot")),
                "bank_id": str(_get(proposal, "bank_id")),
                "bank_idx": int(_get(proposal, "bank_idx")),
                "runtime_prefix_fingerprint": str(_get(proposal, "runtime_prefix_fingerprint")),
                "structure_digest": str(_get(proposal, "structure_digest")),
                "action_digest": str(_get(proposal, "action_digest")),
                "policy_seed": int(_get(proposal, "policy_seed")),
                "model_seed": int(_get(proposal, "model_seed")),
                "data_seed": int(_get(proposal, "data_seed")),
                "phase_a_completed": True,
                "proxy_accuracy": phase_a[proposal_id].proxy_score,
                "consumed_cost": phase_a[proposal_id].c1_cost,
                "metadata": {
                    "candidate_owner_claim_v1": dict(expected_owner_claims[proposal_id]),
                    "state_handle_digest": phase_a[proposal_id].state_handle_digest,
                    "c3_decision_digest": execution.c3_decision.decision_digest,
                    "c3_artifact_digest": execution.c3_decision.artifact_digest,
                    "c3_artifact_publication_status": execution.c3_decision.publication_status,
                    "c3_inactive_or_noop_reason": execution.c3_decision.noop_reason,
                    "fidelity_mode": self.executor.fidelity_mode,
                    "paper_runtime_schema_version": PAPER_RUNTIME_SCHEMA_VERSION,
                },
            }
            if decisions[proposal_id].keep:
                outcomes.append(
                    {
                        **base,
                        "outcome": "complete_success",
                        "fidelity": "cumulative_frozen_3",
                        "validation_accuracy": phase_b[proposal_id].validation_accuracy,
                    }
                )
            else:
                outcomes.append(
                    {
                        **base,
                        "outcome": "pruned_censored",
                        "fidelity": "proxy_1",
                        "prune_reason": decisions[proposal_id].reason,
                    }
                )
        expected_ids = sorted(by_id)
        phase_a_ids = sorted(phase_a)
        c3_ids = sorted(decisions) if decisions else expected_ids
        expected_survivor_ids = (
            expected_ids if execution.c3_decision is None else sorted(execution.c3_decision.kept_proposal_ids)
        )
        observed_phase_b_ids = sorted(phase_b)
        outcome_ids = sorted((item["proposal_id"] for item in outcomes))
        round_vector = _digested_artifact(
            "RoundCompleteVectorCertificationV1",
            {
                "attempt_id": attempt_id,
                "attempt_count": 1,
                "expected_proposal_ids": expected_ids,
                "phase_a_proposal_ids": phase_a_ids,
                "c3_decision_proposal_ids": c3_ids,
                "survivor_proposal_ids": expected_survivor_ids,
                "phase_b_proposal_ids": observed_phase_b_ids,
                "outcome_proposal_ids": outcome_ids,
                "missing_count": len(set(expected_ids) - set(outcome_ids)),
                "duplicate_count": len(outcome_ids) - len(set(outcome_ids)),
                "unknown_count": len(set(outcome_ids) - set(expected_ids)),
                "partial_count": int(outcome_ids != expected_ids) + int(observed_phase_b_ids != expected_survivor_ids),
                "fallback_count": int(execution.telemetry.get("fallback_count", 0)),
                "migration_count": int(execution.telemetry.get("candidate_migration_count", 0)),
                "failure_count": 0,
                "complete": outcome_ids == expected_ids and observed_phase_b_ids == expected_survivor_ids,
            },
        )
        _exec_telemetry = dict(execution.telemetry)
        _internal = dict(_exec_telemetry.get("execute_internal_subspans") or {})
        if _internal:
            _phase_span_total = sum(
                (
                    float(_exec_telemetry.get(key, 0.0) or 0.0)
                    for key in (
                        "attempt_setup_seconds",
                        "phase_a_inclusive_seconds",
                        "c3_decision_seconds",
                        "phase_b_inclusive_seconds",
                        "attempt_cleanup_seconds",
                    )
                )
            )
            _internal["execute_internal_residual_seconds"] = (
                _dispatch_executor_execute_seconds - _phase_span_total - sum((float(v) for v in _internal.values()))
            )
        execution = replace(
            execution,
            telemetry={
                **_exec_telemetry,
                "outcome_vector": outcomes,
                "round_complete_vector_certification": round_vector,
                "execute_internal_subspans": _internal,
                "dispatch_subspans": {
                    "dispatch_executor_execute_seconds": _dispatch_executor_execute_seconds,
                    "dispatch_post_seconds": time.perf_counter() - _dispatch_post_started,
                },
            },
        )
        self.last_execution = execution
        self.executions.append(execution)
        return tuple(outcomes)

    def _fi_adapter(self) -> Any | None:
        c3 = getattr(self.executor, "c3", None)
        if c3 is None or not callable(getattr(c3, "prepare_history_binding", None)):
            return None
        return c3

    def begin_round_binding(
        self,
        *,
        round_id: int,
        attempt_id: str,
        prepared_action_digest: str,
        prepared_logical_action_digest: str,
        prepared_proposal_ids: Sequence[str],
    ) -> None:
        adapter = self._fi_adapter()
        if adapter is None:
            raise RuntimeError("paper runtime provider has no FI history adapter")
        adapter.begin_round_binding(
            round_id=round_id,
            attempt_id=attempt_id,
            prepared_action_digest=prepared_action_digest,
            prepared_logical_action_digest=prepared_logical_action_digest,
            prepared_proposal_ids=prepared_proposal_ids,
        )

    def prepare_history_binding(
        self, *, round_id: int, prepared_action_digest: str, prepared_proposal_ids: Sequence[str]
    ) -> Any | None:
        adapter = self._fi_adapter()
        if adapter is None:
            return None
        return adapter.prepare_history_binding(
            round_id=round_id,
            prepared_action_digest=prepared_action_digest,
            prepared_proposal_ids=prepared_proposal_ids,
        )

    def publish_round_failure(self, *, error: BaseException) -> Any | None:
        adapter = self._fi_adapter()
        if adapter is None:
            return None
        publisher = getattr(adapter, "publish_round_failure", None)
        if not callable(publisher):
            return None
        return publisher(error=error)

    def close(self) -> None:
        c3 = getattr(self.executor, "c3", None)
        try:
            close = getattr(self.executor, "close", None)
            if callable(close):
                close()
        finally:
            c3_close = getattr(c3, "close", None)
            if callable(c3_close):
                c3_close()


__all__ = [
    "DIRECT_FROZEN_COEXEC_3_V1",
    "PAPER_RUNTIME_FIDELITY_MODES",
    "POST_PHASE_A_STATEFUL_COEXEC_1_PLUS_2_V1",
    "PAPER_RUNTIME_PROVIDER_NAME",
    "PAPER_RUNTIME_SCHEMA_VERSION",
    "ArbitraryGPaperExecutorV1",
    "FinalResultV1",
    "FinalTaskV1",
    "IndependentFinalExecutionV1",
    "IndependentFinalExecutorV1",
    "LocalStatefulPaperWorkerV1",
    "PaperRuntimeBackendSessionV1",
    "PaperRuntimeExecutionV1",
    "PhaseAExecutionV1",
    "PhaseBExecutionV1",
    "S3PaperRuntimeProviderV1",
    "TimedWorkerBatchV1",
    "effective_final_seed_v1",
    "final_checkpoint_identity_v1",
    "global_archive_top_k",
]
