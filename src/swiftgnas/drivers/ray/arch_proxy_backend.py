from __future__ import annotations
import logging
import math
import os
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any
import ray
from swiftgnas.drivers.ray.arch_proxy_worker import ArchProxyWorker, ArchProxyWorkerCore
from swiftgnas.execution.trainers.eval_timing import (
    build_eval_timing_by_worker,
    combine_eval_timing_observations,
    validate_eval_timing_observation,
)
from swiftgnas.plan.prefix_chunk_planner import WEIGHTED_PLACEMENT_SCHEMA_VERSION

if TYPE_CHECKING:
    from swiftgnas.runtime.pipeline.record import EvalRecord
logger = logging.getLogger(__name__)


def _is_64hex(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all((character in "0123456789abcdef" for character in value))


def _validate_fi_g2_worker_identities(expected_bindings: Any, actual_identities: Any) -> list[dict[str, Any]]:
    expected_rows = [dict(row) for row in expected_bindings]
    actual_rows = [dict(row) for row in actual_identities]
    expected_host = {str(row["hostname"]) for row in expected_rows}
    expected_by_uuid = {str(row["uuid"]): row for row in expected_rows}
    actual_by_uuid = {str(row["uuid"]): row for row in actual_rows}
    if len(expected_host) != 1 or len(expected_by_uuid) != len(expected_rows):
        raise RuntimeError("authorized FI G2 expected identity vector is not unique")
    if len(actual_by_uuid) != len(actual_rows):
        raise RuntimeError("authorized FI G2 worker identity vector is not unique")
    if set(actual_by_uuid) != set(expected_by_uuid):
        raise RuntimeError("authorized FI G2 workers landed on unexpected physical GPU UUIDs")
    for uuid, actual in actual_by_uuid.items():
        expected = expected_by_uuid[uuid]
        if (
            str(actual["hostname"]) != str(expected["hostname"])
            or str(actual["pci_bus_id"]) != str(expected["pci_bus_id"])
            or str(actual["name"]) != str(expected["name"])
        ):
            raise RuntimeError("authorized FI G2 worker physical identity differs from authorization")
    return [actual_by_uuid[uuid] for uuid in sorted(actual_by_uuid)]


def _validate_worker_gpu_bindings(bindings: Any, *, expected_workers: int) -> list[dict[str, Any]]:
    rows = [dict(row) for row in bindings]
    if len(rows) != expected_workers:
        raise RuntimeError(
            f"worker GPU binding attestation is incomplete: {len(rows)} identities for {expected_workers} workers"
        )
    uuids = [str(row.get("uuid", "")) for row in rows]
    if any((not uuid for uuid in uuids)):
        raise RuntimeError("worker GPU binding identity is missing a physical UUID")
    if len(set(uuids)) != len(uuids):
        raise RuntimeError("worker pool shares a physical GPU: duplicate worker physical UUIDs")
    for row in rows:
        visible = str(row.get("cuda_visible_devices", ""))
        assigned = [entry.strip() for entry in visible.split(",") if entry.strip()]
        if len(assigned) != 1:
            raise RuntimeError(f"worker GPU binding must expose exactly the device Ray assigned (saw {visible!r})")
        entry = assigned[0]
        if entry.startswith("GPU-") and entry != str(row["uuid"]):
            raise RuntimeError("worker bound a different physical GPU than Ray assigned")
    return rows


def _attest_worker_gpu_bindings(identities: Any, *, expected_workers: int) -> tuple[bool, list[dict[str, Any]]]:
    rows = [None if row is None else dict(row) for row in identities]
    if len(rows) != expected_workers:
        raise RuntimeError(
            f"worker GPU binding attestation is incomplete: {len(rows)} identities for {expected_workers} workers"
        )
    present = [row is not None for row in rows]
    if not any(present):
        return (False, [])
    if not all(present):
        raise RuntimeError("GPU worker pool is heterogeneous: some workers report no CUDA")
    return (True, _validate_worker_gpu_bindings(rows, expected_workers=expected_workers))


def _timed_worker_rows(
    payload: Any, *, phase: str, worker_id: int
) -> tuple[tuple[Any, ...], float, float | None, Mapping[str, Any] | None]:
    from swiftgnas.runtime.method.paper_runtime import TimedWorkerBatchV1

    if not isinstance(payload, TimedWorkerBatchV1):
        raise TypeError(f"paper worker {worker_id} {phase} returned an untyped timing payload")
    if payload.phase != phase or payload.worker_id != worker_id:
        raise ValueError(
            f"paper worker timing identity mismatch: expected=({phase!r},{worker_id}), actual=({payload.phase!r},{payload.worker_id})"
        )
    if payload.rows and payload.wall_seconds <= 0.0:
        raise ValueError(f"paper worker {worker_id} {phase} returned non-positive busy wall for non-empty rows")
    eval_seconds = getattr(payload, "eval_seconds", None)
    eval_timing = getattr(payload, "eval_timing", None)
    if eval_timing is not None:
        validate_eval_timing_observation(eval_timing)
    return (payload.rows, payload.wall_seconds, None if eval_seconds is None else float(eval_seconds), eval_timing)


def _validate_retained_final_candidate_row(
    payload: Any, *, entry: Mapping[str, Any], worker_id: int, proposal_id: str, checkpoint_identity: str
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise TypeError("retained final candidate evaluation returned a non-mapping payload")
    result = dict(payload)
    if result.get("schema") != "RetainedFinalChampionEvaluationV1":
        raise ValueError("retained final candidate evaluation returned an unknown row schema")
    if result.get("proposal_id") != proposal_id or result.get("checkpoint_identity") != checkpoint_identity:
        raise ValueError("retained final candidate evaluation identity mismatch")
    if result.get("worker_id") != worker_id:
        raise ValueError("retained final candidate evaluation worker mismatch")
    if result.get("state_sha256") != entry["state_sha256"]:
        raise ValueError("retained final candidate evaluation state digest mismatch")
    if result.get("effective_seed") != entry["effective_seed"]:
        raise ValueError("retained final candidate evaluation seed mismatch")
    if result.get("checkpoint_path") != entry["checkpoint_path"]:
        raise ValueError("retained final candidate evaluation checkpoint path mismatch")
    if result.get("endpoint_roles", "val_and_test") != "val_and_test":
        raise ValueError("retained final candidate evaluation roles mismatch")
    for key in ("validation_accuracy", "test_accuracy"):
        value = result.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or (not math.isfinite(value))
            or (not 0 <= value <= 1)
        ):
            raise ValueError(f"retained final candidate evaluation lacks numeric {key}")
    eval_seconds = result.get("eval_seconds")
    if (
        isinstance(eval_seconds, bool)
        or not isinstance(eval_seconds, (int, float))
        or (not math.isfinite(eval_seconds))
        or (eval_seconds < 0)
    ):
        raise ValueError("retained final candidate evaluation lacks numeric eval_seconds")
    if "eval_timing" in result and result["eval_timing"] is not None:
        validate_eval_timing_observation(result["eval_timing"])
    else:
        result.pop("eval_timing", None)
    return result


class ArchProxyBackend:
    def __init__(self) -> None:
        self._workers: list[Any] = []
        self._num_workers: int = 0
        self._dataset_ref: Any = None
        self._config_snapshot: dict[str, Any] = {}
        self._last_dispatch_stats: list[dict[str, Any]] = []
        self._worker_gpu_identities: list[dict[str, Any]] = []
        self._gpu_bindings_enforced: bool = False
        self._mps_final_pool: bool = False
        self._sealed_retained_candidates: dict[tuple[int, str], dict[str, Any]] | None = None
        self._retained_final_candidate_receipts: list[dict[str, Any]] = []
        self.fi_gpu_worker_attestation_digest: str | None = None
        self._started_local_ray: bool = False
        self._setup_seconds: float = 0.0
        self._last_timing: dict[str, float] = {}
        self._cum_dispatch_seconds: float = 0.0
        self._cum_ray_get_seconds: float = 0.0
        self._cum_worker_wall_seconds: float = 0.0
        self._cum_worker_busy_max_seconds: float = 0.0
        self._cum_inclusive_seconds: float = 0.0

    def setup(
        self, dataset: Any, num_workers: int, config_snapshot: dict[str, Any], *, num_cpus_per_worker: float = 1.0
    ) -> None:
        if num_workers <= 0:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        if (
            isinstance(num_cpus_per_worker, bool)
            or not isinstance(num_cpus_per_worker, (int, float))
            or float(num_cpus_per_worker) <= 0.0
        ):
            raise ValueError("num_cpus_per_worker must be positive")
        actor_num_cpus = float(num_cpus_per_worker)
        expected_bindings = config_snapshot.get("fi_gpu_expected_physical_bindings")
        if expected_bindings is not None:
            if os.environ.get("RAY_ADDRESS"):
                raise RuntimeError("authorized FI G2 telemetry forbids ambient RAY_ADDRESS")
            if ray.is_initialized():
                raise RuntimeError("authorized FI G2 telemetry requires a fresh local Ray runtime")
        import torch

        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        if expected_bindings is not None:
            ray.init(address="local", include_dashboard=False)
            self._started_local_ray = True
        _t0 = time.perf_counter()
        ds_cpu = dataset.to("cpu") if hasattr(dataset, "to") else dataset
        self._dataset_ref = ray.put(ds_cpu)
        self._config_snapshot = dict(config_snapshot)
        self._num_workers = int(num_workers)
        self._workers = []
        worker_class = ArchProxyWorker
        attest_gpu_bindings = True
        self._mps_final_pool = False
        if config_snapshot.get("final_intra_gpu_mode", "serial") in {"mps_v1", "mps_small_group_v1"}:
            from swiftgnas.drivers.ray.mps_final_worker import MPSFinalWorkerCore

            if expected_bindings is not None or torch.cuda.is_initialized():
                raise ValueError("dedicated MPS F backend requires CPU-only driver and no FI binding contract")
            worker_class = ray.remote(max_concurrency=2)(MPSFinalWorkerCore)
            attest_gpu_bindings = False
            self._mps_final_pool = True
        try:
            for i in range(self._num_workers):
                self._workers.append(
                    worker_class.options(num_gpus=1, num_cpus=actor_num_cpus).remote(
                        i, self._dataset_ref, None, self._config_snapshot
                    )
                )
        except Exception:
            for worker in self._workers:
                try:
                    ray.kill(worker)
                except Exception:
                    logger.warning("ArchProxyBackend.setup: cleanup ray.kill failed", exc_info=True)
            self._workers = []
            self._num_workers = 0
            if self._started_local_ray and ray.is_initialized():
                ray.shutdown()
                self._started_local_ray = False
            raise
        try:
            if attest_gpu_bindings:
                identities = ray.get([worker.gpu_binding_identity.remote() for worker in self._workers])
                self._gpu_bindings_enforced, self._worker_gpu_identities = _attest_worker_gpu_bindings(
                    identities, expected_workers=self._num_workers
                )
            if expected_bindings is not None:
                if not self._gpu_bindings_enforced:
                    raise RuntimeError("authorized FI G2 worker attestation requires CUDA-capable workers")
                self._worker_gpu_identities = _validate_fi_g2_worker_identities(expected_bindings, identities)
                authorization_digest = str(config_snapshot.get("fi_gpu_authorization_digest", ""))
                layer1_digest = str(config_snapshot.get("fi_gpu_layer1_receipt_digest", ""))
                instance_digest = str(config_snapshot.get("fi_gpu_launch_instance_digest", ""))
                if not all((_is_64hex(value) for value in (authorization_digest, layer1_digest, instance_digest))):
                    raise RuntimeError("authorized FI G2 worker attestation lacks 64hex launch-continuity digests")
                from swiftgnas.evidence.prefix_policy_artifacts import digest_json

                self.fi_gpu_worker_attestation_digest = digest_json(
                    {
                        "schema": "FiGpuG2WorkerIdentityAttestationV1",
                        "authorization_digest": authorization_digest,
                        "layer1_receipt_digest": layer1_digest,
                        "launch_instance_digest": instance_digest,
                        "worker_identities": self._worker_gpu_identities,
                    }
                )
        except Exception:
            for worker in self._workers:
                try:
                    ray.kill(worker)
                except Exception:
                    logger.warning("ArchProxyBackend.setup: identity cleanup ray.kill failed", exc_info=True)
            self._workers = []
            self._num_workers = 0
            if self._started_local_ray and ray.is_initialized():
                ray.shutdown()
                self._started_local_ray = False
            raise
        self._setup_seconds = round(time.perf_counter() - _t0, 3)
        logger.info(
            "ArchProxyBackend.setup: spawned %d workers, dataset ObjectRef shared (setup_seconds=%.3f)",
            self._num_workers,
            self._setup_seconds,
        )

    def install_worker_runtime_hook(self, hook: Any) -> list[dict[str, Any]]:
        if not self._workers or self._num_workers < 1:
            raise RuntimeError("worker runtime hook installation requires a configured actor pool")
        if self._mps_final_pool:
            raise RuntimeError(
                "MPS F actors expose no runtime hook surface: their CUDA contexts live in guardian subprocesses"
            )
        if not callable(hook):
            raise TypeError("worker runtime hook must be callable")
        rows = ray.get([worker.install_worker_runtime_hook.remote(hook) for worker in self._workers])
        if (
            not isinstance(rows, list)
            or len(rows) != self._num_workers
            or any((not isinstance(row, dict) or row.get("installed") is not True for row in rows))
        ):
            raise RuntimeError("worker runtime hook installation returned an incomplete receipt vector")
        worker_ids = [row.get("worker_id") for row in rows]
        if sorted(worker_ids) != list(range(self._num_workers)) or len(set(worker_ids)) != self._num_workers:
            raise RuntimeError("worker runtime hook worker identities are missing or duplicated")
        return sorted(rows, key=lambda row: int(row["worker_id"]))

    @property
    def gpu_bindings_enforced(self) -> bool:
        return self._gpu_bindings_enforced

    @property
    def worker_gpu_identities(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._worker_gpu_identities]

    def paper_system_warmup(self, record: Any, config: Mapping[str, Any]) -> dict[str, Any]:
        if not self._workers or self._num_workers < 1:
            raise RuntimeError("paper system warmup requires a configured actor pool")
        started = time.perf_counter()
        rows = ray.get([worker.paper_system_warmup.remote(record, dict(config)) for worker in self._workers])
        inclusive = time.perf_counter() - started
        if (
            not isinstance(rows, list)
            or len(rows) != self._num_workers
            or any((not isinstance(row, dict) for row in rows))
        ):
            raise RuntimeError("paper system warmup returned an incomplete worker vector")
        worker_ids = [row.get("worker_id") for row in rows]
        if sorted(worker_ids) != list(range(self._num_workers)) or len(set(worker_ids)) != self._num_workers:
            raise RuntimeError("paper system warmup worker identities are missing or duplicated")
        if any((row.get("complete") is not True or row.get("rng_restored") is not True for row in rows)):
            raise RuntimeError("paper system warmup returned an incomplete or RNG-unsafe receipt")
        contract_digests = {str(row.get("contract_digest", "")) for row in rows}
        if len(contract_digests) != 1 or "" in contract_digests:
            raise RuntimeError("paper system warmup worker contracts disagree")
        ordered = sorted(rows, key=lambda row: int(row["worker_id"]))
        per_worker = {str(row["worker_id"]): float(row["wall_seconds"]) for row in ordered}
        return {
            "schema_version": 1,
            "mode": "fullbatch_step_v1",
            "record_idx": int(ordered[0]["record_idx"]),
            "candidate_digest": str(ordered[0]["candidate_digest"]),
            "worker_count": self._num_workers,
            "workers": ordered,
            "per_worker_wall_seconds": per_worker,
            "critical_wall_seconds": max(per_worker.values(), default=0.0),
            "driver_inclusive_wall_seconds": inclusive,
            "execution_determinism_mode": str(config["execution_determinism_mode"]),
            "excluded_from_rl_search_stage": True,
            "complete": True,
        }

    def dispatch_standalone(
        self,
        records: list[EvalRecord],
        effective_qstar_seed: int,
        config_snapshot: dict[str, Any],
        *,
        assignment_by_idx: Mapping[int, int] | None = None,
    ) -> tuple[dict[int, dict[str, Any]], dict[str, float], list[dict[str, Any]]]:
        if not self._workers:
            raise RuntimeError("ArchProxyBackend.setup was not called (no workers)")
        if bool(config_snapshot.get("validation_only_seal", False)):
            raise RuntimeError("validation-only-sealed preset forbids the q* baseline dispatch")
        snapshot_seed = config_snapshot.get("torch_seed")
        if snapshot_seed is not None and int(snapshot_seed) != int(effective_qstar_seed):
            raise ValueError("dispatch_standalone requires config_snapshot['torch_seed'] to equal effective_qstar_seed")
        paper_determinism = bool(config_snapshot.get("paper_determinism", False))
        from swiftgnas.execution.runtime.canonical_reference import normalize_execution_determinism_mode

        snapshot_mode = config_snapshot.get("execution_determinism_mode")
        if snapshot_mode is not None:
            determinism_mode: str | None = normalize_execution_determinism_mode(snapshot_mode)
        elif paper_determinism:
            determinism_mode = "paper_v1"
        else:
            determinism_mode = None
        seen: set[int] = set()
        shards: list[list[tuple[EvalRecord, int, int]]] = [[] for _ in self._workers]
        record_indices = {int(record.idx) for record in records}
        if len(record_indices) != len(records):
            raise ValueError("dispatch_standalone requires unique record idx")
        if assignment_by_idx is not None:
            if set(assignment_by_idx) != record_indices:
                raise ValueError("dispatch_standalone assignment must cover the exact record index set")
            for idx, worker_idx in assignment_by_idx.items():
                if isinstance(idx, bool) or not isinstance(idx, int):
                    raise TypeError("dispatch_standalone assignment indices must be integers")
                if isinstance(worker_idx, bool) or not isinstance(worker_idx, int):
                    raise TypeError("dispatch_standalone assignment workers must be integers")
                if not 0 <= worker_idx < self._num_workers:
                    raise ValueError("dispatch_standalone assignment names an unavailable worker")
        for record in records:
            idx = int(record.idx)
            if idx in seen:
                raise ValueError(f"dispatch_standalone requires unique record idx; duplicate={idx}")
            seen.add(idx)
            worker_idx = idx % self._num_workers if assignment_by_idx is None else assignment_by_idx[idx]
            shards[worker_idx].append((record, int(effective_qstar_seed) + idx, int(effective_qstar_seed)))
        if not records:
            self._last_dispatch_stats = [
                {
                    "worker_id": worker_idx,
                    "candidate_count": 0,
                    "busy_seconds": 0.0,
                    "peak_memory_bytes": 0,
                    "oom_count": 0,
                }
                for worker_idx in range(self._num_workers)
            ]
            self._last_timing = {
                "dispatch_seconds": 0.0,
                "ray_get_seconds": 0.0,
                "worker_wall_seconds": 0.0,
                "worker_busy_max_seconds": 0.0,
                "inclusive_seconds": 0.0,
            }
            return ({}, dict(self._last_timing), list(self._last_dispatch_stats))
        t_dispatch = time.perf_counter()
        futures: list[tuple[int, list[tuple[EvalRecord, int, int]], Any]] = []
        for worker_idx, shard in enumerate(shards):
            if shard:
                future = self._workers[worker_idx].train_standalone_batch.remote(shard)
                futures.append((worker_idx, shard, future))
        dispatch_seconds = time.perf_counter() - t_dispatch
        t_get = time.perf_counter()
        scores: dict[int, dict[str, Any]] = {}
        per_worker: list[dict[str, Any]] = [
            {
                "worker_id": worker_idx,
                "candidate_count": len(shard),
                "busy_seconds": 0.0,
                "eval_seconds": 0.0,
                "peak_memory_bytes": 0,
                "oom_count": 0,
            }
            for worker_idx, shard in enumerate(shards)
        ]
        for worker_idx, shard, future in futures:
            worker_results = ray.get(future)
            if not isinstance(worker_results, dict):
                raise TypeError(f"worker {worker_idx} returned non-dict standalone results")
            expected_worker_indices = {int(item[0].idx) for item in shard}
            actual_worker_indices = {int(idx) for idx in worker_results}
            if actual_worker_indices != expected_worker_indices:
                raise RuntimeError(
                    f"dispatch_standalone worker result ownership mismatch: worker={worker_idx} expected={sorted(expected_worker_indices)} actual={sorted(actual_worker_indices)}"
                )
            worker_stats = per_worker[worker_idx]
            for raw_idx, result in worker_results.items():
                idx = int(raw_idx)
                if idx in scores:
                    raise ValueError(f"dispatch_standalone worker results duplicate idx={idx}")
                if not isinstance(result, dict):
                    raise TypeError(f"worker {worker_idx} returned invalid result for idx={idx}")
                status = result.get("status")
                if status == "oom":
                    worker_stats["oom_count"] += 1
                    raise RuntimeError(f"F4b standalone baseline OOM for candidate idx={idx} on worker={worker_idx}")
                if status != "ok" or "val" not in result or "test" not in result:
                    raise RuntimeError(f"invalid F4b standalone result for candidate idx={idx}: {result!r}")
                if determinism_mode is not None:
                    contract = result.get("runtime_contract")
                    if not isinstance(contract, Mapping):
                        raise RuntimeError(
                            f"{determinism_mode} standalone result missing runtime contract for idx={idx}"
                        )
                    normalized_contract = dict(contract)
                    if determinism_mode == "paper_v1":
                        contract_ok = (
                            normalized_contract.get("deterministic_algorithms") is True
                            and normalized_contract.get("cudnn_deterministic") is True
                            and (normalized_contract.get("cudnn_benchmark") is False)
                            and (normalized_contract.get("cublas_workspace_config") == ":4096:8")
                            and (int(normalized_contract.get("torch_num_threads", 0) or 0) > 0)
                        )
                    else:
                        contract_ok = (
                            normalized_contract.get("deterministic_algorithms") is False
                            and normalized_contract.get("cudnn_deterministic") is False
                            and (int(normalized_contract.get("torch_num_threads", 0) or 0) > 0)
                        )
                    if not contract_ok:
                        raise RuntimeError(
                            f"{determinism_mode} standalone runtime contract mismatch for idx={idx}: {normalized_contract!r}"
                        )
                    prior_contract = worker_stats.get("runtime_contract")
                    if prior_contract is not None and prior_contract != normalized_contract:
                        raise RuntimeError(f"worker {worker_idx} changed standalone runtime contract within one batch")
                    worker_stats["runtime_contract"] = normalized_contract
                scores[idx] = result
                worker_stats["busy_seconds"] += float(result.get("wall_seconds", 0.0) or 0.0)
                worker_stats["eval_seconds"] += float(result.get("eval_seconds", 0.0) or 0.0)
                worker_stats["peak_memory_bytes"] = max(
                    int(worker_stats["peak_memory_bytes"]), int(result.get("peak_memory_bytes", 0) or 0)
                )
        ray_get_seconds = time.perf_counter() - t_get
        expected = seen
        if set(scores) != expected:
            missing = sorted(expected - set(scores))
            extra = sorted(set(scores) - expected)
            raise RuntimeError(f"F4b standalone result set mismatch: missing={missing}, extra={extra}")
        for stats in per_worker:
            stats["busy_seconds"] = round(float(stats["busy_seconds"]), 3)
            stats["candidate_wall_sum_seconds"] = stats["busy_seconds"]
        worker_busy_max = max((float(s["busy_seconds"]) for s in per_worker), default=0.0)
        worker_non_eval_max = max(
            (float(s["busy_seconds"]) - float(s.get("eval_seconds", 0.0)) for s in per_worker), default=0.0
        )
        inclusive_seconds = dispatch_seconds + ray_get_seconds
        timing = {
            "dispatch_seconds": round(dispatch_seconds, 3),
            "ray_get_seconds": round(ray_get_seconds, 3),
            "worker_wall_seconds": round(worker_busy_max, 3),
            "worker_busy_max_seconds": round(worker_busy_max, 3),
            "baseline_non_eval_wall_seconds": round(worker_non_eval_max, 3),
            "inclusive_seconds": round(inclusive_seconds, 3),
        }
        self._last_dispatch_stats = list(per_worker)
        self._last_timing = timing
        self._cum_dispatch_seconds += dispatch_seconds
        self._cum_ray_get_seconds += ray_get_seconds
        self._cum_worker_wall_seconds += worker_busy_max
        self._cum_worker_busy_max_seconds += worker_busy_max
        self._cum_inclusive_seconds += inclusive_seconds
        return (scores, timing, list(per_worker))

    def paper_executor(
        self, config: dict[str, Any], *, c3: Any = None, owns_backend: bool = True
    ) -> ArchProxyPaperExecutorV1:
        if not self._workers:
            raise RuntimeError("ArchProxyBackend.setup was not called (no workers)")
        return ArchProxyPaperExecutorV1(self, config=config, c3=c3, owns_backend=owns_backend)

    def dispatch_final_independent(self, archive: list[Any], *, k: int, final_seed: int, config: dict[str, Any]) -> Any:
        from swiftgnas.runtime.method.paper_runtime import (
            FinalNumericalFailureV1,
            IndependentFinalExecutionV1,
            ValidationOnlyFinalExecutionV1,
            ValidationOnlyFinalResultV1,
            global_archive_top_k,
        )

        if not self._workers:
            raise RuntimeError("ArchProxyBackend.setup was not called (no workers)")
        sealed = bool(config.get("validation_only_seal", False))
        from swiftgnas.execution.numerical_failure import normalize_numerical_failure_protocol

        failure_protocol = normalize_numerical_failure_protocol(config.get("numerical_failure_protocol"))
        tasks = global_archive_top_k(archive, k=k)
        from swiftgnas.drivers.ray.mps_final_protocol import normalize_retained_final_candidates

        retention = normalize_retained_final_candidates(config)
        if retention is not None and len(tasks) > retention[1]:
            raise ValueError("retained final candidate vector exceeds the global retention limit")
        assignment_policy = config.get(
            "final_assignment_policy", self._config_snapshot.get("final_assignment_policy", "a_lpt_public_c1_cost_v1")
        )
        final_mode = config.get("final_intra_gpu_mode", self._config_snapshot.get("final_intra_gpu_mode", "serial"))
        quota = None
        if assignment_policy == "equal_count_lpt_v1":
            from swiftgnas.runtime.method.final_assignment import equal_count_assignments, equal_count_quota

            if final_mode not in {"mps_v1", "mps_small_group_v1", "small_group_v1"}:
                raise ValueError("equal_count_lpt_v1 requires mps_v1, mps_small_group_v1 or small_group_v1")
            if len(self._workers) != self._num_workers:
                raise ValueError("equal_count_lpt_v1 requires all configured workers")
            models_per_client = 2 if final_mode in {"mps_small_group_v1", "small_group_v1"} else 1
            active_clients = 1 if final_mode == "small_group_v1" else self._config_snapshot["final_mps_max_active"]
            candidates_per_wave = active_clients * models_per_client
            quota = equal_count_quota(k, self._num_workers)
            equal_assignments = equal_count_assignments(tasks, k=k, worker_count=self._num_workers)
        elif assignment_policy != "a_lpt_public_c1_cost_v1":
            raise ValueError("unknown final_assignment_policy")
        effective = min(self._num_workers, len(tasks))
        if effective == 0:
            raise ValueError("independent final requires at least one task")
        loads = [0.0 for _ in range(effective)]
        assignments: dict[int, list[Any]] = {worker_id: [] for worker_id in range(effective)}
        for task in sorted(tasks, key=lambda item: (-item.estimated_cost, item.proposal_id)):
            worker_id = min(range(effective), key=lambda index: (loads[index], index))
            assignments[worker_id].append(task)
            loads[worker_id] += float(task.estimated_cost)
        if quota is not None:
            assignments = equal_assignments
        phase_started = time.perf_counter()
        dispatch_started = time.perf_counter()
        futures = [
            (
                worker_id,
                self._workers[worker_id].train_final_independent_batch.remote(
                    assignments[worker_id], final_seed=final_seed, config=config
                ),
            )
            for worker_id in range(effective)
        ]
        dispatch_seconds = time.perf_counter() - dispatch_started
        results: list[Any] = []
        per_worker_busy: dict[int, float] = {}
        per_worker_eval: dict[int, float | None] = {}
        per_worker_timing: dict[int, Mapping[str, Any] | None] = {}
        for worker_id, future in futures:
            rows, worker_wall, final_eval, final_timing = _timed_worker_rows(
                ray.get(future), phase="final", worker_id=worker_id
            )
            per_worker_busy[worker_id] = worker_wall
            per_worker_eval[worker_id] = final_eval
            per_worker_timing[worker_id] = final_timing
            if sealed:
                for row in rows:
                    if type(row) is not ValidationOnlyFinalResultV1 and (
                        not (failure_protocol is not None and type(row) is FinalNumericalFailureV1)
                    ):
                        raise ValueError("sealed final worker returned a non-ValidationOnlyFinalResultV1 row")
            expected = {item.proposal_id for item in assignments[worker_id]}
            actual = [item.proposal_id for item in rows]
            if len(actual) != len(set(actual)) or set(actual) != expected:
                raise ValueError("final worker result is missing, duplicate, unknown, or partial")
            if any((item.worker_id != worker_id for item in rows)):
                raise ValueError("final worker result has wrong worker identity")
            results.extend(rows)
        if {item.proposal_id for item in results} != {item.proposal_id for item in tasks} or len(results) != len(tasks):
            raise ValueError("independent final result vector is incomplete")
        inclusive_seconds = time.perf_counter() - phase_started
        missing_eval_workers = [worker_id for worker_id, value in per_worker_eval.items() if value is None]
        eval_complete = not missing_eval_workers
        worker_non_eval_busy = {
            worker_id: max(0.0, busy - float(per_worker_eval[worker_id]))
            for worker_id, busy in per_worker_busy.items()
            if per_worker_eval[worker_id] is not None
        }
        worker_busy_max = max(per_worker_busy.values(), default=0.0)
        worker_non_eval_busy_max = max(worker_non_eval_busy.values(), default=0.0)
        critical_path_eval = max(0.0, worker_busy_max - worker_non_eval_busy_max) if eval_complete else None
        mps_details = None
        if self._config_snapshot.get("final_intra_gpu_mode", "serial") in {"mps_v1", "mps_small_group_v1"}:
            mps_details = {
                str(worker_id): ray.get(self._workers[worker_id].final_execution_details.remote())
                for worker_id in range(effective)
            }
        execution_cls = ValidationOnlyFinalExecutionV1 if sealed else IndependentFinalExecutionV1
        return execution_cls(
            tasks=tasks,
            results=tuple(sorted(results, key=lambda item: item.proposal_id)),
            assignments={key: tuple((item.proposal_id for item in value)) for key, value in assignments.items()},
            telemetry={
                "schema_version": 1,
                "protocol": "validation_only_fresh_v1" if sealed else "independent_fresh_v1",
                "requested_k": k,
                "achieved_k": len(tasks),
                "available_worker_count": self._num_workers,
                "effective_worker_count": effective,
                "idle_worker_count": self._num_workers - effective,
                "assignment_policy": assignment_policy,
                **(
                    {
                        "equal_count_assignment": {
                            "requested_k": k,
                            "selected_k": len(tasks),
                            "worker_count": effective,
                            "quota_per_worker": quota,
                            "max_active": 2 if final_mode == "small_group_v1" else active_clients,
                            **({"execution_processes_per_worker": 1} if final_mode == "small_group_v1" else {}),
                            "per_worker_count": {str(i): len(rows) for i, rows in assignments.items()},
                            "planned_waves_per_worker": (quota + candidates_per_wave - 1) // candidates_per_wave,
                            **(
                                {"models_per_client": 2, "candidate_limit_per_wave": candidates_per_wave}
                                if models_per_client == 2
                                else {}
                            ),
                        }
                    }
                    if quota is not None
                    else {}
                ),
                "dispatch_seconds": dispatch_seconds,
                "inclusive_seconds": inclusive_seconds,
                "per_worker_busy_seconds": {
                    worker_id: per_worker_busy.get(worker_id, 0.0) for worker_id in range(effective)
                },
                "worker_busy_max_seconds": worker_busy_max,
                "final_stage_segments_v1": {
                    "schema": "FinalStageSegmentDecompositionV1",
                    "schema_version": 1,
                    "source": "ray_mps_group_then_worker_critical_path_v1"
                    if mps_details is not None
                    else "ray_worker_timer_critical_path_v2",
                    "candidate_count": len(tasks),
                    "model_build_seconds_source": "not_measured_ray_worker_combined_wall",
                    "worker_seconds": {
                        "busy": sum(per_worker_busy.values()),
                        "eval": sum((float(value) for value in per_worker_eval.values() if value is not None))
                        if eval_complete
                        else None,
                        "non_eval": sum(worker_non_eval_busy.values()) if eval_complete else None,
                    },
                    "eval_seconds": critical_path_eval,
                    "eval_seconds_source": "worker_busy_minus_non_eval_max_critical_path_v1"
                    if eval_complete
                    else "not_measured_missing_worker_eval",
                    "missing_eval_worker_ids": missing_eval_workers,
                    "total_seconds": sum(per_worker_busy.values()),
                    "per_worker_busy_seconds": {
                        str(worker_id): per_worker_busy.get(worker_id, 0.0) for worker_id in range(effective)
                    },
                    "per_worker_eval_seconds": {
                        str(worker_id): per_worker_eval.get(worker_id) for worker_id in range(effective)
                    },
                    "per_worker_non_eval_busy_seconds": {
                        str(worker_id): worker_non_eval_busy.get(worker_id) for worker_id in range(effective)
                    },
                    "worker_busy_max_seconds": worker_busy_max,
                    "worker_non_eval_busy_max_seconds": worker_non_eval_busy_max if eval_complete else None,
                    "eval_timing_by_worker": build_eval_timing_by_worker(
                        {worker_id: per_worker_timing.get(worker_id) for worker_id in range(effective)}
                    ),
                },
                "fallback_count": 0,
                **({"mps_worker_details": mps_details} if mps_details is not None else {}),
                "complete": True,
                **({"validation_only_seal": True} if sealed else {}),
            },
        )

    def _require_retained_final_candidate_pool(self) -> None:
        if self._mps_final_pool or self._config_snapshot.get("final_intra_gpu_mode") in {
            "mps_v1",
            "mps_small_group_v1",
        }:
            return
        raise ValueError("retained final candidates require the dedicated MPS final worker pool")

    def seal_retained_final_candidates(self, selections: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        self._require_retained_final_candidate_pool()
        if not self._workers:
            raise RuntimeError("ArchProxyBackend.setup was not called (no workers)")
        if self._sealed_retained_candidates is not None:
            raise ValueError("retained final candidates are already sealed")
        rows = [dict(selection) for selection in selections]
        if not rows:
            raise ValueError("retained final candidates require a nonempty frozen selection list")
        per_worker: dict[int, list[dict[str, Any]]] = {worker_id: [] for worker_id in range(self._num_workers)}
        proposals: set[str] = set()
        previous_rank = 0
        for row in rows:
            worker_id = row.get("worker_id")
            if (
                isinstance(worker_id, bool)
                or not isinstance(worker_id, int)
                or (not 0 <= worker_id < self._num_workers)
            ):
                raise ValueError("retained final selection has an invalid worker identity")
            proposal_id = row.get("proposal_id")
            if not isinstance(proposal_id, str) or not proposal_id:
                raise ValueError("retained final selection requires a proposal_id")
            if proposal_id in proposals:
                raise ValueError("retained final selection duplicates a proposal_id")
            proposals.add(proposal_id)
            if not _is_64hex(row.get("checkpoint_identity")):
                raise ValueError("retained final selection requires a checkpoint identity")
            rank = row.get("rank")
            if isinstance(rank, bool) or not isinstance(rank, int) or rank <= previous_rank:
                raise ValueError("retained final selection ranks must be positive and strictly increasing")
            previous_rank = rank
            accuracy = row.get("selection_val_accuracy")
            if (
                isinstance(accuracy, bool)
                or not isinstance(accuracy, (int, float))
                or (not math.isfinite(accuracy))
                or (not 0 <= accuracy <= 1)
            ):
                raise ValueError("retained final selection requires a finite selection_val_accuracy")
            per_worker[worker_id].append(row)
        refs = [
            self._workers[worker_id].seal_retained_final_candidates.remote(per_worker[worker_id])
            for worker_id in range(self._num_workers)
        ]
        try:
            results = ray.get(refs)
            metadata_by_owner: dict[tuple[int, str], dict[str, Any]] = {}
            for worker_id, result in zip(range(self._num_workers), results, strict=True):
                if not isinstance(result, Sequence) or isinstance(result, (str, bytes)):
                    raise TypeError("retained final candidate seal returned a non-sequence payload")
                for item in result:
                    if not isinstance(item, Mapping):
                        raise TypeError("retained final candidate seal returned a non-mapping metadata row")
                    entry = dict(item)
                    proposal_id = entry.get("proposal_id")
                    if not isinstance(proposal_id, str) or not proposal_id:
                        raise ValueError("retained final candidate seal metadata lacks a proposal id")
                    owner = (worker_id, proposal_id)
                    if entry.get("worker_id") != worker_id or owner in metadata_by_owner:
                        raise ValueError("retained final candidate seal metadata identity mismatch")
                    if not _is_64hex(entry.get("state_sha256")):
                        raise ValueError("retained final candidate seal lacks a state digest")
                    effective_seed = entry.get("effective_seed")
                    if isinstance(effective_seed, bool) or not isinstance(effective_seed, int) or effective_seed < 0:
                        raise ValueError("retained final candidate seal lacks an effective seed")
                    if not isinstance(entry.get("checkpoint_path"), str) or not entry["checkpoint_path"]:
                        raise ValueError("retained final candidate seal lacks a checkpoint path")
                    metadata_by_owner[owner] = entry
            ordered: list[dict[str, Any]] = []
            for row in rows:
                owner = (row["worker_id"], row["proposal_id"])
                entry = metadata_by_owner.pop(owner, None)
                if entry is None:
                    raise ValueError("retained final candidate seal is missing a worker receipt")
                if entry.get("checkpoint_identity") != row["checkpoint_identity"]:
                    raise ValueError("retained final candidate seal checkpoint identity mismatch")
                if entry.get("selection_val_accuracy") != row["selection_val_accuracy"]:
                    raise ValueError("retained final candidate seal selection accuracy mismatch")
                ordered.append(entry)
            if metadata_by_owner:
                raise ValueError("retained final candidate seal returned unknown metadata")
        except BaseException:
            try:
                self.clear_retained_final_champions()
            except BaseException:
                logger.warning("ArchProxyBackend.seal_retained_final_candidates: cleanup failed", exc_info=True)
            raise
        self._sealed_retained_candidates = {
            (row["worker_id"], row["proposal_id"]): entry for row, entry in zip(rows, ordered, strict=True)
        }
        return ordered

    def evaluate_retained_final_candidate(
        self, *, worker_id: int, proposal_id: str, checkpoint_identity: str, eval_device: str | None = None
    ) -> dict[str, Any]:
        self._require_retained_final_candidate_pool()
        if isinstance(worker_id, bool) or not isinstance(worker_id, int) or (not 0 <= worker_id < len(self._workers)):
            raise ValueError("retained final candidate has an invalid worker identity")
        sealed = self._sealed_retained_candidates
        if sealed is None:
            raise ValueError("retained final candidates are not sealed")
        entry = sealed.get((worker_id, proposal_id))
        if entry is None:
            raise ValueError("retained final candidate is not in the sealed manifest")
        if entry["checkpoint_identity"] != checkpoint_identity:
            raise ValueError("retained final candidate checkpoint identity mismatch")
        del sealed[worker_id, proposal_id]
        receipt = {
            "proposal_id": proposal_id,
            "worker_id": worker_id,
            "checkpoint_identity": checkpoint_identity,
            "state_sha256": entry["state_sha256"],
            "rank": entry.get("rank"),
            "selection_val_accuracy": entry.get("selection_val_accuracy"),
            "checkpoint_path": entry.get("checkpoint_path"),
            "eval_device": eval_device,
            "status": "started",
            "started_at": time.time(),
        }
        self._retained_final_candidate_receipts.append(receipt)
        try:
            payload = ray.get(
                self._workers[worker_id].evaluate_retained_final_candidate.remote(
                    proposal_id, checkpoint_identity, eval_device
                )
            )
            result = _validate_retained_final_candidate_row(
                payload,
                entry=entry,
                worker_id=worker_id,
                proposal_id=proposal_id,
                checkpoint_identity=checkpoint_identity,
            )
        except BaseException as exc:
            receipt.update({"status": "failed", "error": repr(exc), "finished_at": time.time()})
            raise
        result.update(
            {
                "worker_id": worker_id,
                "effective_seed": entry["effective_seed"],
                "state_sha256": entry["state_sha256"],
                "checkpoint_path": entry["checkpoint_path"],
                "checkpoint_file_sha256": entry.get("checkpoint_file_sha256"),
                "rank": entry.get("rank"),
                "selection_val_accuracy": entry.get("selection_val_accuracy"),
                "training_spec_sha256": entry.get("training_spec_sha256"),
            }
        )
        receipt.update(
            {
                "status": "returned",
                "validation_accuracy": result["validation_accuracy"],
                "test_accuracy": result["test_accuracy"],
                "eval_seconds": result["eval_seconds"],
                "finished_at": time.time(),
            }
        )
        return result

    @property
    def retained_final_candidate_receipts(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._retained_final_candidate_receipts]

    def evaluate_retained_final_champion(
        self,
        *,
        worker_id: int,
        proposal_id: str,
        checkpoint_identity: str,
        eval_device: str | None = None,
        endpoint_roles: str = "val_and_test",
    ) -> dict[str, Any]:
        if endpoint_roles not in ("val_and_test", "val_only"):
            raise ValueError(f"unknown champion endpoint roles {endpoint_roles!r}")
        if worker_id < 0 or worker_id >= len(self._workers):
            raise ValueError("retained final champion has an invalid worker identity")
        if endpoint_roles == "val_and_test":
            payload = ray.get(
                self._workers[worker_id].evaluate_retained_final_champion.remote(
                    proposal_id, checkpoint_identity, eval_device
                )
            )
        else:
            payload = ray.get(
                self._workers[worker_id].evaluate_retained_final_champion.remote(
                    proposal_id, checkpoint_identity, eval_device, endpoint_roles
                )
            )
        if not isinstance(payload, Mapping):
            raise TypeError("retained final champion evaluation returned a non-mapping payload")
        result = dict(payload)
        if (
            result.get("schema") != "RetainedFinalChampionEvaluationV1"
            or result.get("proposal_id") != proposal_id
            or result.get("checkpoint_identity") != checkpoint_identity
        ):
            raise ValueError("retained final champion evaluation identity mismatch")
        if result.get("endpoint_roles", "val_and_test") != endpoint_roles:
            raise ValueError("retained final champion evaluation roles mismatch")
        required = (
            ("validation_accuracy", "eval_seconds")
            if endpoint_roles == "val_only"
            else ("validation_accuracy", "test_accuracy", "eval_seconds")
        )
        for key in required:
            if not isinstance(result.get(key), (int, float)):
                raise ValueError(f"retained final champion evaluation lacks numeric {key}")
        if endpoint_roles == "val_only" and result.get("test_accuracy") is not None:
            raise ValueError("val-only retained final champion evaluation must not carry test accuracy")
        if "eval_timing" in result and result["eval_timing"] is not None:
            validate_eval_timing_observation(result["eval_timing"])
        else:
            result.pop("eval_timing", None)
        return result

    def clear_retained_final_champions(self) -> None:
        self._sealed_retained_candidates = None
        ray.get([worker.clear_retained_final_champion.remote() for worker in self._workers])

    @property
    def num_workers(self) -> int:
        return self._num_workers

    @property
    def last_dispatch_stats(self) -> list[dict[str, Any]]:
        return list(self._last_dispatch_stats)

    @property
    def setup_seconds(self) -> float:
        return self._setup_seconds

    @property
    def last_timing(self) -> dict[str, float]:
        return dict(self._last_timing)

    @property
    def cumulative_timing(self) -> dict[str, float]:
        inclusive = self._setup_seconds + self._cum_inclusive_seconds
        return {
            "schema_version": 2,
            "setup_seconds": round(self._setup_seconds, 3),
            "dispatch_seconds": round(self._cum_dispatch_seconds, 3),
            "ray_get_seconds": round(self._cum_ray_get_seconds, 3),
            "worker_wall_seconds": round(self._cum_worker_wall_seconds, 3),
            "worker_busy_max_seconds": round(self._cum_worker_busy_max_seconds, 3),
            "inclusive_wall_seconds": round(inclusive, 3),
        }

    def shutdown(self, *, wait_gpu_seconds: float = 30.0, poll_interval_seconds: float = 0.5) -> None:
        had_workers = bool(self._workers)
        try:
            ray_was_up = bool(ray.is_initialized())
        except Exception:
            ray_was_up = False
        mps_shutdown_errors = []
        pending_workers = []
        if self._config_snapshot.get("final_intra_gpu_mode", "serial") in {"mps_v1", "mps_small_group_v1"}:
            closes = []
            for worker in self._workers:
                try:
                    closes.append((worker, worker.close.remote()))
                except Exception as exc:
                    closes.append((worker, exc))
            ready_workers = []
            for worker, future in closes:
                try:
                    if isinstance(future, Exception):
                        raise future
                    ray.get(future, timeout=95)
                    ready_workers.append(worker)
                except ray.exceptions.RayActorError as exc:
                    ready_workers.append(worker)
                    mps_shutdown_errors.append(exc)
                except Exception as exc:
                    pending_workers.append(worker)
                    mps_shutdown_errors.append(exc)
        else:
            ready_workers = self._workers
        for worker in ready_workers:
            try:
                ray.kill(worker)
            except Exception:
                logger.warning("ArchProxyBackend.shutdown: ray.kill failed", exc_info=True)
        self._workers = pending_workers
        self._num_workers = len(pending_workers)
        if pending_workers:
            raise RuntimeError(f"MPS cleanup unconfirmed for {len(pending_workers)} workers: {mps_shutdown_errors}")
        self._dataset_ref = None
        self._worker_gpu_identities = []
        self._gpu_bindings_enforced = False
        self._mps_final_pool = False
        self.fi_gpu_worker_attestation_digest = None
        if ray_was_up:
            try:
                ray.shutdown()
            except Exception:
                logger.warning("ArchProxyBackend.shutdown: ray.shutdown failed", exc_info=True)
            _driver_cuda_cleanup()
            if wait_gpu_seconds > 0:
                _wait_foreign_gpu_compute_clear(
                    timeout_seconds=wait_gpu_seconds, poll_interval_seconds=poll_interval_seconds
                )
        elif had_workers:
            _driver_cuda_cleanup()
        if mps_shutdown_errors:
            raise RuntimeError(f"MPS actors died during shutdown; healthy workers released: {mps_shutdown_errors}")


class ArchProxyPaperExecutorV1:
    def __init__(
        self, backend: ArchProxyBackend, *, config: dict[str, Any], c3: Any = None, owns_backend: bool = True
    ) -> None:
        from swiftgnas.c3.post_phase_a_c3 import PostPhaseAC3V1
        from swiftgnas.execution.runtime.canonical_reference import CanonicalReferenceRegistryV1
        from swiftgnas.runtime.method.paper_runtime import (
            FIDELITY_ALIGNMENT_TRACE_DIGEST_MODES,
            FIDELITY_ALIGNMENT_TRACE_DIGEST_OFF_V1,
            PAPER_RUNTIME_FIDELITY_MODES,
        )

        self.backend = backend
        self.config = dict(config)
        self.c3 = c3 or PostPhaseAC3V1()
        self.owns_backend = owns_backend
        from swiftgnas.c3.post_phase_a_c3 import FiScAcpHistoryC3AdapterV1

        if isinstance(self.c3, FiScAcpHistoryC3AdapterV1):
            raise RuntimeError("Research-only execution is not distributed")
        self.arm_identity = str(self.config.get("arm_identity", "paper-arm-v1"))
        self.profile = str(self.config.get("profile", "u_paper_e2e_v1"))
        self.dataset_identity = str(self.config.get("dataset_identity", "paper-dataset-v1"))
        self.model_config_identity = str(self.config.get("model_config_identity", "paper-model-v1"))
        self.expected_model_seed = int(self.config.get("model_seed", self.config.get("torch_seed", 3000)))
        self.expected_data_seed = int(self.config.get("data_seed", self.config.get("seed", 0)))
        self.fidelity_mode = str(self.config.get("fidelity_mode", "post_phase_a_stateful_coexec_1_plus_2_v1"))
        self.config["fidelity_mode"] = self.fidelity_mode
        if self.fidelity_mode not in PAPER_RUNTIME_FIDELITY_MODES:
            raise ValueError(f"unsupported paper runtime fidelity mode {self.fidelity_mode!r}")
        self.budget_emax_upper_bound = self.config.get("budget_emax_upper_bound")
        if self.fidelity_mode in ("runtime_calibrated_frozen_v1", "staged_exit_frozen_v1"):
            if (
                isinstance(self.budget_emax_upper_bound, bool)
                or not isinstance(self.budget_emax_upper_bound, int)
                or self.budget_emax_upper_bound < 1
            ):
                raise ValueError("runtime-budget Ray executor requires an Emax upper bound >= 1")
        elif self.budget_emax_upper_bound is not None:
            raise ValueError("budget_emax_upper_bound is legal only for the runtime-budget fidelity mode")
        self.fidelity_alignment_trace_digest_mode = str(
            self.config.get("fidelity_alignment_trace_digest_mode", FIDELITY_ALIGNMENT_TRACE_DIGEST_OFF_V1)
        )
        if self.fidelity_alignment_trace_digest_mode not in FIDELITY_ALIGNMENT_TRACE_DIGEST_MODES:
            raise ValueError(
                f"fidelity_alignment_trace_digest_mode must be 'off_v1' or 'full_v1', got {self.fidelity_alignment_trace_digest_mode!r}"
            )
        self.max_phase_b_coexec_size = int(self.config.get("max_phase_b_coexec_size", 8))
        if self.max_phase_b_coexec_size < 1:
            raise ValueError("max_phase_b_coexec_size must be positive")
        self.placement_schema_version = int(
            self.config.get("placement_schema_version", WEIGHTED_PLACEMENT_SCHEMA_VERSION)
        )
        if self.placement_schema_version != WEIGHTED_PLACEMENT_SCHEMA_VERSION:
            raise ValueError("paper Ray executor requires weighted placement schema version 2")
        self.logical_effective_strategy_digest = self.config.get("logical_effective_strategy_digest")
        self.placement_estimator_context_digest = self.config.get("placement_estimator_context_digest")
        self.placement_contract_digest = self.config.get("placement_contract_digest")
        self.runtime_effective_digest = self.config.get("runtime_effective_digest")
        self.cost_contract_digest = self.config.get("cost_contract_digest")
        if (
            not isinstance(self.logical_effective_strategy_digest, str)
            or len(self.logical_effective_strategy_digest) != 64
        ):
            raise ValueError("weighted paper Ray executor requires the logical effective strategy digest")
        if (
            not isinstance(self.placement_estimator_context_digest, str)
            or len(self.placement_estimator_context_digest) != 64
        ):
            raise ValueError("weighted paper Ray executor requires the placement estimator context digest")
        if any(
            (
                not isinstance(value, str) or len(value) != 64
                for value in (self.placement_contract_digest, self.runtime_effective_digest, self.cost_contract_digest)
            )
        ):
            raise ValueError("weighted paper Ray executor requires placement/runtime/cost-contract digests")
        self.reference_registry = CanonicalReferenceRegistryV1(self.arm_identity)
        self.parallel_reference_materialization = bool(self.config.get("parallel_reference_materialization", False))
        self._reference_producer_workers: dict[str, int] = {}
        self._reference_producer_load = [0] * self.backend.num_workers
        self._worker_replica_digests: dict[int, dict[str, str]] = {}
        self._round_reference_expectation: Mapping[str, Any] | None = None

    def set_round_reference_expectation(self, expectation: Mapping[str, Any] | None) -> None:
        self._round_reference_expectation = None if expectation is None else dict(expectation)

    def _reference_producer_worker_id(self, prefix_identity: str) -> int:
        if not self.parallel_reference_materialization:
            return 0
        prior = self._reference_producer_workers.get(prefix_identity)
        if prior is not None:
            return prior
        worker_id = min(
            range(self.backend.num_workers), key=lambda candidate: (self._reference_producer_load[candidate], candidate)
        )
        self._reference_producer_workers[prefix_identity] = worker_id
        self._reference_producer_load[worker_id] += 1
        return worker_id

    def execute(
        self,
        *,
        proposals: list[Any] | tuple[Any, ...],
        attempt_id: str,
        placement: Any,
        expected_owner_claims: dict[str, dict[str, Any]],
        round_budget: Any = None,
    ) -> Any:
        from collections import Counter, defaultdict
        from swiftgnas.execution.runtime.candidate_state import semantic_digest
        from swiftgnas.execution.runtime.canonical_reference import build_reference_request_v1
        from swiftgnas.runtime.method.paper_runtime import (
            PaperRuntimeExecutionV1,
            _candidate_migration_count,
            _event_sequence_artifact,
            _execution_vector_artifact,
            _fidelity_alignment_artifact,
            _fidelity_result_vector,
            _phase_a_pre_c3_certification,
            _phase_b_pre_dispatch_certification,
            _phase_b_task_payload,
            _placement_execution_interpretation,
            _placement_plan_payload,
            _pre_mutation_certification,
            _reference_alignment_artifact,
            _replica_receipt,
            _reuse_declared_reference_requests,
            _warm_state_tensor_manifest,
            build_phase_b_coexec_task_v1,
            enforce_round_reference_expectation,
            validate_owner_claim_vector_v1,
        )
        from swiftgnas.plan.prefix_chunk_planner import (
            placement_runtime_metadata,
            validate_chunk_partition,
            verify_placement_plan_for_dispatch,
        )

        _sub: dict[str, float] = {}

        def _mark(key: str, started: float) -> None:
            _sub[key] = _sub.get(key, 0.0) + (time.perf_counter() - started)

        _entry_verify_started = time.perf_counter()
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
        workers = self.backend._workers
        if placement.placements[0].worker_count != self.backend._num_workers:
            raise ValueError("paper placement worker count differs from Ray backend")
        by_id = {str(item.proposal_id): item for item in proposals}
        if len(by_id) != len(proposals):
            raise ValueError("paper Ray executor proposal vector contains duplicates")
        prefix_proposals: dict[str, list[str]] = defaultdict(list)
        for item in proposals:
            prefix_proposals[str(item.runtime_prefix_fingerprint)].append(str(item.proposal_id))
        validate_chunk_partition(placement.tasks, prefix_proposals)
        _mark("entry_verify_seconds", _entry_verify_started)
        _entry_owner_claims_started = time.perf_counter()
        owner_tokens = validate_owner_claim_vector_v1(
            proposals_by_id=by_id, attempt_id=attempt_id, placement=placement, owner_claims=expected_owner_claims
        )
        _mark("entry_owner_claims_seconds", _entry_owner_claims_started)
        _entry_reference_requests_started = time.perf_counter()
        requests = []
        for prefix in sorted(prefix_proposals):
            prefix_items = [by_id[proposal_id] for proposal_id in prefix_proposals[prefix]]
            requests.append(
                build_reference_request_v1(
                    proposals=prefix_items,
                    arm_identity=self.arm_identity,
                    profile=self.profile,
                    dataset_identity=self.dataset_identity,
                    model_config_identity=self.model_config_identity,
                    reference_epochs=int(self.config.get("reference_epochs", 1)),
                    optimizer_contract={
                        "optimizer": str(self.config.get("optimizer", "Adam")),
                        "lr": float(self.config.get("lr", 0.01)),
                        "weight_decay": float(self.config.get("weight_decay", 0.0)),
                    },
                    loader_contract={
                        "batch_size": self.config.get("batch_size"),
                        "fan_out": self.config.get("fan_out"),
                    },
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
        _mark("entry_pre_mutation_seconds", _entry_pre_mutation_started)
        _entry_c3_prepare_started = time.perf_counter()
        events: list[dict[str, Any]] = [
            {"sequence": 0, "event": "pre_mutation_certified", "artifact_digest": pre_mutation["artifact_digest"]}
        ]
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
            if self.fidelity_mode == "direct_frozen_coexec_3_v1":
                disabled_artifact = self.c3.publish_disabled_by_preset()
                if disabled_artifact is not None:
                    events.append(
                        {
                            "sequence": len(events),
                            "event": "c3_disabled_artifact_published",
                            "artifact_digest": disabled_artifact["artifact_digest"],
                        }
                    )
        _mark("entry_c3_prepare_seconds", _entry_c3_prepare_started)
        materialization_count_before = self.reference_registry.materialization_count
        reference_replica_hydrated = 0
        telemetry: dict[str, Any] | None = None
        try:
            attempt_setup_started = time.perf_counter()
            ray.get([worker.paper_begin_attempt.remote(attempt_id, self.config) for worker in workers])
            begin_attempt_broadcast_seconds = time.perf_counter() - attempt_setup_started
            events.append({"sequence": len(events), "event": "worker_attempt_begin_complete"})
            producer_workers: dict[str, int] = {}
            requirements = []
            for request, _ in requests:
                prefix_identity = request.reference_identity.prefix_identity
                worker_id = self._reference_producer_worker_id(prefix_identity)
                producer_workers[prefix_identity] = worker_id
                requirements.append((request, f"paper-worker-{worker_id}-v1"))
            self.reference_registry.declare_round_requirements(requirements)
            prefix_workers: dict[str, set[int]] = defaultdict(set)
            for task, assigned in zip(placement.tasks, placement.placements, strict=True):
                prefix_workers[task.prefix_fingerprint].add(assigned.assigned_worker_id)
            reference_records: list[dict[str, Any]] = []
            events.append({"sequence": len(events), "event": "reference_materialization_start"})
            pending_materializations: dict[str, Any] = {}
            if self.parallel_reference_materialization:
                for request, anchor_proposal in requests:
                    prefix_identity = request.reference_identity.prefix_identity
                    if self.reference_registry.lifecycle(prefix_identity) != "published":
                        worker_id = producer_workers[prefix_identity]
                        pending_materializations[prefix_identity] = workers[
                            worker_id
                        ].paper_materialize_reference.remote(request, anchor_proposal)
            reference_acquire_seconds = 0.0
            reference_install_rpc_seconds = 0.0
            reference_record_build_seconds = 0.0
            for request, anchor_proposal in requests:
                prefix_identity = request.reference_identity.prefix_identity
                producer_worker_id = producer_workers[prefix_identity]
                producer_token = f"paper-worker-{producer_worker_id}-v1"
                lifecycle_before = self.reference_registry.lifecycle(prefix_identity)
                count_before = self.reference_registry.materialization_count
                _acquire_started = time.perf_counter()
                if self.parallel_reference_materialization:
                    future = pending_materializations.get(prefix_identity)

                    def _collect_materialized(future=future):
                        if future is None:
                            raise RuntimeError("missing parallel reference materialization future")
                        return ray.get(future)

                    producer = _collect_materialized
                else:
                    producer_worker = workers[producer_worker_id]

                    def _materialize_on_producer(
                        request=request, anchor_proposal=anchor_proposal, producer_worker=producer_worker
                    ):
                        return ray.get(producer_worker.paper_materialize_reference.remote(request, anchor_proposal))

                    producer = _materialize_on_producer
                materialized = self.reference_registry.acquire(
                    request, producer_token=producer_token, producer=producer
                )
                reference_acquire_seconds += time.perf_counter() - _acquire_started
                replica_receipts = []
                _install_rpc_started = time.perf_counter()
                canonical_digest = materialized.warm_state.snapshot_digest
                target_worker_ids = sorted(prefix_workers[prefix_identity])
                if self.parallel_reference_materialization:
                    install_jobs = []
                    for worker_id in target_worker_ids:
                        hydrate = (
                            self._worker_replica_digests.get(worker_id, {}).get(prefix_identity) == canonical_digest
                        )
                        if hydrate:
                            future = workers[worker_id].paper_hydrate_reference.remote(
                                prefix_identity, canonical_digest
                            )
                        else:
                            future = workers[worker_id].paper_install_reference.remote(materialized)
                        install_jobs.append((worker_id, hydrate, future))
                    installed = zip(install_jobs, ray.get([job[2] for job in install_jobs]), strict=True)
                else:
                    sequential_installs = []
                    for worker_id in target_worker_ids:
                        hydrate = (
                            self._worker_replica_digests.get(worker_id, {}).get(prefix_identity) == canonical_digest
                        )
                        if hydrate:
                            installed_digest = ray.get(
                                workers[worker_id].paper_hydrate_reference.remote(prefix_identity, canonical_digest)
                            )
                        else:
                            installed_digest = ray.get(workers[worker_id].paper_install_reference.remote(materialized))
                        sequential_installs.append(((worker_id, hydrate, None), installed_digest))
                    installed = iter(sequential_installs)
                for (worker_id, hydrate, _), installed_digest in installed:
                    if hydrate:
                        reference_replica_hydrated += 1
                    else:
                        self._worker_replica_digests.setdefault(worker_id, {})[prefix_identity] = installed_digest
                    if installed_digest != canonical_digest:
                        raise ValueError("paper Ray worker installed a non-canonical reference replica")
                    replica_receipts.append(
                        _replica_receipt(
                            worker_id=worker_id,
                            reference_identity_digest=materialized.receipt.reference_identity_digest,
                            warm_state_digest=installed_digest,
                        )
                    )
                reference_install_rpc_seconds += time.perf_counter() - _install_rpc_started
                _record_build_started = time.perf_counter()
                binding = self.reference_registry.binding(prefix_identity)
                reference_record = {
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
                if self.parallel_reference_materialization:
                    reference_record["producer_worker_id"] = producer_worker_id
                    reference_record["parallel_materialization"] = True
                reference_records.append(reference_record)
                reference_record_build_seconds += time.perf_counter() - _record_build_started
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
            attempt_setup_subspans = {
                "begin_attempt_broadcast_seconds": begin_attempt_broadcast_seconds,
                "reference_acquire_seconds": reference_acquire_seconds,
                "reference_install_rpc_seconds": reference_install_rpc_seconds,
                "reference_record_build_seconds": reference_record_build_seconds,
            }
            if self.fidelity_mode in ("runtime_calibrated_frozen_v1", "staged_exit_frozen_v1"):
                from swiftgnas.runtime.method.fidelity_budget import RoundBudgetRequestV1
                from swiftgnas.runtime.method.paper_runtime import BudgetExecutionV1, build_budget_group_task_v1

                if not isinstance(round_budget, RoundBudgetRequestV1):
                    raise ValueError("runtime-budget Ray execution requires a frozen round budget request")
                observed_rounds = {int(str(getattr(item, "round_id"))) for item in proposals}
                if observed_rounds != {round_budget.round_id}:
                    raise ValueError("runtime-budget round budget differs from the proposal round")
                if round_budget.target_epoch > self.budget_emax_upper_bound:
                    raise ValueError("runtime-budget target exceeds the configured Emax upper bound")
                staged_round = bool(getattr(round_budget, "is_staged_exit", False))
                if staged_round and self.fidelity_mode != "staged_exit_frozen_v1":
                    raise ValueError("staged-exit round request requires the staged-exit fidelity mode")
                if not staged_round and self.fidelity_mode == "staged_exit_frozen_v1":
                    raise ValueError("staged-exit fidelity mode requires staged-exit round requests")
                events.append({"sequence": len(events), "event": "budget_mutation_start"})
                budget_started = time.perf_counter()
                dispatch_started = time.perf_counter()
                budget_futures = []
                for task, assigned in sorted(
                    zip(placement.tasks, placement.placements, strict=True), key=lambda pair: pair[1].assignment_order
                ):
                    proposal_ids = tuple(task.ordered_proposal_ids)
                    materialized = self.reference_registry.get(self.arm_identity, task.prefix_fingerprint)
                    group_task = build_budget_group_task_v1(
                        round_id=round_budget.round_id,
                        attempt_id=attempt_id,
                        owner_worker_id=assigned.assigned_worker_id,
                        owner_tokens=tuple((owner_tokens[proposal_id] for proposal_id in proposal_ids)),
                        placement_digest=placement.placements[0].placement_digest,
                        prefix_fingerprint=task.prefix_fingerprint,
                        reference_identity_digest=materialized.receipt.reference_identity_digest,
                        warm_state_digest=materialized.warm_state.snapshot_digest,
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
                    budget_futures.append(
                        (
                            group_task,
                            proposal_ids,
                            assigned.assigned_worker_id,
                            workers[assigned.assigned_worker_id].paper_run_budget_group.remote(
                                group_task, [by_id[proposal_id] for proposal_id in proposal_ids]
                            ),
                        )
                    )
                budget_dispatch_seconds = time.perf_counter() - dispatch_started
                budget_rows: list[BudgetExecutionV1] = []
                per_worker_busy: dict[int, float] = defaultdict(float)
                per_worker_eval: dict[int, float] = defaultdict(float)
                per_worker_timing: dict[int, list[Mapping[str, Any] | None]] = defaultdict(list)
                for group_task, proposal_ids, worker_id, future in budget_futures:
                    rows, worker_wall, worker_eval, worker_timing = _timed_worker_rows(
                        ray.get(future), phase="budget", worker_id=worker_id
                    )
                    per_worker_busy[worker_id] += worker_wall
                    per_worker_eval[worker_id] += float(worker_eval or 0.0)
                    if worker_timing is not None:
                        per_worker_timing[worker_id].append(worker_timing)
                    actual_ids = [row.proposal_id for row in rows]
                    if len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != set(proposal_ids):
                        raise ValueError("budget Ray chunk result is missing, duplicate, unknown, or partial")
                    if any((row.worker_id != worker_id for row in rows)):
                        raise ValueError("budget Ray result violates same-owner binding")
                    for row in rows:
                        if row.numerical_failure is not None:
                            from swiftgnas.execution.numerical_failure import normalize_failure_detail
                            from swiftgnas.runtime.method.paper_runtime import _budget_state_handle_digest

                            normalize_failure_detail(row.numerical_failure)
                            if row.pruned or row.state_handle_digest != _budget_state_handle_digest(
                                row.proposal_id, owner_tokens[row.proposal_id], group_task
                            ):
                                raise ValueError("budget Ray numerical failure has invalid state identity or pruning")
                            continue
                        if staged_round:
                            if row.pruned:
                                if row.trained_epochs != round_budget.screen_epoch or set(row.scores_by_epoch) != {
                                    round_budget.screen_epoch
                                }:
                                    raise ValueError("staged-exit Ray pruned row violates the two-level schedule")
                            elif row.trained_epochs != round_budget.target_epoch or set(row.scores_by_epoch) != set(
                                round_budget.eval_depths
                            ):
                                raise ValueError("staged-exit Ray survivor row violates the two-level schedule")
                        elif row.trained_epochs != round_budget.target_epoch:
                            raise ValueError("budget Ray result trained_epochs differs from the request target")
                        if round_budget.score_epoch not in row.scores_by_epoch and (not (staged_round and row.pruned)):
                            raise ValueError("budget Ray result misses the requested score epoch")
                    if staged_round:
                        alive_rows = [row for row in rows if row.numerical_failure is None]
                        late_failures = sum(
                            (
                                bool(row.numerical_failure and row.numerical_failure.get("screen_survivor"))
                                for row in rows
                            )
                        )
                        group_survivor_count = group_task.survivor_count
                        if group_survivor_count is None:
                            raise ValueError("staged-exit Ray group task is missing its resolved survivor count")
                        expected_survivors = min(group_survivor_count, len(alive_rows) + late_failures) - late_failures
                        if sum((not row.pruned for row in alive_rows)) != expected_survivors:
                            raise ValueError("staged-exit Ray group survivor count differs from the request q")
                    budget_rows.extend(rows)
                if len(budget_rows) != len(by_id) or {row.proposal_id for row in budget_rows} != set(by_id):
                    raise ValueError("runtime-budget Ray result vector is incomplete")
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
                    "schema_version": 1,
                    **plan_metadata,
                    "placement_plan": _placement_plan_payload(placement),
                    "pre_mutation_certification": pre_mutation,
                    "reference_alignment": reference_alignment,
                    "mutation_boundary_sequence": _event_sequence_artifact(events),
                    "executor": "arch_proxy_ray_typed_v1",
                    "fidelity_mode": self.fidelity_mode,
                    "budget_count": len(ordered_budget),
                    "budget_round": budget_round_payload,
                    "budget_task_digests": [item[0].task_digest for item in budget_futures],
                    "worker_count": self.backend._num_workers,
                    "effective_worker_count": placement.effective_worker_count,
                    "idle_worker_reasons": dict(placement.idle_worker_reasons),
                    "chunk_count": len(placement.tasks),
                    "candidate_migration_count": _candidate_migration_count(owner_tokens, (), ()),
                    "attempt_setup_seconds": attempt_setup_seconds,
                    "attempt_setup_subspans": attempt_setup_subspans,
                    "reference_replica_hydrated_count": reference_replica_hydrated,
                    "budget_dispatch_seconds": budget_dispatch_seconds,
                    "budget_inclusive_seconds": time.perf_counter() - budget_started,
                    "budget_per_worker_busy_seconds": {
                        worker_id: per_worker_busy.get(worker_id, 0.0) for worker_id in range(self.backend._num_workers)
                    },
                    "budget_worker_busy_max_seconds": max(per_worker_busy.values(), default=0.0),
                    "budget_per_worker_eval_seconds": {
                        worker_id: per_worker_eval.get(worker_id, 0.0) for worker_id in range(self.backend._num_workers)
                    },
                    "search_non_eval_wall_seconds": max(
                        (busy - per_worker_eval[worker_id] for worker_id, busy in per_worker_busy.items()), default=0.0
                    ),
                    "search_total_busy_max_seconds": max(per_worker_busy.values(), default=0.0),
                    "fallback_count": 0,
                    "complete": True,
                }
                budget_eval_timing = build_eval_timing_by_worker(
                    {
                        worker_id: combine_eval_timing_observations(per_worker_timing.get(worker_id, ()))
                        for worker_id in sorted(per_worker_timing)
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
            if self.fidelity_mode == "direct_frozen_coexec_3_v1":
                events.append({"sequence": len(events), "event": "direct3_mutation_start"})
                direct_started = time.perf_counter()
                dispatch_started = time.perf_counter()
                direct_futures = []
                for task, assigned in sorted(
                    zip(placement.tasks, placement.placements, strict=True), key=lambda pair: pair[1].assignment_order
                ):
                    proposal_ids = tuple(task.ordered_proposal_ids)
                    direct_futures.append(
                        (
                            proposal_ids,
                            assigned.assigned_worker_id,
                            workers[assigned.assigned_worker_id].paper_run_direct_chunk.remote(
                                [by_id[proposal_id] for proposal_id in proposal_ids],
                                {proposal_id: expected_owner_claims[proposal_id] for proposal_id in proposal_ids},
                            ),
                        )
                    )
                dispatch_seconds = time.perf_counter() - dispatch_started
                phase_b = []
                per_worker_busy: dict[int, float] = defaultdict(float)
                for proposal_ids, worker_id, future in direct_futures:
                    rows, worker_wall, _direct_eval, _direct_timing = _timed_worker_rows(
                        ray.get(future), phase="direct3", worker_id=worker_id
                    )
                    per_worker_busy[worker_id] += worker_wall
                    actual = [row.proposal_id for row in rows]
                    if len(actual) != len(set(actual)) or set(actual) != set(proposal_ids):
                        raise ValueError("direct3 Ray chunk result is missing, duplicate, unknown, or partial")
                    if any((row.worker_id != worker_id for row in rows)):
                        raise ValueError("direct3 Ray result violates same-owner binding")
                    phase_b.extend(rows)
                if len(phase_b) != len(by_id) or {row.proposal_id for row in phase_b} != set(by_id):
                    raise ValueError("direct3 Ray result vector is incomplete")
                ordered_phase_b = tuple(sorted(phase_b, key=lambda item: item.proposal_id))
                _telem_fidelity_vector_started = time.perf_counter()
                fidelity_vector = _fidelity_result_vector(
                    ordered_phase_b, fidelity_mode=self.fidelity_mode, required=True
                )
                _mark("telem_fidelity_vector_seconds", _telem_fidelity_vector_started)
                _telem_complete_vector_started = time.perf_counter()
                complete_vector = _execution_vector_artifact(
                    proposals=proposals, phase_a=(), phase_b=ordered_phase_b, survivor_ids=tuple(by_id)
                )
                _mark("telem_complete_vector_seconds", _telem_complete_vector_started)
                _telem_fidelity_alignment_started = time.perf_counter()
                fidelity_alignment = _fidelity_alignment_artifact(
                    proposals=proposals,
                    phase_a=(),
                    phase_b=ordered_phase_b,
                    reference_alignment=reference_alignment,
                    fidelity_mode=self.fidelity_mode,
                    trace_digest_mode=self.fidelity_alignment_trace_digest_mode,
                )
                _mark("telem_fidelity_alignment_seconds", _telem_fidelity_alignment_started)
                _telem_payloads_started = time.perf_counter()
                telemetry = {
                    "schema_version": 1,
                    **plan_metadata,
                    "placement_plan": _placement_plan_payload(placement),
                    "placement_execution_interpretation": _placement_execution_interpretation(
                        placement, fidelity_mode=self.fidelity_mode
                    ),
                    "pre_mutation_certification": pre_mutation,
                    "reference_alignment": reference_alignment,
                    "mutation_boundary_sequence": _event_sequence_artifact(events),
                    "executor": "arch_proxy_ray_typed_v1",
                    "fidelity_mode": self.fidelity_mode,
                    "fidelity_result_vector": fidelity_vector,
                    "fidelity_evidence_complete": all((bool(item) for item in fidelity_vector)),
                    "fidelity_alignment": fidelity_alignment,
                    "complete_vector_certification": complete_vector,
                    "worker_count": self.backend._num_workers,
                    "phase_a_count": 0,
                    "phase_b_count": len(phase_b),
                    "pruned_count": 0,
                    "chunk_count": len(direct_futures),
                    "c3_called": False,
                    "state_store_used": False,
                    "phase_b_tasks": [],
                    "candidate_migration_count": _candidate_migration_count(owner_tokens, (), ordered_phase_b),
                    "attempt_setup_seconds": attempt_setup_seconds,
                    "attempt_setup_subspans": attempt_setup_subspans,
                    "reference_replica_hydrated_count": reference_replica_hydrated,
                    "phase_b_dispatch_seconds": dispatch_seconds,
                    "phase_b_inclusive_seconds": time.perf_counter() - direct_started,
                    "phase_b_per_worker_busy_seconds": {
                        worker_id: per_worker_busy.get(worker_id, 0.0) for worker_id in range(self.backend._num_workers)
                    },
                    "phase_b_worker_busy_max_seconds": max(per_worker_busy.values(), default=0.0),
                    "fallback_count": 0,
                    "complete": True,
                }
                _mark("telem_payloads_seconds", _telem_payloads_started)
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
            phase_a_dispatch_started = time.perf_counter()
            futures = []
            for task, assigned in sorted(
                zip(placement.tasks, placement.placements, strict=True), key=lambda pair: pair[1].assignment_order
            ):
                task_proposals = [by_id[proposal_id] for proposal_id in task.ordered_proposal_ids]
                claims = {proposal_id: expected_owner_claims[proposal_id] for proposal_id in task.ordered_proposal_ids}
                future = workers[assigned.assigned_worker_id].paper_phase_a_chunk.remote(
                    task, assigned, task_proposals, claims
                )
                futures.append((task, assigned, future))
            phase_a_dispatch_seconds = time.perf_counter() - phase_a_dispatch_started
            phase_a: list[Any] = []
            phase_a_per_worker_busy: dict[int, float] = defaultdict(float)
            phase_a_per_worker_eval: dict[int, float] = defaultdict(float)
            phase_a_per_worker_timing: dict[int, list[Mapping[str, Any] | None]] = defaultdict(list)
            phase_a_task_wall_vector: list[dict[str, Any]] = []
            for collection_order, (task, assigned, future) in enumerate(futures):
                worker_id = assigned.assigned_worker_id
                rows, worker_wall, worker_eval, worker_timing = _timed_worker_rows(
                    ray.get(future), phase="phase_a", worker_id=worker_id
                )
                phase_a_per_worker_busy[worker_id] += worker_wall
                phase_a_per_worker_eval[worker_id] += worker_eval
                if worker_timing is not None:
                    phase_a_per_worker_timing[worker_id].append(worker_timing)
                phase_a_task_wall_vector.append(
                    {
                        "task_digest": task.task_digest,
                        "worker_id": worker_id,
                        "proposal_ids": list(task.ordered_proposal_ids),
                        "dispatch_order": int(assigned.assignment_order),
                        "collection_order": collection_order,
                        "wall_seconds": worker_wall,
                        "eval_seconds": worker_eval,
                        "non_eval_seconds": max(0.0, worker_wall - worker_eval),
                    }
                )
                actual = [row.proposal_id for row in rows]
                if len(actual) != len(set(actual)) or set(actual) != set(task.ordered_proposal_ids):
                    raise ValueError("Phase-A Ray chunk result is missing, duplicate, or unknown")
                if any(
                    (
                        row.worker_id != assigned.assigned_worker_id
                        or row.task_digest != task.task_digest
                        or row.placement_digest != assigned.placement_digest
                        for row in rows
                    )
                ):
                    raise ValueError("Phase-A Ray result identity mismatch")
                phase_a.extend(rows)
            phase_a_by_id = {item.proposal_id: item for item in phase_a}
            if len(phase_a_by_id) != len(phase_a) or set(phase_a_by_id) != set(by_id):
                raise ValueError("Phase-A Ray result vector is incomplete")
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
            planned = Counter((str(item.runtime_prefix_fingerprint) for item in proposals))
            _mark("mid_planned_counts_seconds", _mid_started)
            c3_started = time.perf_counter()
            decision = self.c3.decide(
                [item.observation() for item in phase_a],
                expected_proposal_ids=tuple(by_id),
                planned_count_by_prefix=planned,
            )
            c3_artifact = self.c3.last_artifact
            if c3_artifact is not None and c3_artifact.get("publication_status") == "published":
                events.append(
                    {
                        "sequence": len(events),
                        "event": "c3_artifact_published",
                        "artifact_digest": c3_artifact["artifact_digest"],
                    }
                )
            c3_decision_seconds = time.perf_counter() - c3_started
            _mid_post_c3_started = time.perf_counter()
            decisions = {item.proposal_id: item for item in decision.decisions}
            if set(decisions) != set(by_id):
                raise ValueError("C3 decision is not a complete proposal vector")
            _mark("mid_post_c3_seconds", _mid_post_c3_started)
            phase_b_started = time.perf_counter()
            phase_b_dispatch_started = time.perf_counter()
            phase_b_futures = []
            prune_descriptors = []
            survivors: dict[tuple[int, str], list[str]] = defaultdict(list)
            for proposal_id in sorted(by_id):
                phase_a_row = phase_a_by_id[proposal_id]
                token = owner_tokens[proposal_id]
                worker = workers[token.worker_id]
                if decisions[proposal_id].keep:
                    survivors[token.worker_id, phase_a_row.prefix_fingerprint].append(proposal_id)
                else:
                    prune_descriptors.append((proposal_id, token.worker_id, worker, phase_a_row.state_handle_digest))
            phase_b_tasks = []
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
            prune_futures = []
            if prune_descriptors:
                events.append({"sequence": len(events), "event": "pruned_state_cleanup_start"})
                prune_futures.extend(
                    (
                        (proposal_id, worker_id, worker.paper_prune.remote(proposal_id, state_handle_digest))
                        for proposal_id, worker_id, worker, state_handle_digest in prune_descriptors
                    )
                )
            events.append({"sequence": len(events), "event": "phase_b_mutation_start"})
            if self.fidelity_mode == "sequential_full_1_plus_2_v1":
                for task in phase_b_tasks:
                    if len(task.ordered_proposal_ids) != 1:
                        raise ValueError("sequential Ray Phase-B requires singleton tasks")
                    proposal_id = task.ordered_proposal_ids[0]
                    owner_token = task.owner_tokens[0]
                    phase_b_futures.append(
                        (
                            task,
                            workers[task.owner_worker_id].paper_continue_phase_b.remote(
                                proposal_id,
                                task.ordered_state_handle_digests[0],
                                {
                                    "round_id": owner_token.round_id,
                                    "attempt_id": owner_token.attempt_id,
                                    "proposal_id": owner_token.proposal_id,
                                    "assigned_worker_id": owner_token.worker_id,
                                    "placement_digest": owner_token.placement_digest,
                                },
                            ),
                        )
                    )
            else:
                phase_b_futures.extend(
                    (
                        (task, workers[task.owner_worker_id].paper_continue_phase_b_group.remote(task))
                        for task in phase_b_tasks
                    )
                )
            phase_b_dispatch_seconds = time.perf_counter() - phase_b_dispatch_started
            phase_b_per_worker_busy: dict[int, float] = defaultdict(float)
            phase_b_per_worker_eval: dict[int, float] = defaultdict(float)
            phase_b_per_worker_timing: dict[int, list[Mapping[str, Any] | None]] = defaultdict(list)
            phase_b_task_wall_vector: list[dict[str, Any]] = []
            for proposal_id, worker_id, future in prune_futures:
                rows, worker_wall, _prune_eval, _prune_timing = _timed_worker_rows(
                    ray.get(future), phase="prune", worker_id=worker_id
                )
                if rows:
                    raise ValueError(f"paper prune result for {proposal_id!r} must not contain rows")
                phase_b_per_worker_busy[worker_id] += worker_wall
            phase_b = []
            for collection_order, (task, future) in enumerate(phase_b_futures):
                rows, worker_wall, worker_eval, worker_timing = _timed_worker_rows(
                    ray.get(future), phase="phase_b", worker_id=task.owner_worker_id
                )
                phase_b_per_worker_busy[task.owner_worker_id] += worker_wall
                phase_b_per_worker_eval[task.owner_worker_id] += worker_eval
                if worker_timing is not None:
                    phase_b_per_worker_timing[task.owner_worker_id].append(worker_timing)
                phase_b_task_wall_vector.append(
                    {
                        "task_digest": task.task_digest,
                        "worker_id": task.owner_worker_id,
                        "proposal_ids": list(task.ordered_proposal_ids),
                        "dispatch_order": collection_order,
                        "collection_order": collection_order,
                        "wall_seconds": worker_wall,
                        "eval_seconds": worker_eval,
                        "non_eval_seconds": max(0.0, worker_wall - worker_eval),
                    }
                )
                actual = [row.proposal_id for row in rows]
                if len(actual) != len(set(actual)) or set(actual) != set(task.ordered_proposal_ids):
                    raise ValueError("Phase-B grouped Ray result is missing, duplicate, unknown, or partial")
                for row in rows:
                    if row.worker_id != task.owner_worker_id:
                        raise ValueError("Phase-B grouped Ray result violates same-owner binding")
                    expected_index = task.ordered_proposal_ids.index(row.proposal_id)
                    if row.state_handle_digest != task.ordered_state_handle_digests[expected_index]:
                        raise ValueError("Phase-B grouped Ray state handle mismatch")
                phase_b.extend(rows)
            if {item.proposal_id for item in phase_b} != set(decision.kept_proposal_ids):
                raise ValueError("Phase-B Ray result vector is incomplete")
            if self.fidelity_mode != "sequential_full_1_plus_2_v1":
                cleanup_futures = [
                    (task.owner_worker_id, workers[task.owner_worker_id].paper_cleanup_phase_b.remote(task))
                    for task in phase_b_tasks
                ]
                for worker_id, future in cleanup_futures:
                    rows, worker_wall, _cleanup_eval, _cleanup_timing = _timed_worker_rows(
                        ray.get(future), phase="phase_b_cleanup", worker_id=worker_id
                    )
                    if rows:
                        raise ValueError("Phase-B cleanup result must not contain rows")
                    phase_b_per_worker_busy[worker_id] += worker_wall
            phase_b_inclusive_seconds = time.perf_counter() - phase_b_started
            per_worker = Counter((item.worker_id for item in phase_a))
            ordered_phase_a = tuple(sorted(phase_a, key=lambda item: item.proposal_id))
            ordered_phase_b = tuple(sorted(phase_b, key=lambda item: item.proposal_id))
            _telem_fidelity_vector_started = time.perf_counter()
            fidelity_vector = _fidelity_result_vector(ordered_phase_b, fidelity_mode=self.fidelity_mode, required=True)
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
                "schema_version": 1,
                **plan_metadata,
                "placement_plan": _placement_plan_payload(placement),
                "placement_execution_interpretation": _placement_execution_interpretation(
                    placement, fidelity_mode=self.fidelity_mode
                ),
                "pre_mutation_certification": pre_mutation,
                "reference_alignment": reference_alignment,
                "mutation_boundary_sequence": _event_sequence_artifact(events),
                "executor": "arch_proxy_ray_typed_v1",
                "fidelity_mode": self.fidelity_mode,
                "fidelity_result_vector": fidelity_vector,
                "fidelity_evidence_complete": all((bool(item) for item in fidelity_vector)),
                "fidelity_alignment": fidelity_alignment,
                "complete_vector_certification": complete_vector,
                "worker_count": self.backend._num_workers,
                "effective_worker_count": placement.effective_worker_count,
                "idle_worker_reasons": dict(placement.idle_worker_reasons),
                "phase_a_count": len(phase_a),
                "phase_b_count": len(phase_b),
                "pruned_count": len(phase_a) - len(phase_b),
                "per_worker_phase_a_count": {
                    worker_id: per_worker.get(worker_id, 0) for worker_id in range(self.backend._num_workers)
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
                "attempt_setup_subspans": attempt_setup_subspans,
                "reference_replica_hydrated_count": reference_replica_hydrated,
                "phase_a_dispatch_seconds": phase_a_dispatch_seconds,
                "phase_a_inclusive_seconds": phase_a_inclusive_seconds,
                "phase_a_per_worker_busy_seconds": {
                    worker_id: phase_a_per_worker_busy.get(worker_id, 0.0)
                    for worker_id in range(self.backend._num_workers)
                },
                "phase_a_task_wall_vector": phase_a_task_wall_vector,
                "phase_a_worker_busy_max_seconds": max(phase_a_per_worker_busy.values(), default=0.0),
                "c3_decision_seconds": c3_decision_seconds,
                "phase_b_dispatch_seconds": phase_b_dispatch_seconds,
                "phase_b_inclusive_seconds": phase_b_inclusive_seconds,
                "phase_b_per_worker_busy_seconds": {
                    worker_id: phase_b_per_worker_busy.get(worker_id, 0.0)
                    for worker_id in range(self.backend._num_workers)
                },
                "phase_b_task_wall_vector": phase_b_task_wall_vector,
                "phase_b_worker_busy_max_seconds": max(phase_b_per_worker_busy.values(), default=0.0),
                "search_non_eval_wall_seconds": max(
                    (
                        phase_a_per_worker_busy.get(w, 0.0)
                        + phase_b_per_worker_busy.get(w, 0.0)
                        - phase_a_per_worker_eval.get(w, 0.0)
                        - phase_b_per_worker_eval.get(w, 0.0)
                        for w in set(phase_a_per_worker_busy) | set(phase_b_per_worker_busy)
                    ),
                    default=0.0,
                ),
                "search_total_busy_max_seconds": max(
                    (
                        phase_a_per_worker_busy.get(w, 0.0) + phase_b_per_worker_busy.get(w, 0.0)
                        for w in set(phase_a_per_worker_busy) | set(phase_b_per_worker_busy)
                    ),
                    default=0.0,
                ),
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
            ray.get([worker.paper_close_attempt.remote() for worker in workers])
            if telemetry is not None:
                telemetry["attempt_cleanup_seconds"] = time.perf_counter() - cleanup_started

    def close(self) -> None:
        self.reference_registry.close()
        if self.owns_backend:
            self.backend.shutdown()


def _driver_cuda_cleanup() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        logger.debug("ArchProxyBackend: driver CUDA cleanup skipped", exc_info=True)


def _wait_foreign_gpu_compute_clear(*, timeout_seconds: float, poll_interval_seconds: float) -> None:
    import os

    deadline = time.perf_counter() + float(timeout_seconds)
    self_pid = os.getpid()
    while True:
        foreign = _foreign_gpu_compute_pids(self_pid=self_pid)
        if foreign is None:
            return
        if not foreign:
            return
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            logger.warning(
                "ArchProxyBackend.shutdown: GPU compute still held by pids=%s after %.1fs; proceeding (final_retrain may OOM)",
                sorted(foreign),
                timeout_seconds,
            )
            return
        time.sleep(min(poll_interval_seconds, remaining))


def _foreign_gpu_compute_pids(*, self_pid: int) -> set[int] | None:
    import subprocess

    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    pids: set[int] = set()
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if not line or line.upper() == "N/A":
            continue
        try:
            pid = int(line.split()[0])
        except ValueError:
            continue
        if pid != self_pid:
            pids.add(pid)
    return pids


__all__ = ["ArchProxyBackend", "ArchProxyPaperExecutorV1", "ArchProxyWorker", "ArchProxyWorkerCore"]
