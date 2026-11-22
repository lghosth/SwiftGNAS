from __future__ import annotations
import logging
import os
import socket
import subprocess
import time
from typing import TYPE_CHECKING, Any
import ray
import torch
from swiftgnas.execution.eval_streaming import (
    evaluation_streaming_kwargs,
    streaming_inference_receipt,
    training_streaming_kwargs,
    validate_training_streaming,
)
from swiftgnas.execution.trainers.kernels import train_standalone

if TYPE_CHECKING:
    from swiftgnas.runtime.pipeline.record import EvalRecord
    from swiftgnas.ir.registry import RegistryData
logger = logging.getLogger(__name__)


def _torch_runtime_contract() -> dict[str, Any]:
    return {
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "torch_num_threads": int(torch.get_num_threads()),
    }


class ArchProxyWorkerCore:
    def __init__(
        self,
        worker_id: int,
        dataset: Any,
        registry: RegistryData,
        config_snapshot: dict[str, Any],
        device: str = "cuda:0",
    ) -> None:
        streaming = validate_training_streaming(
            config_snapshot.get("eval_streaming"), config_snapshot.get("eval_device")
        )
        if streaming is not None and (
            config_snapshot.get("group_shared_validation", False)
            or config_snapshot.get("final_intra_gpu_mode", "serial") not in {"serial", "small_group_v1"}
        ):
            raise ValueError("unsupported streaming actor snapshot")
        self.worker_id = worker_id
        self.device = device
        from swiftgnas.execution.runtime.canonical_reference import (
            enable_execution_determinism_v1,
            normalize_execution_determinism_mode,
        )

        snapshot_mode = config_snapshot.get("execution_determinism_mode")
        legacy_paper_determinism = bool(config_snapshot.get("paper_determinism", False))
        if snapshot_mode is not None:
            self._execution_determinism_mode = normalize_execution_determinism_mode(snapshot_mode)
        elif legacy_paper_determinism:
            self._execution_determinism_mode = "paper_v1"
        else:
            self._execution_determinism_mode = None
        self._paper_determinism_requested = self._execution_determinism_mode == "paper_v1"
        if self._execution_determinism_mode is not None:
            enable_execution_determinism_v1(self._execution_determinism_mode)
        self._standalone_runtime_contract = _torch_runtime_contract()
        if isinstance(dataset, ray.ObjectRef):
            dataset = ray.get(dataset)
        self.dataset = dataset.to(device) if hasattr(dataset, "to") else dataset
        if registry is None:
            from swiftgnas.ir.registry import load_registry

            registry = load_registry()
        self._registry = registry
        from swiftgnas.execution.runtime.domains import ensure_domain_registered

        domain = getattr(self.dataset, "domain", "gnn")
        ensure_domain_registered(domain)
        self._config_snapshot = dict(config_snapshot)
        self._torch_seed_base = int(config_snapshot.get("torch_seed", 3000))
        self._inflight_model: Any = None
        self._paper_worker: Any = None
        self._retained_final_champion: dict[str, Any] | None = None
        self._reference_replica_cache: dict[str, tuple[Any, str]] = {}

    def gpu_execution_identity(self) -> dict[str, Any]:
        if not torch.cuda.is_available():
            raise RuntimeError("GPU execution identity requires CUDA")
        device_index = int(torch.cuda.current_device())
        properties = torch.cuda.get_device_properties(device_index)
        raw_uuid = getattr(properties, "uuid", None)
        if raw_uuid is None:
            raise RuntimeError("CUDA device properties do not expose a UUID")
        uuid = raw_uuid.decode("ascii") if isinstance(raw_uuid, bytes) else str(raw_uuid)
        uuid = uuid.strip()
        if not uuid.startswith("GPU-"):
            uuid = f"GPU-{uuid}"
        completed = subprocess.run(
            ["nvidia-smi", f"--id={uuid}", "--query-gpu=uuid,pci.bus_id,name", "--format=csv,noheader,nounits"],
            check=False,
            capture_output=True,
            text=True,
        )
        rows = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        if completed.returncode != 0 or len(rows) != 1:
            raise RuntimeError("cannot resolve the actor CUDA UUID through nvidia-smi")
        parts = [part.strip() for part in rows[0].split(",", 2)]
        if len(parts) != 3 or parts[0] != uuid:
            raise RuntimeError("actor CUDA UUID inventory response is invalid")
        return {
            "worker_id": self.worker_id,
            "hostname": socket.gethostname(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cuda_device_index": device_index,
            "uuid": parts[0],
            "pci_bus_id": parts[1],
            "name": parts[2],
        }

    def gpu_binding_identity(self) -> dict[str, Any] | None:
        if not torch.cuda.is_available():
            return None
        return self.gpu_execution_identity()

    def install_worker_runtime_hook(self, hook: Any) -> dict[str, Any]:
        if not callable(hook):
            raise TypeError("worker runtime hook must be callable")
        hook()
        return {
            "worker_id": self.worker_id,
            "pid": os.getpid(),
            "installed": True,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }

    def train_standalone_batch(
        self, records_with_seeds: list[tuple[EvalRecord, int, int]]
    ) -> dict[int, dict[str, Any]]:
        cfg = self._config_snapshot
        if cfg.get("eval_streaming") is not None:
            raise ValueError("eval_streaming is unsupported in the legacy standalone batch path")
        results: dict[int, dict[str, Any]] = {}
        for record, model_seed, neighbor_seed in records_with_seeds:
            t0 = time.perf_counter()
            model: Any = None
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            try:
                model = self._build_model(record, [], model_seed=int(model_seed))
                self._inflight_model = model
                from swiftgnas.execution.trainers.eval_timing import eval_timer

                _bet = eval_timer()
                _bet.__enter__()
                try:
                    val_acc, test_acc = train_standalone(
                        model,
                        self.dataset,
                        num_epochs=int(cfg.get("num_epochs", 50)),
                        lr=float(cfg.get("lr", 0.01)),
                        weight_decay=float(cfg.get("weight_decay", 0.0005)),
                        batch_size=cfg.get("batch_size"),
                        fan_out=cfg.get("fan_out"),
                        seed=int(neighbor_seed),
                        device=self.device,
                        evaluation_roles=str(cfg.get("evaluation_roles", "val_and_test")),
                    )
                finally:
                    _bet.__exit__(None, None, None)
                peak = self._peak_memory_bytes()
                results[record.idx] = {
                    "val": float(val_acc),
                    "test": None if test_acc is None else float(test_acc),
                    "status": "ok",
                    "wall_seconds": round(time.perf_counter() - t0, 3),
                    "eval_seconds": round(_bet.seconds, 3),
                    "peak_memory_bytes": peak,
                }
                if self._execution_determinism_mode is not None:
                    results[record.idx]["runtime_contract"] = dict(self._standalone_runtime_contract)
            except torch.cuda.OutOfMemoryError:
                peak = self._peak_memory_bytes()
                results[record.idx] = {
                    "status": "oom",
                    "wall_seconds": round(time.perf_counter() - t0, 3),
                    "peak_memory_bytes": peak,
                }
                logger.warning(
                    "worker %s: candidate idx=%s OOM during standalone baseline",
                    self.worker_id,
                    getattr(record, "idx", "?"),
                )
            finally:
                self._inflight_model = None
                if model is not None:
                    del model
                self._clear_cuda_cache()
        return results

    def paper_system_warmup(self, record: Any, config: dict[str, Any]) -> dict[str, Any]:
        from swiftgnas.execution.runtime.system_warmup import (
            run_fullbatch_system_warmup_v1,
            run_minibatch_system_warmup_v1,
        )
        from swiftgnas.ir.identity import structure_fingerprint

        batch_size = config.get("batch_size")
        fan_out = config.get("fan_out")
        is_minibatch = batch_size is not None and fan_out is not None
        replica_before = {
            key: (value[0].snapshot_digest, value[1]) for key, value in self._reference_replica_cache.items()
        }
        paper_worker_before = self._paper_worker
        seed_offset = getattr(record, "seed_offset", None)
        if seed_offset is not None:
            raise ValueError("actor warmup requires a record without seed_offset")
        offset = int(record.idx)
        model_seed = int(config["torch_seed"]) + offset
        common_kwargs = dict(
            worker_id=self.worker_id,
            record_idx=int(record.idx),
            candidate_digest=structure_fingerprint(record.candidate.proposal.dag),
            model_seed=model_seed,
            model_factory=lambda: self._build_model(record, list(record.prefix_node_ids)),
            dataset=self.dataset,
            device=self.device,
            lr=float(config["lr"]),
            weight_decay=float(config["weight_decay"]),
            execution_determinism_mode=str(config["execution_determinism_mode"]),
        )
        if is_minibatch:
            receipt = run_minibatch_system_warmup_v1(**common_kwargs, batch_size=int(batch_size), fan_out=fan_out)
        else:
            receipt = run_fullbatch_system_warmup_v1(**common_kwargs)
        replica_after = {
            key: (value[0].snapshot_digest, value[1]) for key, value in self._reference_replica_cache.items()
        }
        if replica_after != replica_before:
            raise RuntimeError("paper system warmup mutated the actor reference-replica cache")
        if self._paper_worker is not paper_worker_before:
            raise RuntimeError("paper system warmup mutated the formal paper worker")
        return receipt.to_dict()

    def paper_begin_attempt(self, attempt_id: str, config: dict[str, Any]) -> None:
        from types import SimpleNamespace
        from swiftgnas.execution.runtime.canonical_reference import (
            normalize_execution_determinism_mode,
            train_canonical_reference_v1,
        )
        from swiftgnas.execution.trainers.stateful_frozen import StatefulFrozenConfigV1
        from swiftgnas.runtime.method.paper_runtime import LocalStatefulPaperWorkerV1

        attempt_mode = normalize_execution_determinism_mode(config.get("execution_determinism_mode"))
        actor_mode = self._execution_determinism_mode or "throughput_v1"
        if attempt_mode != actor_mode:
            raise RuntimeError(
                f"paper_begin_attempt execution determinism mode mismatch: actor={actor_mode!r} attempt={attempt_mode!r}"
            )

        def model_factory(proposal: Any) -> Any:
            candidate = proposal.candidate
            record = SimpleNamespace(
                idx=int(proposal.planned_slot), candidate=candidate, prefix_node_ids=tuple(candidate.prefix.node_ids)
            )
            return self._build_model(
                record, list(candidate.prefix.node_ids), model_seed=int(proposal.model_seed), model_seed_is_base=True
            )

        def warm_state_factory(prefix: str, proposals: list[Any], request: Any) -> Any:
            anchor = proposals[0]
            if str(anchor.runtime_prefix_fingerprint) != prefix:
                raise ValueError("paper reference prefix identity mismatch")
            candidate = anchor.candidate
            reference_record = SimpleNamespace(
                idx=0, candidate=candidate, prefix_node_ids=tuple(candidate.prefix.node_ids)
            )
            ref_model = self._build_model(
                reference_record,
                list(candidate.prefix.node_ids),
                model_seed=int(request.reference_identity.initialization_seed),
                model_seed_is_base=True,
            )
            return train_canonical_reference_v1(
                request=request,
                model=ref_model,
                dataset=self.dataset,
                prefix_node_ids=tuple(anchor.candidate.prefix.node_ids),
                device=self.device,
            )

        self._paper_worker = LocalStatefulPaperWorkerV1(
            worker_id=self.worker_id,
            dataset=self.dataset,
            model_factory=model_factory,
            warm_state_factory=warm_state_factory,
            config=StatefulFrozenConfigV1(
                lr=float(config["lr"]),
                weight_decay=float(config["weight_decay"]),
                batch_size=config.get("batch_size"),
                fan_out=None if config.get("fan_out") is None else tuple(config["fan_out"]),
                device=self.device,
                eval_device=config.get("eval_device"),
                **training_streaming_kwargs(config.get("eval_streaming")),
                group_shared_validation=bool(config.get("group_shared_validation", False)),
                execution_determinism_mode=actor_mode,
                per_layer_trim=config.get("per_layer_trim", "off"),
            ),
            fidelity_mode=str(config["fidelity_mode"]),
            numerical_failure_protocol=config.get("numerical_failure_protocol"),
            run_telemetry_v1=config.get("run_telemetry_v1", False),
            run_telemetry_journal_dir=config.get("run_telemetry_journal_dir"),
            timing_profile=config.get("timing_profile"),
        )
        self._paper_worker.begin_attempt(attempt_id)

    def paper_materialize_reference(self, request: Any, anchor_proposal: Any) -> Any:
        if self._paper_worker is None:
            raise RuntimeError("paper_begin_attempt must precede reference materialization")
        return self._paper_worker.materialize_reference(request, anchor_proposal)

    def _replica_cache(self) -> dict[str, tuple[Any, str]]:
        cache = getattr(self, "_reference_replica_cache", None)
        if cache is None:
            cache = {}
            self._reference_replica_cache = cache
        return cache

    def paper_install_reference(self, materialized: Any) -> str:
        if self._paper_worker is None:
            raise RuntimeError("paper_begin_attempt must precede reference installation")
        installed_digest = self._paper_worker.install_reference(materialized)
        warm = materialized.warm_state
        cache = self._replica_cache()
        cached = cache.get(warm.prefix_identity)
        if cached is None or cached[0].snapshot_digest != warm.snapshot_digest:
            cache[warm.prefix_identity] = (warm.replica(), materialized.receipt.reference_identity_digest)
        return installed_digest

    def paper_hydrate_reference(self, prefix_identity: str, expected_snapshot_digest: str) -> str:
        if self._paper_worker is None:
            raise RuntimeError("paper_begin_attempt must precede reference hydration")
        cached = self._replica_cache().get(str(prefix_identity))
        if cached is None:
            raise RuntimeError(f"reference replica cache miss for prefix {prefix_identity!r}")
        pristine, reference_identity_digest = cached
        if pristine.snapshot_digest != str(expected_snapshot_digest):
            raise RuntimeError(
                f"reference replica cache digest mismatch for prefix {prefix_identity!r}: cached={pristine.snapshot_digest!r} expected={expected_snapshot_digest!r}"
            )
        return self._paper_worker.install_cached_reference_replica(
            pristine, reference_identity_digest=reference_identity_digest
        )

    def paper_phase_a_chunk(
        self, task: Any, placement: Any, proposals: list[Any], owner_claims: dict[str, dict[str, Any]]
    ) -> Any:
        if self._paper_worker is None:
            raise RuntimeError("paper_begin_attempt must precede Phase A")
        from swiftgnas.runtime.method.paper_runtime import TimedWorkerBatchV1
        from swiftgnas.plan.prefix_chunk_planner import CandidateOwnerTokenV1

        tokens = {
            proposal_id: CandidateOwnerTokenV1(
                round_id=int(claim["round_id"]),
                attempt_id=str(claim["attempt_id"]),
                proposal_id=str(claim["proposal_id"]),
                worker_id=int(claim["assigned_worker_id"]),
                placement_digest=str(claim["placement_digest"]),
            )
            for proposal_id, claim in owner_claims.items()
        }
        from swiftgnas.execution.trainers.eval_timing import eval_timer

        started = time.perf_counter()
        _et = eval_timer()
        _et.__enter__()
        try:
            rows = tuple(self._paper_worker.run_phase_a_chunk(task, placement, proposals, tokens))
        finally:
            _et.__exit__(None, None, None)
        return TimedWorkerBatchV1(
            phase="phase_a",
            worker_id=self.worker_id,
            rows=rows,
            wall_seconds=time.perf_counter() - started,
            eval_seconds=_et.seconds,
            eval_timing=_et.observation,
        )

    def paper_prune(self, proposal_id: str, state_handle_digest: str) -> Any:
        if self._paper_worker is None:
            raise RuntimeError("paper attempt is not active")
        from swiftgnas.runtime.method.paper_runtime import TimedWorkerBatchV1

        started = time.perf_counter()
        self._paper_worker.prune(proposal_id, state_handle_digest)
        return TimedWorkerBatchV1(
            phase="prune", worker_id=self.worker_id, rows=(), wall_seconds=time.perf_counter() - started
        )

    def paper_continue_phase_b(self, proposal_id: str, state_handle_digest: str, owner_claim: dict[str, Any]) -> Any:
        if self._paper_worker is None:
            raise RuntimeError("paper attempt is not active")
        from swiftgnas.runtime.method.paper_runtime import TimedWorkerBatchV1
        from swiftgnas.plan.prefix_chunk_planner import CandidateOwnerTokenV1

        token = CandidateOwnerTokenV1(
            round_id=int(owner_claim["round_id"]),
            attempt_id=str(owner_claim["attempt_id"]),
            proposal_id=str(owner_claim["proposal_id"]),
            worker_id=int(owner_claim["assigned_worker_id"]),
            placement_digest=str(owner_claim["placement_digest"]),
        )
        from swiftgnas.execution.trainers.eval_timing import eval_timer

        started = time.perf_counter()
        _et = eval_timer()
        _et.__enter__()
        try:
            row = self._paper_worker.continue_phase_b(proposal_id, state_handle_digest, token)
        finally:
            _et.__exit__(None, None, None)
        return TimedWorkerBatchV1(
            phase="phase_b",
            worker_id=self.worker_id,
            rows=(row,),
            wall_seconds=time.perf_counter() - started,
            eval_seconds=_et.seconds,
            eval_timing=_et.observation,
        )

    def paper_continue_phase_b_group(self, task: Any) -> Any:
        if self._paper_worker is None:
            raise RuntimeError("paper attempt is not active")
        from swiftgnas.runtime.method.paper_runtime import PhaseBCoexecTaskV1, TimedWorkerBatchV1

        if not isinstance(task, PhaseBCoexecTaskV1):
            raise TypeError("paper Phase-B requires a typed coexec task")
        from swiftgnas.execution.trainers.eval_timing import eval_timer

        task.verify()
        started = time.perf_counter()
        _et = eval_timer()
        _et.__enter__()
        try:
            rows = tuple(self._paper_worker.continue_phase_b_group(task))
        finally:
            _et.__exit__(None, None, None)
        return TimedWorkerBatchV1(
            phase="phase_b",
            worker_id=self.worker_id,
            rows=rows,
            wall_seconds=time.perf_counter() - started,
            eval_seconds=_et.seconds,
            eval_timing=_et.observation,
        )

    def paper_cleanup_phase_b(self, task: Any) -> Any:
        if self._paper_worker is None:
            raise RuntimeError("paper attempt is not active")
        from swiftgnas.runtime.method.paper_runtime import PhaseBCoexecTaskV1, TimedWorkerBatchV1

        if not isinstance(task, PhaseBCoexecTaskV1):
            raise TypeError("paper Phase-B cleanup requires a typed coexec task")
        task.verify()
        started = time.perf_counter()
        self._paper_worker.cleanup_phase_b(task)
        return TimedWorkerBatchV1(
            phase="phase_b_cleanup", worker_id=self.worker_id, rows=(), wall_seconds=time.perf_counter() - started
        )

    def paper_run_direct_chunk(self, proposals: list[Any], owner_claims: dict[str, dict[str, Any]]) -> Any:
        if self._paper_worker is None:
            raise RuntimeError("paper attempt is not active")
        from swiftgnas.runtime.method.paper_runtime import TimedWorkerBatchV1
        from swiftgnas.plan.prefix_chunk_planner import CandidateOwnerTokenV1

        tokens = {
            proposal_id: CandidateOwnerTokenV1(
                round_id=int(claim["round_id"]),
                attempt_id=str(claim["attempt_id"]),
                proposal_id=str(claim["proposal_id"]),
                worker_id=int(claim["assigned_worker_id"]),
                placement_digest=str(claim["placement_digest"]),
            )
            for proposal_id, claim in owner_claims.items()
        }
        started = time.perf_counter()
        rows = tuple(self._paper_worker.run_direct_chunk(proposals, tokens))
        return TimedWorkerBatchV1(
            phase="direct3", worker_id=self.worker_id, rows=rows, wall_seconds=time.perf_counter() - started
        )

    def paper_run_budget_group(self, task: Any, proposals: list[Any]) -> Any:
        if self._paper_worker is None:
            raise RuntimeError("paper attempt is not active")
        from swiftgnas.execution.trainers.eval_timing import eval_timer
        from swiftgnas.runtime.method.paper_runtime import TimedWorkerBatchV1

        started = time.perf_counter()
        with eval_timer() as timer:
            rows = tuple(self._paper_worker.run_budget_group(task, proposals))
        return TimedWorkerBatchV1(
            phase="budget",
            worker_id=self.worker_id,
            rows=rows,
            wall_seconds=time.perf_counter() - started,
            eval_seconds=timer.seconds,
            eval_timing=timer.observation,
        )

    def paper_close_attempt(self) -> None:
        if self._paper_worker is not None:
            self._paper_worker.close_attempt()
        self._paper_worker = None

    def train_final_independent_batch(self, tasks: list[Any], *, final_seed: int, config: dict[str, Any]) -> Any:
        mode = config.get("final_intra_gpu_mode", "serial")
        if mode == "small_group_v1":
            from swiftgnas.drivers.ray.small_group_final import train_final_small_groups

            return train_final_small_groups(self, tasks, final_seed=final_seed, config=config)
        if mode != "serial":
            raise ValueError("ordinary F actor requires serial or small_group_v1; MPS needs its dedicated backend")
        from types import SimpleNamespace
        from swiftgnas.execution.numerical_failure import (
            CandidateNumericalFailure,
            normalize_failure_detail,
            normalize_numerical_failure_protocol,
        )
        from swiftgnas.runtime.method.paper_runtime import (
            FinalNumericalFailureV1,
            FinalResultV1,
            TimedWorkerBatchV1,
            ValidationOnlyFinalResultV1,
            effective_final_seed_v1,
            final_checkpoint_identity_v1,
        )

        protocol = normalize_numerical_failure_protocol(config.get("numerical_failure_protocol"))
        sealed = bool(config.get("validation_only_seal", False))
        eval_roles = str(config.get("evaluation_roles", "val_and_test"))
        retain_champion_model = sealed and bool(config.get("retain_champion_model", False))
        self._retained_final_champion = None
        started = time.perf_counter()
        results: list[Any] = []
        from swiftgnas.execution.trainers.eval_timing import eval_timer
        from swiftgnas.execution.trainers.run_telemetry import collection_scope

        with eval_timer() as batch_timer:
            for task in tasks:
                effective_seed = effective_final_seed_v1(int(final_seed), task.proposal_id)
                candidate = task.candidate
                record = SimpleNamespace(idx=0, candidate=candidate, prefix_node_ids=tuple(candidate.prefix.node_ids))
                model = self._build_model(record, list(candidate.prefix.node_ids), model_seed=effective_seed)
                try:
                    with collection_scope(
                        config.get("run_telemetry_v1", False),
                        journal_dir=config.get("run_telemetry_journal_dir"),
                        timing_profile=config.get("timing_profile"),
                        instance_ids=[task.proposal_id],
                        scope_id=f"final:{task.proposal_id}",
                        stage="final",
                        worker_id=self.worker_id,
                        device=self.device,
                        fidelity="full",
                    ) as trace:
                        val_acc, test_acc = train_standalone(
                            model,
                            self.dataset,
                            num_epochs=int(config["num_epochs"]),
                            lr=float(config["lr"]),
                            weight_decay=float(config["weight_decay"]),
                            batch_size=config.get("batch_size"),
                            fan_out=config.get("fan_out"),
                            seed=effective_seed,
                            device=self.device,
                            evaluation_roles=eval_roles,
                            eval_device=config.get("eval_device"),
                            **training_streaming_kwargs(config.get("eval_streaming")),
                            **{"run_telemetry": trace} if trace is not None else {},
                        )
                except CandidateNumericalFailure as error:
                    if protocol is None:
                        raise
                    detail = normalize_failure_detail(
                        {**error.detail, "instance": task.proposal_id, "phase": "final", "worker_id": self.worker_id}
                    )
                    results.append(
                        FinalNumericalFailureV1(
                            task.proposal_id,
                            self.worker_id,
                            detail,
                            run_telemetry=trace.for_instance(task.proposal_id) if trace is not None else None,
                        )
                    )
                    del model
                    continue
                checkpoint_identity = final_checkpoint_identity_v1(
                    protocol="validation_only_fresh_v1" if sealed else "independent_fresh_v1",
                    proposal_id=task.proposal_id,
                    effective_seed=effective_seed,
                )
                if sealed:
                    if retain_champion_model:
                        retained = self._retained_final_champion
                        if retained is None or (-float(val_acc), task.proposal_id) < (
                            -float(retained["validation_accuracy"]),
                            str(retained["proposal_id"]),
                        ):
                            self._retained_final_champion = {
                                "proposal_id": task.proposal_id,
                                "checkpoint_identity": checkpoint_identity,
                                "validation_accuracy": float(val_acc),
                                "model": model,
                                **training_streaming_kwargs(config.get("eval_streaming")),
                            }
                    results.append(
                        ValidationOnlyFinalResultV1(
                            proposal_id=task.proposal_id,
                            worker_id=self.worker_id,
                            validation_accuracy=val_acc,
                            checkpoint_identity=checkpoint_identity,
                            run_telemetry=trace.for_instance(task.proposal_id) if trace is not None else None,
                        )
                    )
                else:
                    results.append(
                        FinalResultV1(
                            proposal_id=task.proposal_id,
                            worker_id=self.worker_id,
                            validation_accuracy=val_acc,
                            test_accuracy=test_acc,
                            checkpoint_identity=checkpoint_identity,
                        )
                    )
        return TimedWorkerBatchV1(
            phase="final",
            worker_id=self.worker_id,
            rows=tuple(results),
            wall_seconds=time.perf_counter() - started,
            eval_seconds=batch_timer.seconds,
            eval_timing=batch_timer.observation,
        )

    def evaluate_retained_final_champion(
        self, proposal_id: str, checkpoint_identity: str, eval_device: str | None = None
    ) -> dict[str, Any]:
        from swiftgnas.execution.trainers.eval_timing import eval_timer
        from swiftgnas.execution.trainers.kernels import _eval_val_test

        retained = self._retained_final_champion
        try:
            if retained is None:
                raise RuntimeError("no retained final champion on this worker")
            if retained["proposal_id"] != proposal_id or retained["checkpoint_identity"] != checkpoint_identity:
                raise ValueError("retained final champion identity mismatch")
            with eval_timer() as endpoint_timer:
                val_acc, test_acc = _eval_val_test(
                    retained["model"],
                    self.dataset,
                    evaluation_roles="val_and_test",
                    eval_device=eval_device,
                    **evaluation_streaming_kwargs(retained.get("eval_streaming")),
                )
            if test_acc is None:
                raise RuntimeError("retained final champion did not produce test accuracy")
            row: dict[str, Any] = {
                **streaming_inference_receipt(retained.get("eval_streaming")),
                "schema": "RetainedFinalChampionEvaluationV1",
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
            self._retained_final_champion = None

    def clear_retained_final_champion(self) -> None:
        self._retained_final_champion = None

    def _build_model(
        self,
        record: EvalRecord,
        prefix_node_ids: list[str],
        *,
        model_seed: int | None = None,
        model_seed_is_base: bool = False,
    ) -> Any:
        from swiftgnas.execution.runtime import DAGRuntimeModel

        seed_offset = getattr(record, "seed_offset", None)
        offset = record.idx if seed_offset is None else int(seed_offset)
        if model_seed is None:
            seed = self._torch_seed_base + offset
        elif model_seed_is_base:
            seed = int(model_seed) + offset
        else:
            seed = int(model_seed)
        torch.manual_seed(seed)
        kwargs: dict[str, Any] = dict(
            resolved_dag=record.candidate.proposal.dag,
            registry=self._registry,
            input_shape=self.dataset.input_shape,
            num_classes=self.dataset.num_classes,
        )
        if prefix_node_ids:
            kwargs["prefix_node_ids"] = list(prefix_node_ids)
        return DAGRuntimeModel(**kwargs).to(self.device)

    @staticmethod
    def _peak_memory_bytes() -> int:
        if not torch.cuda.is_available():
            return 0
        return int(torch.cuda.max_memory_allocated())

    def _clear_cuda_cache(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


ArchProxyWorker = ray.remote(ArchProxyWorkerCore)
