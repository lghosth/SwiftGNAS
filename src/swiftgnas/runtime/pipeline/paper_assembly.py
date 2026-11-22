from __future__ import annotations
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any
from swiftgnas.runtime.pipeline.pipeline import StageContext
from swiftgnas.runtime.pipeline.record import CandidateScores, EvalRecord
from swiftgnas.execution.eval_streaming import (
    bind_streaming_inference,
    evaluation_streaming_kwargs,
    streaming_inference_receipt,
    training_streaming_kwargs,
)
from swiftgnas.execution.trainers.eval_timing import (
    build_eval_timing_by_worker,
    combine_eval_timing_observations,
    eval_timer,
    validate_eval_timing_observation,
)
from swiftgnas.execution.trainers.kernels import train_standalone
from swiftgnas.execution.trainers.telemetry_journal import telemetry_runtime_options


class _ImmutableDict(dict):
    @staticmethod
    def _blocked(*_args: Any, **_kwargs: Any) -> None:
        raise TypeError("immutable assembly payload")

    __setitem__ = _blocked
    __delitem__ = _blocked
    clear = _blocked
    pop = _blocked
    popitem = _blocked
    setdefault = _blocked
    update = _blocked


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _ImmutableDict({str(key): _freeze_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple((_freeze_json(item) for item in value))
    return value


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_json(item) for item in value]
    return value


def _tensor_content_identity(value: Any) -> Mapping[str, Any] | None:
    if value is None:
        return None
    import hashlib
    import torch

    source = value.detach().cpu().contiguous()
    raw = source.view(torch.uint8)
    return {
        "dtype": str(source.dtype),
        "shape": list(source.shape),
        "sha256": hashlib.sha256(raw.numpy().tobytes()).hexdigest(),
    }


def paper_dataset_identity_v1(*, dataset_name: str, dataset: Any, validation_only_seal: bool) -> str:
    from swiftgnas.evidence.prefix_policy_artifacts import digest_json

    dataset_input_shape = tuple(getattr(dataset, "input_shape", ()))
    dataset_num_classes = getattr(dataset, "num_classes", None)
    dataset_num_nodes = getattr(dataset, "num_nodes", None)
    if validation_only_seal:
        labels_tensor = getattr(dataset, "labels", None)
        train_mask = getattr(dataset, "train_mask", None)
        val_mask = getattr(dataset, "val_mask", None)
        if labels_tensor is not None and train_mask is not None and (val_mask is not None):
            labels_identity = _tensor_content_identity(labels_tensor[train_mask | val_mask])
        else:
            labels_identity = _tensor_content_identity(labels_tensor)
        test_mask_identity = "__sealed_validation_only_omitted__"
    else:
        labels_identity = _tensor_content_identity(getattr(dataset, "labels", None))
        test_mask_identity = _tensor_content_identity(getattr(dataset, "test_mask", None))
    return digest_json(
        {
            "schema": "PaperDatasetIdentityV1",
            "dataset": str(dataset_name),
            "input_shape": list(dataset_input_shape),
            "num_classes": None if dataset_num_classes is None else int(dataset_num_classes),
            "num_nodes": None if dataset_num_nodes is None else int(dataset_num_nodes),
            "x": _tensor_content_identity(getattr(dataset, "x", None)),
            "labels": labels_identity,
            "edge_index": _tensor_content_identity(getattr(dataset, "edge_index", None)),
            "train_mask": _tensor_content_identity(getattr(dataset, "train_mask", None)),
            "val_mask": _tensor_content_identity(getattr(dataset, "val_mask", None)),
            "test_mask": test_mask_identity,
        }
    )


def _cfg(ctx: StageContext, name: str, default: Any) -> Any:
    return getattr(ctx.config, name, default) if ctx.config is not None else default


def _champion_test_endpoint_from_topk_member(member: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": "ChampionTestEndpointV1",
        "schema_version": 1,
        "proposal_id": member["proposal_id"],
        "selection_val_accuracy": float(member["selection_val_accuracy"]),
        "endpoint_val_accuracy": float(member["endpoint_val_accuracy"]),
        "test_accuracy": float(member["test_accuracy"]),
        "checkpoint_identity": member["checkpoint_identity"],
        "protocol": "retained_f_champion_same_model_eval_v1",
        **({"inference": dict(member["inference"])} if "inference" in member else {}),
        "final_epochs": int(member["final_epochs"]),
        "endpoint_wall_seconds": float(member["endpoint_wall_seconds"]),
        "endpoint_eval_seconds": float(member["endpoint_eval_seconds"]),
        "endpoint_eval_seconds_source": str(member["endpoint_eval_seconds_source"]),
        "search_and_selection_test_free": True,
        "state_sha256": str(member["state_sha256"]),
        **({"endpoint_eval_timing": dict(member["endpoint_eval_timing"])} if "endpoint_eval_timing" in member else {}),
    }


def _runtime_budget_emax_from_config(ctx: StageContext) -> int:
    return _runtime_budget_config_from_usage(ctx).emax


def _runtime_budget_config_from_usage(ctx: StageContext) -> Any:
    from swiftgnas.runtime.method.fidelity_budget import FidelityBudgetConfigV1

    budget = _cfg(ctx, "fidelity_budget", None)
    if budget is None:
        raise ValueError("runtime_budget_prototype_v1 requires the fidelity_budget configuration domain")
    if isinstance(budget, FidelityBudgetConfigV1):
        return budget
    return FidelityBudgetConfigV1.from_mapping(budget)


def _can_train(ctx: StageContext) -> bool:
    return ctx.dataset is not None and ctx.registry is not None


def _eval_roles(ctx: StageContext) -> str:
    return "val_only" if bool(getattr(ctx.config, "validation_only_seal", False)) else "val_and_test"


def _final_epochs(ctx: StageContext) -> int:
    if bool(getattr(ctx.config, "validation_only_seal", False)):
        override = getattr(ctx.config, "fresh_final_epochs_override", None)
        if override is not None:
            return int(override)
        final_epochs = getattr(ctx.config, "final_epochs", None)
        if final_epochs is not None:
            return int(final_epochs)
    return int(_cfg(ctx, "num_epochs", 50))


def _build_model(
    record: EvalRecord,
    ctx: StageContext,
    *,
    prefix_node_ids: Any = None,
    torch_seed_override: int | None = None,
    torch_seed_is_effective: bool = False,
) -> Any:
    import torch
    from swiftgnas.execution.runtime import DAGRuntimeModel

    torch_seed = torch_seed_override if torch_seed_override is not None else _cfg(ctx, "torch_seed", 3000)
    torch.manual_seed(torch_seed if torch_seed_is_effective else torch_seed + record.idx)
    kwargs: dict[str, Any] = dict(
        resolved_dag=record.candidate.proposal.dag,
        registry=ctx.registry,
        input_shape=ctx.dataset.input_shape,
        num_classes=ctx.dataset.num_classes,
    )
    if prefix_node_ids is not None:
        kwargs["prefix_node_ids"] = list(prefix_node_ids)
    return DAGRuntimeModel(**kwargs).to(ctx.device)


def train_final_independent(
    records: list[EvalRecord],
    scores: dict[int, CandidateScores],
    ctx: StageContext,
    *,
    search_certification: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if _cfg(ctx, "final_assignment_policy", "a_lpt_public_c1_cost_v1") == "equal_count_lpt_v1":
        from swiftgnas.runtime.method.final_assignment import equal_count_quota

        requested_k = _cfg(ctx, "top_k", 20)
        equal_count_quota(requested_k, _cfg(ctx, "gpu_count", 1))
        if len(records) < requested_k:
            raise ValueError("equal_count_lpt_v1 requires the complete configured K before F setup")
    if _cfg(ctx, "final_intra_gpu_mode", "serial") not in {"mps_v1", "mps_small_group_v1"}:
        return _train_final_independent_impl(records, scores, ctx, search_certification=search_certification)
    import torch
    from swiftgnas.drivers.ray.arch_proxy_backend import ArchProxyBackend

    if not str(ctx.device).startswith("cuda") or torch.cuda.is_initialized():
        raise RuntimeError("MPS F requires a CPU-only driver and CUDA Ray execution; restart with mps_v1 configured")
    if not _cfg(ctx, "validation_only_seal", False) or not _cfg(ctx, "use_arch_proxy_backend", False):
        raise ValueError("MPS F requires sealed Ray execution")
    session = ctx.paper_runtime_session
    if session is not None:
        session.close_for_mps_final()
    backend = ArchProxyBackend()
    started = time.perf_counter()
    setup = 0.0
    try:
        backend.setup(
            dataset=ctx.dataset,
            num_workers=int(_cfg(ctx, "gpu_count", 1)),
            config_snapshot={
                "torch_seed": int(_cfg(ctx, "torch_seed", 3000)),
                "execution_determinism_mode": _cfg(ctx, "execution_determinism_mode", "throughput_v1"),
                "final_intra_gpu_mode": _cfg(ctx, "final_intra_gpu_mode", "serial"),
                "final_mps_max_active": int(_cfg(ctx, "final_mps_max_active", 3)),
                "final_assignment_policy": _cfg(ctx, "final_assignment_policy", "a_lpt_public_c1_cost_v1"),
                "final_mps_timeout_seconds": float(_cfg(ctx, "final_mps_timeout_seconds", 3600)),
            },
            num_cpus_per_worker=int(_cfg(ctx, "final_mps_max_active", 3))
            + (2 if _cfg(ctx, "final_intra_gpu_mode", "serial") == "mps_small_group_v1" else 1),
        )
        setup = time.perf_counter() - started
        result = _train_final_independent_impl(
            records, scores, ctx, search_certification=search_certification, _mps_backend=backend
        )
    finally:
        teardown = time.perf_counter()
        backend.shutdown()
        teardown = time.perf_counter() - teardown
    wall = time.perf_counter() - started
    result["final_executor"]["mps_lifecycle"] = {
        "ownership": "dedicated_final_" + _cfg(ctx, "final_intra_gpu_mode", "serial"),
        "setup_seconds": setup,
        "shutdown_seconds": teardown,
        "allocated_wall_seconds": wall,
        "allocated_gpu_seconds": wall * int(_cfg(ctx, "gpu_count", 1)),
        "cpu_per_worker": int(_cfg(ctx, "final_mps_max_active", 3))
        + (2 if _cfg(ctx, "final_intra_gpu_mode", "serial") == "mps_small_group_v1" else 1),
        "reused_for": ["independent_final"]
        + (
            ["retained_final_candidate_endpoints"]
            if "final_topk_test_endpoint" in result
            else ["retained_champion_endpoint"]
            if "champion_test_endpoint" in result or "champion_restore_validation" in result
            else []
        ),
    }
    return result


def _train_final_independent_impl(
    records: list[EvalRecord],
    scores: dict[int, CandidateScores],
    ctx: StageContext,
    *,
    search_certification: Mapping[str, Any] | None = None,
    _mps_backend: Any = None,
) -> dict[str, Any]:
    from swiftgnas.evidence.prefix_policy_artifacts import digest_json
    from swiftgnas.runtime.method.paper_runtime import (
        FinalResultV1,
        FinalTaskV1,
        IndependentFinalExecutorV1,
        ValidationOnlyFinalExecutorV1,
        ValidationOnlyFinalResultV1,
        effective_final_seed_v1,
        final_checkpoint_identity_v1,
        global_archive_top_k,
    )

    sealed = bool(_cfg(ctx, "validation_only_seal", False))
    champion_test_enabled = sealed and bool(_cfg(ctx, "champion_test_endpoint", False))
    champion_restore_enabled = sealed and bool(_cfg(ctx, "champion_restore_validation", False))
    if champion_restore_enabled and _mps_backend is None:
        raise RuntimeError("champion_restore_validation requires the dedicated MPS final backend")
    retain_comparison_enabled = sealed and bool(_cfg(ctx, "retain_champion_for_comparison", False))
    retain_champion_enabled = champion_test_enabled or champion_restore_enabled or retain_comparison_enabled
    final_test_top_k = _cfg(ctx, "final_test_top_k", 1)
    if isinstance(final_test_top_k, bool) or not isinstance(final_test_top_k, int) or final_test_top_k < 1:
        raise ValueError("final_test_top_k must be a positive integer")
    topk_test_enabled = final_test_top_k > 1
    if topk_test_enabled and (
        not champion_test_enabled
        or str(_cfg(ctx, "final_intra_gpu_mode", "serial")) != "mps_v1"
        or _mps_backend is None
    ):
        raise ValueError("final_test_top_k>1 requires champion_test_endpoint under the dedicated mps_v1 final backend")
    final_executor_cls = ValidationOnlyFinalExecutorV1 if sealed else IndependentFinalExecutorV1
    final_epochs = _final_epochs(ctx)
    worker_count = int(_cfg(ctx, "gpu_count", 1))
    configured_final_seed = _cfg(ctx, "final_retrain_torch_seed", None)
    base_final_seed = int(configured_final_seed if configured_final_seed is not None else _cfg(ctx, "torch_seed", 3000))
    record_by_id = {str(record.candidate.proposal.proposal_id): record for record in records}
    segment_rows: list[dict[str, Any]] = []
    small_group_batches: list[Any] = []
    numerical_failure_protocol = _cfg(ctx, "numerical_failure_protocol", None)

    class _LocalFinalWorker:
        def __init__(self, worker_id: int) -> None:
            self.worker_id = worker_id
            self._retained_final_champion: dict[str, Any] | None = None

        def train_final(self, tasks: Sequence[Any], *, final_seed: int) -> tuple[Any, ...]:
            if _cfg(ctx, "final_intra_gpu_mode", "serial") == "small_group_v1":
                from swiftgnas.drivers.ray.arch_proxy_worker import ArchProxyWorkerCore
                from swiftgnas.execution.trainers.telemetry_journal import telemetry_runtime_options

                core = ArchProxyWorkerCore(
                    self.worker_id,
                    ctx.dataset,
                    ctx.registry,
                    {
                        "torch_seed": final_seed,
                        "execution_determinism_mode": _cfg(ctx, "execution_determinism_mode", "throughput_v1"),
                    },
                    device=str(ctx.device),
                )
                config = {
                    "num_epochs": final_epochs,
                    "lr": _cfg(ctx, "lr", 0.01),
                    "weight_decay": _cfg(ctx, "weight_decay", 0.0005),
                    "batch_size": _cfg(ctx, "batch_size", None),
                    "fan_out": _cfg(ctx, "fan_out", None),
                    "evaluation_roles": "val_only",
                    "eval_device": "cpu",
                    "validation_only_seal": True,
                    "retain_champion_model": retain_champion_enabled,
                    "final_intra_gpu_mode": "small_group_v1",
                    "numerical_failure_protocol": numerical_failure_protocol,
                    **telemetry_runtime_options(
                        _cfg(ctx, "run_telemetry_v1", False), _cfg(ctx, "timing_profile", None)
                    ),
                    **training_streaming_kwargs(_cfg(ctx, "eval_streaming", None)),
                }
                batch = core.train_final_independent_batch(list(tasks), final_seed=final_seed, config=config)
                self._retained_final_champion = core._retained_final_champion
                small_group_batches.append(batch)
                return batch.rows
            from swiftgnas.execution.numerical_failure import (
                CandidateNumericalFailure,
                normalize_failure_detail,
                numerical_failure_detail,
            )

            rows = []
            for task in tasks:
                record = record_by_id[task.proposal_id]
                effective_seed = effective_final_seed_v1(int(final_seed), task.proposal_id)
                _build_started = time.perf_counter()
                model = _build_model(record, ctx, torch_seed_override=effective_seed, torch_seed_is_effective=True)
                _build_seconds = time.perf_counter() - _build_started
                _train_started = time.perf_counter()
                val_acc: float | None = None
                test_acc: float | None = None
                failure_row: dict[str, Any] | None = None
                from swiftgnas.execution.trainers.run_telemetry import collection_scope

                try:
                    with (
                        collection_scope(
                            _cfg(ctx, "run_telemetry_v1", False),
                            timing_profile=_cfg(ctx, "timing_profile", None),
                            instance_ids=[task.proposal_id],
                            scope_id=f"final:{task.proposal_id}",
                            stage="final",
                            worker_id=self.worker_id,
                            device=str(ctx.device),
                            fidelity="full",
                        ) as trace,
                        eval_timer() as _final_eval,
                    ):
                        val_acc, test_acc = train_standalone(
                            model,
                            ctx.dataset,
                            num_epochs=final_epochs,
                            lr=_cfg(ctx, "lr", 0.01),
                            weight_decay=_cfg(ctx, "weight_decay", 0.0005),
                            batch_size=_cfg(ctx, "batch_size", None),
                            fan_out=_cfg(ctx, "fan_out", None),
                            seed=effective_seed,
                            device=ctx.device,
                            evaluation_roles=_eval_roles(ctx),
                            eval_device=_cfg(ctx, "eval_device", None),
                            **training_streaming_kwargs(_cfg(ctx, "eval_streaming", None)),
                            **{"run_telemetry": trace} if trace is not None else {},
                        )
                except CandidateNumericalFailure as error:
                    if numerical_failure_protocol is None:
                        raise
                    detail = numerical_failure_detail(error) or {}
                    failure_row = normalize_failure_detail(
                        {
                            **detail,
                            "instance": task.proposal_id,
                            "phase": "final",
                            "worker_id": self.worker_id,
                            "location": "final_retrain_standalone",
                            "elapsed_seconds": time.perf_counter() - _train_started,
                        }
                    )
                _wall_seconds = time.perf_counter() - _train_started
                _eval_seconds = min(max(0.0, float(_final_eval.seconds)), _wall_seconds)
                if failure_row is not None:
                    segment_rows.append(
                        {
                            "proposal_id": task.proposal_id,
                            "worker_id": self.worker_id,
                            "model_build_seconds": _build_seconds,
                            "train_seconds": max(0.0, _wall_seconds - _eval_seconds),
                            "eval_seconds": _eval_seconds,
                            "total_seconds": _build_seconds + _wall_seconds,
                            "numerical_failure": dict(failure_row),
                        }
                    )
                    from swiftgnas.runtime.method.paper_runtime import FinalNumericalFailureV1

                    rows.append(
                        FinalNumericalFailureV1(
                            proposal_id=task.proposal_id,
                            worker_id=self.worker_id,
                            numerical_failure=dict(failure_row),
                            run_telemetry=trace.for_instance(task.proposal_id) if trace is not None else None,
                        )
                    )
                    continue
                segment_rows.append(
                    {
                        "proposal_id": task.proposal_id,
                        "worker_id": self.worker_id,
                        "model_build_seconds": _build_seconds,
                        "train_seconds": _wall_seconds - _eval_seconds,
                        "eval_seconds": _eval_seconds,
                        "total_seconds": _build_seconds + _wall_seconds,
                        **(
                            {"eval_timing": dict(_final_eval.observation)}
                            if _final_eval.observation is not None
                            else {}
                        ),
                    }
                )
                checkpoint_identity = final_checkpoint_identity_v1(
                    protocol="validation_only_fresh_v1" if sealed else "independent_fresh_v1",
                    proposal_id=task.proposal_id,
                    effective_seed=effective_seed,
                )
                if sealed:
                    if retain_champion_enabled:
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
                                **training_streaming_kwargs(_cfg(ctx, "eval_streaming", None)),
                            }
                    rows.append(
                        ValidationOnlyFinalResultV1(
                            proposal_id=task.proposal_id,
                            worker_id=self.worker_id,
                            validation_accuracy=val_acc,
                            checkpoint_identity=checkpoint_identity,
                            run_telemetry=trace.for_instance(task.proposal_id) if trace is not None else None,
                        )
                    )
                else:
                    rows.append(
                        FinalResultV1(
                            proposal_id=task.proposal_id,
                            worker_id=self.worker_id,
                            validation_accuracy=val_acc,
                            test_accuracy=test_acc,
                            checkpoint_identity=checkpoint_identity,
                        )
                    )
            return tuple(rows)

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
                        ctx.dataset,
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

    archive = [
        FinalTaskV1(
            proposal_id=str(record.candidate.proposal.proposal_id),
            candidate=record.candidate,
            proxy_score=float(scores[record.idx].proxy_val or 0.0),
            estimated_cost=float(getattr(record.candidate, "total_seconds", 0.0)),
        )
        for record in records
    ]
    final_k = int(_cfg(ctx, "top_k", 20))
    if _cfg(ctx, "final_assignment_policy", "a_lpt_public_c1_cost_v1") == "equal_count_lpt_v1":
        if len(archive) < final_k:
            raise ValueError("equal_count_lpt_v1 cannot shrink configured K")
    else:
        final_k = min(final_k, len(archive))
    selected_tasks = global_archive_top_k(archive, k=final_k)
    selected_task_vector = [
        {"proposal_id": task.proposal_id, "proxy_score": task.proxy_score, "estimated_cost": task.estimated_cost}
        for task in selected_tasks
    ]
    expected_final_ids = sorted((task.proposal_id for task in selected_tasks))
    if search_certification is not None:
        search_selected_ids = sorted((str(item) for item in search_certification["selected_proposal_ids"]))
        if search_selected_ids != expected_final_ids:
            raise ValueError("final input cohort differs from the search-certified selected vector")
    if set(record_by_id) != set(expected_final_ids):
        raise ValueError("aligned final input records differ from the authenticated selected task vector")
    from swiftgnas.execution.trainers.dispatch_telemetry import declare_dispatch

    declare_dispatch(
        stage="final",
        instance_ids=expected_final_ids,
        metadata={"producer": "fresh_F", "final_seed": base_final_seed, "epochs": final_epochs},
    )
    topk_retained_final_dir: str | None = None
    if topk_test_enabled:
        from swiftgnas.runtime.pipeline.final_topk_endpoint import retained_final_artifact_dir

        topk_retained_final_dir = str(retained_final_artifact_dir(ctx.logger))
    local_final_workers: list[Any] | None = None
    if _mps_backend is not None or (worker_count > 1 and str(ctx.device).startswith("cuda")):
        if not bool(_cfg(ctx, "use_arch_proxy_backend", False)):
            raise RuntimeError("multi-GPU independent final requires use_arch_proxy_backend=true")
        _final_config = {
            "num_epochs": final_epochs,
            "lr": float(_cfg(ctx, "lr", 0.01)),
            "weight_decay": float(_cfg(ctx, "weight_decay", 0.0005)),
            "batch_size": _cfg(ctx, "batch_size", None),
            "fan_out": _cfg(ctx, "fan_out", None),
            "evaluation_roles": _eval_roles(ctx),
            "validation_only_seal": sealed,
            "retain_champion_model": retain_champion_enabled,
            **(
                {
                    "retain_final_candidates": True,
                    "retained_final_artifact_dir": topk_retained_final_dir,
                    "final_intra_gpu_mode": "mps_v1",
                }
                if topk_test_enabled
                else {}
            ),
            **(
                {"final_assignment_policy": "equal_count_lpt_v1"}
                if _cfg(ctx, "final_assignment_policy", "a_lpt_public_c1_cost_v1") == "equal_count_lpt_v1"
                else {}
            ),
            **({"numerical_failure_protocol": numerical_failure_protocol} if numerical_failure_protocol else {}),
            **telemetry_runtime_options(_cfg(ctx, "run_telemetry_v1", False), _cfg(ctx, "timing_profile", None)),
            **(
                {"final_intra_gpu_mode": "small_group_v1"}
                if _cfg(ctx, "final_intra_gpu_mode", "serial") == "small_group_v1"
                else {}
            ),
            "eval_device": _cfg(ctx, "eval_device", None),
            **training_streaming_kwargs(_cfg(ctx, "eval_streaming", None)),
        }
        session = ctx.paper_runtime_session
        if _mps_backend is not None:
            execution = _mps_backend.dispatch_final_independent(
                archive, k=final_k, final_seed=base_final_seed, config=_final_config
            )
        elif session is not None:
            if session.closed or session.worker_count != worker_count:
                raise RuntimeError("paper final received an invalid shared backend session")
            backend = session.backend
            execution = backend.dispatch_final_independent(
                archive, k=final_k, final_seed=base_final_seed, config=_final_config
            )
        else:
            from swiftgnas.drivers.ray.arch_proxy_backend import ArchProxyBackend

            backend = ArchProxyBackend()
            try:
                backend.setup(
                    dataset=ctx.dataset,
                    num_workers=worker_count,
                    config_snapshot={
                        "torch_seed": base_final_seed,
                        "execution_determinism_mode": str(_cfg(ctx, "execution_determinism_mode", "throughput_v1")),
                    },
                )
                execution = backend.dispatch_final_independent(
                    archive, k=final_k, final_seed=base_final_seed, config=_final_config
                )
            finally:
                backend.shutdown()
    else:
        local_final_workers = [_LocalFinalWorker(worker_id) for worker_id in range(worker_count)]
        executor_kwargs = {"numerical_failure_protocol": numerical_failure_protocol} if sealed else {}
        execution = final_executor_cls(local_final_workers, **executor_kwargs).execute(
            archive, k=final_k, final_seed=base_final_seed
        )
    if retain_champion_enabled and (not (champion_test_enabled or champion_restore_enabled)):
        if _mps_backend is not None:
            _mps_backend.clear_retained_final_champions()
        elif worker_count > 1 and str(ctx.device).startswith("cuda"):
            session = ctx.paper_runtime_session
            if session is not None:
                session.backend.clear_retained_final_champions()
        elif local_final_workers is not None:
            for worker in local_final_workers:
                worker.clear_retained_final_champion()
    result_ids = [item.proposal_id for item in execution.results]
    result_duplicate_count = len(result_ids) - len(set(result_ids))
    result_by_id = {item.proposal_id: item for item in execution.results}
    assignment_ids = sorted((proposal_id for values in execution.assignments.values() for proposal_id in values))
    assignment_duplicate_count = len(assignment_ids) - len(set(assignment_ids))
    final_ids = sorted(result_by_id)
    missing_ids = sorted(set(expected_final_ids) - set(final_ids))
    unknown_ids = sorted(set(final_ids) - set(expected_final_ids))
    duplicate_count = assignment_duplicate_count + result_duplicate_count
    if (
        duplicate_count
        or len(execution.results) != len(expected_final_ids)
        or assignment_ids != expected_final_ids
        or (final_ids != expected_final_ids)
    ):
        raise ValueError("independent final execution returned an incomplete assignment/result vector")
    final_result_vector = []
    final_failure_rows: list[dict[str, Any]] = []
    final_success_results = []
    for item in sorted(execution.results, key=lambda item: item.proposal_id):
        from swiftgnas.runtime.method.paper_runtime import FinalNumericalFailureV1

        if isinstance(item, FinalNumericalFailureV1):
            final_failure_rows.append(
                {
                    "proposal_id": item.proposal_id,
                    "worker_id": item.worker_id,
                    "numerical_failure": dict(item.numerical_failure),
                }
            )
            continue
        row = {
            "proposal_id": item.proposal_id,
            "validation_accuracy": item.validation_accuracy,
            "checkpoint_identity": item.checkpoint_identity,
        }
        if not sealed:
            row["test_accuracy"] = getattr(item, "test_accuracy")
        final_result_vector.append(row)
        final_success_results.append(item)
    final_ranked_results = sorted(
        final_success_results, key=lambda item: (-float(item.validation_accuracy), item.proposal_id)
    )
    if not final_ranked_results:
        from swiftgnas.runtime.method.paper_runtime import NoValidFinalCandidateError

        raise NoValidFinalCandidateError(
            f"every selected final candidate ended in an explicit numerical-failure terminal (k={final_k}, failures={sorted((row['proposal_id'] for row in final_failure_rows))})",
            failures=final_failure_rows,
        )
    if topk_test_enabled and final_failure_rows:
        raise ValueError(
            f"final_test_top_k>1 requires the complete successful F vector; numerical failures={sorted((row['proposal_id'] for row in final_failure_rows))}"
        )
    final_vector_payload = {
        "schema": "ValidationOnlyFinalCompleteVectorCertificationV1"
        if sealed
        else "FinalCompleteVectorCertificationV1",
        "schema_version": 1,
        "archive_task_vector": [
            {"proposal_id": task.proposal_id, "proxy_score": task.proxy_score, "estimated_cost": task.estimated_cost}
            for task in archive
        ],
        "selection_contract": {"ordering": "proxy_desc_proposal_id_v1", "k": final_k},
        "selected_task_vector": selected_task_vector,
        "assigned_proposal_ids": assignment_ids,
        "final_result_vector": final_result_vector,
        "final_result_proposal_ids": final_ids,
        "final_selection_contract": "validation_desc_proposal_id_v1",
        "final_ranked_proposal_ids": [item.proposal_id for item in final_ranked_results],
        "selected_final_proposal_id": final_ranked_results[0].proposal_id,
        "attempt_count": 1,
        "missing_count": len(missing_ids),
        "assignment_duplicate_count": assignment_duplicate_count,
        "result_duplicate_count": result_duplicate_count,
        "duplicate_count": duplicate_count,
        "unknown_count": len(unknown_ids),
        "partial_count": int(final_ids != expected_final_ids),
        "fallback_count": int(execution.telemetry.get("fallback_count", 0)),
        "migration_count": 0,
        "failure_count": len(final_failure_rows),
        **(
            {"numerical_failure_protocol": numerical_failure_protocol, "numerical_failure_vector": final_failure_rows}
            if numerical_failure_protocol
            else {}
        ),
    }
    final_vector = {**final_vector_payload, "artifact_digest": digest_json(final_vector_payload)}
    for proposal_id, record in record_by_id.items():
        result = result_by_id[proposal_id]
        from swiftgnas.runtime.method.paper_runtime import FinalNumericalFailureV1

        if isinstance(result, FinalNumericalFailureV1):
            scores[record.idx].final_val = None
            scores[record.idx].final_test = None
            continue
        scores[record.idx].final_val = result.validation_accuracy
        scores[record.idx].final_test = None if sealed else result.test_accuracy
    final_executor_telemetry = dict(execution.telemetry)
    mode = _cfg(ctx, "final_intra_gpu_mode", "serial")
    if mode != "serial":
        final_executor_telemetry["intra_gpu_mode"] = mode
        if mode == "small_group_v1":
            final_executor_telemetry["small_group_max_active"] = 2
    if small_group_batches:
        complete_eval = all((b.eval_seconds is not None for b in small_group_batches))
        final_executor_telemetry["final_stage_segments_v1"] = {
            "schema": "FinalStageSegmentDecompositionV1",
            "schema_version": 1,
            "source": "local_small_group_combined_worker_wall_v1",
            "candidate_count": sum((len(b.rows) for b in small_group_batches)),
            "model_build_seconds": None,
            "model_build_seconds_source": "included_in_group_wall_not_separated",
            "eval_seconds": sum((float(b.eval_seconds) for b in small_group_batches if b.eval_seconds is not None))
            if complete_eval
            else None,
            "total_seconds": sum((b.wall_seconds for b in small_group_batches)),
            "eval_timing_by_worker": build_eval_timing_by_worker(
                {b.worker_id: b.eval_timing for b in small_group_batches}
            ),
            "per_worker_busy_seconds": {str(b.worker_id): b.wall_seconds for b in small_group_batches},
            "worker_busy_max_seconds": max((b.wall_seconds for b in small_group_batches)),
            "wall_semantics": "local worker calls execute sequentially; worker max is not command wall",
        }
    from swiftgnas.execution.trainers.run_telemetry import observations_from_rows

    observations = observations_from_rows(execution.results)
    if observations:
        final_executor_telemetry["run_telemetry_v1"] = observations
    if segment_rows:
        per_worker_busy: dict[int, float] = {}
        per_worker_observations: dict[int, list[Mapping[str, Any] | None]] = {}
        for row in segment_rows:
            worker_id = int(row["worker_id"])
            per_worker_busy[worker_id] = per_worker_busy.get(worker_id, 0.0) + float(row["total_seconds"])
            per_worker_observations.setdefault(worker_id, []).append(row.get("eval_timing"))
        final_executor_telemetry["final_stage_segments_v1"] = {
            "schema": "FinalStageSegmentDecompositionV1",
            "schema_version": 1,
            "source": "local_final_worker_perf_counter_v1",
            "candidate_count": len(segment_rows),
            "model_build_seconds": sum((float(row["model_build_seconds"]) for row in segment_rows)),
            "train_seconds": sum((float(row["train_seconds"]) for row in segment_rows)),
            "eval_seconds": sum((float(row["eval_seconds"]) for row in segment_rows)),
            "total_seconds": sum((float(row["total_seconds"]) for row in segment_rows)),
            "per_worker_busy_seconds": {str(key): per_worker_busy[key] for key in sorted(per_worker_busy)},
            "worker_busy_max_seconds": max(per_worker_busy.values(), default=0.0),
            "per_candidate": sorted(segment_rows, key=lambda row: str(row["proposal_id"])),
            "eval_timing_by_worker": build_eval_timing_by_worker(
                {
                    worker_id: combine_eval_timing_observations(per_worker_observations.get(worker_id, ()))
                    for worker_id in sorted(per_worker_observations)
                }
            ),
        }
    champion_test_endpoint: dict[str, Any] | None = None
    champion_restore_validation: dict[str, Any] | None = None
    final_topk_test_endpoint: dict[str, Any] | None = None
    if topk_test_enabled and final_ranked_results:
        from swiftgnas.runtime.pipeline.final_topk_endpoint import (
            evaluate_final_topk_endpoint,
            freeze_final_topk_selections,
        )

        if _mps_backend is None or topk_retained_final_dir is None:
            raise RuntimeError("final Top-K endpoint lost its dedicated backend or run-scoped retained dir")
        try:
            selections = freeze_final_topk_selections(
                final_test_top_k=final_test_top_k,
                successful_results=final_ranked_results,
                base_final_seed=base_final_seed,
            )
            final_topk_test_endpoint = evaluate_final_topk_endpoint(
                backend=_mps_backend,
                selections=selections,
                artifact_dir=topk_retained_final_dir,
                final_epochs=int(final_epochs),
                eval_device=_cfg(ctx, "eval_device", None),
                eval_streaming=_cfg(ctx, "eval_streaming", None),
            )
        finally:
            _mps_backend.clear_retained_final_champions()
        champion_test_endpoint = _champion_test_endpoint_from_topk_member(final_topk_test_endpoint["members"][0])
    elif champion_test_enabled and final_ranked_results:
        champion = final_ranked_results[0]
        _endpoint_started = time.perf_counter()
        if _mps_backend is not None:
            try:
                endpoint_row = _mps_backend.evaluate_retained_final_champion(
                    worker_id=int(champion.worker_id),
                    proposal_id=champion.proposal_id,
                    checkpoint_identity=champion.checkpoint_identity,
                    eval_device=_cfg(ctx, "eval_device", None),
                )
            finally:
                _mps_backend.clear_retained_final_champions()
        elif worker_count > 1 and str(ctx.device).startswith("cuda"):
            session = ctx.paper_runtime_session
            if session is None:
                raise RuntimeError("champion test endpoint on multi-GPU requires the shared backend session")
            try:
                endpoint_row = session.backend.evaluate_retained_final_champion(
                    worker_id=int(champion.worker_id),
                    proposal_id=champion.proposal_id,
                    checkpoint_identity=champion.checkpoint_identity,
                    eval_device=_cfg(ctx, "eval_device", None),
                )
            finally:
                session.backend.clear_retained_final_champions()
        else:
            if local_final_workers is None:
                raise RuntimeError("local final workers were not retained for the champion endpoint")
            try:
                endpoint_row = local_final_workers[int(champion.worker_id)].evaluate_retained_final_champion(
                    champion.proposal_id, champion.checkpoint_identity, _cfg(ctx, "eval_device", None)
                )
            finally:
                for worker in local_final_workers:
                    worker.clear_retained_final_champion()
        if (
            endpoint_row.get("proposal_id") != champion.proposal_id
            or endpoint_row.get("checkpoint_identity") != champion.checkpoint_identity
        ):
            raise ValueError("champion test endpoint returned a different F model identity")
        endpoint_observation = endpoint_row.get("eval_timing")
        if endpoint_observation is not None:
            validate_eval_timing_observation(endpoint_observation)
        champion_test_endpoint = {
            "schema": "ChampionTestEndpointV1",
            "schema_version": 1,
            "proposal_id": champion.proposal_id,
            "selection_val_accuracy": float(champion.validation_accuracy),
            "endpoint_val_accuracy": float(endpoint_row["validation_accuracy"]),
            "test_accuracy": float(endpoint_row["test_accuracy"]),
            "checkpoint_identity": champion.checkpoint_identity,
            "protocol": "retained_f_champion_same_model_eval_v1",
            **bind_streaming_inference(_cfg(ctx, "eval_streaming", None), endpoint_row),
            "final_epochs": int(final_epochs),
            "endpoint_wall_seconds": time.perf_counter() - _endpoint_started,
            "endpoint_eval_seconds": float(endpoint_row["eval_seconds"]),
            "endpoint_eval_seconds_source": "retained_f_champion_eval_timer_v1",
            "search_and_selection_test_free": True,
            **({"state_sha256": endpoint_row["state_sha256"]} if _mps_backend is not None else {}),
            **({"endpoint_eval_timing": dict(endpoint_observation)} if endpoint_observation is not None else {}),
        }
    elif champion_restore_enabled and final_ranked_results:
        champion = final_ranked_results[0]
        _restore_started = time.perf_counter()
        assert _mps_backend is not None
        try:
            restore_row = _mps_backend.evaluate_retained_final_champion(
                worker_id=int(champion.worker_id),
                proposal_id=champion.proposal_id,
                checkpoint_identity=champion.checkpoint_identity,
                eval_device=_cfg(ctx, "eval_device", None),
                endpoint_roles="val_only",
            )
        finally:
            _mps_backend.clear_retained_final_champions()
        if (
            restore_row.get("proposal_id") != champion.proposal_id
            or restore_row.get("checkpoint_identity") != champion.checkpoint_identity
        ):
            raise ValueError("champion restore validation returned a different F model identity")
        if float(restore_row["validation_accuracy"]) != float(champion.validation_accuracy):
            raise ValueError("champion restore validation changed the same-state validation accuracy")
        restore_observation = restore_row.get("eval_timing")
        if restore_observation is not None:
            validate_eval_timing_observation(restore_observation)
        champion_restore_validation = {
            "schema": "ChampionRestoreValidationV1",
            "schema_version": 1,
            "proposal_id": champion.proposal_id,
            "checkpoint_identity": champion.checkpoint_identity,
            "state_sha256": restore_row["state_sha256"],
            "selection_val_accuracy": float(champion.validation_accuracy),
            "endpoint_val_accuracy": float(restore_row["validation_accuracy"]),
            "endpoint_roles": "val_only",
            "test_read": False,
            "restored_state_digest_verified": True,
            "final_epochs": int(final_epochs),
            "endpoint_wall_seconds": time.perf_counter() - _restore_started,
            "endpoint_eval_seconds": float(restore_row["eval_seconds"]),
            "endpoint_eval_seconds_source": "retained_f_champion_val_only_eval_timer_v1",
            **({"endpoint_eval_timing": dict(restore_observation)} if restore_observation is not None else {}),
        }
    return {
        "final_executor": final_executor_telemetry,
        "final_assignments": {str(key): list(value) for key, value in execution.assignments.items()},
        "final_checkpoint_identities": {item.proposal_id: item.checkpoint_identity for item in final_success_results},
        "final_complete_vector_certification": final_vector,
        **({} if champion_test_endpoint is None else {"champion_test_endpoint": champion_test_endpoint}),
        **({} if final_topk_test_endpoint is None else {"final_topk_test_endpoint": final_topk_test_endpoint}),
        **({} if champion_restore_validation is None else {"champion_restore_validation": champion_restore_validation}),
    }


def build_paper_provider(arm: Any, ctx: StageContext, *, assembly_context: Any = None) -> Any:
    if _cfg(ctx, "strategy_preset", None) is None:
        raise ValueError(
            "paper runtime requires an explicit strategy preset (--strategy-preset); preset-less runs were made illegal in 0726C phase 2"
        )
    from swiftgnas.policy.strategy_presets import verify_strategy_receipt, verify_strategy_runtime_contract

    if not _can_train(ctx):
        raise RuntimeError("paper runtime requires dataset and registry")
    runtime_profile = str(_cfg(ctx, "paper_runtime_profile", "disabled"))
    if runtime_profile not in {"u_paper_e2e_v1", "u_no_c3", "u_no_coexec", "runtime_budget_prototype_v1"}:
        raise ValueError("aligned paper provider requires an explicit supported runtime profile")
    fi_arm = str(_cfg(ctx, "fi_sc_acp_smoke_arm", "off"))
    gpu_layer1 = getattr(ctx, "fi_gpu_layer1_receipt", None)
    gpu_instance = getattr(ctx, "fi_gpu_launch_instance", None)
    gpu_assembly = getattr(ctx, "fi_assembly_context", None)
    gpu_authorized = gpu_layer1 is not None or gpu_instance is not None or gpu_assembly is not None
    gpu_identity_digest: str | None = None
    from swiftgnas.policy.strategy_presets import is_runtime_budget_preset

    strategy_receipt = verify_strategy_receipt(ctx.config)
    strategy_effective = verify_strategy_runtime_contract(
        strategy_receipt,
        emax=_runtime_budget_emax_from_config(ctx)
        if is_runtime_budget_preset(strategy_receipt.get("preset_id"))
        else None,
    )
    fidelity_mode = str(strategy_effective["fidelity"]["mode"])
    expected_fidelity = {"u_no_c3": "direct_frozen_coexec_3_v1", "u_no_coexec": "sequential_full_1_plus_2_v1"}.get(
        runtime_profile, "post_phase_a_stateful_coexec_1_plus_2_v1"
    )
    if runtime_profile == "runtime_budget_prototype_v1":
        if fidelity_mode != "runtime_calibrated_frozen_v1":
            raise ValueError("runtime profile and authenticated strategy fidelity differ")
        budget_usage = _runtime_budget_config_from_usage(ctx)
        if budget_usage.is_full_train_baseline:
            raise ValueError(
                "fidelity_budget.full_train_baseline selects the online full-train baseline provider (online_full_train_baseline.build_online_full_train_provider), not the paper runtime provider"
            )
        fidelity_mode = "staged_exit_frozen_v1" if budget_usage.is_staged_exit else "runtime_calibrated_frozen_v1"
    elif fidelity_mode != expected_fidelity:
        raise ValueError("runtime profile and authenticated strategy fidelity differ")
    alignment_trace_digest_mode = str(_cfg(ctx, "fidelity_alignment_trace_digest_mode", "off_v1"))
    worker_count = int(_cfg(ctx, "gpu_count", 1))
    placement_schema_version = int(strategy_effective["placement"]["schema_version"])
    if placement_schema_version != 2:
        raise ValueError("paper runtime requires weighted placement schema version 2")
    logical_effective_strategy_digest = strategy_receipt["effective_strategy_digest"]
    placement_contract_digest = strategy_receipt["placement_contract_digest"]
    runtime_effective_digest = strategy_receipt["runtime_effective_digest"]
    from swiftgnas.plan.prefix_chunk_planner import build_weighted_cost_contract

    budget_emax_upper_bound = (
        _runtime_budget_emax_from_config(ctx)
        if fidelity_mode in ("runtime_calibrated_frozen_v1", "staged_exit_frozen_v1")
        else None
    )
    cost_contract_digest = build_weighted_cost_contract(
        strategy_effective,
        emax=budget_emax_upper_bound,
        noise_cv=_cfg(ctx, "placement_noise_cv", None),
        noise_seed=_cfg(ctx, "placement_noise_seed", None),
    ).contract_digest
    from swiftgnas.runtime.pipeline.record import EvalRecord
    from swiftgnas.c3.post_phase_a_c3 import DownsampleTargetV1, PostPhaseAC3V1
    from swiftgnas.execution.runtime.canonical_reference import train_canonical_reference_v1
    from swiftgnas.execution.trainers.stateful_frozen import StatefulFrozenConfigV1
    from swiftgnas.runtime.method.paper_runtime import (
        ArbitraryGPaperExecutorV1,
        LocalStatefulPaperWorkerV1,
        S3PaperRuntimeProviderV1,
    )

    def model_factory(proposal: Any) -> Any:
        candidate = proposal.candidate
        prefix_node_ids = tuple(candidate.prefix.node_ids)
        record = EvalRecord(
            idx=int(proposal.planned_slot), candidate=candidate, context=(), flops=0.0, prefix_node_ids=prefix_node_ids
        )
        return _build_model(record, ctx, prefix_node_ids=prefix_node_ids, torch_seed_override=int(proposal.model_seed))

    def warm_state_factory(prefix: str, proposals: Sequence[Any], request: Any) -> Any:
        anchor = proposals[0]
        if str(anchor.runtime_prefix_fingerprint) != prefix:
            raise ValueError("reference proposal prefix identity mismatch")
        candidate = anchor.candidate
        prefix_node_ids = tuple(candidate.prefix.node_ids)
        reference_record = EvalRecord(
            idx=0, candidate=candidate, context=(), flops=0.0, prefix_node_ids=prefix_node_ids
        )
        model = _build_model(
            reference_record,
            ctx,
            prefix_node_ids=prefix_node_ids,
            torch_seed_override=int(request.reference_identity.initialization_seed),
        )
        return train_canonical_reference_v1(
            request=request, model=model, dataset=ctx.dataset, prefix_node_ids=prefix_node_ids, device=ctx.device
        )

    import hashlib
    from pathlib import Path
    from swiftgnas.evidence.prefix_policy_artifacts import C3DecisionArtifactSinkV1, digest_json
    from swiftgnas.ir.cost import GraphStats as CGraphStats
    from swiftgnas.plan.prefix_chunk_planner import placement_estimator_context_payload, registry_identity_payload

    placement_estimator_context_digest = digest_json(
        placement_estimator_context_payload(
            graph_stats=CGraphStats(
                num_nodes=ctx.dataset.num_nodes,
                num_edges=ctx.dataset.edge_index.size(1),
                bytes_per_element=_cfg(ctx, "bytes_per_element", 4),
            ),
            input_dim=int(ctx.dataset.input_shape[-1]),
            registry=ctx.registry,
        )
    )
    expected_model_seed = int(_cfg(ctx, "torch_seed", 3000))
    expected_data_seed = int(_cfg(ctx, "seed", 0))
    arm_identity_payload = {
        "schema": "PaperArmIdentityV2",
        "arm": str(arm.name),
        "profile": runtime_profile,
        "logical_preset_id": None
        if not strategy_receipt
        else strategy_receipt.get("logical_preset_id", strategy_receipt["preset_id"]),
        "effective_strategy_digest": None if not strategy_receipt else strategy_receipt["effective_strategy_digest"],
    }
    arm_identity = digest_json(arm_identity_payload)
    dataset_identity = paper_dataset_identity_v1(
        dataset_name=str(_cfg(ctx, "dataset", "unknown")),
        dataset=ctx.dataset,
        validation_only_seal=bool(_cfg(ctx, "validation_only_seal", False)),
    )
    dag_template = Path(_cfg(ctx, "dag_template", "configs/search_space.json"))
    template_digest = hashlib.sha256(dag_template.read_bytes()).hexdigest() if dag_template.is_file() else None
    registry_type = f"{type(ctx.registry).__module__}.{type(ctx.registry).__qualname__}"
    if all((hasattr(ctx.registry, name) for name in ("schema_version", "mode", "io_types", "operators"))):
        registry_payload: Mapping[str, Any] = registry_identity_payload(ctx.registry)
    else:
        registry_payload = {"registry_type": registry_type}
    dataset_shape = tuple(getattr(ctx.dataset, "input_shape", ()))
    dataset_classes = getattr(ctx.dataset, "num_classes", None)
    model_config_identity = digest_json(
        {
            "schema": "PaperModelConfigIdentityV1",
            "dag_template_digest": template_digest,
            "input_shape": list(dataset_shape),
            "num_classes": None if dataset_classes is None else int(dataset_classes),
            "registry_type": registry_type,
            "registry_payload": registry_payload,
        }
    )
    reference_epochs = int(_cfg(ctx, "reference_epochs", None) or _cfg(ctx, "num_epochs", 50))
    optimizer_contract = {
        "optimizer": "Adam",
        "lr": float(_cfg(ctx, "lr", 0.01)),
        "weight_decay": float(_cfg(ctx, "weight_decay", 0.0005)),
    }
    loader_contract = {"batch_size": _cfg(ctx, "batch_size", None), "fan_out": _cfg(ctx, "fan_out", None)}
    training_config = StatefulFrozenConfigV1(
        lr=float(_cfg(ctx, "lr", 0.01)),
        weight_decay=float(_cfg(ctx, "weight_decay", 0.0005)),
        batch_size=_cfg(ctx, "batch_size", None),
        fan_out=_cfg(ctx, "fan_out", None),
        device=ctx.device,
        eval_device=_cfg(ctx, "eval_device", None),
        **training_streaming_kwargs(_cfg(ctx, "eval_streaming", None)),
        group_shared_validation=bool(_cfg(ctx, "group_shared_validation", False)),
        execution_determinism_mode=str(_cfg(ctx, "execution_determinism_mode", "throughput_v1")),
        per_layer_trim=_cfg(ctx, "per_layer_trim", "off"),
    )
    artifact_root = _cfg(ctx, "prefix_policy_artifact_root", None)
    c3_artifact_root = None if artifact_root is None else Path(artifact_root) / "c3-arms-v1" / arm_identity
    if runtime_profile == "runtime_budget_prototype_v1":
        c3 = None
    else:
        c3_sink = None if c3_artifact_root is None else C3DecisionArtifactSinkV1(c3_artifact_root, append=False)
        c3 = None
    c3_contract = dict(strategy_effective["c3"])
    downsample_contract = dict(c3_contract.get("downsample_target", {}))
    phase_b_max = int(strategy_effective["chunking"]["phase_b_max"])
    if runtime_profile == "u_no_coexec" and phase_b_max != 1:
        raise ValueError("U-no-coexec receipt must authenticate singleton Phase-B execution")
    if runtime_profile != "runtime_budget_prototype_v1":
        c3 = PostPhaseAC3V1(
            epsilon_regret=float(c3_contract.get("epsilon_regret", 0.001)),
            min_samples=int(c3_contract.get("min_samples", _cfg(ctx, "post_phase_a_c3_min_samples", 3))),
            fine_median_samples=int(c3_contract.get("fine_median_samples", 10)),
            sparse_median_samples=int(c3_contract.get("sparse_median_samples", 5)),
            max_low_sample_ratio=float(c3_contract.get("max_low_sample_ratio", 0.5)),
            min_quality_spread=float(c3_contract.get("min_quality_spread", 0.02)),
            guard_pct=float(c3_contract.get("guard_pct", 0.05)),
            survivor_floor_per_prefix=int(c3_contract.get("survivor_floor_per_prefix", 1)),
            force_keep_count=None
            if _cfg(ctx, "post_phase_a_c3_force_keep_count", None) is None
            else int(_cfg(ctx, "post_phase_a_c3_force_keep_count", None)),
            downsample_target=DownsampleTargetV1(
                target_kind=str(downsample_contract.get("kind", "ratio")), value=downsample_contract.get("value", 0.5)
            ),
            preset_identity={
                "schema": "StrategyPresetIdentityV1",
                "preset_id": strategy_receipt.get("logical_preset_id", strategy_receipt["preset_id"]),
                "preset_digest": strategy_receipt.get("logical_preset_digest", strategy_receipt["preset_digest"]),
                "effective_strategy_digest": strategy_receipt["effective_strategy_digest"],
            }
            if strategy_receipt
            else {
                "schema": "B5CPreStrategyPresetIdentityV1",
                "status": "pre_b5d_schema_pending",
                "preset_id": "adaptive_tuning_v1",
            },
            artifact_sink=c3_sink,
        )
    if (
        worker_count > 1
        or _cfg(ctx, "final_intra_gpu_mode", "serial") in {"mps_v1", "small_group_v1", "mps_small_group_v1"}
    ) and str(ctx.device).startswith("cuda"):
        if not bool(_cfg(ctx, "use_arch_proxy_backend", False)):
            raise RuntimeError("multi-GPU paper runtime requires use_arch_proxy_backend=true")
        session = ctx.paper_runtime_session
        if session is not None:
            if session.closed or session.worker_count != worker_count:
                raise RuntimeError("paper search received an invalid shared backend session")
            backend = session.backend
            owns_backend = False
        else:
            from swiftgnas.drivers.ray.arch_proxy_backend import ArchProxyBackend

            backend = ArchProxyBackend()
            try:
                backend.setup(
                    dataset=ctx.dataset,
                    num_workers=worker_count,
                    config_snapshot={
                        "torch_seed": _cfg(ctx, "torch_seed", 3000),
                        "execution_determinism_mode": str(_cfg(ctx, "execution_determinism_mode", "throughput_v1")),
                    },
                    num_cpus_per_worker=float(_cfg(ctx, "paper_runtime_num_cpus_per_worker", 1.0) or 1.0),
                )
            except Exception:
                backend.shutdown()
                if c3 is not None:
                    c3.close()
                raise
            owns_backend = True
        try:
            executor = backend.paper_executor(
                {
                    "arm_identity": arm_identity,
                    "profile": runtime_profile,
                    "fidelity_mode": fidelity_mode,
                    "fidelity_alignment_trace_digest_mode": alignment_trace_digest_mode,
                    "dataset_identity": dataset_identity,
                    "model_config_identity": model_config_identity,
                    "reference_epochs": reference_epochs,
                    "model_seed": expected_model_seed,
                    "data_seed": expected_data_seed,
                    "max_phase_b_coexec_size": phase_b_max,
                    "placement_schema_version": placement_schema_version,
                    "logical_effective_strategy_digest": logical_effective_strategy_digest,
                    "placement_estimator_context_digest": placement_estimator_context_digest,
                    "placement_contract_digest": placement_contract_digest,
                    "runtime_effective_digest": runtime_effective_digest,
                    "cost_contract_digest": cost_contract_digest,
                    "execution_determinism_mode": str(_cfg(ctx, "execution_determinism_mode", "throughput_v1")),
                    "budget_emax_upper_bound": budget_emax_upper_bound,
                    "fi_gpu_contract_id": _cfg(ctx, "fi_gpu_contract_id", None),
                    "fi_gpu_authorization_digest": None,
                    "fi_gpu_layer1_receipt_digest": None,
                    "fi_gpu_launch_instance_digest": None,
                    "fi_gpu_worker_attestation_digest": getattr(backend, "fi_gpu_worker_attestation_digest", None),
                    "eval_device": _cfg(ctx, "eval_device", None),
                    **training_streaming_kwargs(_cfg(ctx, "eval_streaming", None)),
                    "group_shared_validation": bool(_cfg(ctx, "group_shared_validation", False)),
                    "per_layer_trim": training_config.per_layer_trim,
                    **telemetry_runtime_options(
                        _cfg(ctx, "run_telemetry_v1", False), _cfg(ctx, "timing_profile", None)
                    ),
                    "numerical_failure_protocol": _cfg(ctx, "numerical_failure_protocol", None),
                    "parallel_reference_materialization": bool(
                        _cfg(ctx, "paper_runtime_parallel_reference_materialization", False)
                    ),
                    **optimizer_contract,
                    **loader_contract,
                },
                c3=c3,
                owns_backend=owns_backend,
            )
        except Exception:
            if owns_backend:
                backend.shutdown()
            if c3 is not None:
                c3.close()
            raise
        return S3PaperRuntimeProviderV1(executor, require_c3_artifact=runtime_profile != "runtime_budget_prototype_v1")
    workers = [
        LocalStatefulPaperWorkerV1(
            worker_id=worker_id,
            dataset=ctx.dataset,
            model_factory=model_factory,
            warm_state_factory=warm_state_factory,
            config=training_config,
            fidelity_mode=fidelity_mode,
            numerical_failure_protocol=_cfg(ctx, "numerical_failure_protocol", None),
            run_telemetry_v1=_cfg(ctx, "run_telemetry_v1", False),
            timing_profile=_cfg(ctx, "timing_profile", None),
        )
        for worker_id in range(worker_count)
    ]
    return S3PaperRuntimeProviderV1(
        ArbitraryGPaperExecutorV1(
            workers,
            c3=c3,
            arm_identity=arm_identity,
            profile=runtime_profile,
            fidelity_mode=fidelity_mode,
            fidelity_alignment_trace_digest_mode=alignment_trace_digest_mode,
            dataset_identity=dataset_identity,
            model_config_identity=model_config_identity,
            reference_epochs=reference_epochs,
            optimizer_contract=optimizer_contract,
            loader_contract=loader_contract,
            expected_model_seed=expected_model_seed,
            expected_data_seed=expected_data_seed,
            max_phase_b_coexec_size=phase_b_max,
            placement_schema_version=placement_schema_version,
            logical_effective_strategy_digest=logical_effective_strategy_digest,
            placement_estimator_context_digest=placement_estimator_context_digest,
            placement_contract_digest=placement_contract_digest,
            runtime_effective_digest=runtime_effective_digest,
            cost_contract_digest=cost_contract_digest,
            budget_emax_upper_bound=budget_emax_upper_bound,
        ),
        require_c3_artifact=runtime_profile != "runtime_budget_prototype_v1",
    )


def verify_fi_gpu_adapter_receipt_continuity(*, transaction: Any, provider: Any) -> None:
    adapter = getattr(getattr(provider, "executor", None), "c3", None)
    adapter_digest = getattr(adapter, "fi_gpu_layer1_receipt_digest", None)
    if (transaction.fi_gpu_layer1_receipt_digest or None) != (adapter_digest or None):
        raise ValueError("FI GPU Layer 1 receipt digest differs between the transaction and the C3 adapter")
    adapter_instance_digest = getattr(adapter, "fi_gpu_launch_instance_digest", None)
    if (transaction.fi_gpu_launch_instance_digest or None) != (adapter_instance_digest or None):
        raise ValueError("FI GPU launch instance digest differs between the transaction and the C3 adapter")


def build_hierarchical_runtime(
    ctx: StageContext,
    provider: Any,
    *,
    assembly_context: Any = None,
    fi_gpu_layer1_receipt: Any = None,
    fi_gpu_launch_instance: Any = None,
) -> dict[str, Any]:
    from pathlib import Path
    from swiftgnas.runtime.method.prefix_policy_feedback import SyntheticCumulativeFrozenProvider

    is_synthetic = isinstance(provider, SyntheticCumulativeFrozenProvider)
    if _cfg(ctx, "strategy_preset", None) is None:
        raise ValueError(
            "hierarchical runtime requires an explicit strategy preset (--strategy-preset); preset-less runs were made illegal in 0726C phase 2"
        )
    from swiftgnas.policy.strategy_presets import (
        prefix_control_strategy_identity,
        verify_strategy_receipt,
        verify_strategy_runtime_contract,
    )

    fi_arm = str(_cfg(ctx, "fi_sc_acp_smoke_arm", "off"))
    from swiftgnas.policy.strategy_presets import is_runtime_budget_preset

    strategy_receipt = verify_strategy_receipt(ctx.config)
    effective = verify_strategy_runtime_contract(
        strategy_receipt,
        emax=_runtime_budget_emax_from_config(ctx)
        if is_runtime_budget_preset(strategy_receipt.get("preset_id"))
        else None,
    )
    strategy_identity: dict[str, Any] = prefix_control_strategy_identity(strategy_receipt)
    chunking = effective["chunking"]
    if not int(_cfg(ctx, "min_coexec_chunk_size", -1)) == int(chunking["phase_a_min"]) == int(
        chunking["phase_b_min"]
    ) or not int(_cfg(ctx, "max_coexec_chunk_size", -1)) == int(chunking["phase_a_max"]) == int(
        chunking["phase_b_max"]
    ):
        raise ValueError("strategy receipt chunk bounds differ from the runtime contract")
    if int(effective["placement"]["schema_version"]) != 2:
        raise ValueError("strategy receipt requires weighted placement schema version 2")
    if effective["prefix_control"]["suffix_control"]["mode"] != "online_v1":
        raise ValueError("aligned prefix control cannot disable suffix RL")
    if not is_synthetic:
        configured_fidelity = effective["fidelity"]["mode"]
        raw_runtime_fidelity = getattr(getattr(provider, "executor", None), "fidelity_mode", None)
        if raw_runtime_fidelity is None:
            raise ValueError("aligned strategy provider lacks an authenticated fidelity mode")
        if (
            str(configured_fidelity) == "runtime_calibrated_frozen_v1"
            and str(_cfg(ctx, "paper_runtime_profile", "disabled")) == "runtime_budget_prototype_v1"
        ):
            allowed_runtime_fidelity = (
                {"full_train_online_v1"}
                if _runtime_budget_config_from_usage(ctx).is_full_train_baseline
                else {"runtime_calibrated_frozen_v1", "staged_exit_frozen_v1"}
            )
        else:
            allowed_runtime_fidelity = {str(configured_fidelity)}
        if str(raw_runtime_fidelity) not in allowed_runtime_fidelity:
            raise ValueError("strategy receipt fidelity differs from the runtime provider")
    placement_schema_version = int(strategy_receipt["effective_payload"]["placement"]["schema_version"])
    if placement_schema_version != 2:
        raise ValueError("hierarchical runtime requires weighted placement schema version 2")
    from swiftgnas.plan.prefix_chunk_planner import BASELINE_PLACEMENT_POLICY_WEIGHTED, build_weighted_cost_contract

    runtime_budget_profile = str(_cfg(ctx, "paper_runtime_profile", "disabled")) == "runtime_budget_prototype_v1"
    budget_emax = _runtime_budget_emax_from_config(ctx) if runtime_budget_profile else None
    baseline_placement_policy = str(_cfg(ctx, "baseline_placement_policy", BASELINE_PLACEMENT_POLICY_WEIGHTED))
    budget_cost_contract = (
        build_weighted_cost_contract(
            strategy_receipt["effective_payload"],
            emax=budget_emax,
            baseline_placement_policy=baseline_placement_policy,
            noise_cv=_cfg(ctx, "placement_noise_cv", None),
            noise_seed=_cfg(ctx, "placement_noise_seed", None),
        )
        if runtime_budget_profile
        else None
    )
    expected_cost_contract_digest = (
        budget_cost_contract.contract_digest
        if budget_cost_contract is not None
        else build_weighted_cost_contract(strategy_receipt["effective_payload"]).contract_digest
    )
    if not _can_train(ctx):
        raise RuntimeError("hierarchical runtime construction requires dataset graph metadata and registry")
    persistence_mode = str(_cfg(ctx, "prefix_policy_persistence_mode", "final_only"))
    if persistence_mode != "final_only":
        raise ValueError("prefix_policy_persistence_mode must be 'final_only'")
    from swiftgnas.runtime.pipeline.factory import load_dag_template
    from swiftgnas.controllers.rl_dag import RLDAGController
    from swiftgnas.evidence.prefix_policy_artifacts import digest_json
    from swiftgnas.ir.cost import GraphStats as CGraphStats
    from swiftgnas.runtime.method.prefix_policy_transaction import HierarchicalRoundTransaction
    from swiftgnas.policy.hierarchical_prefix_policy import HierarchicalPrefixPolicy
    from swiftgnas.policy.prefix_policy_bank import build_prefix_bank_for_source

    template_path = Path(_cfg(ctx, "dag_template", Path("configs/search_space.json")))
    template = load_dag_template(template_path, config=ctx.config)
    graph_stats = CGraphStats(
        num_nodes=ctx.dataset.num_nodes,
        num_edges=ctx.dataset.edge_index.size(1),
        bytes_per_element=_cfg(ctx, "bytes_per_element", 4),
    )
    input_dim = int(ctx.dataset.input_shape[-1])
    from swiftgnas.plan.prefix_chunk_planner import placement_estimator_context_payload

    placement_estimator_context_digest = digest_json(
        placement_estimator_context_payload(graph_stats=graph_stats, input_dim=input_dim, registry=ctx.registry)
    )
    bank = build_prefix_bank_for_source(
        str(_cfg(ctx, "prefix_bank_source", "canonical_operator_cover_v1")),
        template,
        ctx.registry,
        graph_stats=graph_stats,
        input_dim=input_dim,
        template_hash_hex=template_path,
        calibration=_cfg(ctx, "calibration", None),
        **{"initial_recipe_id": _cfg(ctx, "prefix_round_schedule", {}).get("initial_recipe_id")}
        if _cfg(ctx, "prefix_round_schedule", None) is not None
        and _cfg(ctx, "prefix_round_schedule", {}).get("initial_recipe_id") is not None
        else {},
    )
    gpu_count = int(_cfg(ctx, "gpu_count", 1))
    policy_seed = int(_cfg(ctx, "prefix_policy_seed", 0))
    active_prefix_count_mode = str(_cfg(ctx, "active_prefix_count_mode", "fixed_gpu"))
    policy_kwargs: dict[str, Any] = {}
    if active_prefix_count_mode == "fixed_logical_v2":
        policy_kwargs = {
            "active_prefix_count_mode": active_prefix_count_mode,
            "active_prefix_count": _cfg(ctx, "active_prefix_count", None),
            "round_proposal_budget": _cfg(ctx, "round_proposal_budget", None),
        }
    from swiftgnas.policy.seeded_catalog_policy import SELECTION_MODES as _SEEDED_SELECTION_MODES

    prefix_selection_mode = str(_cfg(ctx, "prefix_selection_mode", "preset_v3"))
    if prefix_selection_mode == "roundwise_prefix_explore_reuse_v1":
        from swiftgnas.policy.roundwise_policy import RoundSchedule, RoundwisePrefixPolicy

        if str(getattr(bank, "source", "")) != "balanced_prefix24_v1":
            raise ValueError("roundwise_prefix_explore_reuse_v1 requires the balanced_prefix24_v1 bank")
        num_rounds_cfg = int(_cfg(ctx, "rl_num_rounds", None) or 0)
        active_cfg = int(_cfg(ctx, "active_prefix_count", 0) or 0)
        policy = RoundwisePrefixPolicy(
            bank,
            policy_seed=policy_seed,
            search_seed=int(_cfg(ctx, "seed", 0)),
            schedule=RoundSchedule.resolve(
                _cfg(ctx, "prefix_round_schedule", None), rounds=num_rounds_cfg, active_prefix_count=active_cfg
            ),
            round_proposal_budget=int(_cfg(ctx, "round_proposal_budget", 0) or 0),
            strategy_identity_v1=strategy_identity,
            numerical_failure_protocol=_cfg(ctx, "numerical_failure_protocol", None),
        )
    elif prefix_selection_mode in _SEEDED_SELECTION_MODES:
        from swiftgnas.policy.seeded_catalog_policy import SeededCatalogPolicy, SeededExpansionConfig

        policy = SeededCatalogPolicy(
            policy_seed=policy_seed,
            selection_mode=prefix_selection_mode,
            active_prefix_count=int(_cfg(ctx, "active_prefix_count", 8)),
            round_proposal_budget=int(_cfg(ctx, "round_proposal_budget", 64)),
            expansion=SeededExpansionConfig(
                enabled=bool(_cfg(ctx, "prefix_expansion_enabled", False)),
                max_new_entries=int(_cfg(ctx, "prefix_expansion_max_new_entries", 8)),
            ),
            bank_id=str(bank.bank_id),
            strategy_identity_v1=strategy_identity,
        )
    else:
        policy = HierarchicalPrefixPolicy(
            bank_id=bank.bank_id,
            entries=bank.entries,
            gpu_count=gpu_count,
            policy_seed=policy_seed,
            control=str(_cfg(ctx, "prefix_policy_control", "s2_v1")),
            strategy_identity_v1=strategy_identity,
            **policy_kwargs,
        )
    controller = RLDAGController.build_hierarchical(
        template,
        ctx.registry,
        seed=int(_cfg(ctx, "torch_seed", 3000)),
        proposal_seed=policy_seed,
        prefix_bank=bank.as_prefix_bank(),
    )
    config_identity = digest_json(policy.logical_identity)
    dispatch = provider.dispatch if hasattr(provider, "dispatch") else None
    if is_synthetic and active_prefix_count_mode == "fixed_logical_v2":

        def dispatch(
            proposals: Sequence[Any],
            *,
            attempt_id: str,
            placement: Any,
            expected_owner_claims: Mapping[str, Mapping[str, Any]],
        ) -> tuple[Any, ...]:
            if placement is None or not expected_owner_claims:
                raise RuntimeError("v2 synthetic dispatch requires placement and owner claims")
            from swiftgnas.plan.prefix_chunk_planner import verify_placement_plan_for_dispatch

            verify_placement_plan_for_dispatch(
                placement,
                proposals=proposals,
                attempt_id=attempt_id,
                expected_schema_version=placement_schema_version,
                expected_estimator_context_digest=placement_estimator_context_digest,
                expected_placement_contract_digest=strategy_receipt["placement_contract_digest"],
                expected_runtime_effective_digest=strategy_receipt["runtime_effective_digest"],
                expected_cost_contract_digest=expected_cost_contract_digest,
            )
            outcomes = provider.evaluate(proposals, round_id=int(proposals[0].round_id), attempt_id=attempt_id)
            return tuple(
                (
                    replace(
                        outcome,
                        metadata={
                            **dict(outcome.metadata),
                            "candidate_owner_claim_v1": dict(expected_owner_claims[outcome.proposal_id]),
                        },
                    )
                    for outcome in outcomes
                )
            )

    code_identity_record: dict[str, Any] | None = None
    backfill_mode = str(_cfg(ctx, "fi_sc_acp_partial_anytime_backfill_mode", "off"))
    backfill_protocol = None
    backfill_metadata: dict[str, Any] | None = None
    if backfill_mode == "capture_only":
        raise ValueError("partial-anytime backfill capture requires the c_phasea_active arm")
    transaction_kwargs: dict[str, Any] = {
        "controller": controller,
        "policy": policy,
        "bank": bank,
        "provider": provider,
        "registry": ctx.registry,
        "graph_stats": graph_stats,
        "input_dim": input_dim,
        "prefix_depth": 1,
        "model_seed": int(_cfg(ctx, "torch_seed", 3000)),
        "data_seed": int(_cfg(ctx, "seed", 0)),
        "config_identity": config_identity,
        "worker_count": gpu_count,
        "weighted_strategy_receipt": strategy_receipt,
        "calibration": _cfg(ctx, "calibration", None),
        "fi_assembly_context": None,
        "fi_gpu_layer1_receipt_digest": None,
        "fi_gpu_launch_instance_digest": None,
        **(
            {
                "min_chunk_size": int(_cfg(ctx, "min_coexec_chunk_size", 3)),
                "max_chunk_size": int(_cfg(ctx, "max_coexec_chunk_size", 8)),
            }
            if active_prefix_count_mode == "fixed_logical_v2"
            else {}
        ),
        "partial_anytime_backfill_protocol": backfill_protocol,
        **({"execution_retry_disabled": True} if runtime_budget_profile else {}),
        **({} if budget_cost_contract is None else {"budget_cost_contract": budget_cost_contract}),
    }
    try:
        transaction = HierarchicalRoundTransaction(
            **transaction_kwargs,
            production=not is_synthetic,
            feedback_mode="legacy",
            fi_sc_acp_arm=fi_arm,
            numerical_failure_protocol=_cfg(ctx, "numerical_failure_protocol", None),
        )
    except Exception:
        if backfill_protocol is not None:
            backfill_protocol.close()
        raise
    try:
        pass
    except Exception:
        if backfill_protocol is not None:
            backfill_protocol.close()
        raise
    fidelity_budget_config = None
    if runtime_budget_profile:
        from swiftgnas.runtime.method.fidelity_budget import FidelityBudgetConfigV1

        budget = _cfg(ctx, "fidelity_budget", None)
        fidelity_budget_config = (
            budget if isinstance(budget, FidelityBudgetConfigV1) else FidelityBudgetConfigV1.from_mapping(budget)
        )
    return {
        "transaction": transaction,
        "dispatch": dispatch,
        "policy": policy,
        "bank": bank,
        "artifacts": None,
        "config_identity": config_identity,
        "persistence_mode": persistence_mode,
        "strategy_preset_receipt": strategy_receipt or None,
        "strategy_identity": strategy_identity,
        "partial_anytime_backfill": backfill_metadata,
        "partial_anytime_backfill_protocol": backfill_protocol,
        **({} if fidelity_budget_config is None else {"fidelity_budget_config": fidelity_budget_config}),
        **({} if code_identity_record is None else {"code_identity": code_identity_record}),
    }
