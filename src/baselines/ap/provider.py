from __future__ import annotations
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any
from swiftgnas.execution.eval_streaming import bind_streaming_inference, training_streaming_kwargs
from swiftgnas.execution.trainers.eval_timing import validate_eval_timing_observation
from swiftgnas.execution.trainers.telemetry_journal import telemetry_runtime_options
from swiftgnas.runtime.method.fidelity_budget import BUDGET_STAGE_FULL_TRAIN_ONLINE
from baselines.ap.executor import (
    ONLINE_FULL_TRAIN_ACTOR_CONFIG_SCHEMA,
    ONLINE_FULL_TRAIN_ENDPOINT_PROTOCOL,
    ONLINE_FULL_TRAIN_PROTOCOL,
    ONLINE_FULL_TRAIN_PROVIDER_NAME,
    ONLINE_FULL_TRAIN_RAY_SESSION_KIND,
    ONLINE_FULL_TRAIN_ROUND_SCHEMA,
    ONLINE_FULL_TRAIN_SUMMARY_SCHEMA,
    FullTrainCandidateFailureV1,
    FullTrainCandidateResultV1,
    FullTrainWorkerV1,
    LocalFullTrainWorkerV1,
    OnlineFullTrainExecutionV1,
    OnlineFullTrainProviderV1,
    ParallelRemoteWorkerExecutorV1,
    full_train_checkpoint_identity_v1,
)
from swiftgnas.runtime.method.paper_runtime import NoValidFinalCandidateError


def online_full_train_ray_flow(config: Any, *, device: Any) -> bool:
    return (
        bool(getattr(config, "_online_full_train_flow", False))
        and int(getattr(config, "gpu_count", 1)) > 1
        and str(device).startswith("cuda")
        and bool(getattr(config, "use_arch_proxy_backend", False))
    )


def online_full_train_actor_config_v1(config: Any, *, device: Any) -> dict[str, Any]:
    epochs_source: Any = getattr(config, "_online_full_train_epochs", None)
    epochs: Any = epochs_source() if callable(epochs_source) else epochs_source
    if epochs is None:
        raise ValueError("online full-train actor config requires the baseline full_train_epochs")
    fan_out = getattr(config, "fan_out", None)
    return {
        "schema": ONLINE_FULL_TRAIN_ACTOR_CONFIG_SCHEMA,
        "schema_version": 1,
        "expected_device": "cuda" if str(device).startswith("cuda") else "cpu",
        "worker_count": int(getattr(config, "gpu_count", 1)),
        "full_train_epochs": int(epochs),
        "lr": float(getattr(config, "lr", 0.01)),
        "weight_decay": float(getattr(config, "weight_decay", 0.0005)),
        "batch_size": getattr(config, "batch_size", None),
        "fan_out": None if fan_out is None else list(fan_out),
        "eval_device": getattr(config, "eval_device", None),
        **training_streaming_kwargs(getattr(config, "eval_streaming", None)),
        "retain_champion": bool(
            getattr(config, "champion_test_endpoint", False) or getattr(config, "retain_champion_for_comparison", False)
        ),
        "execution_determinism_mode": str(getattr(config, "execution_determinism_mode", "throughput_v1")),
        **telemetry_runtime_options(
            getattr(config, "run_telemetry_v1", False), getattr(config, "timing_profile", None)
        ),
        **(
            {"numerical_failure_protocol": config.numerical_failure_protocol}
            if getattr(config, "numerical_failure_protocol", None)
            else {}
        ),
    }


def online_full_train_ray_workers_from_session(
    session: Any, *, worker_count: int, full_train_epochs: int, retain_champion: bool
) -> tuple[FullTrainWorkerV1, ...]:
    if session is None:
        raise RuntimeError(
            "online full-train baseline multi-GPU execution requires the arm-scoped Ray actor session (OnlineFullTrainRaySessionV1) on the stage context; the CLI starts it for gpu_count>1"
        )
    if getattr(session, "session_kind", None) != ONLINE_FULL_TRAIN_RAY_SESSION_KIND:
        raise RuntimeError(
            "online full-train baseline received a foreign backend session (the U ArchProxy actors are not the baseline executor); expected OnlineFullTrainRaySessionV1"
        )
    if bool(getattr(session, "closed", True)):
        raise RuntimeError("online full-train baseline received a closed Ray actor session")
    workers = tuple(getattr(session, "workers", ()) or ())
    if int(getattr(session, "worker_count", -1)) != int(worker_count) or len(workers) != int(worker_count):
        raise RuntimeError("online full-train Ray actor session worker count differs from gpu_count")
    if [int(worker.worker_id) for worker in workers] != list(range(int(worker_count))):
        raise RuntimeError("online full-train Ray actor handles must be numbered 0..W-1 in order")
    actor_config = getattr(session, "actor_config", None)
    if not isinstance(actor_config, Mapping):
        raise RuntimeError("online full-train Ray actor session lacks its actor config snapshot")
    if int(actor_config.get("full_train_epochs", -1)) != int(full_train_epochs):
        raise RuntimeError("online full-train Ray actors were configured for a different E_F than this arm")
    if bool(actor_config.get("retain_champion")) != bool(retain_champion):
        raise RuntimeError(
            "online full-train Ray actors retain-champion policy differs from this arm's champion_test_endpoint/retain_champion_for_comparison retention"
        )
    return workers


def online_full_train_placement_contract(ctx: Any) -> dict[str, Any]:
    from swiftgnas.runtime.pipeline.paper_assembly import _cfg, _runtime_budget_emax_from_config
    from swiftgnas.evidence.prefix_policy_artifacts import digest_json
    from swiftgnas.ir.cost import GraphStats
    from swiftgnas.plan.prefix_chunk_planner import (
        BASELINE_PLACEMENT_POLICY_WEIGHTED,
        build_weighted_cost_contract,
        placement_estimator_context_payload,
    )
    from swiftgnas.policy.strategy_presets import verify_strategy_receipt

    strategy_receipt = verify_strategy_receipt(ctx.config)
    cost_contract_digest = build_weighted_cost_contract(
        strategy_receipt["effective_payload"],
        emax=_runtime_budget_emax_from_config(ctx),
        baseline_placement_policy=str(_cfg(ctx, "baseline_placement_policy", BASELINE_PLACEMENT_POLICY_WEIGHTED)),
    ).contract_digest
    placement_estimator_context_digest = digest_json(
        placement_estimator_context_payload(
            graph_stats=GraphStats(
                num_nodes=ctx.dataset.num_nodes,
                num_edges=ctx.dataset.edge_index.size(1),
                bytes_per_element=_cfg(ctx, "bytes_per_element", 4),
            ),
            input_dim=int(ctx.dataset.input_shape[-1]),
            registry=ctx.registry,
        )
    )
    return {
        "strategy_receipt": strategy_receipt,
        "placement_schema_version": int(strategy_receipt["effective_payload"]["placement"]["schema_version"]),
        "placement_estimator_context_digest": placement_estimator_context_digest,
        "placement_contract_digest": str(strategy_receipt["placement_contract_digest"]),
        "runtime_effective_digest": str(strategy_receipt["runtime_effective_digest"]),
        "cost_contract_digest": cost_contract_digest,
    }


def build_online_full_train_provider(arm: Any, ctx: Any) -> OnlineFullTrainProviderV1:
    from swiftgnas.runtime.pipeline.paper_assembly import _cfg, _runtime_budget_config_from_usage
    from swiftgnas.evidence.prefix_policy_artifacts import digest_json

    if ctx.dataset is None or ctx.registry is None:
        raise RuntimeError("online full-train baseline requires dataset and registry")
    usage = _runtime_budget_config_from_usage(ctx)
    if not usage.is_full_train_baseline:
        raise ValueError("online full-train provider requires the fidelity_budget full_train_baseline usage")
    if not bool(_cfg(ctx, "validation_only_seal", False)):
        raise ValueError("online full-train baseline runs only under the validation-only sealed budget preset")
    placement_mode = str(_cfg(ctx, "active_prefix_count_mode", "fixed_gpu"))
    if placement_mode != "fixed_logical_v2":
        raise ValueError(
            "online full-train baseline requires active_prefix_count_mode=fixed_logical_v2 (the owner-aware public-cost placement seam); placement-free fixed_gpu execution is not supported"
        )
    gpu_count = int(_cfg(ctx, "gpu_count", 1))
    if gpu_count < 1:
        raise ValueError("online full-train baseline requires gpu_count >= 1")
    contract = online_full_train_placement_contract(ctx)
    strategy_receipt = contract["strategy_receipt"]
    retain = bool(_cfg(ctx, "champion_test_endpoint", False) or _cfg(ctx, "retain_champion_for_comparison", False))
    workers: Sequence[FullTrainWorkerV1]
    worker_executor = None
    if gpu_count == 1:
        workers = [
            LocalFullTrainWorkerV1(
                0,
                dataset=ctx.dataset,
                registry=ctx.registry,
                device=str(ctx.device),
                lr=float(_cfg(ctx, "lr", 0.01)),
                weight_decay=float(_cfg(ctx, "weight_decay", 0.0005)),
                batch_size=_cfg(ctx, "batch_size", None),
                fan_out=_cfg(ctx, "fan_out", None),
                eval_device=_cfg(ctx, "eval_device", None),
                **training_streaming_kwargs(_cfg(ctx, "eval_streaming", None)),
                retain_champion=retain,
                numerical_failure_protocol=_cfg(ctx, "numerical_failure_protocol", None),
                run_telemetry_v1=_cfg(ctx, "run_telemetry_v1", False),
                timing_profile=_cfg(ctx, "timing_profile", None),
            )
        ]
    else:
        if not bool(_cfg(ctx, "use_arch_proxy_backend", False)):
            raise NotImplementedError(
                f"online full-train baseline multi-GPU execution (gpu_count={gpu_count}) requires use_arch_proxy_backend=true (Ray architecture-parallel RayFullTrainWorkerV1 actors, one GPU each, consuming the public-cost placement); run with gpu_count=1 for the in-process baseline"
            )
        if not str(ctx.device).startswith("cuda"):
            raise NotImplementedError(
                f"online full-train baseline multi-GPU execution (gpu_count={gpu_count}) requires a CUDA driver device, got {str(ctx.device)!r}; CPU verification runs with gpu_count=1"
            )
        workers = online_full_train_ray_workers_from_session(
            getattr(ctx, "paper_runtime_session", None),
            worker_count=gpu_count,
            full_train_epochs=int(usage.full_train_epochs),
            retain_champion=retain,
        )
        worker_executor = ParallelRemoteWorkerExecutorV1()
    arm_identity = digest_json(
        {
            "schema": "OnlineFullTrainArmIdentityV1",
            "arm": str(getattr(arm, "name", arm)),
            "provider": ONLINE_FULL_TRAIN_PROVIDER_NAME,
            "full_train_epochs": int(usage.full_train_epochs),
            "gpu_count": gpu_count,
            "strategy_digest": str(strategy_receipt["effective_strategy_digest"]),
        }
    )
    return OnlineFullTrainProviderV1(
        workers=workers,
        epochs=int(usage.full_train_epochs),
        arm_identity=arm_identity,
        placement_schema_version=contract["placement_schema_version"],
        placement_estimator_context_digest=contract["placement_estimator_context_digest"],
        placement_contract_digest=contract["placement_contract_digest"],
        runtime_effective_digest=contract["runtime_effective_digest"],
        cost_contract_digest=contract["cost_contract_digest"],
        eval_device=_cfg(ctx, "eval_device", None),
        worker_executor=worker_executor,
    )


def summarize_online_full_train_search(
    *,
    provider: OnlineFullTrainProviderV1,
    all_results: Sequence[tuple[Any, float]],
    top_k: int,
    num_rounds: int,
    groups: int,
    round_proposal_budget: int,
) -> dict[str, Any]:
    rows_by_id: dict[str, Any] = {}
    failure_rows_by_id: dict[str, FullTrainCandidateFailureV1] = {}
    for execution in provider.executions:
        for row in execution.results:
            if row.proposal_id in rows_by_id or row.proposal_id in failure_rows_by_id:
                raise ValueError(f"online full-train search evaluated {row.proposal_id!r} twice")
            if isinstance(row, FullTrainCandidateFailureV1):
                failure_rows_by_id[row.proposal_id] = row
                continue
            rows_by_id[row.proposal_id] = row
    archive_entries = []
    for candidate, score in all_results:
        proposal_id = str(candidate.proposal.proposal_id)
        row = rows_by_id.get(proposal_id)
        if row is None:
            raise ValueError(f"online full-train archive lacks the executed row for {proposal_id!r}")
        if abs(float(row.validation_accuracy) - float(score)) > 1e-12:
            raise ValueError(f"online full-train archive score differs from the executed row for {proposal_id!r}")
        archive_entries.append(
            {
                "proposal_id": proposal_id,
                "validation_accuracy": float(row.validation_accuracy),
                "selection_score": float(row.validation_accuracy),
                "trained_epochs": int(row.trained_epochs),
                "score_epochs": int(row.trained_epochs),
                "worker_id": int(row.worker_id),
                "checkpoint_identity": row.checkpoint_identity,
                "model_seed": int(row.model_seed),
                "wall_seconds": float(row.wall_seconds),
                "eval_seconds": float(row.eval_seconds),
                "budget_stage": BUDGET_STAGE_FULL_TRAIN_ONLINE,
            }
        )
    if len(archive_entries) != len(rows_by_id):
        raise ValueError("online full-train archive does not cover every executed candidate")
    archive_entries.sort(key=lambda entry: (-entry["validation_accuracy"], entry["proposal_id"]))
    selected = archive_entries[: int(top_k)]
    champion = archive_entries[0] if archive_entries else None
    if champion is None and (rows_by_id or failure_rows_by_id):
        raise NoValidFinalCandidateError(
            f"online full-train search produced no valid candidate ({len(failure_rows_by_id)} explicit numerical-failure terminals)",
            failures=[
                {"proposal_id": row.proposal_id, "numerical_failure": dict(row.numerical_failure)}
                for row in failure_rows_by_id.values()
            ],
        )
    numerical_failure_vector = [
        {
            "proposal_id": row.proposal_id,
            "worker_id": row.worker_id,
            "trained_epochs": int(row.trained_epochs),
            "wall_seconds": float(row.wall_seconds),
            "numerical_failure": dict(row.numerical_failure),
        }
        for row in sorted(failure_rows_by_id.values(), key=lambda item: item.proposal_id)
    ]
    busy = sum((float(item.telemetry["worker_seconds"]["busy"]) for item in provider.executions))
    eval_seconds = sum((float(item.telemetry["worker_seconds"]["eval"]) for item in provider.executions))
    inclusive = sum((float(item.telemetry["full_train_inclusive_seconds"]) for item in provider.executions))
    observations = [
        observation for item in provider.executions for observation in item.telemetry.get("run_telemetry_v1", [])
    ]
    return {
        **({"run_telemetry_v1": observations} if observations else {}),
        "schema": ONLINE_FULL_TRAIN_SUMMARY_SCHEMA,
        "schema_version": 1,
        "provider": ONLINE_FULL_TRAIN_PROVIDER_NAME,
        "protocol": ONLINE_FULL_TRAIN_PROTOCOL,
        "execution": provider.executions[0].telemetry["execution"] if provider.executions else None,
        "worker_count": len(provider.workers),
        "full_train_epochs": int(provider.epochs),
        "num_rounds": int(num_rounds),
        "rounds_executed": len(provider.executions),
        "active_prefix_count": int(groups),
        "round_proposal_budget": int(round_proposal_budget),
        "candidate_count": len(archive_entries) + len(failure_rows_by_id),
        "expected_candidate_count": int(num_rounds) * int(round_proposal_budget),
        "full_model_epoch_units": len(archive_entries) * int(provider.epochs)
        + sum((row.trained_epochs for row in failure_rows_by_id.values())),
        "candidate_scorings": len(archive_entries),
        "feedback_source": "own_full_training_validation_accuracy_at_full_depth_v1",
        "final_stage": "none_champion_selected_in_search_v1",
        "selection_contract": "validation_accuracy_desc_then_proposal_id_v1",
        "archive_entries": archive_entries,
        "selected_entries": selected,
        "selected_proposal_ids": [entry["proposal_id"] for entry in selected],
        "champion": champion,
        **(
            {
                "numerical_failure_count": len(numerical_failure_vector),
                "numerical_failure_vector": numerical_failure_vector,
            }
            if numerical_failure_vector
            else {}
        ),
        "timing": {
            "worker_busy_seconds_total": busy,
            "worker_eval_seconds_total": eval_seconds,
            "worker_non_eval_seconds_total": busy - eval_seconds,
            "inclusive_seconds_total": inclusive,
            "per_round_inclusive_seconds": [
                float(item.telemetry["full_train_inclusive_seconds"]) for item in provider.executions
            ],
            "eval_accounting": str(provider.worker_executor.eval_accounting),
        },
    }


def complete_online_full_train_selection(
    records: Sequence[Any], scores: Mapping[int, Any], ctx: Any, *, prev_result: Any
) -> dict[str, Any]:
    from swiftgnas.runtime.pipeline.paper_assembly import _cfg

    if prev_result is None:
        raise RuntimeError("online full-train selection requires the search stage result")
    provider = prev_result.extra.get("online_full_train_provider")
    try:
        summary = (
            prev_result.extra.get("prefix_policy_runtime", {}).get("paper_runtime", {}).get("online_full_train_summary")
        )
        if not isinstance(summary, Mapping) or provider is None:
            raise RuntimeError("online full-train selection requires the baseline summary and provider handle")
        entries = {str(entry["proposal_id"]): dict(entry) for entry in summary["archive_entries"]}
        ranked_records = sorted(
            records,
            key=lambda record: (
                -float(entries[str(record.candidate.proposal.proposal_id)]["validation_accuracy"]),
                str(record.candidate.proposal.proposal_id),
            ),
        )
        vector: list[dict[str, Any]] = []
        checkpoint_identities: dict[str, str] = {}
        for record in ranked_records:
            proposal_id = str(record.candidate.proposal.proposal_id)
            entry = entries.get(proposal_id)
            if entry is None:
                raise RuntimeError(f"online full-train selection lacks the executed row for {proposal_id!r}")
            score = scores[record.idx]
            score.final_val = float(entry["validation_accuracy"])
            score.final_test = None
            checkpoint_identities[proposal_id] = str(entry["checkpoint_identity"])
            vector.append(
                {
                    "proposal_id": proposal_id,
                    "validation_accuracy": float(entry["validation_accuracy"]),
                    "checkpoint_identity": str(entry["checkpoint_identity"]),
                    "worker_id": int(entry["worker_id"]),
                    "trained_epochs": int(entry["trained_epochs"]),
                }
            )
        if not vector:
            raise RuntimeError("online full-train selection received no admitted candidates")
        champion = vector[0]
        if summary.get("champion") and str(summary["champion"]["proposal_id"]) != champion["proposal_id"]:
            raise RuntimeError("online full-train champion differs between the search summary and the admitted records")
        worker_count = len(provider.workers)
        endpoint: dict[str, Any] | None = None
        endpoint_eval_seconds = 0.0
        try:
            if bool(_cfg(ctx, "champion_test_endpoint", False)):
                retained = provider.retained_champions()
                owners = [
                    worker_id
                    for worker_id, item in retained.items()
                    if str(item["proposal_id"]) == champion["proposal_id"]
                    and str(item["checkpoint_identity"]) == champion["checkpoint_identity"]
                ]
                if len(owners) != 1:
                    raise RuntimeError("the search champion model is not retained by exactly one worker")
                started = time.perf_counter()
                row = provider.evaluate_retained_champion(
                    worker_id=owners[0],
                    proposal_id=champion["proposal_id"],
                    checkpoint_identity=champion["checkpoint_identity"],
                    eval_device=_cfg(ctx, "eval_device", None),
                )
                endpoint_eval_seconds = float(row["eval_seconds"])
                endpoint_observation = row.get("eval_timing")
                if endpoint_observation is not None:
                    validate_eval_timing_observation(endpoint_observation)
                endpoint = {
                    **bind_streaming_inference(_cfg(ctx, "eval_streaming", None), row),
                    "schema": "ChampionTestEndpointV1",
                    "schema_version": 1,
                    "proposal_id": champion["proposal_id"],
                    "selection_val_accuracy": float(champion["validation_accuracy"]),
                    "endpoint_val_accuracy": float(row["validation_accuracy"]),
                    "test_accuracy": float(row["test_accuracy"]),
                    "checkpoint_identity": champion["checkpoint_identity"],
                    "protocol": ONLINE_FULL_TRAIN_ENDPOINT_PROTOCOL,
                    "final_epochs": int(champion["trained_epochs"]),
                    "endpoint_wall_seconds": time.perf_counter() - started,
                    "endpoint_eval_seconds": endpoint_eval_seconds,
                    "endpoint_eval_seconds_source": "retained_search_champion_eval_timer_v1",
                    "search_and_selection_test_free": True,
                    **(
                        {"endpoint_eval_timing": dict(endpoint_observation)} if endpoint_observation is not None else {}
                    ),
                }
        finally:
            pass
        certification = {
            "schema": "OnlineFullTrainSelectionCertificationV1",
            "schema_version": 1,
            "selection_source": "search_full_training_validation_accuracy_no_f_stage_v1",
            "final_selection_contract": "validation_desc_proposal_id_v1",
            "final_result_vector": vector,
            "final_result_proposal_ids": [item["proposal_id"] for item in vector],
            "final_ranked_proposal_ids": [item["proposal_id"] for item in vector],
            "selected_final_proposal_id": champion["proposal_id"],
            "requested_k": len(vector),
            "achieved_k": len(vector),
            "missing_count": 0,
            "duplicate_count": 0,
            "unknown_count": 0,
            "partial_count": 0,
            "failure_count": 0,
            "fallback_count": 0,
            "migration_count": 0,
            "fresh_final_retrain_executed": False,
        }
        final_executor = {
            "schema_version": 1,
            "protocol": "online_full_train_no_f_stage_v1",
            "requested_k": 0,
            "achieved_k": 0,
            "no_f_stage": True,
            "complete": True,
            "fallback_count": 0,
            "available_worker_count": worker_count,
            "effective_worker_count": 0,
            "idle_worker_count": worker_count,
            "assignment_policy": "none_no_f_stage_v1",
            "validation_only_seal": True,
            "final_stage_segments_v1": {
                "schema": "FinalStageSegmentDecompositionV1",
                "schema_version": 1,
                "source": "no_f_stage_online_full_train_v1",
                "candidate_count": 0,
                "model_build_seconds": 0.0,
                "train_seconds": 0.0,
                "eval_seconds": 0.0,
                "total_seconds": 0.0,
                "per_candidate": [],
                "note": "the online full-train baseline trains no fresh F model; its champion is the search-time model",
            },
        }
        return {
            "final_executor": final_executor,
            "final_assignments": {},
            "final_checkpoint_identities": checkpoint_identities,
            "final_complete_vector_certification": certification,
            **({} if endpoint is None else {"champion_test_endpoint": endpoint}),
        }
    finally:
        _clear = getattr(provider, "clear_retained_champions", None)
        if callable(_clear):
            _primary = sys.exc_info()[1]
            try:
                _clear()
            except Exception as cleanup_exc:
                if _primary is not None:
                    _primary.add_note(f"retained-champion cleanup also failed: {cleanup_exc}")
                else:
                    raise


__all__ = [
    "FullTrainCandidateResultV1",
    "FullTrainWorkerV1",
    "LocalFullTrainWorkerV1",
    "ONLINE_FULL_TRAIN_ENDPOINT_PROTOCOL",
    "ONLINE_FULL_TRAIN_PROTOCOL",
    "ONLINE_FULL_TRAIN_PROVIDER_NAME",
    "ONLINE_FULL_TRAIN_ROUND_SCHEMA",
    "ONLINE_FULL_TRAIN_SUMMARY_SCHEMA",
    "OnlineFullTrainExecutionV1",
    "OnlineFullTrainProviderV1",
    "ParallelRemoteWorkerExecutorV1",
    "build_online_full_train_provider",
    "complete_online_full_train_selection",
    "full_train_checkpoint_identity_v1",
    "online_full_train_actor_config_v1",
    "online_full_train_placement_contract",
    "online_full_train_ray_flow",
    "online_full_train_ray_workers_from_session",
    "summarize_online_full_train_search",
]
