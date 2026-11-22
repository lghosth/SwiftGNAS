from __future__ import annotations
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from swiftgnas.runtime.pipeline.paper_assembly import (
    _can_train,
    _cfg,
    build_hierarchical_runtime,
    build_paper_provider,
    train_final_independent,
)
from swiftgnas.runtime.pipeline.pipeline import StageContext, StageResult
from swiftgnas.runtime.pipeline.record import CandidateScores, EvalRecord


def _c3_arm_artifact_binding_v1(
    *,
    provider: Any,
    arm_name: str,
    runtime_profile: str,
    executions: Sequence[Any],
    gpu_launch_receipts_digest: str | None = None,
) -> dict[str, Any]:
    executor = getattr(provider, "executor", None)
    c3 = getattr(executor, "c3", None)
    artifact_path = Path(str(getattr(c3, "artifact_path", "") or ""))
    arm_identity = str(getattr(executor, "arm_identity", "") or "")
    if not arm_identity or len(arm_identity) != 64:
        raise ValueError("paper runtime lacks a valid arm identity for C3 artifact binding")
    if not artifact_path.is_file():
        raise ValueError(f"paper runtime C3 artifact is missing: {artifact_path}")
    records = [json.loads(line) for line in artifact_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any((str(record.get("arm_identity", "")) != arm_identity for record in records)):
        raise ValueError("C3 artifact contains a record owned by a different arm")
    published_round_digests = [
        str(item.telemetry["c3_artifact_digest"])
        for item in executions
        if item.telemetry.get("c3_artifact_publication_status") == "published"
    ]
    record_digests = [str(record.get("artifact_digest", "")) for record in records]
    if runtime_profile != "u_no_c3" and len(published_round_digests) != len(executions):
        raise ValueError("C3-enabled paper runtime lacks published evidence for every round")
    if record_digests != published_round_digests:
        raise ValueError("C3 artifact records differ from the published round evidence vector")
    from swiftgnas.evidence.prefix_policy_artifacts import digest_json

    layout = f"c3-arms-v1/{arm_identity}/c3-decisions.jsonl"
    if artifact_path.as_posix().endswith(layout) is False:
        raise ValueError("C3 artifact path does not follow the arm-scoped layout")
    canonical_records = sorted(
        records,
        key=lambda record: (
            str(record.get("arm_identity", "")),
            int(record.get("round_id", -1)),
            str(record.get("attempt_id", "")),
        ),
    )
    fi_identity_digest = str(getattr(c3, "fi_identity_digest", "unavailable"))
    if getattr(c3, "gpu_authorized_execution_identity_digest", None) is not None and (not gpu_launch_receipts_digest):
        raise ValueError("authorized FI GPU C3 binding requires the persisted launch receipts digest")
    return {
        "schema": "C3ArmArtifactBindingV1",
        "schema_version": 1,
        "arm_name": arm_name,
        "arm_identity": arm_identity,
        "profile": runtime_profile,
        "relative_path": layout,
        "resolved_path": str(artifact_path),
        "artifact_schema": "C3FidelityArtifactV1",
        "record_count": len(records),
        "jsonl_record_vector_digest": digest_json(canonical_records),
        "round_artifact_digests": record_digests,
        "publication_status": "published" if records else "disabled_by_preset",
        **(
            {}
            if fi_identity_digest == "unavailable"
            else {"fi_sc_acp_identity_digest": fi_identity_digest, "fi_sc_acp_smoke_arm": str(getattr(c3, "arm", ""))}
        ),
        **(
            {}
            if getattr(c3, "gpu_authorized_execution_identity_digest", None) is None
            else {
                "fi_gpu_authorized_execution_identity_digest": str(c3.gpu_authorized_execution_identity_digest),
                "fi_gpu_layer1_receipt_digest": str(c3.fi_gpu_layer1_receipt_digest),
                "fi_gpu_launch_instance_digest": str(c3.fi_gpu_launch_instance_digest),
                "fi_gpu_launch_receipts_digest": str(gpu_launch_receipts_digest),
            }
        ),
    }


def _online_full_train_usage(ctx: StageContext) -> bool:
    budget = _cfg(ctx, "fidelity_budget", None)
    if budget is None:
        return False
    from swiftgnas.runtime.pipeline.paper_assembly import _runtime_budget_config_from_usage

    return bool(_runtime_budget_config_from_usage(ctx).is_full_train_baseline)


def _paper_round_metrics_v1(round_results: Sequence[Any], executions: Sequence[Any]) -> list[dict[str, Any]]:
    from swiftgnas.runtime.pipeline.rl_search_assembly import round_to_metrics_dict

    if len(round_results) != len(executions):
        raise RuntimeError("paper round result/execution timing coverage mismatch")
    rows: list[dict[str, Any]] = []
    for round_result, execution in zip(round_results, executions, strict=True):
        row = round_to_metrics_dict(round_result)
        timing = dict(execution.telemetry)
        direct3 = timing.get("fidelity_mode") == "direct_frozen_coexec_3_v1"
        budget_mode = timing.get("fidelity_mode") in ("runtime_calibrated_frozen_v1", "staged_exit_frozen_v1")
        if timing.get("fidelity_mode") == "full_train_online_v1":
            observed_count = timing.get("full_train_count", -1)
            if int(observed_count) != int(round_result.candidates_evaluated):
                raise RuntimeError("online full-train round timing count differs from committed outcomes")
            worker_count = int(timing["worker_count"])
            busy = dict(timing.get("full_train_per_worker_busy_seconds", {}))
            per_worker_busy = [float(busy.get(worker_id, 0.0)) for worker_id in range(worker_count)]
            worker_busy_max = max(per_worker_busy, default=0.0)
            elapsed = sum(
                (
                    float(timing.get(key, 0.0))
                    for key in ("attempt_setup_seconds", "full_train_inclusive_seconds", "attempt_cleanup_seconds")
                )
            )
            row.update(
                {
                    "elapsed_seconds": elapsed,
                    "dispatch_wall_sum": float(timing.get("full_train_dispatch_seconds", 0.0)),
                    "per_worker_busy_seconds": per_worker_busy,
                    "worker_busy_max_seconds": worker_busy_max,
                    "overhead_seconds": max(0.0, elapsed - worker_busy_max - float(row["controller_seconds"])),
                    "paper_runtime_schema_version": int(timing["schema_version"]),
                    "execution": str(timing.get("execution", "")),
                    "full_train_round": dict(timing.get("full_train_round", {})),
                }
            )
            rows.append(row)
            continue
        if budget_mode:
            observed_count = timing.get("budget_count", -1)
            if int(observed_count) != int(round_result.candidates_evaluated):
                raise RuntimeError("paper round timing budget count differs from committed outcomes")
            worker_count = int(timing["worker_count"])
            budget_busy = dict(timing.get("budget_per_worker_busy_seconds", {}))
            per_worker_busy = [float(budget_busy.get(worker_id, 0.0)) for worker_id in range(worker_count)]
            worker_busy_max = max(per_worker_busy, default=0.0)
            elapsed = sum(
                (
                    float(timing.get(key, 0.0))
                    for key in ("attempt_setup_seconds", "budget_inclusive_seconds", "attempt_cleanup_seconds")
                )
            )
            budget_round = dict(timing.get("budget_round", {}))
            row.update(
                {
                    "elapsed_seconds": elapsed,
                    "dispatch_wall_sum": float(timing.get("budget_dispatch_seconds", 0.0)),
                    "per_worker_busy_seconds": per_worker_busy,
                    "worker_busy_max_seconds": worker_busy_max,
                    "overhead_seconds": max(0.0, elapsed - worker_busy_max - float(row["controller_seconds"])),
                    "paper_runtime_schema_version": int(timing["schema_version"]),
                    "budget_round": budget_round,
                }
            )
            rows.append(row)
            continue
        observed_count = timing.get("phase_b_count" if direct3 else "phase_a_count", -1)
        if int(observed_count) != int(round_result.candidates_evaluated):
            phase = "Phase-B" if direct3 else "Phase-A"
            raise RuntimeError(f"paper round timing {phase} count differs from committed outcomes")
        worker_count = int(timing["worker_count"])
        phase_a_busy = dict(timing.get("phase_a_per_worker_busy_seconds", {}))
        phase_b_busy = dict(timing.get("phase_b_per_worker_busy_seconds", {}))
        per_worker_busy = [
            float(phase_a_busy.get(worker_id, 0.0)) + float(phase_b_busy.get(worker_id, 0.0))
            for worker_id in range(worker_count)
        ]
        worker_busy_max = max(per_worker_busy, default=0.0)
        elapsed = sum(
            (
                float(timing.get(key, 0.0))
                for key in (
                    "attempt_setup_seconds",
                    "phase_a_inclusive_seconds",
                    "c3_decision_seconds",
                    "phase_b_inclusive_seconds",
                    "attempt_cleanup_seconds",
                )
            )
        )
        dispatch_wall = float(timing.get("phase_a_dispatch_seconds", 0.0)) + float(
            timing.get("phase_b_dispatch_seconds", 0.0)
        )
        row.update(
            {
                "elapsed_seconds": elapsed,
                "dispatch_wall_sum": dispatch_wall,
                "per_worker_busy_seconds": per_worker_busy,
                "worker_busy_max_seconds": worker_busy_max,
                "overhead_seconds": max(0.0, elapsed - worker_busy_max - float(row["controller_seconds"])),
                "paper_runtime_schema_version": int(timing["schema_version"]),
                "placement_digest": str(timing["placement_digest"]),
                "c3_decision_digest": str(
                    timing.get("c3_decision_digest", timing.get("c3_artifact_digest", "c3_disabled_by_preset"))
                ),
                "c3_decision_seconds": float(timing.get("c3_decision_seconds", 0.0)),
            }
        )
        rows.append(row)
    return rows


def build_hierarchical_policy_skeleton(ctx: StageContext) -> dict[str, Any] | None:
    if _cfg(ctx, "prefix_policy_mode", "legacy_full_bank") != "hierarchical_v1":
        return None
    from swiftgnas.policy.hierarchical_prefix_policy import hierarchical_policy_metadata

    return hierarchical_policy_metadata(
        control=_cfg(ctx, "prefix_policy_control", "s2_v1"),
        policy_seed=int(_cfg(ctx, "prefix_policy_seed", 0)),
        bank_source=_cfg(ctx, "prefix_bank_source", "canonical_operator_cover_v1"),
        artifacts_required=bool(_cfg(ctx, "prefix_policy_artifacts_required", False)),
        active_prefix_count_mode=str(_cfg(ctx, "active_prefix_count_mode", "fixed_gpu")),
        active_prefix_count=_cfg(ctx, "active_prefix_count", None),
        round_proposal_budget=_cfg(ctx, "round_proposal_budget", None),
        selection_mode=_cfg(ctx, "prefix_selection_mode", None),
        expansion_enabled=bool(_cfg(ctx, "prefix_expansion_enabled", False)),
        expansion_max_new_entries=int(_cfg(ctx, "prefix_expansion_max_new_entries", 8)),
        round_schedule=_cfg(ctx, "prefix_round_schedule", None),
    )


class FinalRetrainStage:
    name = "final_retrain"

    def __init__(self, arm_config: Any) -> None:
        self.arm = arm_config

    def run(
        self,
        records: list[EvalRecord],
        scores: dict[int, CandidateScores],
        ctx: StageContext,
        prev_result: StageResult | None = None,
    ) -> StageResult:
        t0 = time.perf_counter()
        paper_final = (
            _cfg(ctx, "paper_runtime_profile", "disabled")
            in {"u_paper_e2e_v1", "u_no_c3", "u_no_coexec", "runtime_budget_prototype_v1"}
            and _cfg(ctx, "final_executor_mode", "legacy_grouped") == "independent_fresh_v1"
        )
        final_extra: dict[str, Any] = {}
        online_full_train = _cfg(
            ctx, "paper_runtime_profile", "disabled"
        ) == "runtime_budget_prototype_v1" and _online_full_train_usage(ctx)
        if online_full_train and records:
            from baselines.ap.provider import complete_online_full_train_selection

            final_extra = complete_online_full_train_selection(records, scores, ctx, prev_result=prev_result)
        elif _can_train(ctx) and records:
            if paper_final:
                search_certification = None
                if prev_result is not None:
                    search_certification = (
                        prev_result.extra.get("prefix_policy_runtime", {})
                        .get("paper_runtime", {})
                        .get("search_complete_vector_certification")
                    )
                weighted_runtime = (_cfg(ctx, "strategy_preset_receipt", None) or {}).get(
                    "schema"
                ) == "StrategyPresetReceiptV2"
                if weighted_runtime and search_certification is None:
                    raise RuntimeError("weighted paper final requires the search complete-vector certification")
                final_extra = train_final_independent(records, scores, ctx, search_certification=search_certification)
            else:
                mode = str(_cfg(ctx, "final_executor_mode", "legacy_grouped"))
                raise ValueError(
                    f"final_retrain requires final_executor_mode='independent_fresh_v1', got {mode!r} (the legacy_grouped route was retired in 0726C phase 1)"
                )
        elapsed = time.perf_counter() - t0
        gpu_count = int(_cfg(ctx, "gpu_count", 1))
        final_segments = (final_extra.get("final_executor") or {}).get("final_stage_segments_v1")
        endpoint = final_extra.get("champion_test_endpoint")
        restore = final_extra.get("champion_restore_validation")
        base_eval = final_segments.get("eval_seconds") if isinstance(final_segments, dict) else None
        endpoint_eval = endpoint.get("endpoint_eval_seconds") if isinstance(endpoint, dict) else 0.0
        topk_endpoint = final_extra.get("final_topk_test_endpoint")
        if isinstance(topk_endpoint, dict):
            members = topk_endpoint.get("members")
            values = [row.get("endpoint_eval_seconds") for row in members] if isinstance(members, list) else []
            complete = len(values) == topk_endpoint.get("k") and bool(values)
            valid = all((type(value) in (int, float) and math.isfinite(value) and (value >= 0) for value in values))
            endpoint_eval = sum(values) if complete and valid else None
        elif endpoint_eval == 0.0 and isinstance(restore, dict):
            endpoint_eval = restore.get("endpoint_eval_seconds")
        precise_eval = isinstance(base_eval, (int, float)) and isinstance(endpoint_eval, (int, float))
        timing: dict[str, Any] = {
            "schema": "FinalTimingV1",
            "final_wall_seconds": elapsed,
            "final_allocated_gpu_seconds": gpu_count * elapsed,
            "allocated_gpu_seconds_source": "gpu_count_times_stage_wall_derived_v1",
            "gpu_count": gpu_count,
        }
        if precise_eval:
            timing.update(
                final_eval_seconds=float(base_eval) + float(endpoint_eval),
                final_eval_seconds_source="final_stage_segments_v1_plus_retained_final_topk_endpoints_v1"
                if isinstance(topk_endpoint, dict)
                else "final_stage_segments_v1_plus_retained_champion_endpoint_v1"
                if isinstance(endpoint, dict) or isinstance(restore, dict)
                else "final_stage_segments_v1",
                final_non_eval_wall_seconds=max(0.0, elapsed - float(base_eval) - float(endpoint_eval)),
            )
        else:
            timing.update(
                final_eval_seconds_source="not_measured_missing_final_worker_decomposition",
                final_decomposition_missing_source=(final_segments or {}).get(
                    "eval_seconds_source", "not_measured_no_decomposition"
                )
                if isinstance(final_segments, dict)
                else "not_measured_no_decomposition",
            )
        final_extra.setdefault("final_timing_v1", timing)
        failed_final_ids = {
            row["proposal_id"]
            for row in (final_extra.get("final_complete_vector_certification") or {}).get(
                "numerical_failure_vector", ()
            )
        }
        return StageResult(
            stage_name=self.name,
            elapsed_seconds=elapsed,
            survivor_indices=[
                r.idx
                for r in records
                if not failed_final_ids or str(r.candidate.proposal.proposal_id) not in failed_final_ids
            ],
            extra={"final_count": len(records), "skipped_empty": len(records) == 0, **final_extra},
        )


class RLSearchStage:
    name = "rl_search"

    def __init__(
        self, arm_config: Any, *, prefix_policy_provider: Any = None, prefix_policy_runtime: Any = None
    ) -> None:
        self.arm = arm_config
        self._prefix_policy_provider = prefix_policy_provider
        self._prefix_policy_runtime = prefix_policy_runtime

    def run(
        self,
        records: list[EvalRecord],
        scores: dict[int, CandidateScores],
        ctx: StageContext,
        prev_result: StageResult | None = None,
    ) -> StageResult:
        import time

        t0 = time.perf_counter()
        mode = _cfg(ctx, "prefix_policy_mode", "legacy_full_bank")
        if mode != "hierarchical_v1":
            raise ValueError(
                f"rl_search requires prefix_policy_mode='hierarchical_v1', got {mode!r} (the legacy_full_bank route was retired in 0726C phase 1)"
            )
        return self._run_hierarchical(records, scores, ctx, t0)

    def _run_hierarchical(
        self, records: list[EvalRecord], scores: dict[int, CandidateScores], ctx: StageContext, t0: float
    ) -> StageResult:
        if _cfg(ctx, "strategy_preset", None) is not None:
            from swiftgnas.policy.strategy_presets import verify_strategy_receipt

            verify_strategy_receipt(ctx.config)
        runtime_profile = str(_cfg(ctx, "paper_runtime_profile", "disabled"))
        provider = self._prefix_policy_provider
        owns_provider = provider is None
        fi_assembly_context = None
        fi_arm = str(_cfg(ctx, "fi_sc_acp_smoke_arm", "off"))
        gpu_layer1 = getattr(ctx, "fi_gpu_layer1_receipt", None)
        gpu_instance = getattr(ctx, "fi_gpu_launch_instance", None)
        gpu_assembly = getattr(ctx, "fi_assembly_context", None)
        gpu_authorized = gpu_layer1 is not None or gpu_instance is not None or gpu_assembly is not None
        online_full_train = runtime_profile == "runtime_budget_prototype_v1" and _online_full_train_usage(ctx)
        from swiftgnas.policy.bank16_contract import require_bank16_source_contract

        require_bank16_source_contract(ctx.config)
        if provider is None:
            if online_full_train:
                from baselines.ap.provider import build_online_full_train_provider

                provider = build_online_full_train_provider(self.arm, ctx)
            elif runtime_profile in {"u_paper_e2e_v1", "u_no_c3", "u_no_coexec", "runtime_budget_prototype_v1"}:
                provider = build_paper_provider(self.arm, ctx)
            else:
                skeleton = build_hierarchical_policy_skeleton(ctx)
                raise RuntimeError(
                    f"hierarchical_v1 is not executable through the legacy RLSearchLoop without a trusted cumulative-frozen@3 provider; Phase 2 transaction/feedback injection is required (skeleton={skeleton!r})"
                )
        runtime = self._prefix_policy_runtime
        owns_runtime = runtime is None
        if runtime is None:
            try:
                runtime = build_hierarchical_runtime(ctx, provider)
            except Exception as exc:
                if owns_provider and callable(getattr(provider, "close", None)):
                    try:
                        provider.close()
                    except Exception as cleanup_exc:
                        exc.add_note(f"paper provider cleanup also failed: {cleanup_exc}")
                raise
        if runtime is not None:
            from swiftgnas.runtime.method.prefix_policy_feedback import (
                SyntheticCumulativeFrozenProvider,
                validate_provider_capability,
            )

            validate_provider_capability(
                provider, production=not isinstance(provider, SyntheticCumulativeFrozenProvider)
            )
            transaction = (
                runtime.get("transaction") if isinstance(runtime, Mapping) else getattr(runtime, "transaction", None)
            )
            policy = runtime.get("policy") if isinstance(runtime, Mapping) else getattr(runtime, "policy", None)
            if transaction is None or policy is None:
                raise RuntimeError("injected hierarchical runtime must contain transaction and policy")
            if getattr(transaction, "provider", None) is not provider:
                raise RuntimeError("injected hierarchical runtime/provider capability mismatch")
            from swiftgnas.runtime.pipeline.rl_search_assembly import HierarchicalSearchLoopV1, SearchLoopConfigV1

            num_rounds = int(_cfg(ctx, "rl_num_rounds", None) or getattr(self.arm, "rl_num_rounds", 50))
            budget_controller = None
            if runtime_profile == "runtime_budget_prototype_v1" and (not online_full_train):
                from swiftgnas.runtime.method.fidelity_budget import BudgetControllerV1

                budget_config = runtime.get("fidelity_budget_config")
                if budget_config is None:
                    raise RuntimeError("runtime-budget runtime lacks the parsed fidelity_budget config")
                budget_controller = BudgetControllerV1(budget_config, num_rounds=num_rounds)
            loop = HierarchicalSearchLoopV1(
                config=SearchLoopConfigV1(num_rounds=num_rounds, gpu_count=int(_cfg(ctx, "gpu_count", 1))),
                hierarchical_transaction=transaction,
                prefix_policy=policy,
                hierarchical_dispatch=runtime.get("dispatch")
                if isinstance(runtime, Mapping)
                else getattr(runtime, "dispatch", None),
                budget_controller=budget_controller,
            )
            from swiftgnas.execution.trainers.eval_timing import eval_timer

            search_eval_timer = eval_timer()
            _hier_pre_loop = time.perf_counter()
            _backfill_finalization: dict[str, Any] | None = None
            _loop_completed = False
            try:
                with search_eval_timer:
                    all_results, round_results = loop.run()
                    _hier_loop_run_end = time.perf_counter()
                _loop_completed = True
            finally:
                if not _loop_completed:
                    clear_retained = getattr(provider, "clear_retained_champions", None)
                    if callable(clear_retained):
                        _primary = sys.exc_info()[1]
                        try:
                            clear_retained()
                        except Exception as cleanup_exc:
                            if _primary is not None:
                                _primary.add_note(f"retained-champion cleanup also failed: {cleanup_exc}")
                            else:
                                raise
                if owns_runtime:
                    cleanup_errors: list[Exception] = []
                    _backfill_protocol = (
                        runtime.get("partial_anytime_backfill_protocol")
                        if isinstance(runtime, Mapping)
                        else getattr(runtime, "partial_anytime_backfill_protocol", None)
                    )
                    if _backfill_protocol is not None:
                        try:
                            _backfill_finalization = _backfill_protocol.close()
                        except Exception as cleanup_exc:
                            cleanup_errors.append(cleanup_exc)
                    if owns_provider and callable(getattr(provider, "close", None)):
                        try:
                            provider.close()
                        except Exception as cleanup_exc:
                            cleanup_errors.append(cleanup_exc)
                    if cleanup_errors:
                        primary = sys.exc_info()[1]
                        if primary is not None:
                            for cleanup_error in cleanup_errors:
                                primary.add_note(f"hierarchical runtime cleanup also failed: {cleanup_error}")
                        else:
                            first, *rest = cleanup_errors
                            for cleanup_error in rest:
                                first.add_note(f"additional hierarchical cleanup failure: {cleanup_error}")
                            raise first
            _post_loop_returned = False
            try:
                if runtime_profile in {"u_paper_e2e_v1", "u_no_c3", "u_no_coexec", "runtime_budget_prototype_v1"}:
                    all_results = sorted(
                        all_results, key=lambda item: (-float(item[1]), str(item[0].proposal.proposal_id))
                    )
                base_idx = max((record.idx for record in records), default=-1) + 1
                survivor_indices: list[int] = []
                pending_survivors: list[tuple[EvalRecord, CandidateScores]] = []
                for offset, (candidate, proxy_val) in enumerate(all_results[: int(_cfg(ctx, "top_k", 20))]):
                    idx = base_idx + offset
                    pending_survivors.append(
                        (
                            EvalRecord(
                                idx=idx,
                                candidate=candidate,
                                context=(),
                                flops=0.0,
                                prefix_node_ids=tuple(candidate.prefix.node_ids),
                            ),
                            CandidateScores(proxy_val=float(proxy_val)),
                        )
                    )
                    survivor_indices.append(idx)
                artifact_metadata = {
                    "schema_version": 1,
                    "persistence_mode": runtime.get("persistence_mode", "final_only"),
                    "per_round_persistence_enabled": False,
                }
                _backfill_metadata = (
                    runtime.get("partial_anytime_backfill")
                    if isinstance(runtime, Mapping)
                    else getattr(runtime, "partial_anytime_backfill", None)
                )
                if _backfill_metadata is not None:
                    artifact_metadata["partial_anytime_backfill"] = {
                        **dict(_backfill_metadata),
                        **(
                            {}
                            if _backfill_finalization is None
                            else {"finalization_receipt": dict(_backfill_finalization)}
                        ),
                    }
                if runtime_profile in {"u_paper_e2e_v1", "u_no_c3", "u_no_coexec"}:
                    weighted_runtime = (
                        runtime.get("strategy_preset_receipt", {}).get("schema") == "StrategyPresetReceiptV2"
                    )
                    artifact_metadata.update(
                        {
                            "runtime_alignment_artifacts": "embedded_in_paper_runtime_rounds_v1",
                            "reference_artifact_schema": "ReferenceAlignmentArtifactV1",
                            "pre_mutation_artifact_schema": "PreMutationCertificationV1",
                            "fidelity_artifact_schema": "FidelityAlignmentArtifactV1",
                            "placement_plan_schema": "WeightedPlacementPlanV2",
                            "c3_decisions_path": str(
                                getattr(getattr(getattr(provider, "executor", None), "c3", None), "artifact_path", "")
                                or ""
                            ),
                            "c3_schema": "C3FidelityArtifactV1",
                        }
                    )
                elif runtime_profile == "runtime_budget_prototype_v1":
                    artifact_metadata.update(
                        {
                            "runtime_alignment_artifacts": "embedded_in_paper_runtime_rounds_v1",
                            "reference_artifact_schema": "ReferenceAlignmentArtifactV1",
                            "pre_mutation_artifact_schema": "PreMutationCertificationV1",
                            "placement_plan_schema": "WeightedPlacementPlanV2",
                            "c3_persistence_status": "disabled_runtime_budget_v1",
                        }
                    )
                last_placement = getattr(transaction, "last_placement", None)
                placement_metadata = None
                if last_placement is not None:
                    from swiftgnas.runtime.method.paper_runtime import _placement_plan_payload
                    from swiftgnas.plan.prefix_chunk_planner import placement_runtime_metadata

                    placement_metadata = placement_runtime_metadata(last_placement)
                    placement_metadata["plan"] = _placement_plan_payload(last_placement)
                    strategy_receipt = runtime.get("strategy_preset_receipt")
                    if (
                        isinstance(strategy_receipt, Mapping)
                        and strategy_receipt.get("schema") == "StrategyPresetReceiptV2"
                    ):
                        placement_metadata["logical_effective_strategy_digest"] = strategy_receipt[
                            "effective_strategy_digest"
                        ]
                runtime_metadata = {
                    "bank": runtime["bank"].to_dict() if hasattr(runtime.get("bank"), "to_dict") else None,
                    "artifacts": artifact_metadata,
                    "resumed": False,
                    "persistence_mode": runtime.get("persistence_mode", "final_only"),
                    "config_identity": runtime.get("config_identity"),
                    "strategy_preset_receipt": runtime.get("strategy_preset_receipt"),
                    "strategy_identity": runtime.get("strategy_identity"),
                    "placement": placement_metadata,
                }
                policy_report = getattr(runtime.get("policy"), "round_report", None)
                if callable(policy_report):
                    runtime_metadata["roundwise_policy"] = policy_report()
                if getattr(provider, "last_execution", None) is not None:
                    executions = list(getattr(provider, "executions", ()))
                    fidelity_modes = sorted(
                        {str(item.telemetry.get("fidelity_mode", "unknown")) for item in executions}
                    )
                    from swiftgnas.evidence.prefix_policy_artifacts import digest_json

                    complete_round_evidence = False
                    online_full_train_summary = None
                    if online_full_train:
                        from baselines.ap.provider import summarize_online_full_train_search

                        online_full_train_summary = summarize_online_full_train_search(
                            provider=provider,
                            all_results=all_results,
                            top_k=int(_cfg(ctx, "top_k", 20)),
                            num_rounds=num_rounds,
                            groups=int(_cfg(ctx, "active_prefix_count", 0) or 0),
                            round_proposal_budget=int(_cfg(ctx, "round_proposal_budget", 0) or 0),
                        )
                        search_vector = None
                    elif runtime_profile == "runtime_budget_prototype_v1":
                        selection = budget_controller.selection_view()
                        archive_entries = [
                            {
                                "proposal_id": str(item[0].proposal.proposal_id),
                                "selection_score": float(item[1]),
                                **(
                                    {
                                        "round_id": item[0].round_id,
                                        "structure_digest": item[0].proposal.fingerprint,
                                        "runtime_prefix_fingerprint": item[0].prefix.fingerprint,
                                        **{
                                            key: item[0].proposal.metadata[key]
                                            for key in ("model_seed", "data_seed", "policy_seed")
                                        },
                                    }
                                    if bool(_cfg(ctx, "search_only", False))
                                    else {}
                                ),
                                **{
                                    key: value
                                    for key, value in (
                                        (
                                            "selection_epochs",
                                            selection[str(item[0].proposal.proposal_id)].selection_epochs,
                                        ),
                                        ("feedback_score", selection[str(item[0].proposal.proposal_id)].feedback_score),
                                        ("score_epochs", selection[str(item[0].proposal.proposal_id)].score_epochs),
                                        ("trained_epochs", selection[str(item[0].proposal.proposal_id)].trained_epochs),
                                        ("budget_stage", selection[str(item[0].proposal.proposal_id)].budget_stage),
                                        ("survivor", selection[str(item[0].proposal.proposal_id)].survivor),
                                    )
                                },
                            }
                            for item in all_results
                        ]
                        selected_entries = archive_entries[: int(_cfg(ctx, "top_k", 20))]
                        budget_summary_payload = {
                            **budget_controller.summary(),
                            "archive_entries": archive_entries,
                            "selected_entries": selected_entries,
                            "selected_proposal_ids": [entry["proposal_id"] for entry in selected_entries],
                        }
                        search_vector = {
                            **budget_summary_payload,
                            "artifact_digest": digest_json(budget_summary_payload),
                        }
                    else:
                        if runtime_profile in {"u_paper_e2e_v1", "u_no_c3", "u_no_coexec"}:
                            artifact_metadata["c3_arm_artifact"] = _c3_arm_artifact_binding_v1(
                                provider=provider,
                                arm_name=str(self.arm.name),
                                runtime_profile=runtime_profile,
                                executions=executions,
                                gpu_launch_receipts_digest=getattr(ctx, "fi_gpu_launch_receipts_digest", None),
                            )
                        complete_round_evidence = all(
                            (
                                "outcome_vector" in item.telemetry
                                and "round_complete_vector_certification" in item.telemetry
                                for item in executions
                            )
                        )
                        weighted_runtime = (
                            runtime.get("strategy_preset_receipt", {}).get("schema") == "StrategyPresetReceiptV2"
                        )
                        if weighted_runtime and (not complete_round_evidence):
                            raise ValueError("weighted aligned runtime lacks complete round evidence")
                        search_vector = None
                    budget_profile = runtime_profile == "runtime_budget_prototype_v1"
                    if not budget_profile and complete_round_evidence:
                        archive_entries = [
                            {"proposal_id": str(item[0].proposal.proposal_id), "validation_accuracy": float(item[1])}
                            for item in all_results
                        ]
                        archive_ids = [item["proposal_id"] for item in archive_entries]
                        expected_archive_entries = sorted(
                            (
                                {
                                    "proposal_id": str(outcome["proposal_id"]),
                                    "validation_accuracy": float(outcome["validation_accuracy"]),
                                }
                                for execution in executions
                                for outcome in execution.telemetry["outcome_vector"]
                                if outcome["outcome"] == "complete_success"
                            ),
                            key=lambda item: (-item["validation_accuracy"], item["proposal_id"]),
                        )
                        if archive_entries != expected_archive_entries or len(archive_ids) != len(set(archive_ids)):
                            raise ValueError(
                                "aligned paper archive differs from the certified successful outcome ledger"
                            )
                        selected_entries = archive_entries[: int(_cfg(ctx, "top_k", 20))]
                        selected_ids = [item["proposal_id"] for item in selected_entries]
                        search_vector_payload = {
                            "schema": "SearchCompleteVectorCertificationV1",
                            "schema_version": 1,
                            "round_certification_digests": [
                                item.telemetry["round_complete_vector_certification"]["artifact_digest"]
                                for item in executions
                            ],
                            "archive_entries": archive_entries,
                            "archive_proposal_ids": archive_ids,
                            "selection_contract": {
                                "ordering": "validation_accuracy_desc_then_proposal_id_v1",
                                "k": int(_cfg(ctx, "top_k", 20)),
                            },
                            "selected_entries": selected_entries,
                            "selected_proposal_ids": selected_ids,
                            "round_count": len(executions),
                            "missing_count": 0,
                            "duplicate_count": 0,
                            "unknown_count": 0,
                            "partial_count": 0,
                            "fallback_count": sum(
                                (int(item.telemetry.get("fallback_count", 0)) for item in executions)
                            ),
                            "migration_count": sum(
                                (int(item.telemetry.get("candidate_migration_count", 0)) for item in executions)
                            ),
                            "failure_count": 0,
                        }
                        search_vector = {**search_vector_payload, "artifact_digest": digest_json(search_vector_payload)}
                    runtime_metadata["paper_runtime"] = {
                        "schema_version": 1,
                        "arm_name": str(self.arm.name),
                        "arm_identity": str(getattr(getattr(provider, "executor", None), "arm_identity", "")),
                        "profile": runtime_profile,
                        "round_count": len(executions),
                        "rounds": [dict(item.telemetry) for item in executions],
                        **({} if search_vector is None else {"search_complete_vector_certification": search_vector}),
                        "post_phase_a_c3": "disabled_runtime_budget_v1"
                        if runtime_profile == "runtime_budget_prototype_v1"
                        else type(getattr(getattr(provider, "executor", None), "c3", None)).__name__,
                        **(
                            {}
                            if runtime_profile != "runtime_budget_prototype_v1"
                            else {
                                "budget_search_summary": dict(search_vector) if search_vector is not None else None,
                                "code_identity": dict(runtime.get("code_identity") or {}),
                            }
                        ),
                        **(
                            {}
                            if online_full_train_summary is None
                            else {"online_full_train_summary": dict(online_full_train_summary)}
                        ),
                        **{},
                        **{},
                        "fidelity_modes": fidelity_modes,
                        "stateful_fidelity": fidelity_modes[0] if len(fidelity_modes) == 1 else "mixed_invalid",
                        "execution_device": str(ctx.device),
                        "gpu_evidence": str(ctx.device).startswith("cuda"),
                        "execution_status": "gpu_smoke" if str(ctx.device).startswith("cuda") else "cpu_local_only",
                    }
                else:
                    executions = []
                if runtime_profile in {"u_paper_e2e_v1", "u_no_c3", "u_no_coexec", "runtime_budget_prototype_v1"}:
                    round_metrics = _paper_round_metrics_v1(round_results, executions)
                else:
                    from swiftgnas.runtime.pipeline.rl_search_assembly import round_to_metrics_dict

                    round_metrics = [round_to_metrics_dict(item) for item in round_results]
                for record, candidate_scores in pending_survivors:
                    records.append(record)
                    scores[record.idx] = candidate_scores
                _stage_result = StageResult(
                    stage_name=self.name,
                    elapsed_seconds=time.perf_counter() - t0,
                    survivor_indices=survivor_indices,
                    extra={
                        "c3_signal": "rl",
                        "candidate_source": "hierarchical_round_transaction",
                        "hierarchical": True,
                        "rl_search_eval_seconds": search_eval_timer.seconds,
                        "search_allocated_gpu_seconds": int(_cfg(ctx, "gpu_count", 1)) * (time.perf_counter() - t0),
                        "search_allocated_gpu_seconds_source": "gpu_count_times_stage_wall_derived_v1",
                        "hier_stage_envelope": {
                            "stage_pre_loop_seconds": round(_hier_pre_loop - t0, 3),
                            "loop_run_wall_seconds": round(_hier_loop_run_end - _hier_pre_loop, 3),
                            "stage_post_loop_seconds": round(time.perf_counter() - _hier_loop_run_end, 3),
                        },
                        "rl_round_metrics": round_metrics,
                        "rl_rounds": len(round_results),
                        "rl_total_candidates": len(all_results),
                        "rl_generated_candidates": sum((int(item.candidates_proposed) for item in round_results)),
                        "prefix_policy_runtime": runtime_metadata,
                        **({"online_full_train_provider": provider} if online_full_train else {}),
                    },
                )
                _post_loop_returned = True
                return _stage_result
            finally:
                if not _post_loop_returned:
                    _release = getattr(provider, "clear_retained_champions", None)
                    if callable(_release):
                        _primary = sys.exc_info()[1]
                        try:
                            _release()
                        except Exception as cleanup_exc:
                            if _primary is not None:
                                _primary.add_note(f"retained-champion cleanup also failed: {cleanup_exc}")
                            else:
                                raise
        raise RuntimeError(
            "hierarchical_v1 production execution is unavailable until a registered S3 cumulative-frozen@3 runtime is implemented; synthetic providers are test-only constructor injections"
        )


STAGE_CLASSES: dict[str, type] = {"rl_search": RLSearchStage, "final_retrain": FinalRetrainStage}


def build_stages_map(arm_config: Any) -> dict[str, Any]:
    return {name: cls(arm_config) for name, cls in STAGE_CLASSES.items()}
