from __future__ import annotations
from swiftgnas.runtime.pipeline.paper_assembly import _build_model
import sys, time, math, json
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any
from swiftgnas.runtime.pipeline.config import PipelineConfig
from swiftgnas.runtime.pipeline.arms import ArmConfig
from swiftgnas.runtime.pipeline.pipeline import Pipeline, StageContext, ArmResult, StageResult
from swiftgnas.runtime.pipeline.record import EvalRecord, CandidateScores
from swiftgnas.runtime.pipeline.stages import build_stages_map
from swiftgnas.runtime.pipeline.pipeline_logging import PipelineLogger
from swiftgnas.runtime.pipeline.pipeline_timing import PipelineTimer


def _reject_unsupported_execution_boundaries(config: PipelineConfig, *, resolved_device: str | None = None) -> None:
    if getattr(config, "final_assignment_policy", "a_lpt_public_c1_cost_v1") == "equal_count_lpt_v1":
        target = resolved_device or config.device
        if target != "auto" and (not str(target).startswith("cuda")):
            raise ValueError("equal_count_lpt_v1 requires resolved CUDA Ray execution")
    if getattr(config, "final_intra_gpu_mode", "serial") in {"mps_v1", "mps_small_group_v1"}:
        target = resolved_device or config.device
        if target != "auto" and (not str(target).startswith("cuda")):
            raise ValueError("mps_v1 requires a CUDA execution device with a CPU-only driver")
    if config.regularization_profile != "disabled":
        from swiftgnas.runtime.pipeline.factory import load_dag_template

        load_dag_template(config.dag_template, config=config)
    if not config._online_full_train_flow or int(config.gpu_count) == 1:
        return
    gpu_count = int(config.gpu_count)
    if not bool(config.use_arch_proxy_backend):
        raise NotImplementedError(
            f"online full-train baseline multi-GPU execution (gpu_count={gpu_count}) requires use_arch_proxy_backend=true: the Ray architecture-parallel executor (one RayFullTrainWorkerV1 actor per GPU consuming the public-cost placement) is the only multi-GPU baseline path; run the in-process baseline with gpu_count=1"
        )
    device = str(config.device if resolved_device is None else resolved_device)
    if device != "auto" and (not device.startswith("cuda")):
        raise NotImplementedError(
            f"online full-train baseline multi-GPU execution (gpu_count={gpu_count}) requires a CUDA driver device (the Ray actors claim one GPU each), got device={device!r}; run CPU verification with gpu_count=1"
        )
    if str(getattr(config, "paper_runtime_system_warmup_mode", "none")) != "none":
        raise NotImplementedError(
            "online full-train baseline multi-GPU execution does not implement the paper-runtime system warmup on its Ray actors; set paper_runtime_system_warmup_mode=none or run with gpu_count=1"
        )


def _resolve_device(device: str) -> str:
    if device == "auto":
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _load_runtime_assets(config: PipelineConfig, *, device: str) -> tuple[Any, Any]:
    from swiftgnas.datasets import load_search_dataset
    from swiftgnas.execution.runtime.domains import ensure_domain_registered
    from swiftgnas.ir.registry import load_registry

    registry = load_registry()
    dataset = load_search_dataset(config.dataset, root=config.dataset_root)
    if hasattr(dataset, "to"):
        dataset = dataset.to(device)
    from swiftgnas.runtime.pipeline.factory import load_dag_template

    template = load_dag_template(config.dag_template, config=config)
    ensure_domain_registered(template.domain)
    return (registry, dataset)


_RL_SEARCH_METRIC_KEYS = (
    "candidate_source",
    "gpu_count",
    "rl_rounds",
    "rl_k_prime",
    "rl_total_candidates",
    "rl_generated_candidates",
    "rl_ref_cache_stats",
    "rl_worker_ref_cache_stats",
    "rl_round_metrics",
    "arch_proxy",
    "kernel",
    "observed_cost_ema",
    "prefix_bank_source",
    "topk_artifact_path",
    "requested_bank_size",
    "actual_bank_size",
    "hierarchical",
    "prefix_policy_runtime",
    "paper_runtime_system_warmup",
)


def _collect_search_metrics(res: Any) -> tuple[int, dict[str, Any]] | None:
    if res.stage_name == "rl_search":
        keys = _RL_SEARCH_METRIC_KEYS
        generated = res.extra.get("rl_total_candidates", 0)
    elif res.stage_name == "final_retrain" and res.extra.get("final_executor"):
        keys = (
            "final_executor",
            "final_assignments",
            "final_checkpoint_identities",
            "final_complete_vector_certification",
            "champion_test_endpoint",
            "champion_restore_validation",
            "final_topk_test_endpoint",
            "paper_runtime_lifecycle",
        )
        generated = 0
    else:
        return None
    metrics = {k: res.extra[k] for k in keys if k in res.extra}
    if "final_topk_test_endpoint" in metrics and "final_timing_v1" in res.extra:
        metrics["final_timing_v1"] = res.extra["final_timing_v1"]
    return (generated, metrics)


def _run_paper_runtime_system_warmup(
    records: list[EvalRecord], ctx: StageContext, paper_runtime_session: Any
) -> dict[str, Any] | None:
    mode = str(getattr(ctx.config, "paper_runtime_system_warmup_mode", "none"))
    if mode == "none":
        return None
    if mode not in {"fullbatch_step_v1", "minibatch_step_v1"}:
        raise ValueError(f"unknown paper runtime system warmup mode {mode!r}")
    if not records:
        raise ValueError("paper runtime system warmup requires at least one initial record")
    if not str(ctx.device).startswith("cuda"):
        raise ValueError("paper runtime system warmup requires CUDA")
    cfg_batch_size = getattr(ctx.config, "batch_size", None)
    cfg_fan_out = getattr(ctx.config, "fan_out", None)
    is_minibatch = mode == "minibatch_step_v1"
    if is_minibatch:
        if cfg_batch_size is None or cfg_fan_out is None:
            raise ValueError("minibatch_step_v1 warmup requires batch_size and fan_out (minibatch dataset)")
    elif cfg_batch_size is not None or cfg_fan_out is not None:
        raise ValueError("fullbatch_step_v1 warmup requires batch_size=None and fan_out=None")
    record = min(records, key=lambda item: item.idx)
    seed_offset = getattr(record, "seed_offset", None)
    if seed_offset is not None:
        raise ValueError("paper runtime system warmup requires an initial record without seed_offset")
    offset = int(record.idx)
    model_seed = int(ctx.config.torch_seed) + offset
    warmup_config = {
        "torch_seed": int(ctx.config.torch_seed),
        "lr": float(ctx.config.lr),
        "weight_decay": float(ctx.config.weight_decay),
        "batch_size": cfg_batch_size,
        "fan_out": cfg_fan_out,
        "execution_determinism_mode": str(ctx.config.execution_determinism_mode),
    }
    result: dict[str, Any]
    if paper_runtime_session is not None:
        result = dict(paper_runtime_session.backend.paper_system_warmup(record, warmup_config))
    else:
        from swiftgnas.execution.runtime.canonical_reference import enable_execution_determinism_v1
        from swiftgnas.execution.runtime.system_warmup import (
            run_fullbatch_system_warmup_v1,
            run_minibatch_system_warmup_v1,
        )
        from swiftgnas.ir.identity import structure_fingerprint

        enable_execution_determinism_v1(str(ctx.config.execution_determinism_mode))
        started = time.perf_counter()
        _warmup_common = dict(
            worker_id=0,
            record_idx=int(record.idx),
            candidate_digest=structure_fingerprint(record.candidate.proposal.dag),
            model_seed=model_seed,
            model_factory=lambda: _build_model(record, ctx, prefix_node_ids=record.prefix_node_ids),
            dataset=ctx.dataset,
            device=ctx.device,
            lr=float(ctx.config.lr),
            weight_decay=float(ctx.config.weight_decay),
            execution_determinism_mode=str(ctx.config.execution_determinism_mode),
        )
        if is_minibatch:
            receipt = run_minibatch_system_warmup_v1(
                **_warmup_common, batch_size=int(cfg_batch_size), fan_out=cfg_fan_out
            )
        else:
            receipt = run_fullbatch_system_warmup_v1(**_warmup_common)
        inclusive = time.perf_counter() - started
        row = receipt.to_dict()
        result = {
            "schema_version": 1,
            "mode": mode,
            "record_idx": int(record.idx),
            "candidate_digest": row["candidate_digest"],
            "worker_count": 1,
            "workers": [row],
            "per_worker_wall_seconds": {"0": float(row["wall_seconds"])},
            "critical_wall_seconds": float(row["wall_seconds"]),
            "driver_inclusive_wall_seconds": inclusive,
            "execution_determinism_mode": str(ctx.config.execution_determinism_mode),
            "excluded_from_rl_search_stage": True,
            "complete": True,
        }
    result = dict(result)
    result["backend_setup_seconds"] = (
        0.0 if paper_runtime_session is None else float(paper_runtime_session.setup_seconds)
    )
    result["system_startup_seconds"] = float(result["backend_setup_seconds"]) + float(
        result["driver_inclusive_wall_seconds"]
    )
    return result


def _record_ranking_id(record: EvalRecord) -> str:
    proposal = getattr(getattr(record, "candidate", None), "proposal", None)
    proposal_id = getattr(proposal, "proposal_id", None)
    return str(proposal_id) if proposal_id else f"idx:{record.idx:020d}"


def _compute_arm_timing_breakdown(
    stage_results: Sequence[StageResult], baseline: Mapping[str, Any] | None, system_warmup: Mapping[str, Any] | None
) -> tuple[dict[str, Any], float, float, float | None]:
    stage_breakdown = {r.stage_name: r.elapsed_seconds for r in stage_results}
    total_time = sum(stage_breakdown.values())
    breakdown: dict[str, Any] = dict(stage_breakdown)
    phase_a_stats: dict[str, Any] = {}
    phase_b_stats: dict[str, Any] = {}
    for res in stage_results:
        pa = res.extra.get("proxy_phase_a_time")
        pb = res.extra.get("proxy_phase_b_time")
        if pa is not None:
            breakdown["proxy_phase_a_time"] = pa
        if pb is not None:
            breakdown["proxy_phase_b_time"] = pb
        if res.extra.get("phase_a_stats"):
            phase_a_stats = dict(res.extra["phase_a_stats"])
            breakdown["phase_a_stats"] = phase_a_stats
        if res.extra.get("phase_b_stats"):
            phase_b_stats = dict(res.extra["phase_b_stats"])
            breakdown["phase_b_stats"] = phase_b_stats
    baseline_time = (baseline or {}).get("time_seconds") or 0.0
    speedup = baseline_time / total_time if total_time > 0 else 0.0
    from swiftgnas.execution.trainers.eval_timing import compute_search_non_eval_attribution

    rl_search_wall = stage_breakdown.get("rl_search", 0.0)
    rl_search_res = next((res for res in stage_results if res.stage_name == "rl_search"), None)
    rl_search_extra = getattr(rl_search_res, "extra", {}) or {} if rl_search_res is not None else {}
    driver_eval = float(rl_search_extra.get("rl_search_eval_seconds", 0.0) or 0.0)
    search_attr = compute_search_non_eval_attribution(
        rl_search_wall=float(rl_search_wall or 0.0),
        driver_eval_seconds=driver_eval,
        rl_search_extra=rl_search_extra if isinstance(rl_search_extra, Mapping) else None,
    )
    rl_search_eval = float(search_attr["search_eval_seconds"])
    search_non_eval_wall = float(search_attr["search_non_eval_wall_seconds"])
    baseline_eval = float((baseline or {}).get("eval_seconds", 0.0))
    baseline_non_eval_wall_ray = float((baseline or {}).get("non_eval_wall", 0.0) or 0.0)
    baseline_non_eval_wall = (
        baseline_non_eval_wall_ray if baseline_non_eval_wall_ray > 0.0 else max(baseline_time - baseline_eval, 0.0)
    )
    search_generated = int(
        rl_search_extra.get("rl_generated_candidates") or rl_search_extra.get("rl_total_candidates", 0) or 0
    )
    search_archive = int(rl_search_extra.get("rl_total_candidates", 0) or 0)
    baseline_initial = int(((baseline or {}).get("counts") or {}).get("initial", 0))
    if baseline and baseline_initial > 0 and (search_generated > 0):
        per_candidate_full_non_eval = baseline_non_eval_wall / baseline_initial
        naive_full_search_non_eval_wall = per_candidate_full_non_eval * search_generated
    else:
        naive_full_search_non_eval_wall = baseline_non_eval_wall
    speedup_non_eval_wall_v1 = (
        naive_full_search_non_eval_wall / search_non_eval_wall if baseline and search_non_eval_wall > 0.0 else None
    )
    breakdown["rl_search_eval_seconds"] = rl_search_eval
    breakdown["search_non_eval_wall_seconds"] = search_non_eval_wall
    final_res = next((res for res in stage_results if res.stage_name == "final_retrain"), None)
    final_timing = ((getattr(final_res, "extra", {}) or {}).get("final_timing_v1") if final_res else None) or (
        (final_res.extra.get("final_executor") or {}).get("final_stage_segments_v1") if final_res else None
    )
    if isinstance(final_timing, Mapping):
        final_wall = float(stage_breakdown.get("final_retrain", 0.0))
        final_eval = final_timing.get("final_eval_seconds")
        if isinstance(final_eval, (int, float)):
            final_eval = float(final_eval)
            breakdown["final_retrain_eval_seconds"] = final_eval
            breakdown["final_retrain_non_eval_wall_seconds"] = max(0.0, final_wall - final_eval)
            breakdown["e2e_search_final_non_eval_wall_seconds"] = search_non_eval_wall + max(
                0.0, final_wall - final_eval
            )
        else:
            breakdown["final_retrain_decomposition_missing_source"] = final_timing.get(
                "final_decomposition_missing_source", "not_measured"
            )
        search_allocated = rl_search_extra.get("search_allocated_gpu_seconds")
        final_allocated = final_timing.get("final_allocated_gpu_seconds")
        if search_allocated is not None and final_allocated is not None:
            breakdown["search_allocated_gpu_seconds"] = float(search_allocated)
            breakdown["final_allocated_gpu_seconds"] = float(final_allocated)
            breakdown["e2e_allocated_gpu_seconds"] = float(search_allocated) + float(final_allocated)
            breakdown["allocated_gpu_seconds_source"] = "gpu_count_times_stage_wall_derived_v1"
    breakdown["baseline_non_eval_wall_seconds"] = baseline_non_eval_wall
    breakdown["baseline_eval_seconds"] = baseline_eval
    breakdown["search_generated_candidates"] = search_generated
    breakdown["search_archive_candidates"] = search_archive
    breakdown["baseline_initial_candidates"] = baseline_initial
    breakdown["naive_full_search_non_eval_wall_seconds"] = naive_full_search_non_eval_wall
    if system_warmup is not None:
        startup_warmup = float(system_warmup["driver_inclusive_wall_seconds"])
        system_startup = float(system_warmup["system_startup_seconds"])
        breakdown["paper_runtime_system_warmup"] = dict(system_warmup)
        breakdown["startup_warmup_seconds"] = startup_warmup
        breakdown["system_startup_seconds"] = system_startup
        breakdown["search_timing_profile"] = "warmed_service_v1"
        breakdown["search_steady_state_non_eval_wall_seconds"] = search_non_eval_wall
        breakdown["search_cold_inclusive_non_eval_wall_seconds"] = search_non_eval_wall + system_startup
        breakdown["arm_cold_inclusive_time_seconds"] = total_time + system_startup
    for _attr_key in (
        "search_non_eval_source",
        "search_eval_source",
        "search_worker_non_eval_wall_seconds",
        "search_worker_total_busy_max_seconds",
        "search_worker_eval_critical_path_seconds",
        "search_driver_gap_seconds",
        "paper_attempt_setup_seconds",
        "paper_c3_decision_seconds",
        "paper_phase_ab_inclusive_seconds",
        "paper_runtime_inclusive_seconds",
        "search_outside_paper_runtime_seconds",
        "paper_round_count",
        "hier_plan_round_seconds",
        "hier_prepare_seconds",
        "hier_execute_outer_seconds",
        "hier_commit_outer_seconds",
        "hier_result_seconds",
        "hier_round_wall_seconds",
        "hier_execute_outside_paper_seconds",
        "stage_pre_loop_seconds",
        "loop_run_wall_seconds",
        "stage_post_loop_seconds",
        "stage_reconciliation_error_seconds",
        "per_round_span_residual_seconds",
        "outside_paper_decomposition_seconds",
        "outside_paper_decomposition_source",
        "decomposition_complete",
        "commit_subspan_decomposition",
        "prepare_subspan_decomposition",
    ):
        breakdown[_attr_key] = search_attr[_attr_key]
    return (breakdown, total_time, speedup, speedup_non_eval_wall_v1)


def _collect_arm_search_stats(stage_results: Sequence[StageResult], records: list[EvalRecord]) -> dict[str, Any]:
    c3_policy: dict[str, Any] = {}
    pruned_count = 0
    warmup_count = 0
    proxy_count = 0
    progressive_pruned: set[int] = set()
    search_loop_generated = 0
    search_loop_metrics: dict[str, Any] = {}
    for res in stage_results:
        if res.extra.get("c3_policy"):
            c3_policy = dict(res.extra["c3_policy"])
        if res.pruned_indices:
            pruned_count += len(res.pruned_indices)
        elif res.extra.get("early_stopped_indices"):
            progressive_pruned.update(res.extra["early_stopped_indices"])
        if res.extra.get("selected_indices"):
            warmup_count = len(res.extra["selected_indices"])
        collected = _collect_search_metrics(res)
        if collected is not None:
            generated, collected_metrics = collected
            if res.stage_name in {"search_loop", "rl_search"}:
                search_loop_generated = generated
            search_loop_metrics.update(collected_metrics)
        if res.survivor_indices:
            proxy_count = len(res.survivor_indices)
    total_pruned = pruned_count + len(progressive_pruned)
    surviving_count = len(records) - total_pruned
    return {
        "c3_policy": c3_policy,
        "warmup_count": warmup_count,
        "proxy_count": proxy_count,
        "progressive_pruned": progressive_pruned,
        "search_loop_generated": search_loop_generated,
        "search_loop_metrics": search_loop_metrics,
        "surviving_count": surviving_count,
    }


def _run_single_arm(
    records: list[EvalRecord],
    scores: dict[int, CandidateScores],
    config: PipelineConfig,
    arm_config: ArmConfig,
    baseline: dict[str, Any],
    timer: PipelineTimer,
    logger: PipelineLogger,
    *,
    dataset: Any,
    registry: Any,
    device: str,
    recorder: Any = None,
    candidate_store: Any = None,
    fi_assembly_ctx: Any = None,
    fi_gpu_layer1: Any = None,
    fi_gpu_instance: Any = None,
    fi_gpu_receipts_digest: str | None = None,
) -> ArmResult:
    arm_started = time.perf_counter()
    _reject_unsupported_execution_boundaries(config, resolved_device=str(device))
    pipeline = Pipeline(arm_config, search_only=True) if config.search_only else Pipeline(arm_config)
    stages_map = build_stages_map(arm_config)
    paper_runtime_session = None
    from baselines.ap.provider import online_full_train_ray_flow

    if online_full_train_ray_flow(config, device=device):
        from baselines.ap.provider import online_full_train_actor_config_v1
        from swiftgnas.drivers.ray.full_train_worker import OnlineFullTrainRaySessionV1

        session_options: dict[str, Any] = {}
        if config.paper_runtime_num_cpus_per_worker is not None:
            session_options["num_cpus_per_worker"] = float(config.paper_runtime_num_cpus_per_worker)
        paper_runtime_session = OnlineFullTrainRaySessionV1.start(
            dataset=dataset,
            worker_count=int(config.gpu_count),
            config_snapshot=online_full_train_actor_config_v1(config, device=device),
            **session_options,
        )
    elif (
        config.paper_runtime_profile in {"u_paper_e2e_v1", "u_no_c3", "u_no_coexec", "runtime_budget_prototype_v1"}
        and str(device).startswith("cuda")
        and (int(config.gpu_count) > 1)
        and bool(config.use_arch_proxy_backend)
    ):
        from swiftgnas.runtime.method.paper_runtime import PaperRuntimeBackendSessionV1

        session_config: dict[str, Any] = {
            "torch_seed": config.torch_seed,
            "execution_determinism_mode": str(config.execution_determinism_mode),
        }
        if config.paper_runtime_num_cpus_per_worker is not None:
            session_config["paper_runtime_num_cpus_per_worker"] = config.paper_runtime_num_cpus_per_worker
        if config.fi_gpu_contract_id is not None or any(
            value is not None for value in (fi_assembly_ctx, fi_gpu_layer1, fi_gpu_instance, fi_gpu_receipts_digest)
        ):
            raise RuntimeError("Research-only execution is not distributed")
        paper_runtime_session = PaperRuntimeBackendSessionV1.start(
            dataset=dataset, worker_count=int(config.gpu_count), config_snapshot=session_config
        )
    ctx = StageContext(
        dataset=dataset,
        registry=registry,
        device=device,
        config=config,
        timer=timer,
        logger=logger,
        recorder=recorder,
        candidate_store=candidate_store,
        paper_runtime_session=paper_runtime_session,
        fi_assembly_context=fi_assembly_ctx,
        fi_gpu_layer1_receipt=fi_gpu_layer1,
        fi_gpu_launch_instance=fi_gpu_instance,
        fi_gpu_launch_receipts_digest=fi_gpu_receipts_digest,
    )
    system_warmup = None
    stage_results: list[Any] = []
    try:
        system_warmup = _run_paper_runtime_system_warmup(records, ctx, paper_runtime_session)
        live, _, stage_results = pipeline.run(records, scores, ctx, stages_map)
    finally:
        _release_errors: list[Exception] = []
        for _result in stage_results:
            _retained_provider = getattr(_result, "extra", {}).get("online_full_train_provider")
            _clear = getattr(_retained_provider, "clear_retained_champions", None)
            if callable(_clear):
                try:
                    _clear()
                except Exception as _release_exc:
                    _release_errors.append(_release_exc)
        lifecycle = None if paper_runtime_session is None else paper_runtime_session.close()
        if _release_errors:
            _primary = sys.exc_info()[1]
            if _primary is not None:
                for _release_exc in _release_errors:
                    _primary.add_note(f"retained-champion cleanup also failed: {_release_exc}")
            else:
                raise _release_errors[0]
    rl_search_results = [result for result in stage_results if result.stage_name == "rl_search"]
    if system_warmup is not None:
        if len(rl_search_results) != 1:
            raise RuntimeError("paper system warmup requires exactly one rl_search result")
        rl_search_results[0].extra["paper_runtime_system_warmup"] = dict(system_warmup)
    if lifecycle is not None and (not config.search_only):
        final_results = [result for result in stage_results if result.stage_name == "final_retrain"]
        if len(final_results) != 1 or not final_results[0].extra.get("final_executor"):
            raise RuntimeError("shared paper backend lifecycle requires one independent final result")
        lifecycle_payload = dict(lifecycle)
        if system_warmup is not None:
            lifecycle_payload["system_warmup"] = dict(system_warmup)
        final_results[0].extra["paper_runtime_lifecycle"] = lifecycle_payload
    for res in stage_results:
        logger.log_stage(res, arm_name=arm_config.name)
    breakdown, total_time, speedup, speedup_non_eval_wall_v1 = _compute_arm_timing_breakdown(
        stage_results, baseline, system_warmup
    )
    breakdown["allocated_gpu_seconds_v1"] = float(config.gpu_count) * total_time
    arm_stats = _collect_arm_search_stats(stage_results, records)
    c3_policy = arm_stats["c3_policy"]
    warmup_count = arm_stats["warmup_count"]
    proxy_count = arm_stats["proxy_count"]
    progressive_pruned: set[int] = arm_stats["progressive_pruned"]
    search_loop_generated = arm_stats["search_loop_generated"]
    search_loop_metrics = arm_stats["search_loop_metrics"]
    surviving_count = arm_stats["surviving_count"]
    if config.search_only:
        if len(rl_search_results) != 1 or len(stage_results) != 1:
            raise RuntimeError("search_only requires exactly one completed search stage and no F")
        search_loop_metrics["execution_scope"] = "search_only"
        search_loop_metrics["final_executed"] = False
        breakdown["search_only_arm_wall_seconds"] = time.perf_counter() - arm_started
        if lifecycle is not None:
            search_loop_metrics["paper_runtime_lifecycle"] = dict(lifecycle)
        return ArmResult(
            arm_name=arm_config.name,
            arm_config=arm_config,
            top1_val=None,
            top1_test=None,
            speedup=None,
            test_regret_pp=None,
            time_seconds=total_time,
            total_time_seconds=total_time,
            breakdown=breakdown,
            candidate_counts={
                "initial": len(records),
                "generated": search_loop_generated,
                "search_selected": len(live),
                "final": 0,
            },
            effective_k=0,
            search_loop_metrics=search_loop_metrics,
        )
    if live:
        with_final = [r for r in live if scores[r.idx].final_val is not None]
        top = min(with_final or live, key=lambda r: (-(scores[r.idx].final_val or 0.0), _record_ranking_id(r)))
    else:
        top = None
    top1_val = scores[top.idx].final_val if top else 0.0
    top1_test = (scores[top.idx].final_test if top else None) or 0.0
    baseline_test = (baseline or {}).get("top1_test") or 0.0
    store = getattr(ctx, "candidate_store", None)
    if store is not None and getattr(store, "enabled", True) and live:
        ranked_live = sorted(live, key=lambda r: (-(scores[r.idx].final_val or 0.0), _record_ranking_id(r)))
        live_idx_set = {r.idx for r in ranked_live}
        _arm_name = arm_config.name
        for rank, r in enumerate(ranked_live, start=1):
            try:
                store.update(r.idx, arm=_arm_name, selected_final_top_k=True, final_rank=rank, status="final_selected")
            except KeyError:
                pass
        for r in records:
            if r.idx not in live_idx_set:
                try:
                    store.update(r.idx, arm=_arm_name, selected_final_top_k=False)
                except KeyError:
                    pass
    return ArmResult(
        arm_name=arm_config.name,
        arm_config=arm_config,
        top1_val=top1_val or 0.0,
        top1_test=top1_test or 0.0,
        time_seconds=total_time,
        total_time_seconds=total_time,
        speedup=speedup,
        speedup_non_eval_wall_v1=speedup_non_eval_wall_v1,
        test_regret_pp=(baseline_test - top1_test) * 100.0,
        breakdown=breakdown,
        c3_policy=c3_policy,
        candidate_counts={
            "initial": len(records),
            "warmup": warmup_count,
            "surviving": surviving_count,
            "proxy": proxy_count,
            "final": len(live),
            "early_stopped": len(progressive_pruned),
            "generated": search_loop_generated,
        },
        effective_k=len(live),
        live_indices=[r.idx for r in live],
        top1_idx=top.idx if top else None,
        live_records_by_idx={r.idx: r for r in live},
        topk_payload=_build_topk_payload(live, scores, config, arm_name=arm_config.name),
        search_loop_metrics=search_loop_metrics,
    )


def _prefix_resolved_nodes_dict(record: EvalRecord) -> dict[str, dict[str, Any]]:
    prefix_ids = set(record.prefix_node_ids)
    dag = record.candidate.proposal.dag
    out: dict[str, dict[str, Any]] = {}
    for node in dag.nodes:
        nid = getattr(node, "id", None)
        if nid is None or nid not in prefix_ids:
            continue
        params_raw = dict(getattr(node, "params", {}) or {})
        params = {k: _json_safe_scalar(v) for k, v in params_raw.items()}
        out[str(nid)] = {
            "id": str(nid),
            "op_name": getattr(node, "op_name", "unknown"),
            "params": params,
            "merge": getattr(node, "merge", None),
        }
    return out


def _build_topk_payload(
    live: list[EvalRecord], scores: dict[int, CandidateScores], config: PipelineConfig, *, arm_name: str
) -> dict[str, Any]:
    from swiftgnas.search.candidate_generator import template_file_hash

    requested_k = int(config.topk_artifact_k) if config.topk_artifact_k is not None else int(config.top_k)
    requested_k = max(0, requested_k)
    ranked = sorted(
        (r for r in live if scores[r.idx].final_val is not None),
        key=lambda r: (-(scores[r.idx].final_val or 0.0), _record_ranking_id(r)),
    )[:requested_k]
    entries: list[dict[str, Any]] = []
    _sealed = bool(getattr(config, "validation_only_seal", False))
    for rank, record in enumerate(ranked, start=1):
        sc = scores[record.idx]
        try:
            prefix_fp = record.candidate.prefix.fingerprint
            prefix_nodes = _prefix_resolved_nodes_dict(record)
        except AttributeError:
            continue
        entry = {
            "rank": rank,
            "candidate_idx": record.idx,
            "final_val": sc.final_val,
            "prefix_fingerprint": prefix_fp,
            "prefix_node_ids": list(record.prefix_node_ids),
            "prefix_resolved_nodes": prefix_nodes,
            "context": list(record.context),
            "flops": record.flops,
        }
        if not _sealed:
            entry["final_test"] = sc.final_test
        entries.append(entry)
    for i, entry in enumerate(entries, start=1):
        entry["rank"] = i
    dag_template = str(config.dag_template)
    try:
        t_hash = template_file_hash(config.dag_template)
    except OSError:
        t_hash = ""
    return {
        "schema_version": 1,
        "arm_name": arm_name,
        "dataset": config.dataset,
        "dag_template": dag_template,
        "prefix_depth": int(config.prefix_depth),
        "template_hash": t_hash,
        "requested_k": requested_k,
        "written_count": len(entries),
        "rank_by": "final_val",
        "entries": entries,
    }


def _json_safe_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"prefix node param is not JSON-serialisable: {type(value).__name__}={value!r}")
