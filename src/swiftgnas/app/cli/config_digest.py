from __future__ import annotations
import dataclasses
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from swiftgnas.runtime.pipeline.config import DATASET_RECIPE_TRAINING_FIELDS, PipelineConfig


def _config_snapshot(config: PipelineConfig) -> dict[str, Any]:
    snap = dataclasses.asdict(config)
    if config.eval_streaming is None:
        snap.pop("eval_streaming", None)
    if config.timing_profile is None:
        snap.pop("timing_profile", None)
    if config.placement_noise_cv is None:
        snap.pop("placement_noise_cv", None)
        snap.pop("placement_noise_seed", None)
    if not config.run_telemetry_v1:
        snap.pop("run_telemetry_v1", None)
    if getattr(config, "final_assignment_policy", "a_lpt_public_c1_cost_v1") == "a_lpt_public_c1_cost_v1":
        snap.pop("final_assignment_policy", None)
    if getattr(config, "final_intra_gpu_mode", "serial") == "serial":
        for key in ("final_intra_gpu_mode", "final_mps_max_active", "final_mps_timeout_seconds"):
            snap.pop(key, None)
    if getattr(config, "champion_restore_validation", False) is False:
        snap.pop("champion_restore_validation", None)
    if getattr(config, "final_test_top_k", 1) == 1:
        snap.pop("final_test_top_k", None)
    if getattr(config, "retain_champion_for_comparison", False) is False:
        snap.pop("retain_champion_for_comparison", None)
    if getattr(config, "group_shared_validation", False) is False:
        snap.pop("group_shared_validation", None)
    if config.per_layer_trim == "off":
        snap.pop("per_layer_trim", None)
    if getattr(config, "numerical_failure_protocol", None) is None:
        snap.pop("numerical_failure_protocol", None)
    if getattr(config, "dataset_recipe", None) is None:
        snap.pop("dataset_recipe", None)
    if getattr(config, "prefix_round_schedule", None) is None:
        snap.pop("prefix_round_schedule", None)
    if getattr(config, "regularization_profile", "disabled") == "disabled":
        snap.pop("regularization_profile", None)
        snap.pop("regularization_recipe", None)
    if not config.search_only:
        snap.pop("search_only", None)
    if getattr(config, "eval_device", None) is None:
        snap.pop("eval_device", None)
    snap.pop("calibration", None)
    if getattr(config, "calibration_path", None) is None:
        snap.pop("calibration_path", None)
    if not getattr(config, "full_train_rl_baseline", False):
        snap.pop("full_train_rl_baseline", None)
    if getattr(config, "execution_determinism_mode", "throughput_v1") == "paper_v1":
        snap.pop("execution_determinism_mode", None)
    if getattr(config, "paper_runtime_system_warmup_mode", "none") == "none":
        snap.pop("paper_runtime_system_warmup_mode", None)
    if getattr(config, "paper_runtime_num_cpus_per_worker", None) is None:
        snap.pop("paper_runtime_num_cpus_per_worker", None)
    if not getattr(config, "paper_runtime_parallel_reference_materialization", False):
        snap.pop("paper_runtime_parallel_reference_materialization", None)
    snap.pop("fidelity_batch_trace_persistence_mode", None)
    if getattr(config, "fidelity_alignment_trace_digest_mode", "off_v1") == "off_v1":
        snap.pop("fidelity_alignment_trace_digest_mode", None)
    if config.final_epochs is None:
        snap.pop("final_epochs", None)
    if config.validation_only_seal:
        snap["validation_only_seal"] = True
        for _qfield in ("qstar_bank_path", "qstar_bank_merge_path", "qstar_torch_seed"):
            snap.pop(_qfield, None)
    if getattr(config, "strategy_preset", None) is None:
        snap.pop("strategy_preset", None)
        snap.pop("strategy_preset_receipt", None)
    if getattr(config, "paper_runtime_profile", "disabled") == "disabled":
        snap.pop("paper_runtime_profile", None)
        if getattr(config, "strategy_preset", None) is None:
            for key in (
                "min_coexec_chunk_size",
                "max_coexec_chunk_size",
                "post_phase_a_c3_min_samples",
                "final_executor_mode",
            ):
                snap.pop(key, None)
    if getattr(config, "post_phase_a_c3_force_keep_count", None) is None:
        snap.pop("post_phase_a_c3_force_keep_count", None)
    snap.pop("fi_sc_acp_smoke_arm", None)
    snap.pop("fi_sc_acp_envelope_prune_cap", None)
    snap.pop("fi_gpu_launch_contract_path", None)
    snap.pop("fi_gpu_launch_authorization_digest", None)
    snap.pop("fi_gpu_exact_run_dir", None)
    snap.pop("fi_gpu_contract_id", None)
    snap.pop("fi_sc_acp_partial_anytime_backfill_mode", None)
    if getattr(config, "fidelity_budget", None) is None:
        snap.pop("fidelity_budget", None)
    else:
        from swiftgnas.runtime.method.fidelity_budget import FidelityBudgetConfigV1

        snap["fidelity_budget"] = FidelityBudgetConfigV1.from_mapping(config.fidelity_budget).to_dict()
    if getattr(config, "baseline_placement_policy", "weighted_cost_v2") == "weighted_cost_v2":
        snap.pop("baseline_placement_policy", None)
    snap["dag_template"] = str(config.dag_template)
    snap["dataset_root"] = str(config.dataset_root)
    if config.output_dir is not None:
        snap["output_dir"] = str(config.output_dir)
    if config.qstar_bank_path is not None:
        snap["qstar_bank_path"] = str(config.qstar_bank_path)
    if config.qstar_bank_merge_path is not None:
        snap["qstar_bank_merge_path"] = str(config.qstar_bank_merge_path)
    if config.topk_artifact_path is not None:
        snap["topk_artifact_path"] = str(config.topk_artifact_path)
    for key, value in list(snap.items()):
        if isinstance(value, Path):
            snap[key] = str(value)
    return snap


def _config_hash(config: Mapping[str, Any]) -> str:
    signature = {
        "dataset": config.get("dataset"),
        "pool_size": config.get("pool_size"),
        "num_epochs": config.get("num_epochs"),
        "top_k": config.get("top_k"),
    }
    if config.get("final_assignment_policy", "a_lpt_public_c1_cost_v1") != "a_lpt_public_c1_cost_v1":
        signature["final_assignment_policy"] = config["final_assignment_policy"]
    if config.get("final_intra_gpu_mode", "serial") != "serial":
        signature["final_execution"] = {
            key: config.get(key)
            for key in ("final_intra_gpu_mode", "final_mps_max_active", "final_mps_timeout_seconds")
        }
        if config.get("final_intra_gpu_mode") == "mps_small_group_v1":
            signature["final_execution"].update(
                client_limit=2, models_per_client=2, candidate_limit=4, input_storage="cuda_ipc_xy_v1"
            )
        if config.get("champion_restore_validation", False):
            signature["final_execution"]["champion_restore_validation"] = True
    if config.get("timing_profile") is not None:
        signature["timing_profile"] = config["timing_profile"]
    if config.get("run_telemetry_v1", False):
        signature["run_telemetry_v1"] = True
    if config.get("placement_noise_cv") is not None:
        signature["placement_noise"] = {"cv": config["placement_noise_cv"], "seed": config.get("placement_noise_seed")}
    if config.get("dataset_recipe") is not None:
        signature["dataset_recipe"] = config["dataset_recipe"]
        signature["dataset_recipe_training"] = {name: config.get(name) for name in DATASET_RECIPE_TRAINING_FIELDS}
    if config.get("eval_streaming") is not None:
        signature["eval_streaming"] = config["eval_streaming"]
    if config.get("group_shared_validation", False):
        signature["group_shared_validation"] = True
    if config.get("per_layer_trim", "off") != "off":
        signature["per_layer_trim"] = config["per_layer_trim"]
    if config.get("numerical_failure_protocol") is not None:
        signature["numerical_failure_protocol"] = config["numerical_failure_protocol"]
    if (
        config.get("prefix_policy_mode") == "hierarchical_v1"
        and config.get("active_prefix_count_mode") == "fixed_logical_v2"
    ):
        signature["hierarchical_logical_v2"] = {
            "prefix_policy_mode": "hierarchical_v1",
            "active_prefix_count_mode": "fixed_logical_v2",
            "active_prefix_count": config.get("active_prefix_count"),
            "round_proposal_budget": config.get("round_proposal_budget"),
            "prefix_policy_control": config.get("prefix_policy_control"),
            "prefix_policy_seed": config.get("prefix_policy_seed"),
            "prefix_bank_source": config.get("prefix_bank_source"),
        }
    if config.get("fi_sc_acp_smoke_arm") is not None:
        signature["fi_sc_acp_smoke_arm"] = config["fi_sc_acp_smoke_arm"]
    if config.get("fi_sc_acp_envelope_prune_cap") is not None:
        signature["fi_sc_acp_envelope_prune_cap"] = config["fi_sc_acp_envelope_prune_cap"]
    if config.get("fi_sc_acp_partial_anytime_backfill_mode") not in (None, "off"):
        signature["fi_sc_acp_partial_anytime_backfill_mode"] = config["fi_sc_acp_partial_anytime_backfill_mode"]
    if config.get("fidelity_budget") is not None:
        signature["fidelity_budget"] = config["fidelity_budget"]
    budget = config.get("fidelity_budget")
    if (
        isinstance(budget, Mapping)
        and budget.get("fixed_depth") is not None
        and (config.get("fresh_final_epochs_override") is not None)
    ):
        signature["fixed_control_final_epochs_override"] = config["fresh_final_epochs_override"]
    if config.get("baseline_placement_policy") not in (None, "weighted_cost_v2"):
        signature["baseline_placement_policy"] = config["baseline_placement_policy"]
    schedule = config.get("prefix_round_schedule")
    if isinstance(schedule, Mapping) and any(
        (schedule.get(k) is not None for k in ("initial_recipe_id", "proposal_budgets"))
    ):
        signature["roundwise_variant"] = schedule
    if config.get("search_only"):
        signature["search_only"] = True
    if config.get("regularization_profile", "disabled") != "disabled":
        signature["regularization_profile"] = config["regularization_profile"]
        signature["regularization_recipe"] = config["regularization_recipe"]
    if config.get("final_test_top_k", 1) != 1:
        signature["final_test_top_k"] = config["final_test_top_k"]
    payload = json.dumps(signature, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
