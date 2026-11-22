from __future__ import annotations
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml
import yaml.resolver
from swiftgnas.ir.dataset_final_epochs import canonical_dataset_final_epochs


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    dataset: str = "cora"
    dataset_root: Path = Path("dataset")
    dag_template: Path = Path("configs/search_space.json")
    regularization_profile: str = "disabled"
    regularization_recipe: dict[str, Any] | None = None
    dataset_recipe: str | None = None
    pool_size: int = 100
    prefix_depth: int = 1
    group_size: int = 5
    num_epochs: int = 50
    proxy_epochs: int = 5
    top_k: int = 20
    lr: float = 0.01
    weight_decay: float = 0.0005
    reference_epochs: int | None = None
    c3_budget_pct: float | None = None
    qstar_bank_path: Path | None = None
    full_train_rl_baseline: bool = False
    final_epochs: int | None = None
    search_only: bool = False
    per_layer_trim: str = "off"

    def __post_init__(self) -> None:
        from swiftgnas.policy.regularization import configured_recipe

        if self.per_layer_trim not in (None, "off"):
            from swiftgnas.execution.runtime.layer_trim import normalize_per_layer_trim

            normalize_per_layer_trim(self.per_layer_trim)
        else:
            object.__setattr__(self, "per_layer_trim", "off")
        if self.dataset_recipe is not None and (
            not isinstance(self.dataset_recipe, str) or not self.dataset_recipe.strip()
        ):
            raise ValueError("dataset_recipe must be None or a non-empty recipe name")
        recipe = configured_recipe(self)
        object.__setattr__(self, "regularization_recipe", recipe)
        if recipe is not None:
            if (
                self.validation_only_seal
                and (not self._is_runtime_budget_preset())
                or self.fi_sc_acp_smoke_arm != "off"
            ):
                raise ValueError("fixed regularization cannot modify a sealed/FI profile")
            if self.qstar_bank_path is not None or self.qstar_bank_merge_path is not None:
                raise ValueError("fixed regularization requires fresh artifacts, not a legacy qstar bank")
        if type(self.search_only) is not bool:
            raise ValueError("search_only must be a boolean")
        if self.search_only:
            from swiftgnas.policy.strategy_presets import is_runtime_budget_preset

            if not is_runtime_budget_preset(self.strategy_preset):
                raise ValueError("search_only requires a runtime-budget preset")
        if (self.strategy_preset is None) != (self.strategy_preset_receipt is None):
            raise ValueError("strategy_preset and strategy_preset_receipt must be present together")
        strategy_receipt: Mapping[str, Any] = {}
        if self.strategy_preset is not None:
            from swiftgnas.policy.strategy_presets import verify_strategy_receipt

            strategy_receipt = verify_strategy_receipt(self)
        if self.paper_runtime_profile not in {
            "disabled",
            "u_paper_e2e_v1",
            "u_no_c3",
            "u_no_coexec",
            "runtime_budget_prototype_v1",
        }:
            raise ValueError(
                "paper_runtime_profile must be 'disabled', 'u_paper_e2e_v1', 'u_no_c3', 'u_no_coexec', or 'runtime_budget_prototype_v1'"
            )
        if self.final_executor_mode not in {"legacy_grouped", "independent_fresh_v1"}:
            raise ValueError("unknown final_executor_mode")
        if self.final_assignment_policy not in {"a_lpt_public_c1_cost_v1", "equal_count_lpt_v1"}:
            raise ValueError("unknown final_assignment_policy")
        if self.final_assignment_policy == "equal_count_lpt_v1":
            from swiftgnas.runtime.method.final_assignment import equal_count_quota

            equal_count_quota(self.top_k, self.gpu_count)
            if self.final_intra_gpu_mode not in {"mps_v1", "mps_small_group_v1", "small_group_v1"}:
                raise ValueError("equal_count_lpt_v1 requires mps_v1, mps_small_group_v1 or small_group_v1")
            if self.final_intra_gpu_mode == "small_group_v1" and (
                not self.use_arch_proxy_backend
                or self.gpu_count <= 1
                or (self.device != "auto" and (not self.device.startswith("cuda")))
            ):
                raise ValueError("equal_count_lpt_v1 small_group_v1 requires multi-GPU CUDA Ray execution")
        if self.final_intra_gpu_mode not in {"serial", "mps_v1", "small_group_v1", "mps_small_group_v1"}:
            raise ValueError("final_intra_gpu_mode must be serial, mps_v1, small_group_v1 or mps_small_group_v1")
        if type(self.final_mps_max_active) is not int or not 1 <= self.final_mps_max_active <= 3:
            raise ValueError("final_mps_max_active must be an integer in 1..3")
        if (
            isinstance(self.final_mps_timeout_seconds, bool)
            or not isinstance(self.final_mps_timeout_seconds, (int, float))
            or (not math.isfinite(self.final_mps_timeout_seconds))
            or (self.final_mps_timeout_seconds <= 0)
        ):
            raise ValueError("final_mps_timeout_seconds must be finite and positive")
        if self.final_intra_gpu_mode in {"mps_v1", "mps_small_group_v1"}:
            if self.final_intra_gpu_mode == "mps_small_group_v1" and (
                self.final_mps_max_active != 2 or self.eval_device != "cpu"
            ):
                raise ValueError("mps_small_group_v1 requires two clients, G2/candidate cap4 and CPU evaluation")
            if (
                self.paper_runtime_profile != "runtime_budget_prototype_v1"
                or not self.validation_only_seal
                or (not self.use_arch_proxy_backend)
                or (self.final_executor_mode != "independent_fresh_v1")
                or self.search_only
                or self._online_full_train_flow
                or self.full_train_rl_baseline
                or (self.paper_runtime_system_warmup_mode != "none")
                or (tuple(self.arms) != ("RL_search",))
                or (self.batch_size is None)
                or (self.fan_out is None)
                or (self.device != "auto" and (not self.device.startswith("cuda")))
            ):
                raise ValueError(
                    "mps_v1 requires sealed budget-U Ray CUDA minibatch F, RL_search only, no warmup/baseline"
                )
        elif self.final_mps_max_active != 3 or self.final_mps_timeout_seconds != 3600:
            raise ValueError("MPS tuning fields require final_intra_gpu_mode=mps_v1")
        if self.final_intra_gpu_mode == "small_group_v1" and (
            self.paper_runtime_profile != "runtime_budget_prototype_v1"
            or not self.validation_only_seal
            or (not self.use_arch_proxy_backend)
            or (self.final_executor_mode != "independent_fresh_v1")
            or self.search_only
            or self._online_full_train_flow
            or self.full_train_rl_baseline
            or (self.batch_size is None)
            or (self.fan_out is None)
            or (self.eval_device != "cpu")
            or (tuple(self.arms) != ("RL_search",))
        ):
            raise ValueError("small_group_v1 requires sealed budget-U independent minibatch F and CPU validation")
        if self.execution_determinism_mode not in {"paper_v1", "throughput_v1"}:
            raise ValueError("execution_determinism_mode must be 'paper_v1' or 'throughput_v1'")
        if self.paper_runtime_system_warmup_mode not in {"none", "fullbatch_step_v1", "minibatch_step_v1"}:
            raise ValueError(
                "paper_runtime_system_warmup_mode must be 'none', 'fullbatch_step_v1', or 'minibatch_step_v1'"
            )
        if self.paper_runtime_num_cpus_per_worker is not None:
            value = self.paper_runtime_num_cpus_per_worker
            if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0.0:
                raise ValueError("paper_runtime_num_cpus_per_worker must be positive when configured")
        if not isinstance(self.paper_runtime_parallel_reference_materialization, bool):
            raise ValueError("paper_runtime_parallel_reference_materialization must be boolean")
        if self.paper_runtime_system_warmup_mode != "none":
            enabled_profiles = {"u_paper_e2e_v1", "u_no_c3", "u_no_coexec", "runtime_budget_prototype_v1"}
            if self.paper_runtime_profile not in enabled_profiles:
                raise ValueError("paper runtime system warmup requires an enabled paper_runtime_profile")
            if self.paper_runtime_system_warmup_mode == "fullbatch_step_v1":
                if self.batch_size is not None or self.fan_out is not None:
                    raise ValueError("fullbatch_step_v1 warmup requires batch_size=None and fan_out=None")
            elif self.paper_runtime_system_warmup_mode == "minibatch_step_v1":
                if self.batch_size is None or self.fan_out is None:
                    raise ValueError("minibatch_step_v1 warmup requires batch_size and fan_out (minibatch dataset)")
        for name in ("min_coexec_chunk_size", "max_coexec_chunk_size", "post_phase_a_c3_min_samples"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        fkc = self.post_phase_a_c3_force_keep_count
        if fkc is not None and (isinstance(fkc, bool) or not isinstance(fkc, int) or fkc < 1):
            raise ValueError("post_phase_a_c3_force_keep_count must be a positive integer or None")
        epc = self.fi_sc_acp_envelope_prune_cap
        if epc is not None and (isinstance(epc, bool) or not isinstance(epc, int) or epc not in (2, 3)):
            raise ValueError("fi_sc_acp_envelope_prune_cap must be None or one of {2, 3}")
        if epc is not None and self.fi_sc_acp_smoke_arm == "off":
            raise ValueError("fi_sc_acp_envelope_prune_cap requires an FI smoke arm")
        if self.min_coexec_chunk_size > self.max_coexec_chunk_size:
            raise ValueError("paper chunk bounds require min_coexec_chunk_size <= max_coexec_chunk_size")
        if self.paper_runtime_profile == "runtime_budget_prototype_v1":
            from swiftgnas.policy.strategy_presets import (
                RUNTIME_BUDGET_BANK16_BANK_SOURCE,
                RUNTIME_BUDGET_COMMON16_BANK_SOURCE,
                RUNTIME_BUDGET_COMMON36_BANK_SOURCE,
                RUNTIME_BUDGET_COMMON144_BANK_SOURCE,
                RUNTIME_BUDGET_COMMON400_BANK_SOURCE,
                RUNTIME_BUDGET_PER_HEAD_BANK_SOURCE,
                RUNTIME_BUDGET_SEEDED_CATALOG_BANK_SOURCE,
                is_runtime_budget_preset,
            )

            budget_conflicts: list[str] = []
            if self.execution_determinism_mode != "throughput_v1":
                budget_conflicts.append("execution_determinism_mode must be throughput_v1")
            if self.prefix_policy_mode != "hierarchical_v1":
                budget_conflicts.append("prefix_policy_mode must be hierarchical_v1")
            if self.active_prefix_count_mode != "fixed_logical_v2":
                budget_conflicts.append("active_prefix_count_mode must be fixed_logical_v2")
            if not is_runtime_budget_preset(self.strategy_preset):
                budget_conflicts.append("the runtime-budget profile requires a runtime-budget preset")
            expected_bank_source = (
                RUNTIME_BUDGET_SEEDED_CATALOG_BANK_SOURCE
                if self.strategy_preset == "runtime_budget_seeded_catalog_v1"
                else RUNTIME_BUDGET_COMMON16_BANK_SOURCE
                if self.strategy_preset == "runtime_budget_common16_v1"
                else RUNTIME_BUDGET_COMMON36_BANK_SOURCE
                if self.strategy_preset == "runtime_budget_common36_v1"
                else RUNTIME_BUDGET_COMMON144_BANK_SOURCE
                if self.strategy_preset == "runtime_budget_common144_v1"
                else RUNTIME_BUDGET_COMMON400_BANK_SOURCE
                if self.strategy_preset == "runtime_budget_common400_v1"
                else RUNTIME_BUDGET_PER_HEAD_BANK_SOURCE
                if self.strategy_preset == "runtime_budget_common_gat_per_head_core_v1"
                else "balanced_prefix24_v1"
                if self.strategy_preset == "runtime_budget_bank24_v1"
                else "common_full_axes_independent_v1"
                if self.strategy_preset == "runtime_budget_full_axes_independent_v1"
                else RUNTIME_BUDGET_BANK16_BANK_SOURCE
                if self.strategy_preset == "runtime_budget_bank16_v1"
                else "canonical_operator_cover_v1"
            )
            if self.prefix_bank_source != expected_bank_source:
                budget_conflicts.append(
                    f"prefix_bank_source must be {expected_bank_source} for the selected budget preset"
                )
            if not self.use_coexec:
                budget_conflicts.append("use_coexec must be true (the budget kernel is prefix-once coexec)")
            if self.final_executor_mode != "independent_fresh_v1":
                budget_conflicts.append("final_executor_mode must be independent_fresh_v1")
            if self.fidelity_budget is None:
                budget_conflicts.append("runtime-budget presets require the fidelity_budget domain")
            elif isinstance(self.fidelity_budget, Mapping):
                from swiftgnas.runtime.method.fidelity_budget import FidelityBudgetConfigV1

                try:
                    budget_config = FidelityBudgetConfigV1.from_mapping(self.fidelity_budget)
                    if self.rl_num_rounds is not None:
                        budget_config.validate_run_bounds(num_rounds=self.rl_num_rounds)
                except ValueError as exc:
                    budget_conflicts.append(f"fidelity_budget invalid: {exc}")
            else:
                budget_conflicts.append("fidelity_budget must be a mapping parsed at the YAML/CLI entry")
            if budget_conflicts:
                raise ValueError("runtime-budget-prototype configuration invalid: " + "; ".join(budget_conflicts))
        elif self.paper_runtime_profile in {"u_paper_e2e_v1", "u_no_c3", "u_no_coexec"}:
            paper_conflicts: list[str] = []
            if self.prefix_policy_mode != "hierarchical_v1":
                paper_conflicts.append("prefix_policy_mode must be hierarchical_v1")
            if self.active_prefix_count_mode != "fixed_logical_v2":
                paper_conflicts.append("active_prefix_count_mode must be fixed_logical_v2")
            if self.prefix_bank_source != "canonical_operator_cover_v1":
                paper_conflicts.append("prefix_bank_source must be canonical_operator_cover_v1")
            if self.paper_runtime_profile in {"u_paper_e2e_v1", "u_no_c3"} and (not self.use_coexec):
                paper_conflicts.append("use_coexec must be true")
            if self.final_executor_mode != "independent_fresh_v1":
                paper_conflicts.append("final_executor_mode must be independent_fresh_v1")
            if self.prefix_policy_artifact_root is None:
                paper_conflicts.append("final_only paper runtime requires prefix_policy_artifact_root for C3 evidence")
            fidelity_mode = None if not strategy_receipt else strategy_receipt["effective_payload"]["fidelity"]["mode"]
            if self.paper_runtime_profile == "u_paper_e2e_v1" and fidelity_mode == "direct_frozen_coexec_3_v1":
                paper_conflicts.append("u_paper_e2e_v1 requires split1+2 fidelity")
            if self.paper_runtime_profile == "u_no_c3":
                if fidelity_mode is None:
                    paper_conflicts.append("u_no_c3 requires an authenticated direct3 strategy preset")
                elif fidelity_mode != "direct_frozen_coexec_3_v1":
                    paper_conflicts.append("u_no_c3 requires direct_frozen_coexec_3_v1 fidelity")
            if self.paper_runtime_profile == "u_no_coexec":
                if fidelity_mode != "sequential_full_1_plus_2_v1":
                    paper_conflicts.append("u_no_coexec requires sequential_full_1_plus_2_v1 fidelity")
                if self.use_coexec:
                    paper_conflicts.append("u_no_coexec requires use_coexec=false")
                if self.min_coexec_chunk_size != 1 or self.max_coexec_chunk_size != 1:
                    paper_conflicts.append("u_no_coexec requires singleton Phase-A/Phase-B chunk bounds")
            if self.fidelity_budget is not None:
                paper_conflicts.append("fidelity_budget is legal only under a runtime-budget preset")
            if paper_conflicts:
                label = {"u_paper_e2e_v1": "U-paper-e2e-v1", "u_no_c3": "U-no-C3", "u_no_coexec": "U-no-coexec"}[
                    self.paper_runtime_profile
                ]
                raise ValueError(f"{label} configuration invalid: " + "; ".join(paper_conflicts))
        elif self.fidelity_budget is not None:
            raise ValueError("fidelity_budget is legal only under a runtime-budget preset")
        if not isinstance(self.full_train_rl_baseline, bool):
            raise ValueError("full_train_rl_baseline must be boolean")
        if self.validation_only_seal and self.full_train_rl_baseline:
            raise ValueError("validation-only-sealed preset forbids the full-training RL baseline")
        if self.prefix_policy_persistence_mode != "final_only":
            raise ValueError("prefix_policy_persistence_mode must be 'final_only'")
        if self.fidelity_alignment_trace_digest_mode not in {"off_v1", "full_v1"}:
            raise ValueError("fidelity_alignment_trace_digest_mode must be 'off_v1' or 'full_v1'")
        from swiftgnas.execution.eval_streaming import validate_training_streaming

        streaming = validate_training_streaming(self.eval_streaming, self.eval_device)
        if streaming is not None:
            if (
                self.paper_runtime_profile != "runtime_budget_prototype_v1"
                or self.group_shared_validation
                or self.final_intra_gpu_mode not in {"serial", "mps_v1", "small_group_v1", "mps_small_group_v1"}
                or self.full_train_rl_baseline
                or (self.regularization_profile != "fixed_hidden_dropout_fg_main_v1")
            ):
                raise ValueError(
                    "eval_streaming requires runtime-budget, fixed hidden dropout, serial/MPS independent F and no group_shared_validation"
                )
            object.__setattr__(self, "eval_streaming", streaming)
        if self.eval_device is not None:
            if not isinstance(self.eval_device, str) or not self.eval_device.strip():
                raise ValueError("eval_device must be None or a non-empty device string")
            if self.eval_device.strip().lower() == "auto":
                raise ValueError("eval_device must be a concrete device, not 'auto'")
        if self.qstar_bank_path is not None and self.qstar_bank_merge_path is not None:
            raise ValueError("qstar_bank_path and qstar_bank_merge_path are mutually exclusive")
        if self.validation_only_seal:
            if (
                self.qstar_bank_path is not None
                or self.qstar_bank_merge_path is not None
                or self.qstar_torch_seed is not None
            ):
                raise ValueError("validation-only-sealed preset forbids qstar_bank_path/merge_path/torch_seed")
            _expected_final_epochs = canonical_dataset_final_epochs(self.dataset)
            if self._is_runtime_budget_preset() and self._staged_exit_flow:
                _expected_final_epochs = 50
            elif self._is_runtime_budget_preset() and self._online_full_train_flow:
                _expected_final_epochs = int(self._online_full_train_epochs() or 0)
            if self.final_epochs != _expected_final_epochs:
                raise ValueError(
                    f"validation-only-sealed preset requires final_epochs={_expected_final_epochs} for dataset {self.dataset!r}, got {self.final_epochs!r}"
                )
        elif self.final_epochs is not None:
            raise ValueError("final_epochs may only be set under the validation-only-sealed preset")
        if self.fresh_final_epochs_override is not None:
            if not (self.strategy_preset == "adaptive_tuning_validation_sealed_v1" or self._is_runtime_budget_preset()):
                raise ValueError("fresh_final_epochs_override may only be set under the validation-only-sealed preset")
            if self._is_runtime_budget_preset() and (not (self._staged_exit_flow or self._fixed_control_flow)):
                raise ValueError(
                    "fresh_final_epochs_override is legal only for the staged-exit budget flow or fixed-depth control under a runtime-budget preset"
                )
            if self.fresh_final_epochs_override <= 0:
                raise ValueError("fresh_final_epochs_override must be a positive integer")
        if not isinstance(self.champion_test_endpoint, bool):
            raise ValueError("champion_test_endpoint must be boolean")
        if self.champion_test_endpoint and (
            not (
                self._is_runtime_budget_preset()
                and self.validation_only_seal
                and (self._staged_exit_flow or self._fixed_control_flow or self._online_full_train_flow)
            )
        ):
            raise ValueError(
                "champion_test_endpoint is legal only under the validation-only staged-exit, fixed-depth control or online full-train baseline budget preset"
            )
        if isinstance(self.final_test_top_k, bool) or not isinstance(self.final_test_top_k, int):
            raise ValueError("final_test_top_k must be an integer")
        if self.final_test_top_k < 1:
            raise ValueError("final_test_top_k must be a positive integer")
        if self.final_test_top_k > 1:
            if not self.champion_test_endpoint:
                raise ValueError("final_test_top_k>1 requires champion_test_endpoint=True")
            if not (self._is_runtime_budget_preset() and self.validation_only_seal and self._staged_exit_flow):
                raise ValueError("final_test_top_k>1 is legal only under the validation-only staged-exit budget preset")
            if self.final_intra_gpu_mode != "mps_v1":
                raise ValueError("final_test_top_k>1 requires final_intra_gpu_mode=mps_v1")
            if self.final_test_top_k > self.top_k:
                raise ValueError("final_test_top_k must not exceed the configured final member count (top_k)")
        if not isinstance(self.champion_restore_validation, bool):
            raise ValueError("champion_restore_validation must be boolean")
        from swiftgnas.plan.placement_noise import noise_contract

        noise = noise_contract(self.placement_noise_cv, self.placement_noise_seed)
        if noise is not None and (
            not (
                self._is_runtime_budget_preset()
                and self.validation_only_seal
                and (self._staged_exit_flow or self._fixed_control_flow)
                and (self.fi_sc_acp_smoke_arm == "off")
                and (self.baseline_placement_policy == "weighted_cost_v2")
            )
        ):
            raise ValueError("placement noise is opt-in for ordinary U staged/fixed budget flows only")
        if self.timing_profile not in (None, "sync_breakdown_v1"):
            raise ValueError("unsupported timing_profile")
        if self.timing_profile is not None and (not self.run_telemetry_v1):
            raise ValueError("timing_profile requires run_telemetry_v1")
        if type(self.run_telemetry_v1) is not bool:
            raise ValueError("run_telemetry_v1 must be boolean")
        if self.run_telemetry_v1 and (
            not (
                self._is_runtime_budget_preset()
                and self.validation_only_seal
                and (self._staged_exit_flow or self._fixed_control_flow or self._online_full_train_flow)
            )
        ):
            raise ValueError("run_telemetry_v1 requires a validation-only budget candidate-training flow")
        if self.run_telemetry_v1 and self.final_intra_gpu_mode not in {
            "serial",
            "mps_v1",
            "small_group_v1",
            "mps_small_group_v1",
        }:
            raise ValueError("run_telemetry_v1 requires a telemetry-capable final backend")
        if not isinstance(self.group_shared_validation, bool):
            raise ValueError("group_shared_validation must be boolean")
        if self.group_shared_validation and (
            not (
                self._is_runtime_budget_preset()
                and (self._staged_exit_flow or self._fixed_control_flow or self._online_full_train_flow)
            )
        ):
            raise ValueError(
                "group_shared_validation is legal only under the runtime-budget staged-exit, fixed-depth control or online full-train preset"
            )
        if self.numerical_failure_protocol is not None:
            from swiftgnas.execution.numerical_failure import normalize_numerical_failure_protocol

            normalize_numerical_failure_protocol(self.numerical_failure_protocol)
            if self.final_intra_gpu_mode not in {"serial", "mps_v1", "small_group_v1", "mps_small_group_v1"}:
                raise ValueError("numerical_failure_v1 requires a failure-aware final backend")
            if self.strategy_preset not in {"runtime_budget_bank24_v1", "runtime_budget_full_axes_independent_v1"}:
                raise ValueError(
                    "numerical_failure_protocol is legal only under the 0927A full-axes budget presets (runtime_budget_bank24_v1 / runtime_budget_full_axes_independent_v1)"
                )
        if self.champion_restore_validation and (
            self.final_intra_gpu_mode not in {"mps_v1", "mps_small_group_v1"} or self.champion_test_endpoint
        ):
            raise ValueError(
                "champion_restore_validation is an mps_v1-only val-only endpoint; it cannot run under serial final execution and is redundant once champion_test_endpoint is enabled (that endpoint already verifies the same retained state and additionally reads test)"
            )
        if not isinstance(self.retain_champion_for_comparison, bool):
            raise ValueError("retain_champion_for_comparison must be boolean")
        if self.retain_champion_for_comparison and (
            not (
                self._is_runtime_budget_preset()
                and self.validation_only_seal
                and (self._staged_exit_flow or self._fixed_control_flow or self._online_full_train_flow)
            )
        ):
            raise ValueError(
                "retain_champion_for_comparison is legal only under the validation-only staged-exit, fixed-depth control or online full-train baseline budget preset"
            )
        if not isinstance(self.baseline_placement_policy, str) or self.baseline_placement_policy not in {
            "weighted_cost_v2",
            "candidate_count_v1",
            "full_train_equal_count_v1",
        }:
            raise ValueError(
                f"baseline_placement_policy must be 'weighted_cost_v2', 'candidate_count_v1' or 'full_train_equal_count_v1', got {self.baseline_placement_policy!r}"
            )
        if self.baseline_placement_policy != "weighted_cost_v2" and (
            not (self.validation_only_seal and self._online_full_train_flow)
        ):
            raise ValueError(
                f"{self.baseline_placement_policy} baseline_placement_policy is legal only for the sealed online full-train baseline usage"
            )
        if self.reference_epochs is not None and self.reference_epochs <= 0:
            raise ValueError(f"reference_epochs must be > 0 or None, got {self.reference_epochs}")
        if self.c3_budget_pct is not None:
            if not 0.0 <= self.c3_budget_pct <= 100.0:
                raise ValueError(f"c3_budget_pct must be in [0, 100] or None, got {self.c3_budget_pct}")
        if self.prefix_policy_mode != "hierarchical_v1":
            raise ValueError(
                f"prefix_policy_mode must be 'hierarchical_v1', got {self.prefix_policy_mode!r} (legacy_full_bank was retired in 0726C phase 2)"
            )
        if self.prefix_policy_control != "s2_v1":
            raise ValueError(
                f"prefix_policy_control must be 's2_v1', got {self.prefix_policy_control!r} (control_r lost its executable surface to the mandatory strategy preset, control_s to the retired fixed_gpu mode; both retired in 0726C phase 2)"
            )
        if self.active_prefix_count_mode != "fixed_logical_v2":
            raise ValueError(
                f"active_prefix_count_mode must be 'fixed_logical_v2', got {self.active_prefix_count_mode!r} (fixed_gpu was retired in 0726C phase 2)"
            )
        if self.observability_enabled is not True:
            raise ValueError(
                "observability_enabled must be true (the OFF branch and §14.11 gate 5 were retired in 0726C phase 2)"
            )
        if (
            isinstance(self.prefix_policy_seed, bool)
            or not isinstance(self.prefix_policy_seed, int)
            or self.prefix_policy_seed < 0
        ):
            raise ValueError("prefix_policy_seed must be a non-negative integer")
        _balanced_bank_source_legal = (
            self.prefix_bank_source == "balanced_operator_width_v1"
            and self.strategy_preset == "runtime_budget_bank16_v1"
        )
        from swiftgnas.policy.seeded_catalog_policy import LEGAL_EXPANSION_MAX_NEW_ENTRIES
        from swiftgnas.policy.seeded_catalog_policy import SELECTION_MODES as _SEEDED_SELECTION_MODES

        _seeded_catalog_source_legal = (
            self.prefix_bank_source == "seeded_prefix_catalog_v1"
            and self.strategy_preset == "runtime_budget_seeded_catalog_v1"
        )
        _common16_source_legal = (
            self.prefix_bank_source == "common16_canonical_v1" and self.strategy_preset == "runtime_budget_common16_v1"
        )
        _common36_source_legal = (
            self.prefix_bank_source == "common36_canonical_v1" and self.strategy_preset == "runtime_budget_common36_v1"
        )
        _common144_source_legal = (
            self.prefix_bank_source == "common144_canonical_v1"
            and self.strategy_preset == "runtime_budget_common144_v1"
        )
        _common400_source_legal = (
            self.prefix_bank_source == "common400_canonical_v1"
            and self.strategy_preset == "runtime_budget_common400_v1"
        )
        _per_head_source_legal = (
            self.prefix_bank_source == "common_gat_per_head_core_bank_v1"
            and self.strategy_preset == "runtime_budget_common_gat_per_head_core_v1"
        )
        _full_axes_source_legal = (
            self.prefix_bank_source == "balanced_prefix24_v1"
            and self.strategy_preset == "runtime_budget_bank24_v1"
            or (
                self.prefix_bank_source == "common_full_axes_independent_v1"
                and self.strategy_preset == "runtime_budget_full_axes_independent_v1"
            )
        )
        if (
            not _per_head_source_legal
            and (not _full_axes_source_legal)
            and (self.prefix_bank_source != "canonical_operator_cover_v1")
            and (not _balanced_bank_source_legal)
            and (not _seeded_catalog_source_legal)
            and (not _common16_source_legal)
            and (not _common36_source_legal)
            and (not _common144_source_legal)
            and (not _common400_source_legal)
        ):
            raise ValueError(
                f"prefix_bank_source must be 'canonical_operator_cover_v1' (or the 0916A bank16 preset's 'balanced_operator_width_v1', the 0917K seeded-catalog preset's 'seeded_prefix_catalog_v1', or the 0922A/0924E/0924F/0924H common presets' 'common16/36/144/400_canonical_v1'), got {self.prefix_bank_source!r} (template_ops / topk_replay were retired in 0726C phase 2)"
            )
        _roundwise_mode = "roundwise_prefix_explore_reuse_v1"
        if self.prefix_selection_mode not in {"preset_v3", _roundwise_mode, *_SEEDED_SELECTION_MODES}:
            raise ValueError(
                f"prefix_selection_mode must be 'preset_v3', '{_roundwise_mode}' or one of {sorted(_SEEDED_SELECTION_MODES)}, got {self.prefix_selection_mode!r}"
            )
        if self.prefix_selection_mode == _roundwise_mode:
            if self.prefix_bank_source != "balanced_prefix24_v1":
                raise ValueError(f"{_roundwise_mode} requires the balanced_prefix24_v1 bank source")
        elif self.prefix_selection_mode != "preset_v3" and self.prefix_bank_source != "seeded_prefix_catalog_v1":
            raise ValueError("the seeded selection modes require the seeded_prefix_catalog_v1 bank source")
        if self.prefix_round_schedule is not None and self.prefix_selection_mode != _roundwise_mode:
            raise ValueError(f"prefix_round_schedule is legal only with {_roundwise_mode}")
        if not isinstance(self.prefix_expansion_enabled, bool):
            raise ValueError("prefix_expansion_enabled must be a boolean")
        if self.prefix_expansion_enabled and self.prefix_selection_mode != "seeded_sampled_rl_v1":
            raise ValueError(
                "prefix_expansion_enabled is legal only with the sampled-RL seeded selection mode (the fixed-rule control and the preset_v3 policy never expand)"
            )
        if self.prefix_expansion_max_new_entries not in LEGAL_EXPANSION_MAX_NEW_ENTRIES:
            raise ValueError(
                f"prefix_expansion_max_new_entries must be one of {sorted(LEGAL_EXPANSION_MAX_NEW_ENTRIES)}, got {self.prefix_expansion_max_new_entries!r}"
            )
        from swiftgnas.runtime.pipeline.arms import ARM_PRESETS

        conflicts: list[str] = []
        if isinstance(self.prefix_depth, bool) or not isinstance(self.prefix_depth, int) or self.prefix_depth != 1:
            conflicts.append("prefix_depth must be 1")
        if self.bank_size is not None:
            conflicts.append("bank_size must be unset/None because the canonical bank size is derived")
        if isinstance(self.gpu_count, bool) or not isinstance(self.gpu_count, int) or self.gpu_count <= 0:
            conflicts.append("gpu_count must be > 0")
        invalid_arms = [
            arm_name for arm_name in self.arms if arm_name not in ARM_PRESETS or ARM_PRESETS[arm_name].c3_signal != "rl"
        ]
        if not self.arms:
            conflicts.append("at least one registered RL-search arm is required")
        elif invalid_arms:
            conflicts.append(
                f"all arms must be registered RL-search arms in hierarchical_v1 (invalid={invalid_arms!r})"
            )
        if self.prefix_policy_artifacts_required is not True:
            conflicts.append("prefix_policy_artifacts_required must be true")
        if self.adaptive_bank_budget:
            conflicts.append("adaptive_bank_budget must be false")
        if self.topk_artifact_path is not None:
            conflicts.append("top-K replay path must be absent")
        if (
            isinstance(self.active_prefix_count, bool)
            or not isinstance(self.active_prefix_count, int)
            or self.active_prefix_count <= 0
        ):
            conflicts.append("fixed_logical_v2 requires active_prefix_count > 0")
        if (
            isinstance(self.round_proposal_budget, bool)
            or not isinstance(self.round_proposal_budget, int)
            or (not isinstance(self.active_prefix_count, int))
            or isinstance(self.active_prefix_count, bool)
            or (self.round_proposal_budget < 3 * self.active_prefix_count)
        ):
            conflicts.append("fixed_logical_v2 requires round_proposal_budget >= 3 * active_prefix_count")
        if conflicts:
            raise ValueError("hierarchical_v1 configuration invalid: " + "; ".join(conflicts))

    seed: int = 0
    torch_seed: int = 3000
    warmup_rng_seed: int = 42
    qstar_torch_seed: int | None = None
    final_retrain_torch_seed: int | None = None
    fresh_final_epochs_override: int | None = None
    baseline_placement_policy: str = "weighted_cost_v2"
    champion_test_endpoint: bool = False
    final_test_top_k: int = 1
    champion_restore_validation: bool = False
    retain_champion_for_comparison: bool = False
    group_shared_validation: bool = False
    run_telemetry_v1: bool = False
    timing_profile: str | None = None
    placement_noise_cv: float | None = None
    placement_noise_seed: int | None = None
    numerical_failure_protocol: str | None = None
    qstar_bank_merge_path: Path | None = None
    device: str = "auto"
    eval_device: str | None = None
    eval_streaming: dict[str, Any] | None = None
    batch_size: int | None = None
    fan_out: tuple[int, ...] | None = None
    arms: tuple[str, ...] = ("RL_search",)
    output_dir: Path | None = None
    bytes_per_element: int = 4
    adaptive_k_floor: int = 10
    candidate_generator: str = "random"
    calibration: Any = None
    calibration_path: str | None = None
    k_chunk: int = 8
    use_coexec: bool = True
    verify_coexec_equivalence: bool = False
    gpu_count: int = 1
    use_arch_proxy_backend: bool = False
    rl_num_rounds: int | None = None
    rl_proxy_mode: str = "standalone"
    candidates_per_gpu: int = 5
    bank_size: int | None = None
    adaptive_bank_budget: bool = False
    topk_artifact_k: int | None = None
    prefix_bank_source: str = "canonical_operator_cover_v1"
    prefix_selection_mode: str = "preset_v3"
    prefix_expansion_enabled: bool = False
    prefix_expansion_max_new_entries: int = 8
    prefix_round_schedule: dict[str, Any] | None = None
    topk_artifact_path: Path | None = None
    observability_enabled: bool = True
    prefix_policy_mode: str = "hierarchical_v1"
    prefix_policy_control: str = "s2_v1"
    active_prefix_count_mode: str = "fixed_logical_v2"
    active_prefix_count: int | None = 2
    round_proposal_budget: int | None = 16
    prefix_policy_seed: int = 0
    prefix_policy_artifacts_required: bool = True
    prefix_policy_artifact_root: Path | None = None
    prefix_policy_persistence_mode: str = "final_only"
    fidelity_alignment_trace_digest_mode: str = "off_v1"
    strategy_preset: str | None = None
    strategy_preset_receipt: Mapping[str, Any] | None = None
    paper_runtime_profile: str = "disabled"
    min_coexec_chunk_size: int = 3
    max_coexec_chunk_size: int = 8
    post_phase_a_c3_min_samples: int = 3
    post_phase_a_c3_force_keep_count: int | None = None
    fi_sc_acp_smoke_arm: str = "off"
    fi_sc_acp_envelope_prune_cap: int | None = None
    fi_sc_acp_partial_anytime_backfill_mode: str = "off"
    fi_gpu_launch_contract_path: str | None = None
    fi_gpu_launch_authorization_digest: str | None = None
    fi_gpu_exact_run_dir: str | None = None
    fi_gpu_contract_id: str | None = None
    final_executor_mode: str = "independent_fresh_v1"
    final_assignment_policy: str = "a_lpt_public_c1_cost_v1"
    final_intra_gpu_mode: str = "serial"
    final_mps_max_active: int = 3
    final_mps_timeout_seconds: float = 3600
    execution_determinism_mode: str = "throughput_v1"
    paper_runtime_system_warmup_mode: str = "none"
    paper_runtime_num_cpus_per_worker: float | None = None
    paper_runtime_parallel_reference_materialization: bool = False
    fidelity_budget: Any = None

    @classmethod
    def for_dataset(cls, dataset: str, yaml_path: Path | None = None) -> PipelineConfig:
        path = yaml_path or Path("configs/datasets.yaml")
        if path.exists():
            return cls._from_yaml(dataset, path)
        return cls._python_preset(dataset)

    @classmethod
    def _from_yaml(cls, dataset: str, path: Path) -> PipelineConfig:
        import dataclasses

        data = _load_yaml_strict(path)
        if data is None:
            data = {}
        defaults = data.get("defaults", {})
        ds_block = data.get("datasets", {}).get(dataset.lower(), {})
        merged = {**defaults, **ds_block}
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        kwargs = {k: v for k, v in merged.items() if k in valid_fields}
        kwargs["dataset"] = dataset
        if isinstance(kwargs.get("fan_out"), list):
            kwargs["fan_out"] = tuple(kwargs["fan_out"])
        return cls(**kwargs)

    @classmethod
    def _python_preset(cls, dataset: str) -> PipelineConfig:
        presets: dict[str, PipelineConfig] = {
            "ogbn-arxiv": cls(dataset="ogbn-arxiv", num_epochs=20, proxy_epochs=3, batch_size=256, fan_out=(10, 5)),
            "flickr": cls(dataset="flickr", num_epochs=50, proxy_epochs=5, batch_size=512, fan_out=(10, 5)),
            "computers": cls(dataset="computers"),
        }
        return presets.get(dataset.lower(), cls(dataset=dataset))

    def with_overrides(self, **kwargs) -> PipelineConfig:
        import dataclasses

        if "regularization_recipe" not in kwargs and any(
            (key in kwargs and kwargs[key] != getattr(self, key) for key in ("dataset", "regularization_profile"))
        ):
            kwargs["regularization_recipe"] = None
        return dataclasses.replace(self, **kwargs)

    @property
    def _staged_exit_flow(self) -> bool:
        if not self._is_runtime_budget_preset():
            return False
        budget = self.fidelity_budget
        if budget is None:
            return False
        try:
            from swiftgnas.runtime.method.fidelity_budget import FidelityBudgetConfigV1

            parsed = (
                budget if isinstance(budget, FidelityBudgetConfigV1) else FidelityBudgetConfigV1.from_mapping(budget)
            )
        except ValueError:
            return False
        return parsed.is_staged_exit

    @property
    def _fixed_control_flow(self) -> bool:
        if not self._is_runtime_budget_preset():
            return False
        budget = self.fidelity_budget
        if budget is None:
            return False
        try:
            from swiftgnas.runtime.method.fidelity_budget import FidelityBudgetConfigV1

            parsed = (
                budget if isinstance(budget, FidelityBudgetConfigV1) else FidelityBudgetConfigV1.from_mapping(budget)
            )
        except ValueError:
            return False
        return parsed.is_fixed_control

    @property
    def _online_full_train_flow(self) -> bool:
        if not self._is_runtime_budget_preset():
            return False
        budget = self.fidelity_budget
        if budget is None:
            return False
        try:
            from swiftgnas.runtime.method.fidelity_budget import FidelityBudgetConfigV1

            parsed = (
                budget if isinstance(budget, FidelityBudgetConfigV1) else FidelityBudgetConfigV1.from_mapping(budget)
            )
        except ValueError:
            return False
        return parsed.is_full_train_baseline

    def _online_full_train_epochs(self) -> int | None:
        if not self._online_full_train_flow:
            return None
        from swiftgnas.runtime.method.fidelity_budget import FidelityBudgetConfigV1

        budget = self.fidelity_budget
        parsed = budget if isinstance(budget, FidelityBudgetConfigV1) else FidelityBudgetConfigV1.from_mapping(budget)
        return int(parsed.full_train_epochs)

    def _is_runtime_budget_preset(self) -> bool:
        from swiftgnas.policy.strategy_presets import is_runtime_budget_preset

        return is_runtime_budget_preset(self.strategy_preset)

    @property
    def validation_only_seal(self) -> bool:
        from swiftgnas.policy.strategy_presets import ADAPTIVE_TUNING_VALIDATION_SEALED_PRESET_ID

        return self.strategy_preset in {ADAPTIVE_TUNING_VALIDATION_SEALED_PRESET_ID} or self._is_runtime_budget_preset()

    @property
    def effective_qstar_seed(self) -> int:
        return self.qstar_torch_seed if self.qstar_torch_seed is not None else self.torch_seed

    @property
    def effective_final_seed(self) -> int:
        return self.final_retrain_torch_seed if self.final_retrain_torch_seed is not None else self.torch_seed


def validate_seeded_catalog_selection_pairing(config: PipelineConfig) -> None:
    if (
        getattr(config, "prefix_bank_source", None) == "seeded_prefix_catalog_v1"
        and getattr(config, "prefix_selection_mode", "preset_v3") == "preset_v3"
    ):
        raise ValueError(
            "seeded_prefix_catalog_v1 requires an explicit prefix_selection_mode (seeded_fixed_rule_v1 or seeded_sampled_rl_v1)"
        )
    if (
        getattr(config, "prefix_bank_source", None) == "balanced_prefix24_v1"
        and getattr(config, "prefix_selection_mode", "preset_v3") != "roundwise_prefix_explore_reuse_v1"
    ):
        raise ValueError("balanced_prefix24_v1 requires prefix_selection_mode=roundwise_prefix_explore_reuse_v1")
    if getattr(config, "prefix_selection_mode", "preset_v3") == "roundwise_prefix_explore_reuse_v1":
        from swiftgnas.policy.roundwise_policy import RoundSchedule

        RoundSchedule.resolve(
            getattr(config, "prefix_round_schedule", None),
            rounds=int(getattr(config, "rl_num_rounds", None) or 0),
            active_prefix_count=int(getattr(config, "active_prefix_count", None) or 0),
        )


class _UniqueKeyLoader(yaml.SafeLoader):
    _MERGE_TAG = "tag:yaml.org,2002:merge"

    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
        seen: set[Any] = set()
        for key_node, _value_node in node.value:
            if key_node.tag == self._MERGE_TAG or not isinstance(key_node, yaml.ScalarNode):
                continue
            key = self.construct_object(key_node, deep=deep)
            try:
                duplicate = key in seen
            except TypeError:
                continue
            if duplicate:
                raise ValueError(f"duplicate YAML key {key!r}")
            seen.add(key)
        self.flatten_mapping(node)
        return super().construct_mapping(node, deep=deep)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _UniqueKeyLoader.construct_mapping)


def _load_yaml_strict(path: Path) -> Any:
    try:
        return yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except (ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_dataset_metadata(dataset: str, yaml_path: Path | None = None) -> dict:
    path = yaml_path or Path("configs/datasets.yaml")
    if not path.exists():
        return {}
    data = _load_yaml_strict(path)
    if data is None:
        return {}
    return data.get("datasets", {}).get(dataset.lower(), {})


def list_available_datasets(yaml_path: Path | None = None) -> list[str]:
    path = yaml_path or Path("configs/datasets.yaml")
    if not path.exists():
        return []
    data = _load_yaml_strict(path)
    if data is None:
        return []
    return sorted(data.get("datasets", {}).keys())


DATASET_RECIPE_TRAINING_FIELDS = frozenset({"batch_size", "fan_out", "lr", "weight_decay", "eval_device"})
_DATASET_RECIPE_META_FIELDS = frozenset({"source"})
SUPPORTED_DATASET_RECIPE_VERSION = 1


def _validate_recipe_training_values(fields: Mapping[str, Any], *, context: str) -> None:
    batch_size = fields.get("batch_size")
    if batch_size is not None and (type(batch_size) is not int or batch_size <= 0):
        raise ValueError(f"{context}: batch_size must be a positive integer")
    fan_out = fields.get("fan_out")
    if fan_out is not None:
        if not isinstance(fan_out, (list, tuple)) or not fan_out:
            raise ValueError(f"{context}: fan_out must be a non-empty list or tuple")
        if any((type(n) is not int or (n != -1 and n <= 0) for n in fan_out)):
            raise ValueError(f"{context}: fan_out entries must be positive integers or -1 (all neighbors)")
    for name in ("lr", "weight_decay"):
        value = fields.get(name)
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError(f"{context}: {name} must be a finite non-negative number")
    eval_device = fields.get("eval_device")
    if eval_device is not None and (
        not isinstance(eval_device, str) or re.fullmatch("(?:cpu|cuda)(?::[0-9]+)?", eval_device) is None
    ):
        raise ValueError(f"{context}: eval_device must be a concrete cpu or cuda device")


def validate_dataset_recipe_training(config: PipelineConfig) -> None:
    if config.dataset_recipe is None:
        return
    fields = {name: getattr(config, name) for name in DATASET_RECIPE_TRAINING_FIELDS}
    _validate_recipe_training_values(fields, context=f"dataset recipe {config.dataset_recipe!r}")
    if (config.batch_size is None) != (config.fan_out is None):
        raise ValueError("dataset recipe requires batch_size and fan_out together (or both None for fullbatch)")


def load_dataset_recipes(path: Path | None = None) -> dict[str, Any]:
    if path is None:
        from swiftgnas.config import CONFIG_DIR

        path = CONFIG_DIR / "dataset_recipes.yaml"
    if not path.exists():
        raise ValueError(f"dataset recipe registry not found: {path}")
    data = _load_yaml_strict(path)
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: dataset recipe registry must be a mapping")
    version = data.get("version")
    if version != SUPPORTED_DATASET_RECIPE_VERSION:
        raise ValueError(
            f"{path}: unsupported dataset recipe registry version {version!r}; expected {SUPPORTED_DATASET_RECIPE_VERSION}"
        )
    recipes = data.get("recipes")
    if not isinstance(recipes, Mapping) or not recipes:
        raise ValueError(f"{path}: dataset recipe registry requires a non-empty 'recipes' mapping")
    for ds_name, block in recipes.items():
        if not isinstance(ds_name, str) or not ds_name.strip():
            raise ValueError(f"{path}: dataset recipe names must be non-empty strings")
        if not isinstance(block, Mapping) or not block:
            raise ValueError(f"{path}: recipes.{ds_name} must be a non-empty mapping of named recipes")
        for recipe_name, fields in block.items():
            if not isinstance(recipe_name, str) or not recipe_name.strip():
                raise ValueError(f"{path}: recipes.{ds_name} recipe names must be non-empty strings")
            if not isinstance(fields, Mapping):
                raise ValueError(f"{path}: recipes.{ds_name}.{recipe_name} must be a mapping")
            unknown = sorted(set(fields) - DATASET_RECIPE_TRAINING_FIELDS - _DATASET_RECIPE_META_FIELDS)
            if unknown:
                raise ValueError(
                    f"{path}: recipes.{ds_name}.{recipe_name} has unknown fields {unknown}; allowed training fields: {sorted(DATASET_RECIPE_TRAINING_FIELDS)} (+ optional 'source')"
                )
            _validate_recipe_training_values(fields, context=f"{path}: recipes.{ds_name}.{recipe_name}")
            source = fields.get("source")
            if source is not None and (not isinstance(source, str)):
                raise ValueError(f"{path}: recipes.{ds_name}.{recipe_name}.source must be a string")
    aliases = data.get("aliases", {})
    if not isinstance(aliases, Mapping):
        raise ValueError(f"{path}: 'aliases' must be a mapping")
    for alias, target in aliases.items():
        if not isinstance(alias, str) or not isinstance(target, str) or target not in recipes:
            raise ValueError(f"{path}: alias {alias!r} must map to a registered dataset name")
    return dict(data)


def resolve_dataset_recipe(dataset: str, recipe_name: str, *, path: Path | None = None) -> dict[str, Any]:
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("dataset recipe selection requires an explicit dataset name")
    if not isinstance(recipe_name, str) or not recipe_name.strip():
        raise ValueError("dataset recipe name must be a non-empty string")
    data = load_dataset_recipes(path)
    recipes: Mapping[str, Any] = data["recipes"]
    aliases: Mapping[str, str] = data.get("aliases", {})
    key = dataset.lower()
    key = aliases.get(key, key)
    if key not in recipes:
        raise ValueError(
            f"no dataset recipes registered for dataset {dataset!r}; datasets with recipes: {sorted(recipes)}"
        )
    block = recipes[key]
    if recipe_name not in block:
        raise ValueError(f"unknown dataset recipe {recipe_name!r} for dataset {dataset!r}; available: {sorted(block)}")
    fields = block[recipe_name]
    kwargs: dict[str, Any] = {}
    for name in DATASET_RECIPE_TRAINING_FIELDS:
        value = fields.get(name)
        if value is None:
            continue
        if name == "fan_out":
            if not isinstance(value, list) or not value:
                raise ValueError(f"dataset recipe {dataset!r}:{recipe_name} fan_out must be a non-empty list")
            value = tuple(value)
        kwargs[name] = value
    return kwargs
