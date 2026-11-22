from __future__ import annotations
import dataclasses
import math
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Final
from swiftgnas.evidence.prefix_policy_artifacts import digest_json

STRATEGY_PRESET_SCHEMA_VERSION: Final = 1
STRATEGY_PRESET_SCHEMA: Final = "StrategyPresetV1"
STRATEGY_RECEIPT_SCHEMA: Final = "StrategyPresetReceiptV1"
STRATEGY_REGISTRY_VERSION: Final = "strategy_registry_v1"
STRATEGY_STATUS_EXECUTABLE_NONFORMAL: Final = "executable_nonformal"
STRATEGY_PRESET_SCHEMA_VERSION_V2: Final = 2
STRATEGY_PRESET_SCHEMA_V2: Final = "StrategyPresetV2"
STRATEGY_RECEIPT_SCHEMA_V2: Final = "StrategyPresetReceiptV2"
STRATEGY_REGISTRY_VERSION_V2: Final = "strategy_registry_v2"
DIRECT3_STRATEGY_REGISTRY_VERSION_V2: Final = "strategy_registry_v2_direct3_additive_1"
ADAPTIVE_TUNING_VALIDATION_SEALED_PRESET_ID: Final = "adaptive_tuning_validation_sealed_v1"
STRATEGY_REGISTRY_VERSION_V2_SEALED: Final = "strategy_registry_v2_sealed_additive_1"
SEQUENTIAL_STRATEGY_REGISTRY_VERSION_V2: Final = "strategy_registry_v2_sequential_additive_1"
RUNTIME_BUDGET_PROTOTYPE_PRESET_ID: Final = "runtime_budget_prototype_v1"
RUNTIME_BUDGET_STRATEGY_REGISTRY_VERSION_V2: Final = "strategy_registry_v2_runtime_budget_additive_1"
RUNTIME_BUDGET_PAPER_RUNTIME_PROFILE: Final = "runtime_budget_prototype_v1"
RUNTIME_CALIBRATED_FROZEN_V1: Final = "runtime_calibrated_frozen_v1"
RUNTIME_BUDGET_BANK16_PRESET_ID: Final = "runtime_budget_bank16_v1"
RUNTIME_BUDGET_BANK16_STRATEGY_REGISTRY_VERSION_V2: Final = "strategy_registry_v2_runtime_budget_bank16_additive_1"
RUNTIME_BUDGET_BANK16_BANK_SOURCE: Final = "balanced_operator_width_v1"
RUNTIME_BUDGET_SEEDED_CATALOG_PRESET_ID: Final = "runtime_budget_seeded_catalog_v1"
RUNTIME_BUDGET_SEEDED_CATALOG_STRATEGY_REGISTRY_VERSION_V2: Final = (
    "strategy_registry_v2_runtime_budget_seeded_catalog_additive_1"
)
RUNTIME_BUDGET_SEEDED_CATALOG_BANK_SOURCE: Final = "seeded_prefix_catalog_v1"
RUNTIME_BUDGET_COMMON16_PRESET_ID: Final = "runtime_budget_common16_v1"
RUNTIME_BUDGET_COMMON16_STRATEGY_REGISTRY_VERSION_V2: Final = "strategy_registry_v2_runtime_budget_common16_additive_1"
RUNTIME_BUDGET_COMMON16_BANK_SOURCE: Final = "common16_canonical_v1"
RUNTIME_BUDGET_COMMON36_PRESET_ID: Final = "runtime_budget_common36_v1"
RUNTIME_BUDGET_COMMON36_STRATEGY_REGISTRY_VERSION_V2: Final = "strategy_registry_v2_runtime_budget_common36_additive_1"
RUNTIME_BUDGET_COMMON36_BANK_SOURCE: Final = "common36_canonical_v1"
RUNTIME_BUDGET_COMMON144_PRESET_ID: Final = "runtime_budget_common144_v1"
RUNTIME_BUDGET_COMMON144_STRATEGY_REGISTRY_VERSION_V2: Final = (
    "strategy_registry_v2_runtime_budget_common144_additive_1"
)
RUNTIME_BUDGET_COMMON144_BANK_SOURCE: Final = "common144_canonical_v1"
RUNTIME_BUDGET_COMMON400_PRESET_ID: Final = "runtime_budget_common400_v1"
RUNTIME_BUDGET_COMMON400_STRATEGY_REGISTRY_VERSION_V2: Final = (
    "strategy_registry_v2_runtime_budget_common400_additive_1"
)
RUNTIME_BUDGET_COMMON400_BANK_SOURCE: Final = "common400_canonical_v1"
RUNTIME_BUDGET_PER_HEAD_PRESET_ID: Final = "runtime_budget_common_gat_per_head_core_v1"
RUNTIME_BUDGET_PER_HEAD_BANK_SOURCE: Final = "common_gat_per_head_core_bank_v1"
RUNTIME_BUDGET_PER_HEAD_STRATEGY_REGISTRY_VERSION_V2: Final = "strategy_registry_v2_per_head_core_additive_1"
RUNTIME_BUDGET_BANK24_PRESET_ID: Final = "runtime_budget_bank24_v1"
RUNTIME_BUDGET_BANK24_BANK_SOURCE: Final = "balanced_prefix24_v1"
RUNTIME_BUDGET_BANK24_STRATEGY_REGISTRY_VERSION_V2: Final = "strategy_registry_v2_bank24_full_axes_additive_1"
RUNTIME_BUDGET_FULL_AXES_INDEPENDENT_PRESET_ID: Final = "runtime_budget_full_axes_independent_v1"
RUNTIME_BUDGET_FULL_AXES_INDEPENDENT_BANK_SOURCE: Final = "common_full_axes_independent_v1"
RUNTIME_BUDGET_FULL_AXES_INDEPENDENT_STRATEGY_REGISTRY_VERSION_V2: Final = (
    "strategy_registry_v2_full_axes_independent_additive_1"
)
_FULL_AXES_PRESETS: Final = {
    RUNTIME_BUDGET_BANK24_PRESET_ID: (
        RUNTIME_BUDGET_BANK24_BANK_SOURCE,
        RUNTIME_BUDGET_BANK24_STRATEGY_REGISTRY_VERSION_V2,
    ),
    RUNTIME_BUDGET_FULL_AXES_INDEPENDENT_PRESET_ID: (
        RUNTIME_BUDGET_FULL_AXES_INDEPENDENT_BANK_SOURCE,
        RUNTIME_BUDGET_FULL_AXES_INDEPENDENT_STRATEGY_REGISTRY_VERSION_V2,
    ),
}
RUNTIME_BUDGET_PRESET_IDS: Final = frozenset(
    {
        RUNTIME_BUDGET_PROTOTYPE_PRESET_ID,
        RUNTIME_BUDGET_BANK16_PRESET_ID,
        RUNTIME_BUDGET_SEEDED_CATALOG_PRESET_ID,
        RUNTIME_BUDGET_COMMON16_PRESET_ID,
        RUNTIME_BUDGET_COMMON36_PRESET_ID,
        RUNTIME_BUDGET_COMMON144_PRESET_ID,
        RUNTIME_BUDGET_COMMON400_PRESET_ID,
        RUNTIME_BUDGET_PER_HEAD_PRESET_ID,
        RUNTIME_BUDGET_BANK24_PRESET_ID,
        RUNTIME_BUDGET_FULL_AXES_INDEPENDENT_PRESET_ID,
    }
)


def is_runtime_budget_preset(preset_id: Any) -> bool:
    return isinstance(preset_id, str) and preset_id in RUNTIME_BUDGET_PRESET_IDS


FIXED_ONLY_PRESET_ID: Final = "fixed_only_v1"
ADAPTIVE_TUNING_PRESET_ID: Final = "adaptive_tuning_v1"
FIXED_ONLY_WEIGHTED_PRESET_ID: Final = "fixed_only_weighted_v2"
ADAPTIVE_TUNING_WEIGHTED_PRESET_ID: Final = "adaptive_tuning_weighted_v2"
FIXED_ONLY_DIRECT3_WEIGHTED_PRESET_ID: Final = "fixed_only_direct3_weighted_v2"
FIXED_ONLY_SEQUENTIAL_WEIGHTED_PRESET_ID: Final = "fixed_only_sequential_weighted_v2"
WEIGHTED_EXECUTABLE_PRESET_IDS: Final = frozenset(
    {
        FIXED_ONLY_WEIGHTED_PRESET_ID,
        ADAPTIVE_TUNING_WEIGHTED_PRESET_ID,
        FIXED_ONLY_DIRECT3_WEIGHTED_PRESET_ID,
        ADAPTIVE_TUNING_VALIDATION_SEALED_PRESET_ID,
        FIXED_ONLY_SEQUENTIAL_WEIGHTED_PRESET_ID,
        RUNTIME_BUDGET_PROTOTYPE_PRESET_ID,
        RUNTIME_BUDGET_BANK16_PRESET_ID,
        RUNTIME_BUDGET_SEEDED_CATALOG_PRESET_ID,
        RUNTIME_BUDGET_COMMON16_PRESET_ID,
        RUNTIME_BUDGET_COMMON36_PRESET_ID,
        RUNTIME_BUDGET_COMMON144_PRESET_ID,
        RUNTIME_BUDGET_COMMON400_PRESET_ID,
        RUNTIME_BUDGET_PER_HEAD_PRESET_ID,
        RUNTIME_BUDGET_BANK24_PRESET_ID,
        RUNTIME_BUDGET_FULL_AXES_INDEPENDENT_PRESET_ID,
    }
)
_DOTTED_PATH = re.compile("^[a-z][a-z0-9_]*(\\.[a-z][a-z0-9_]*)+$")


def _common_payload() -> dict[str, Any]:
    return {
        "workload": {
            "policy_mode": "hierarchical_v1",
            "active_prefix_count_mode": "fixed_logical_v2",
            "active_prefix_count": 2,
            "round_proposal_budget": 16,
            "rounds": 50,
            "bank_source": "canonical_operator_cover_v1",
            "prefix_depth": 1,
            "per_prefix_floor": 3,
            "candidates_per_gpu_compat": 5,
            "coverage_contract": "full_committed_coverage_v1",
            "exploration_quota": 0.25,
            "max_forced_round_gap": 2,
            "artifacts_required": True,
            "observability_required": True,
        },
        "prefix_control": {
            "policy_schema_version": 3,
            "control": "s2_v1",
            "selector": {
                "mode": "fixed_only_v1",
                "prior_id": "coverage_recency_prior_v1",
                "selection_id": "deterministic_combined_rank_v1",
                "residual": {"max_abs": 0.0, "global_l2": 0.0},
            },
            "budget": {
                "mode": "fixed_only_v1",
                "base_id": "balanced_rotation_base_v1",
                "projection_id": "bounded_overlay_projection_v1",
                "overlay": {"max_abs_delta": 0, "redistribution_l1": 0, "round_change_l1": 0},
            },
            "suffix_control": {"mode": "online_v1"},
        },
        "reference": {
            "identity_schema": "ReferenceIdentityV1",
            "anchor_rule": "candidate_conditioned_exact_v1",
            "epochs": 5,
            "registry_scope": "arm_prefix_v1",
            "cache_contract": "single_materialize_cross_round_v1",
            "replication_contract": "cross_worker_exact_replica_v1",
        },
        "fidelity": {
            "mode": "post_phase_a_stateful_coexec_1_plus_2_v1",
            "use_coexec": True,
            "proxy_epochs_compat": 3,
            "rl_proxy_mode": "frozen",
        },
        "c3": {
            "component": "PostPhaseAC3V1",
            "mode": "adaptive_v1",
            "policy_selector": "select_c3_policy_v1",
            "epsilon_regret": 0.001,
            "min_samples": 3,
            "fine_median_samples": 10,
            "sparse_median_samples": 5,
            "max_low_sample_ratio": 0.5,
            "min_quality_spread": 0.02,
            "guard_pct": 0.05,
            "downsample_target": {"kind": "ratio", "value": 0.5, "min_eligible_count": 2},
            "survivor_floor_per_prefix": 1,
            "fallback": "adaptive_noop_after_phase_a_v1",
        },
        "chunking": {
            "logical_contract": "owner_prefix_contiguous_v1",
            "legacy_k_chunk_compat": 8,
            "phase_a_min": 3,
            "phase_a_max": 8,
            "phase_b_min": 3,
            "phase_b_max": 8,
        },
        "placement": {
            "planner_id": "placement_plan_v1_count_least_load",
            "schema_version": 1,
            "cost_estimator": "candidate_count_v1",
            "weights": {"candidate_count": 1.0},
            "tie_break": "worker_load_then_worker_id_v1",
        },
        "final": {"k": 20, "epochs": 50, "mode": "independent_fresh_v1", "worker_ceiling": "min_g_k_v1"},
        "stopping": {
            "mode": "nonformal_contract_v1",
            "confirmatory": False,
            "truth_boundary": "qstar_test_final_sealed_v1",
            "stop_protocol": "none_v1",
        },
    }


def _adaptive_payload() -> dict[str, Any]:
    payload = _common_payload()
    payload["prefix_control"]["selector"]["mode"] = "adaptive_full_v1"
    payload["prefix_control"]["selector"]["residual"] = {"max_abs": 0.5, "global_l2": 1.0}
    payload["prefix_control"]["budget"]["mode"] = "bounded_overlay_v1"
    payload["prefix_control"]["budget"]["overlay"] = {"max_abs_delta": 2, "redistribution_l1": 4, "round_change_l1": 4}
    payload["stopping"] = {
        "mode": "validation_only_tuning_v1",
        "confirmatory": False,
        "truth_boundary": "qstar_test_final_sealed_v1",
        "stop_protocol": "pre_registered_resource_and_validation_v1",
    }
    return payload


def _weighted_placement_payload() -> dict[str, Any]:
    return {
        "planner_id": "weighted_lpt_v2",
        "schema_version": 2,
        "placement_cost_channel_schema": "placement_cost_estimate_v1",
        "candidate_estimator": "candidate_total_seconds_identity_v1",
        "reference_estimator": "canonical_anchor_candidate_total_seconds_v1",
        "reference_anchor_rule": "candidate_conditioned_exact_v1",
        "reference_materialization_epochs_source": "preset.reference.epochs",
        "phase_a_epochs": 1,
        "continuation_epochs": 2,
        "expected_continuation_source": "preset.c3.downsample_target.ratio_v1",
        "weights": {"reference_materialization": 1.0, "phase_a_candidate": 1.0, "expected_continuation": 1.0},
        "task_order": "weighted_total_desc_prefix_chunk_task_digest_v1",
        "worker_selection": "predicted_finish_then_ready_then_worker_id_v1",
        "replica_transfer": "telemetry_only_v1",
        "candidate_state_transfer": "forbidden_v1",
    }


def _runtime_budget_placement_payload() -> dict[str, Any]:
    payload = _weighted_placement_payload()
    payload["continuation_epochs"] = 0
    payload["expected_continuation_source"] = "fidelity_budget.emax_upper_bound_v1"
    return payload


def _weighted_payload(logical_payload: Mapping[str, Any]) -> dict[str, Any]:
    payload = deepcopy(dict(logical_payload))
    payload["placement"] = _weighted_placement_payload()
    return payload


def _weighted_payload_for_placement(
    logical_payload: Mapping[str, Any], placement_payload: Mapping[str, Any]
) -> dict[str, Any]:
    payload = deepcopy(dict(logical_payload))
    payload["placement"] = deepcopy(dict(placement_payload))
    return payload


def _direct3_logical_payload() -> dict[str, Any]:
    payload = _common_payload()
    payload["fidelity"]["mode"] = "direct_frozen_coexec_3_v1"
    payload["c3"]["mode"] = "disabled_by_preset_v1"
    payload["c3"]["fallback"] = "c3_disabled_by_preset"
    return payload


def _runtime_budget_logical_payload(bank_source: str = "canonical_operator_cover_v1") -> dict[str, Any]:
    payload = _direct3_logical_payload()
    payload["fidelity"]["mode"] = RUNTIME_CALIBRATED_FROZEN_V1
    payload["workload"]["bank_source"] = bank_source
    return payload


def _sequential_logical_payload() -> dict[str, Any]:
    payload = _common_payload()
    payload["fidelity"]["mode"] = "sequential_full_1_plus_2_v1"
    payload["fidelity"]["use_coexec"] = False
    payload["chunking"].update({"phase_a_min": 1, "phase_a_max": 1, "phase_b_min": 1, "phase_b_max": 1})
    return payload


def _sealed_logical_payload() -> dict[str, Any]:
    payload = _adaptive_payload()
    payload["final"].pop("epochs")
    return payload


_FIXED_OVERRIDE_PATHS = frozenset(
    {
        "workload.active_prefix_count",
        "workload.round_proposal_budget",
        "workload.rounds",
        "workload.candidates_per_gpu_compat",
        "reference.epochs",
        "c3.min_samples",
        "c3.downsample_target.value",
        "chunking.phase_a_min",
        "chunking.phase_a_max",
        "chunking.phase_b_min",
        "chunking.phase_b_max",
        "final.k",
    }
)
_ADAPTIVE_OVERRIDE_PATHS = frozenset(
    _FIXED_OVERRIDE_PATHS
    | {
        "prefix_control.selector.residual.max_abs",
        "prefix_control.selector.residual.global_l2",
        "prefix_control.budget.overlay.max_abs_delta",
        "prefix_control.budget.overlay.redistribution_l1",
        "prefix_control.budget.overlay.round_change_l1",
        "c3.epsilon_regret",
        "c3.max_low_sample_ratio",
        "c3.min_quality_spread",
        "c3.guard_pct",
    }
)
_WEIGHT_OVERRIDE_PATHS = frozenset(
    {
        "placement.weights.reference_materialization",
        "placement.weights.phase_a_candidate",
        "placement.weights.expected_continuation",
    }
)
_ADAPTIVE_WEIGHTED_OVERRIDE_PATHS = frozenset(_ADAPTIVE_OVERRIDE_PATHS | _WEIGHT_OVERRIDE_PATHS)
_DIRECT3_OVERRIDE_PATHS = frozenset(_FIXED_OVERRIDE_PATHS - {"c3.min_samples", "c3.downsample_target.value"})
CONFIG_FIELD_BY_PATH: Final[dict[str, str]] = {
    "workload.policy_mode": "prefix_policy_mode",
    "workload.active_prefix_count_mode": "active_prefix_count_mode",
    "workload.active_prefix_count": "active_prefix_count",
    "workload.round_proposal_budget": "round_proposal_budget",
    "workload.rounds": "rl_num_rounds",
    "workload.bank_source": "prefix_bank_source",
    "workload.prefix_depth": "prefix_depth",
    "workload.candidates_per_gpu_compat": "candidates_per_gpu",
    "workload.artifacts_required": "prefix_policy_artifacts_required",
    "workload.observability_required": "observability_enabled",
    "prefix_control.control": "prefix_policy_control",
    "reference.epochs": "reference_epochs",
    "fidelity.use_coexec": "use_coexec",
    "fidelity.proxy_epochs_compat": "proxy_epochs",
    "fidelity.rl_proxy_mode": "rl_proxy_mode",
    "c3.min_samples": "post_phase_a_c3_min_samples",
    "chunking.legacy_k_chunk_compat": "k_chunk",
    "chunking.phase_a_min": "min_coexec_chunk_size",
    "chunking.phase_a_max": "max_coexec_chunk_size",
    "final.k": "top_k",
    "final.epochs": "num_epochs",
    "final.mode": "final_executor_mode",
}


def _flatten(payload: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in sorted(payload):
        if not isinstance(key, str) or not key:
            raise ValueError("strategy payload keys must be non-empty strings")
        path = f"{prefix}.{key}" if prefix else key
        value = payload[key]
        if isinstance(value, Mapping):
            if not value:
                raise ValueError(f"strategy payload mapping {path!r} cannot be empty")
            result.update(_flatten(value, path))
        else:
            result[path] = value
    return result


def _set_path(payload: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    target = payload
    for part in parts[:-1]:
        child = target.get(part)
        if not isinstance(child, dict):
            raise ValueError(f"strategy override parent {part!r} is not a mapping")
        target = child
    if parts[-1] not in target or isinstance(target[parts[-1]], Mapping):
        raise ValueError(f"strategy override path {path!r} is not an exact scalar leaf")
    target[parts[-1]] = value


def _exact_scalar_type(value: Any, expected: Any, path: str) -> None:
    if isinstance(value, (Mapping, list, tuple, set)) or value is None:
        raise TypeError(f"strategy override {path!r} must be a JSON scalar")
    expected_type = type(expected)
    if expected_type is float:
        if type(value) is not float:
            raise TypeError(f"strategy override {path!r} must have type float")
        if not math.isfinite(value):
            raise ValueError(f"strategy override {path!r} must be finite")
    elif type(value) is not expected_type:
        raise TypeError(f"strategy override {path!r} must have type {expected_type.__name__}")


def _positive_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{path} must be a positive integer")
    return value


def _nonnegative_number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (not math.isfinite(float(value))):
        raise ValueError(f"{path} must be a finite non-negative number")
    if float(value) < 0.0:
        raise ValueError(f"{path} must be a finite non-negative number")
    return float(value)


def _validate_effective_payload(payload: Mapping[str, Any], *, sealed: bool = False) -> None:
    flattened = _flatten(payload)
    expected = _flatten(_common_payload())
    if sealed:
        expected.pop("final.epochs", None)
    if set(flattened) != set(expected):
        missing = sorted(set(expected) - set(flattened))
        unknown = sorted(set(flattened) - set(expected))
        raise ValueError(f"strategy payload leaf mismatch: missing={missing!r}, unknown={unknown!r}")
    for path, expected_value in expected.items():
        _exact_scalar_type(flattened[path], expected_value, path)
    p = _positive_int(flattened["workload.active_prefix_count"], "workload.active_prefix_count")
    budget = _positive_int(flattened["workload.round_proposal_budget"], "workload.round_proposal_budget")
    floor = _positive_int(flattened["workload.per_prefix_floor"], "workload.per_prefix_floor")
    if budget < p * floor:
        raise ValueError("round proposal budget cannot satisfy the per-prefix floor")
    _positive_int(flattened["workload.rounds"], "workload.rounds")
    _positive_int(flattened["reference.epochs"], "reference.epochs")
    _positive_int(flattened["final.k"], "final.k")
    if not sealed:
        _positive_int(flattened["final.epochs"], "final.epochs")
    _positive_int(flattened["c3.min_samples"], "c3.min_samples")
    ratio = float(flattened["c3.downsample_target.value"])
    if not 0.0 < ratio < 1.0:
        raise ValueError("c3.downsample_target.value must satisfy 0 < value < 1")
    for path in (
        "c3.epsilon_regret",
        "c3.max_low_sample_ratio",
        "c3.min_quality_spread",
        "c3.guard_pct",
        "prefix_control.selector.residual.max_abs",
        "prefix_control.selector.residual.global_l2",
    ):
        _nonnegative_number(flattened[path], path)
    for path in ("c3.max_low_sample_ratio", "c3.guard_pct"):
        if float(flattened[path]) > 1.0:
            raise ValueError(f"{path} must be <= 1")
    for minimum, maximum, scope in (
        (flattened["chunking.phase_a_min"], flattened["chunking.phase_a_max"], "phase A"),
        (flattened["chunking.phase_b_min"], flattened["chunking.phase_b_max"], "phase B"),
    ):
        _positive_int(minimum, f"chunking.{scope}.min")
        _positive_int(maximum, f"chunking.{scope}.max")
        if minimum > maximum:
            raise ValueError(f"strategy {scope} chunk bounds are inverted")
    if (
        flattened["chunking.phase_a_min"] != flattened["chunking.phase_b_min"]
        or flattened["chunking.phase_a_max"] != flattened["chunking.phase_b_max"]
    ):
        raise ValueError("B.5-D requires identical Phase-A and Phase-B chunk bounds")
    sequential = flattened["fidelity.mode"] == "sequential_full_1_plus_2_v1"
    if sequential:
        if any(
            (
                flattened[path] != 1
                for path in (
                    "chunking.phase_a_min",
                    "chunking.phase_a_max",
                    "chunking.phase_b_min",
                    "chunking.phase_b_max",
                )
            )
        ):
            raise ValueError("sequential fidelity requires singleton Phase-A and Phase-B chunk bounds")
        if flattened["fidelity.use_coexec"] is not False:
            raise ValueError("sequential fidelity requires use_coexec=false")
    elif not sealed and flattened["chunking.phase_b_min"] != 3:
        raise ValueError("B.5-D current Phase-B runtime requires min coexec chunk size 3")
    overlay = payload["prefix_control"]["budget"]["overlay"]
    max_abs = overlay["max_abs_delta"]
    redistribution = overlay["redistribution_l1"]
    round_change = overlay["round_change_l1"]
    for name, value in overlay.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"prefix_control.budget.overlay.{name} must be a non-negative integer")
    if redistribution % 2 or round_change % 2:
        raise ValueError("budget overlay L1 bounds must be even")
    if round_change < redistribution:
        raise ValueError("budget overlay round_change_l1 must be >= redistribution_l1")
    if redistribution > 2 * p * max_abs:
        raise ValueError("budget overlay redistribution_l1 exceeds per-prefix capacity")


def _validate_weighted_effective_payload(
    payload: Mapping[str, Any], *, sealed: bool = False, runtime_budget: bool = False
) -> None:
    normalized = deepcopy(dict(payload))
    placement = normalized.get("placement")
    if not isinstance(placement, Mapping):
        raise ValueError("weighted strategy payload requires placement mapping")
    expected = _runtime_budget_placement_payload() if runtime_budget else _weighted_placement_payload()
    if set(_flatten(placement)) != set(_flatten(expected)):
        raise ValueError("weighted placement payload leaf mismatch")
    for path, expected_value in _flatten(expected).items():
        value = _flatten(placement)[path]
        _exact_scalar_type(value, expected_value, f"placement.{path}")
    static = deepcopy(dict(placement))
    weights = dict(static.pop("weights"))
    expected_static = deepcopy(expected)
    expected_static.pop("weights")
    if static != expected_static:
        raise ValueError("weighted strategy payload names an unsupported placement contract")
    for name, value in weights.items():
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(f"placement.weights.{name} must be finite and strictly positive")
    normalized["placement"] = _common_payload()["placement"]
    _validate_effective_payload(normalized, sealed=sealed)


def _validate_receipt_effective_payload(
    payload: Mapping[str, Any], *, weighted: bool, sealed: bool = False, runtime_budget: bool = False
) -> None:
    if weighted:
        _validate_weighted_effective_payload(payload, sealed=sealed, runtime_budget=runtime_budget)
    else:
        _validate_effective_payload(payload, sealed=sealed)


def _is_runtime_budget_payload(payload: Mapping[str, Any]) -> bool:
    placement = payload.get("placement")
    return (
        isinstance(placement, Mapping)
        and placement.get("expected_continuation_source") == "fidelity_budget.emax_upper_bound_v1"
    )


def _canonical_override_entries(
    values: Mapping[str, Any] | Sequence[tuple[str, Any]] | None, *, source: str, preset: Any
) -> tuple[dict[str, Any], ...]:
    if values is None:
        return ()
    entries = list(values.items()) if isinstance(values, Mapping) else list(values)
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    base_leaves = _flatten(preset.payload)
    for raw_path, value in entries:
        path = str(raw_path)
        if not _DOTTED_PATH.fullmatch(path):
            raise ValueError(f"invalid strategy override path {path!r}")
        if path in seen:
            raise ValueError(f"duplicate {source} strategy override path {path!r}")
        seen.add(path)
        if path not in preset.override_allowlist:
            raise ValueError(f"strategy override {path!r} is not allowed by {preset.preset_id}")
        _exact_scalar_type(value, base_leaves[path], path)
        normalized = float(value) if type(base_leaves[path]) is float else value
        result.append({"path": path, "value": normalized, "source": source})
    return tuple(result)


@dataclass(frozen=True, slots=True)
class StrategyPresetV2:
    preset_id: str
    logical_preset_id: str
    payload: Mapping[str, Any]
    override_allowlist: frozenset[str]
    status: str = STRATEGY_STATUS_EXECUTABLE_NONFORMAL
    schema: str = STRATEGY_PRESET_SCHEMA_V2
    schema_version: int = STRATEGY_PRESET_SCHEMA_VERSION_V2
    registry_version: str = STRATEGY_REGISTRY_VERSION_V2

    def __post_init__(self) -> None:
        if self.schema != STRATEGY_PRESET_SCHEMA_V2 or self.schema_version != STRATEGY_PRESET_SCHEMA_VERSION_V2:
            raise ValueError("unsupported weighted strategy preset schema")
        sealed = self.preset_id == ADAPTIVE_TUNING_VALIDATION_SEALED_PRESET_ID
        if self.preset_id == FIXED_ONLY_DIRECT3_WEIGHTED_PRESET_ID:
            expected_registry = DIRECT3_STRATEGY_REGISTRY_VERSION_V2
        elif self.preset_id == FIXED_ONLY_SEQUENTIAL_WEIGHTED_PRESET_ID:
            expected_registry = SEQUENTIAL_STRATEGY_REGISTRY_VERSION_V2
        elif self.preset_id == RUNTIME_BUDGET_PROTOTYPE_PRESET_ID:
            expected_registry = RUNTIME_BUDGET_STRATEGY_REGISTRY_VERSION_V2
        elif self.preset_id == RUNTIME_BUDGET_BANK16_PRESET_ID:
            expected_registry = RUNTIME_BUDGET_BANK16_STRATEGY_REGISTRY_VERSION_V2
        elif self.preset_id == RUNTIME_BUDGET_SEEDED_CATALOG_PRESET_ID:
            expected_registry = RUNTIME_BUDGET_SEEDED_CATALOG_STRATEGY_REGISTRY_VERSION_V2
        elif self.preset_id == RUNTIME_BUDGET_COMMON16_PRESET_ID:
            expected_registry = RUNTIME_BUDGET_COMMON16_STRATEGY_REGISTRY_VERSION_V2
        elif self.preset_id == RUNTIME_BUDGET_COMMON36_PRESET_ID:
            expected_registry = RUNTIME_BUDGET_COMMON36_STRATEGY_REGISTRY_VERSION_V2
        elif self.preset_id == RUNTIME_BUDGET_COMMON144_PRESET_ID:
            expected_registry = RUNTIME_BUDGET_COMMON144_STRATEGY_REGISTRY_VERSION_V2
        elif self.preset_id == RUNTIME_BUDGET_COMMON400_PRESET_ID:
            expected_registry = RUNTIME_BUDGET_COMMON400_STRATEGY_REGISTRY_VERSION_V2
        elif self.preset_id == RUNTIME_BUDGET_PER_HEAD_PRESET_ID:
            expected_registry = RUNTIME_BUDGET_PER_HEAD_STRATEGY_REGISTRY_VERSION_V2
        elif self.preset_id in _FULL_AXES_PRESETS:
            expected_registry = _FULL_AXES_PRESETS[self.preset_id][1]
        elif sealed:
            expected_registry = STRATEGY_REGISTRY_VERSION_V2_SEALED
        else:
            expected_registry = STRATEGY_REGISTRY_VERSION_V2
        if self.registry_version != expected_registry:
            raise ValueError("unsupported weighted strategy registry version")
        if self.preset_id not in WEIGHTED_EXECUTABLE_PRESET_IDS:
            raise ValueError("weighted strategy preset id is not registered")
        paired = {
            FIXED_ONLY_WEIGHTED_PRESET_ID: FIXED_ONLY_PRESET_ID,
            ADAPTIVE_TUNING_WEIGHTED_PRESET_ID: ADAPTIVE_TUNING_PRESET_ID,
            FIXED_ONLY_DIRECT3_WEIGHTED_PRESET_ID: FIXED_ONLY_PRESET_ID,
            FIXED_ONLY_SEQUENTIAL_WEIGHTED_PRESET_ID: FIXED_ONLY_PRESET_ID,
            ADAPTIVE_TUNING_VALIDATION_SEALED_PRESET_ID: "adaptive_tuning_sealed_logical_v1",
            RUNTIME_BUDGET_PROTOTYPE_PRESET_ID: FIXED_ONLY_PRESET_ID,
            RUNTIME_BUDGET_BANK16_PRESET_ID: FIXED_ONLY_PRESET_ID,
            RUNTIME_BUDGET_SEEDED_CATALOG_PRESET_ID: FIXED_ONLY_PRESET_ID,
            RUNTIME_BUDGET_COMMON16_PRESET_ID: FIXED_ONLY_PRESET_ID,
            RUNTIME_BUDGET_COMMON36_PRESET_ID: FIXED_ONLY_PRESET_ID,
            RUNTIME_BUDGET_COMMON144_PRESET_ID: FIXED_ONLY_PRESET_ID,
            RUNTIME_BUDGET_COMMON400_PRESET_ID: FIXED_ONLY_PRESET_ID,
            RUNTIME_BUDGET_PER_HEAD_PRESET_ID: FIXED_ONLY_PRESET_ID,
            RUNTIME_BUDGET_BANK24_PRESET_ID: FIXED_ONLY_PRESET_ID,
            RUNTIME_BUDGET_FULL_AXES_INDEPENDENT_PRESET_ID: FIXED_ONLY_PRESET_ID,
        }[self.preset_id]
        if self.logical_preset_id != paired:
            raise ValueError("weighted strategy preset has the wrong logical preset pairing")
        if self.status != STRATEGY_STATUS_EXECUTABLE_NONFORMAL:
            raise ValueError("weighted strategy presets must be executable_nonformal")
        payload = deepcopy(dict(self.payload))
        runtime_budget = is_runtime_budget_preset(self.preset_id)
        _validate_weighted_effective_payload(payload, sealed=sealed, runtime_budget=runtime_budget)
        if sealed:
            paired_logical = _sealed_logical_payload()
        elif self.preset_id == FIXED_ONLY_DIRECT3_WEIGHTED_PRESET_ID:
            paired_logical = _direct3_logical_payload()
        elif self.preset_id == FIXED_ONLY_SEQUENTIAL_WEIGHTED_PRESET_ID:
            paired_logical = _sequential_logical_payload()
        elif self.preset_id == RUNTIME_BUDGET_PROTOTYPE_PRESET_ID:
            paired_logical = _runtime_budget_logical_payload()
        elif self.preset_id == RUNTIME_BUDGET_BANK16_PRESET_ID:
            paired_logical = _runtime_budget_logical_payload(RUNTIME_BUDGET_BANK16_BANK_SOURCE)
        elif self.preset_id == RUNTIME_BUDGET_SEEDED_CATALOG_PRESET_ID:
            paired_logical = _runtime_budget_logical_payload(RUNTIME_BUDGET_SEEDED_CATALOG_BANK_SOURCE)
        elif self.preset_id == RUNTIME_BUDGET_COMMON16_PRESET_ID:
            paired_logical = _runtime_budget_logical_payload(RUNTIME_BUDGET_COMMON16_BANK_SOURCE)
        elif self.preset_id == RUNTIME_BUDGET_COMMON36_PRESET_ID:
            paired_logical = _runtime_budget_logical_payload(RUNTIME_BUDGET_COMMON36_BANK_SOURCE)
        elif self.preset_id == RUNTIME_BUDGET_COMMON144_PRESET_ID:
            paired_logical = _runtime_budget_logical_payload(RUNTIME_BUDGET_COMMON144_BANK_SOURCE)
        elif self.preset_id == RUNTIME_BUDGET_COMMON400_PRESET_ID:
            paired_logical = _runtime_budget_logical_payload(RUNTIME_BUDGET_COMMON400_BANK_SOURCE)
        elif self.preset_id == RUNTIME_BUDGET_PER_HEAD_PRESET_ID:
            paired_logical = _runtime_budget_logical_payload(RUNTIME_BUDGET_PER_HEAD_BANK_SOURCE)
        elif self.preset_id in _FULL_AXES_PRESETS:
            paired_logical = _runtime_budget_logical_payload(_FULL_AXES_PRESETS[self.preset_id][0])
        elif self.logical_preset_id == FIXED_ONLY_PRESET_ID:
            paired_logical = _common_payload()
        elif self.logical_preset_id == ADAPTIVE_TUNING_PRESET_ID:
            paired_logical = _adaptive_payload()
        else:
            raise ValueError("weighted strategy preset has an unknown logical contract id")
        paired_logical.pop("placement")
        actual_logical = deepcopy(payload)
        actual_logical.pop("placement")
        if actual_logical != paired_logical:
            raise ValueError("weighted preset logical payload differs from its paired logical contract")
        leaves = _flatten(payload)
        for path in self.override_allowlist:
            if path not in leaves or not _DOTTED_PATH.fullmatch(path):
                raise ValueError(f"invalid weighted strategy override allowlist path {path!r}")
        object.__setattr__(self, "payload", payload)
        object.__setattr__(self, "override_allowlist", frozenset(self.override_allowlist))

    @property
    def preset_digest(self) -> str:
        return digest_json(self.digest_payload())

    @property
    def logical_preset_digest(self) -> str:
        logical = deepcopy(dict(self.payload))
        logical.pop("placement")
        return digest_json(logical)

    def digest_payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "registry_version": self.registry_version,
            "preset_id": self.preset_id,
            "logical_preset_id": self.logical_preset_id,
            "status": self.status,
            "payload": deepcopy(dict(self.payload)),
            "override_allowlist": sorted(self.override_allowlist),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.digest_payload(),
            "preset_digest": self.preset_digest,
            "logical_preset_digest": self.logical_preset_digest,
        }


_WEIGHTED_PRESETS: Final[dict[str, StrategyPresetV2]] = {
    FIXED_ONLY_WEIGHTED_PRESET_ID: StrategyPresetV2(
        preset_id=FIXED_ONLY_WEIGHTED_PRESET_ID,
        logical_preset_id=FIXED_ONLY_PRESET_ID,
        payload=_weighted_payload(_common_payload()),
        override_allowlist=_FIXED_OVERRIDE_PATHS,
    ),
    ADAPTIVE_TUNING_WEIGHTED_PRESET_ID: StrategyPresetV2(
        preset_id=ADAPTIVE_TUNING_WEIGHTED_PRESET_ID,
        logical_preset_id=ADAPTIVE_TUNING_PRESET_ID,
        payload=_weighted_payload(_adaptive_payload()),
        override_allowlist=_ADAPTIVE_WEIGHTED_OVERRIDE_PATHS,
    ),
    FIXED_ONLY_DIRECT3_WEIGHTED_PRESET_ID: StrategyPresetV2(
        preset_id=FIXED_ONLY_DIRECT3_WEIGHTED_PRESET_ID,
        logical_preset_id=FIXED_ONLY_PRESET_ID,
        payload=_weighted_payload(_direct3_logical_payload()),
        override_allowlist=_DIRECT3_OVERRIDE_PATHS,
        registry_version=DIRECT3_STRATEGY_REGISTRY_VERSION_V2,
    ),
    FIXED_ONLY_SEQUENTIAL_WEIGHTED_PRESET_ID: StrategyPresetV2(
        preset_id=FIXED_ONLY_SEQUENTIAL_WEIGHTED_PRESET_ID,
        logical_preset_id=FIXED_ONLY_PRESET_ID,
        payload=_weighted_payload(_sequential_logical_payload()),
        override_allowlist=_FIXED_OVERRIDE_PATHS,
        registry_version=SEQUENTIAL_STRATEGY_REGISTRY_VERSION_V2,
    ),
    RUNTIME_BUDGET_PROTOTYPE_PRESET_ID: StrategyPresetV2(
        preset_id=RUNTIME_BUDGET_PROTOTYPE_PRESET_ID,
        logical_preset_id=FIXED_ONLY_PRESET_ID,
        payload=_weighted_payload_for_placement(_runtime_budget_logical_payload(), _runtime_budget_placement_payload()),
        override_allowlist=_DIRECT3_OVERRIDE_PATHS,
        registry_version=RUNTIME_BUDGET_STRATEGY_REGISTRY_VERSION_V2,
    ),
    RUNTIME_BUDGET_BANK16_PRESET_ID: StrategyPresetV2(
        preset_id=RUNTIME_BUDGET_BANK16_PRESET_ID,
        logical_preset_id=FIXED_ONLY_PRESET_ID,
        payload=_weighted_payload_for_placement(
            _runtime_budget_logical_payload(RUNTIME_BUDGET_BANK16_BANK_SOURCE), _runtime_budget_placement_payload()
        ),
        override_allowlist=_DIRECT3_OVERRIDE_PATHS,
        registry_version=RUNTIME_BUDGET_BANK16_STRATEGY_REGISTRY_VERSION_V2,
    ),
    RUNTIME_BUDGET_SEEDED_CATALOG_PRESET_ID: StrategyPresetV2(
        preset_id=RUNTIME_BUDGET_SEEDED_CATALOG_PRESET_ID,
        logical_preset_id=FIXED_ONLY_PRESET_ID,
        payload=_weighted_payload_for_placement(
            _runtime_budget_logical_payload(RUNTIME_BUDGET_SEEDED_CATALOG_BANK_SOURCE),
            _runtime_budget_placement_payload(),
        ),
        override_allowlist=_DIRECT3_OVERRIDE_PATHS,
        registry_version=RUNTIME_BUDGET_SEEDED_CATALOG_STRATEGY_REGISTRY_VERSION_V2,
    ),
    RUNTIME_BUDGET_COMMON16_PRESET_ID: StrategyPresetV2(
        preset_id=RUNTIME_BUDGET_COMMON16_PRESET_ID,
        logical_preset_id=FIXED_ONLY_PRESET_ID,
        payload=_weighted_payload_for_placement(
            _runtime_budget_logical_payload(RUNTIME_BUDGET_COMMON16_BANK_SOURCE), _runtime_budget_placement_payload()
        ),
        override_allowlist=_DIRECT3_OVERRIDE_PATHS,
        registry_version=RUNTIME_BUDGET_COMMON16_STRATEGY_REGISTRY_VERSION_V2,
    ),
    RUNTIME_BUDGET_COMMON36_PRESET_ID: StrategyPresetV2(
        preset_id=RUNTIME_BUDGET_COMMON36_PRESET_ID,
        logical_preset_id=FIXED_ONLY_PRESET_ID,
        payload=_weighted_payload_for_placement(
            _runtime_budget_logical_payload(RUNTIME_BUDGET_COMMON36_BANK_SOURCE), _runtime_budget_placement_payload()
        ),
        override_allowlist=_DIRECT3_OVERRIDE_PATHS,
        registry_version=RUNTIME_BUDGET_COMMON36_STRATEGY_REGISTRY_VERSION_V2,
    ),
    RUNTIME_BUDGET_COMMON144_PRESET_ID: StrategyPresetV2(
        preset_id=RUNTIME_BUDGET_COMMON144_PRESET_ID,
        logical_preset_id=FIXED_ONLY_PRESET_ID,
        payload=_weighted_payload_for_placement(
            _runtime_budget_logical_payload(RUNTIME_BUDGET_COMMON144_BANK_SOURCE), _runtime_budget_placement_payload()
        ),
        override_allowlist=_DIRECT3_OVERRIDE_PATHS,
        registry_version=RUNTIME_BUDGET_COMMON144_STRATEGY_REGISTRY_VERSION_V2,
    ),
    RUNTIME_BUDGET_COMMON400_PRESET_ID: StrategyPresetV2(
        preset_id=RUNTIME_BUDGET_COMMON400_PRESET_ID,
        logical_preset_id=FIXED_ONLY_PRESET_ID,
        payload=_weighted_payload_for_placement(
            _runtime_budget_logical_payload(RUNTIME_BUDGET_COMMON400_BANK_SOURCE), _runtime_budget_placement_payload()
        ),
        override_allowlist=_DIRECT3_OVERRIDE_PATHS,
        registry_version=RUNTIME_BUDGET_COMMON400_STRATEGY_REGISTRY_VERSION_V2,
    ),
    RUNTIME_BUDGET_PER_HEAD_PRESET_ID: StrategyPresetV2(
        preset_id=RUNTIME_BUDGET_PER_HEAD_PRESET_ID,
        logical_preset_id=FIXED_ONLY_PRESET_ID,
        payload=_weighted_payload_for_placement(
            _runtime_budget_logical_payload(RUNTIME_BUDGET_PER_HEAD_BANK_SOURCE), _runtime_budget_placement_payload()
        ),
        override_allowlist=_DIRECT3_OVERRIDE_PATHS,
        registry_version=RUNTIME_BUDGET_PER_HEAD_STRATEGY_REGISTRY_VERSION_V2,
    ),
    **{
        _preset_id: StrategyPresetV2(
            preset_id=_preset_id,
            logical_preset_id=FIXED_ONLY_PRESET_ID,
            payload=_weighted_payload_for_placement(
                _runtime_budget_logical_payload(_source), _runtime_budget_placement_payload()
            ),
            override_allowlist=_DIRECT3_OVERRIDE_PATHS,
            registry_version=_registry,
        )
        for _preset_id, (_source, _registry) in _FULL_AXES_PRESETS.items()
    },
    ADAPTIVE_TUNING_VALIDATION_SEALED_PRESET_ID: StrategyPresetV2(
        preset_id=ADAPTIVE_TUNING_VALIDATION_SEALED_PRESET_ID,
        logical_preset_id="adaptive_tuning_sealed_logical_v1",
        payload=_weighted_payload(_sealed_logical_payload()),
        override_allowlist=_ADAPTIVE_WEIGHTED_OVERRIDE_PATHS,
        registry_version=STRATEGY_REGISTRY_VERSION_V2_SEALED,
    ),
}


def list_weighted_strategy_presets() -> tuple[dict[str, Any], ...]:
    return tuple((_WEIGHTED_PRESETS[preset_id].to_dict() for preset_id in sorted(_WEIGHTED_PRESETS)))


def get_strategy_preset(preset_id: str) -> StrategyPresetV2:
    if preset_id in _WEIGHTED_PRESETS:
        return _WEIGHTED_PRESETS[preset_id]
    raise ValueError(f"unknown strategy preset {preset_id!r}")


def resolve_strategy_preset(
    preset_id: str,
    *,
    yaml_overrides: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
    cli_overrides: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
) -> dict[str, Any]:
    preset = get_strategy_preset(preset_id)
    yaml_entries = _canonical_override_entries(yaml_overrides, source="yaml", preset=preset)
    cli_entries = _canonical_override_entries(cli_overrides, source="cli", preset=preset)
    effective = deepcopy(dict(preset.payload))
    final_by_path: dict[str, dict[str, Any]] = {}
    for entry in (*yaml_entries, *cli_entries):
        _set_path(effective, entry["path"], entry["value"])
        final_by_path[entry["path"]] = dict(entry)
    sealed = preset_id == ADAPTIVE_TUNING_VALIDATION_SEALED_PRESET_ID
    runtime_budget = is_runtime_budget_preset(preset_id)
    _validate_receipt_effective_payload(effective, weighted=True, sealed=sealed, runtime_budget=runtime_budget)
    logical_effective = deepcopy(effective)
    logical_effective.pop("placement")
    return {
        "schema": STRATEGY_RECEIPT_SCHEMA_V2,
        "schema_version": STRATEGY_PRESET_SCHEMA_VERSION_V2,
        "registry_version": preset.registry_version,
        "preset_id": preset.preset_id,
        "logical_preset_id": preset.logical_preset_id,
        "status": preset.status,
        "preset_digest": preset.preset_digest,
        "logical_preset_digest": preset.logical_preset_digest,
        "base_payload": deepcopy(dict(preset.payload)),
        "yaml_overrides": [dict(entry) for entry in yaml_entries],
        "cli_overrides": [dict(entry) for entry in cli_entries],
        "effective_overrides": [final_by_path[path] for path in sorted(final_by_path)],
        "effective_payload": effective,
        "effective_strategy_digest": digest_json(logical_effective),
        "placement_contract_digest": digest_json(effective["placement"]),
        "runtime_effective_digest": digest_json(effective),
    }


def verify_b5d_runtime_contract(receipt: Mapping[str, Any]) -> Mapping[str, Any]:
    effective = receipt.get("effective_payload")
    if not isinstance(effective, Mapping):
        raise ValueError("strategy receipt lacks an effective runtime payload")
    static_contracts = {
        "prefix_control": {
            "policy_schema_version": 3,
            "control": "s2_v1",
            "selector_prior_id": "coverage_recency_prior_v1",
            "selector_selection_id": "deterministic_combined_rank_v1",
            "budget_base_id": "balanced_rotation_base_v1",
            "budget_projection_id": "bounded_overlay_projection_v1",
            "suffix_mode": "online_v1",
        },
        "c3": {
            "component": "PostPhaseAC3V1",
            "mode": "adaptive_v1",
            "policy_selector": "select_c3_policy_v1",
            "fallback": "adaptive_noop_after_phase_a_v1",
            "downsample_kind": "ratio",
        },
        "placement": {
            "planner_id": "placement_plan_v1_count_least_load",
            "schema_version": 1,
            "cost_estimator": "candidate_count_v1",
            "weights": {"candidate_count": 1.0},
            "tie_break": "worker_load_then_worker_id_v1",
        },
        "reference": {
            "identity_schema": "ReferenceIdentityV1",
            "anchor_rule": "candidate_conditioned_exact_v1",
            "registry_scope": "arm_prefix_v1",
            "cache_contract": "single_materialize_cross_round_v1",
            "replication_contract": "cross_worker_exact_replica_v1",
        },
        "fidelity": {"mode": "post_phase_a_stateful_coexec_1_plus_2_v1", "use_coexec": True, "rl_proxy_mode": "frozen"},
        "final": {"mode": "independent_fresh_v1", "worker_ceiling": "min_g_k_v1"},
        "stopping": {
            "mode": "validation_only_tuning_v1"
            if receipt.get("preset_id") in {ADAPTIVE_TUNING_PRESET_ID, "adaptive_tuning_sealed_logical_v1"}
            else "nonformal_contract_v1",
            "confirmatory": False,
            "truth_boundary": "qstar_test_final_sealed_v1",
            "stop_protocol": "pre_registered_resource_and_validation_v1"
            if receipt.get("preset_id") in {ADAPTIVE_TUNING_PRESET_ID, "adaptive_tuning_sealed_logical_v1"}
            else "none_v1",
        },
    }
    c3 = effective["c3"]
    observed_c3 = {
        "component": c3["component"],
        "mode": c3["mode"],
        "policy_selector": c3["policy_selector"],
        "fallback": c3["fallback"],
        "downsample_kind": c3["downsample_target"]["kind"],
    }
    prefix_control = effective["prefix_control"]
    observed = {
        "prefix_control": {
            "policy_schema_version": prefix_control["policy_schema_version"],
            "control": prefix_control["control"],
            "selector_prior_id": prefix_control["selector"]["prior_id"],
            "selector_selection_id": prefix_control["selector"]["selection_id"],
            "budget_base_id": prefix_control["budget"]["base_id"],
            "budget_projection_id": prefix_control["budget"]["projection_id"],
            "suffix_mode": prefix_control["suffix_control"]["mode"],
        },
        "c3": observed_c3,
        "placement": effective["placement"],
        "reference": {key: effective["reference"][key] for key in static_contracts["reference"]},
        "fidelity": {key: effective["fidelity"][key] for key in static_contracts["fidelity"]},
        "final": {key: effective["final"][key] for key in static_contracts["final"]},
        "stopping": {key: effective["stopping"][key] for key in static_contracts["stopping"]},
    }
    for group, expected in static_contracts.items():
        if observed[group] != expected:
            raise ValueError(f"strategy receipt names an unsupported B.5-D {group} runtime contract")
    chunking = effective["chunking"]
    if chunking["phase_a_min"] != chunking["phase_b_min"] or chunking["phase_a_max"] != chunking["phase_b_max"]:
        raise ValueError("B.5-D runtime requires identical Phase-A and Phase-B chunk bounds")
    prefix_control_strategy_identity(receipt)
    return effective


def verify_strategy_runtime_contract(receipt: Mapping[str, Any], *, emax: int | None = None) -> Mapping[str, Any]:
    if receipt.get("schema") != STRATEGY_RECEIPT_SCHEMA_V2:
        raise ValueError("unsupported strategy receipt runtime schema")
    effective = deepcopy(dict(receipt.get("effective_payload", {})))
    sealed = receipt.get("preset_id") == ADAPTIVE_TUNING_VALIDATION_SEALED_PRESET_ID
    runtime_budget = is_runtime_budget_preset(receipt.get("preset_id"))
    _validate_weighted_effective_payload(effective, sealed=sealed, runtime_budget=runtime_budget)
    direct3 = receipt.get("preset_id") == FIXED_ONLY_DIRECT3_WEIGHTED_PRESET_ID
    sequential = receipt.get("preset_id") == FIXED_ONLY_SEQUENTIAL_WEIGHTED_PRESET_ID
    logical_effective = deepcopy(effective)
    logical_effective["placement"] = _common_payload()["placement"]
    if direct3:
        direct_contract = _direct3_logical_payload()
        if effective["fidelity"] != direct_contract["fidelity"] or effective["c3"] != direct_contract["c3"]:
            raise ValueError("direct3 weighted preset fidelity/C3 contract mismatch")
        logical_effective["fidelity"] = deepcopy(_common_payload()["fidelity"])
        logical_effective["c3"] = deepcopy(_common_payload()["c3"])
    if runtime_budget:
        budget_contract = _runtime_budget_logical_payload()
        if effective["fidelity"] != budget_contract["fidelity"] or effective["c3"] != budget_contract["c3"]:
            raise ValueError("runtime-budget preset fidelity/C3 contract mismatch")
        logical_effective["fidelity"] = deepcopy(_common_payload()["fidelity"])
        logical_effective["c3"] = deepcopy(_common_payload()["c3"])
    if sequential:
        seq_contract = _sequential_logical_payload()
        if effective["fidelity"] != seq_contract["fidelity"] or effective["chunking"] != seq_contract["chunking"]:
            raise ValueError("sequential weighted preset fidelity/chunking contract mismatch")
        logical_effective["fidelity"] = deepcopy(_common_payload()["fidelity"])
        logical_effective["chunking"] = deepcopy(_common_payload()["chunking"])
    verify_b5d_runtime_contract(
        {
            **dict(receipt),
            "schema": STRATEGY_RECEIPT_SCHEMA,
            "schema_version": STRATEGY_PRESET_SCHEMA_VERSION,
            "registry_version": STRATEGY_REGISTRY_VERSION,
            "preset_id": receipt["logical_preset_id"],
            "preset_digest": receipt["logical_preset_digest"],
            "effective_payload": logical_effective,
        }
    )
    from swiftgnas.plan.prefix_chunk_planner import build_weighted_cost_contract

    build_weighted_cost_contract(effective, emax=emax if runtime_budget else None)
    if receipt.get("placement_contract_digest") != digest_json(effective["placement"]):
        raise ValueError("weighted strategy placement contract digest mismatch")
    if receipt.get("runtime_effective_digest") != digest_json(effective):
        raise ValueError("weighted strategy runtime effective digest mismatch")
    return effective


def prefix_control_strategy_identity(receipt: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(receipt)
    effective = dict(payload.get("effective_payload", {}))
    weighted = payload.get("schema") == STRATEGY_RECEIPT_SCHEMA_V2
    sealed = "final.epochs" not in _flatten(effective)
    runtime_budget = _is_runtime_budget_payload(effective)
    _validate_receipt_effective_payload(effective, weighted=weighted, sealed=sealed, runtime_budget=runtime_budget)
    prefix = effective["prefix_control"]
    workload = effective["workload"]
    common = {
        "selector_mode": prefix["selector"]["mode"],
        "prior_id": prefix["selector"]["prior_id"],
        "selection_id": prefix["selector"]["selection_id"],
        "residual_max_abs": prefix["selector"]["residual"]["max_abs"],
        "residual_global_l2": prefix["selector"]["residual"]["global_l2"],
        "budget_mode": prefix["budget"]["mode"],
        "base_id": prefix["budget"]["base_id"],
        "projection_id": prefix["budget"]["projection_id"],
        "overlay_max_abs_delta": prefix["budget"]["overlay"]["max_abs_delta"],
        "overlay_redistribution_l1": prefix["budget"]["overlay"]["redistribution_l1"],
        "overlay_round_change_l1": prefix["budget"]["overlay"]["round_change_l1"],
        "suffix_mode": prefix["suffix_control"]["mode"],
        "per_prefix_floor": workload["per_prefix_floor"],
    }
    if weighted:
        return {
            "schema": "PrefixControlStrategyIdentityV2",
            "logical_preset_id": str(payload["logical_preset_id"]),
            "logical_preset_digest": str(payload["logical_preset_digest"]),
            "effective_strategy_digest": str(payload["effective_strategy_digest"]),
            **common,
        }
    return {
        "schema": "PrefixControlStrategyIdentityV1",
        "preset_id": str(payload["preset_id"]),
        "preset_digest": str(payload["preset_digest"]),
        "effective_strategy_digest": str(payload["effective_strategy_digest"]),
        **common,
    }


def config_values_from_strategy_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    weighted = payload.get("placement", {}).get("schema_version") == STRATEGY_PRESET_SCHEMA_VERSION_V2
    leaves = _flatten(payload)
    sealed = "final.epochs" not in leaves
    runtime_budget = _is_runtime_budget_payload(payload)
    _validate_receipt_effective_payload(payload, weighted=weighted, sealed=sealed, runtime_budget=runtime_budget)
    return {
        config_field: deepcopy(leaves[path]) for path, config_field in CONFIG_FIELD_BY_PATH.items() if path in leaves
    }


def apply_strategy_preset(
    base_config: Any,
    preset_id: str,
    *,
    yaml_overrides: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
    cli_overrides: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
    fidelity_budget: Mapping[str, Any] | None = None,
    base_overrides: Mapping[str, Any] | None = None,
) -> Any:
    receipt = resolve_strategy_preset(preset_id, yaml_overrides=yaml_overrides, cli_overrides=cli_overrides)
    values = config_values_from_strategy_payload(receipt["effective_payload"])
    values.update(strategy_preset=preset_id, strategy_preset_receipt=receipt)
    if preset_id in {ADAPTIVE_TUNING_VALIDATION_SEALED_PRESET_ID} | RUNTIME_BUDGET_PRESET_IDS:
        from swiftgnas.ir.dataset_final_epochs import canonical_dataset_final_epochs

        if is_runtime_budget_preset(preset_id) and fidelity_budget is not None:
            _usage = _runtime_budget_usage(fidelity_budget)
            if _usage.is_staged_exit:
                values["final_epochs"] = STAGED_EXIT_FINAL_EPOCHS
            elif _usage.is_full_train_baseline:
                values["final_epochs"] = int(_usage.full_train_epochs)
            else:
                values["final_epochs"] = canonical_dataset_final_epochs(_config_value(base_config, "dataset", "cora"))
        else:
            values["final_epochs"] = canonical_dataset_final_epochs(_config_value(base_config, "dataset", "cora"))
    if is_runtime_budget_preset(preset_id):
        if fidelity_budget is None:
            raise ValueError("runtime-budget presets require the fidelity_budget configuration domain")
        from swiftgnas.runtime.method.fidelity_budget import FidelityBudgetConfigV1

        FidelityBudgetConfigV1.from_mapping(fidelity_budget)
        values["paper_runtime_profile"] = RUNTIME_BUDGET_PAPER_RUNTIME_PROFILE
        values["fidelity_budget"] = dict(fidelity_budget)
        if preset_id in _FULL_AXES_PRESETS:
            from swiftgnas.execution.numerical_failure import NUMERICAL_FAILURE_PROTOCOL_V1

            values["numerical_failure_protocol"] = NUMERICAL_FAILURE_PROTOCOL_V1
    elif fidelity_budget is not None:
        raise ValueError("fidelity_budget is legal only under a runtime-budget preset")
    return dataclasses.replace(base_config, **{**(base_overrides or {}), **values})


def _config_value(config: Any, field: str, default: Any = None) -> Any:
    return config.get(field, default) if isinstance(config, Mapping) else getattr(config, field, default)


def effective_strategy_payload_from_config(config: Any) -> dict[str, Any]:
    receipt = _config_value(config, "strategy_preset_receipt")
    if not isinstance(receipt, Mapping):
        raise ValueError("strategy preset config requires a typed receipt")
    effective = deepcopy(dict(receipt.get("effective_payload", {})))
    weighted = receipt.get("schema") == STRATEGY_RECEIPT_SCHEMA_V2
    leaves = _flatten(effective)
    sealed = "final.epochs" not in leaves
    runtime_budget = _is_runtime_budget_payload(effective)
    _validate_receipt_effective_payload(effective, weighted=weighted, sealed=sealed, runtime_budget=runtime_budget)
    for path, config_field in CONFIG_FIELD_BY_PATH.items():
        if path in leaves:
            _set_path(effective, path, deepcopy(_config_value(config, config_field)))
    return effective


def verify_strategy_receipt(config: Any) -> dict[str, Any]:
    preset_id = _config_value(config, "strategy_preset")
    receipt = _config_value(config, "strategy_preset_receipt")
    if preset_id is None and receipt is None:
        return {}
    if not isinstance(preset_id, str) or not isinstance(receipt, Mapping):
        raise ValueError("strategy preset id and receipt must be present together")
    preset = get_strategy_preset(preset_id)
    payload = dict(receipt)
    required = {
        "schema",
        "schema_version",
        "registry_version",
        "preset_id",
        "logical_preset_id",
        "logical_preset_digest",
        "status",
        "preset_digest",
        "base_payload",
        "yaml_overrides",
        "cli_overrides",
        "effective_overrides",
        "effective_payload",
        "effective_strategy_digest",
        "placement_contract_digest",
        "runtime_effective_digest",
    }
    if set(payload) != required:
        raise ValueError("strategy receipt is incomplete or contains unknown fields")
    expected_identity = (STRATEGY_RECEIPT_SCHEMA_V2, STRATEGY_PRESET_SCHEMA_VERSION_V2, preset.registry_version)
    if (
        (payload["schema"], payload["schema_version"], payload["registry_version"]) != expected_identity
        or payload["preset_id"] != preset_id
        or payload["status"] != STRATEGY_STATUS_EXECUTABLE_NONFORMAL
        or (payload["preset_digest"] != preset.preset_digest)
        or (payload["base_payload"] != preset.payload)
        or (payload["logical_preset_id"] != preset.logical_preset_id)
        or (payload["logical_preset_digest"] != preset.logical_preset_digest)
    ):
        raise ValueError("strategy receipt registry identity mismatch")
    reconstructed = resolve_strategy_preset(
        preset_id,
        yaml_overrides=[(item["path"], item["value"]) for item in payload["yaml_overrides"]],
        cli_overrides=[(item["path"], item["value"]) for item in payload["cli_overrides"]],
    )
    if reconstructed != payload:
        raise ValueError("strategy receipt provenance or digest mismatch")
    projected = effective_strategy_payload_from_config(config)
    if projected != payload["effective_payload"]:
        raise ValueError("strategy receipt differs from consumed config fields")
    if preset_id in {ADAPTIVE_TUNING_VALIDATION_SEALED_PRESET_ID} | RUNTIME_BUDGET_PRESET_IDS:
        from swiftgnas.ir.dataset_final_epochs import canonical_dataset_final_epochs

        _final_epochs = _config_value(config, "final_epochs")
        _expected_final = canonical_dataset_final_epochs(_config_value(config, "dataset", ""))
        if is_runtime_budget_preset(preset_id):
            _budget = _config_value(config, "fidelity_budget", None)
            if _budget is not None:
                _usage = _runtime_budget_usage(_budget)
                if _usage.is_staged_exit:
                    _expected_final = STAGED_EXIT_FINAL_EPOCHS
                elif _usage.is_full_train_baseline:
                    _expected_final = int(_usage.full_train_epochs)
        if _final_epochs != _expected_final:
            raise ValueError(
                f"validation-only-sealed preset requires final_epochs={_expected_final}, got {_final_epochs!r}"
            )
    if is_runtime_budget_preset(preset_id):
        budget = _config_value(config, "fidelity_budget", None)
        if budget is None:
            raise ValueError("runtime-budget presets require the fidelity_budget configuration domain")
        emax = _runtime_budget_emax(budget)
    else:
        emax = None
    verify_strategy_runtime_contract(payload, emax=emax)
    return deepcopy(payload)


def _runtime_budget_emax(budget: Any) -> int:
    return _runtime_budget_usage(budget).emax


def _runtime_budget_usage(budget: Any) -> Any:
    from swiftgnas.runtime.method.fidelity_budget import FidelityBudgetConfigV1

    if isinstance(budget, FidelityBudgetConfigV1):
        return budget
    if isinstance(budget, Mapping):
        return FidelityBudgetConfigV1.from_mapping(budget)
    raise ValueError("fidelity_budget must be a mapping or a parsed FidelityBudgetConfigV1")


STAGED_EXIT_FINAL_EPOCHS: Final = 50
__all__ = [
    "ADAPTIVE_TUNING_PRESET_ID",
    "ADAPTIVE_TUNING_WEIGHTED_PRESET_ID",
    "CONFIG_FIELD_BY_PATH",
    "DIRECT3_STRATEGY_REGISTRY_VERSION_V2",
    "RUNTIME_BUDGET_PROTOTYPE_PRESET_ID",
    "RUNTIME_BUDGET_PAPER_RUNTIME_PROFILE",
    "RUNTIME_BUDGET_STRATEGY_REGISTRY_VERSION_V2",
    "RUNTIME_BUDGET_BANK16_PRESET_ID",
    "RUNTIME_BUDGET_BANK16_STRATEGY_REGISTRY_VERSION_V2",
    "RUNTIME_BUDGET_SEEDED_CATALOG_PRESET_ID",
    "RUNTIME_BUDGET_SEEDED_CATALOG_STRATEGY_REGISTRY_VERSION_V2",
    "RUNTIME_BUDGET_SEEDED_CATALOG_BANK_SOURCE",
    "RUNTIME_BUDGET_COMMON16_PRESET_ID",
    "RUNTIME_BUDGET_COMMON36_PRESET_ID",
    "RUNTIME_BUDGET_COMMON144_PRESET_ID",
    "RUNTIME_BUDGET_COMMON400_PRESET_ID",
    "RUNTIME_BUDGET_PER_HEAD_PRESET_ID",
    "RUNTIME_BUDGET_PER_HEAD_BANK_SOURCE",
    "RUNTIME_BUDGET_PER_HEAD_STRATEGY_REGISTRY_VERSION_V2",
    "RUNTIME_BUDGET_BANK24_PRESET_ID",
    "RUNTIME_BUDGET_BANK24_BANK_SOURCE",
    "RUNTIME_BUDGET_FULL_AXES_INDEPENDENT_PRESET_ID",
    "RUNTIME_BUDGET_FULL_AXES_INDEPENDENT_BANK_SOURCE",
    "RUNTIME_BUDGET_COMMON16_STRATEGY_REGISTRY_VERSION_V2",
    "RUNTIME_BUDGET_COMMON16_BANK_SOURCE",
    "RUNTIME_BUDGET_BANK16_BANK_SOURCE",
    "RUNTIME_BUDGET_PRESET_IDS",
    "RUNTIME_CALIBRATED_FROZEN_V1",
    "WEIGHTED_EXECUTABLE_PRESET_IDS",
    "is_runtime_budget_preset",
    "FIXED_ONLY_DIRECT3_WEIGHTED_PRESET_ID",
    "FIXED_ONLY_PRESET_ID",
    "FIXED_ONLY_WEIGHTED_PRESET_ID",
    "STRATEGY_PRESET_SCHEMA",
    "STRATEGY_PRESET_SCHEMA_VERSION",
    "STRATEGY_RECEIPT_SCHEMA",
    "STRATEGY_REGISTRY_VERSION",
    "STRATEGY_PRESET_SCHEMA_VERSION_V2",
    "STRATEGY_PRESET_SCHEMA_V2",
    "STRATEGY_RECEIPT_SCHEMA_V2",
    "STRATEGY_REGISTRY_VERSION_V2",
    "STRATEGY_STATUS_EXECUTABLE_NONFORMAL",
    "StrategyPresetV2",
    "apply_strategy_preset",
    "config_values_from_strategy_payload",
    "effective_strategy_payload_from_config",
    "get_strategy_preset",
    "list_weighted_strategy_presets",
    "prefix_control_strategy_identity",
    "resolve_strategy_preset",
    "verify_strategy_receipt",
    "verify_strategy_runtime_contract",
    "verify_b5d_runtime_contract",
]
