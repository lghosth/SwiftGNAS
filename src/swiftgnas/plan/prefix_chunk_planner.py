from __future__ import annotations
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

CHUNK_TASK_SCHEMA_VERSION = 1
CHUNK_PLACEMENT_SCHEMA_VERSION = 1
OWNER_TOKEN_SCHEMA_VERSION = 1
WEIGHTED_PLACEMENT_SCHEMA_VERSION = 2
PLACEMENT_COST_SOURCE_SCHEMA = "PlacementCostSourceV1"
WEIGHTED_COST_CONTRACT_SCHEMA = "WeightedPlacementCostContractV2"
WEIGHTED_CHUNK_COST_SCHEMA = "WeightedChunkCostV2"
WEIGHTED_PLACEMENT_PLAN_SCHEMA = "WeightedPlacementPlanV2"
WEIGHTED_PLANNER_ID = "weighted_lpt_v2"
BASELINE_PLACEMENT_POLICY_WEIGHTED = "weighted_cost_v2"
BASELINE_PLACEMENT_POLICY_COUNT = "candidate_count_v1"
BASELINE_PLACEMENT_POLICY_FULL_TRAIN_EQUAL_COUNT = "full_train_equal_count_v1"
BASELINE_PLACEMENT_POLICIES = frozenset(
    {
        BASELINE_PLACEMENT_POLICY_WEIGHTED,
        BASELINE_PLACEMENT_POLICY_COUNT,
        BASELINE_PLACEMENT_POLICY_FULL_TRAIN_EQUAL_COUNT,
    }
)
RUNTIME_BUDGET_CONTINUATION_SOURCE = "fidelity_budget.emax_upper_bound_v1"
IDLE_REASON_NO_ASSIGNABLE_CHUNK = "no_assignable_chunk"
_SHA256_RE = re.compile("[0-9a-f]{64}")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return value


def _non_negative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _non_empty_string(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _sha256(name: str, value: Any) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
    return value


def _v2_digest(value: Any) -> str:
    from swiftgnas.evidence.prefix_policy_artifacts import digest_json

    return digest_json(value)


def _positive_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite strictly positive number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite strictly positive number")
    return result


def _non_negative_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return result


def _float_hex(name: str, value: Any, *, positive: bool = False) -> str:
    number = _positive_float(name, value) if positive else _non_negative_float(name, value)
    return number.hex().lower()


def _exact_keys(payload: Mapping[str, Any], expected: set[str], *, scope: str) -> None:
    if set(payload) != expected:
        raise ValueError(f"{scope} is incomplete or contains unknown fields")


def _parse_float_hex(name: str, value: Any, *, positive: bool = False) -> float:
    if not isinstance(value, str) or not value or value != value.lower():
        raise ValueError(f"{name} must be a lowercase float.hex string")
    try:
        number = float.fromhex(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a lowercase float.hex string") from exc
    normalized = _float_hex(name, number, positive=positive)
    if normalized != value:
        raise ValueError(f"{name} must round-trip through float.hex exactly")
    return number


@dataclass(frozen=True, slots=True)
class ChunkTaskV1:
    schema_version: int
    round_id: int
    attempt_id: str
    phase: str
    logical_action_digest: str
    prefix_fingerprint: str
    chunk_ordinal: int
    chunk_count: int
    ordered_proposal_ids: tuple[str, ...]
    membership_digest: str
    candidate_count: int
    parent_prefix_candidate_count: int

    def __post_init__(self) -> None:
        _positive_int("schema_version", self.schema_version)
        if self.schema_version != CHUNK_TASK_SCHEMA_VERSION:
            raise ValueError("unsupported chunk task schema version")
        _non_negative_int("round_id", self.round_id)
        _non_empty_string("attempt_id", self.attempt_id)
        _non_empty_string("phase", self.phase)
        _non_empty_string("prefix_fingerprint", self.prefix_fingerprint)
        _sha256("logical_action_digest", self.logical_action_digest)
        _positive_int("chunk_count", self.chunk_count)
        _non_negative_int("chunk_ordinal", self.chunk_ordinal)
        if not 0 <= self.chunk_ordinal < self.chunk_count:
            raise ValueError("chunk_ordinal must be within chunk_count")
        object.__setattr__(self, "ordered_proposal_ids", tuple(self.ordered_proposal_ids))
        if not self.ordered_proposal_ids or any(
            (not isinstance(item, str) or not item for item in self.ordered_proposal_ids)
        ):
            raise ValueError("chunk membership requires non-empty proposal IDs")
        if len(set(self.ordered_proposal_ids)) != len(self.ordered_proposal_ids):
            raise ValueError("chunk membership cannot contain duplicate proposal IDs")
        _positive_int("candidate_count", self.candidate_count)
        if self.candidate_count != len(self.ordered_proposal_ids):
            raise ValueError("candidate_count must match ordered proposal membership")
        _positive_int("parent_prefix_candidate_count", self.parent_prefix_candidate_count)
        if self.candidate_count > self.parent_prefix_candidate_count:
            raise ValueError("chunk candidate count exceeds parent prefix count")
        expected = _digest(self.membership_payload())
        _sha256("membership_digest", self.membership_digest)
        if self.membership_digest != expected:
            raise ValueError("chunk membership digest mismatch")

    def membership_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "round_id": self.round_id,
            "attempt_id": self.attempt_id,
            "phase": self.phase,
            "logical_action_digest": self.logical_action_digest,
            "prefix_fingerprint": self.prefix_fingerprint,
            "chunk_ordinal": self.chunk_ordinal,
            "chunk_count": self.chunk_count,
            "ordered_proposal_ids": list(self.ordered_proposal_ids),
            "candidate_count": self.candidate_count,
            "parent_prefix_candidate_count": self.parent_prefix_candidate_count,
        }

    @property
    def task_digest(self) -> str:
        return _digest({**self.membership_payload(), "membership_digest": self.membership_digest})

    def to_dict(self) -> dict[str, Any]:
        return {**self.membership_payload(), "membership_digest": self.membership_digest}


@dataclass(frozen=True, slots=True)
class ChunkPlacementV1:
    schema_version: int
    task_digest: str
    worker_count: int
    assigned_worker_id: int
    assignment_order: int
    placement_digest: str

    def __post_init__(self) -> None:
        _positive_int("schema_version", self.schema_version)
        if self.schema_version != CHUNK_PLACEMENT_SCHEMA_VERSION:
            raise ValueError("unsupported chunk placement schema version")
        _positive_int("worker_count", self.worker_count)
        _non_negative_int("assigned_worker_id", self.assigned_worker_id)
        if not 0 <= self.assigned_worker_id < self.worker_count:
            raise ValueError("assigned_worker_id must be within worker_count")
        _non_negative_int("assignment_order", self.assignment_order)
        _sha256("task_digest", self.task_digest)
        _sha256("placement_digest", self.placement_digest)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task_digest": self.task_digest,
            "worker_count": self.worker_count,
            "assigned_worker_id": self.assigned_worker_id,
            "assignment_order": self.assignment_order,
            "placement_digest": self.placement_digest,
        }


@dataclass(frozen=True, slots=True)
class CandidateOwnerTokenV1:
    round_id: int
    attempt_id: str
    proposal_id: str
    worker_id: int
    placement_digest: str

    def __post_init__(self) -> None:
        _non_negative_int("round_id", self.round_id)
        _non_empty_string("attempt_id", self.attempt_id)
        _non_empty_string("proposal_id", self.proposal_id)
        _non_negative_int("worker_id", self.worker_id)
        _sha256("placement_digest", self.placement_digest)

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "attempt_id": self.attempt_id,
            "proposal_id": self.proposal_id,
            "worker_id": self.worker_id,
            "placement_digest": self.placement_digest,
        }


@dataclass(frozen=True, slots=True)
class PlacementCostSourceV1:
    schema: str
    channel_schema: str
    proposal_id: str
    prefix_fingerprint: str
    structure_digest: str
    action_digest: str
    model_seed: int
    data_seed: int
    candidate_estimator: str
    estimator_context_digest: str
    candidate_total_seconds_hex: str
    source_digest: str

    def __post_init__(self) -> None:
        if self.schema != PLACEMENT_COST_SOURCE_SCHEMA:
            raise ValueError("unsupported placement cost source schema")
        if self.channel_schema != "placement_cost_estimate_v1":
            raise ValueError("unsupported placement cost channel schema")
        _non_empty_string("proposal_id", self.proposal_id)
        _non_empty_string("prefix_fingerprint", self.prefix_fingerprint)
        _sha256("structure_digest", self.structure_digest)
        _sha256("action_digest", self.action_digest)
        _non_negative_int("model_seed", self.model_seed)
        _non_negative_int("data_seed", self.data_seed)
        if self.candidate_estimator != "candidate_total_seconds_identity_v1":
            raise ValueError("unsupported placement candidate estimator")
        _sha256("estimator_context_digest", self.estimator_context_digest)
        _parse_float_hex("candidate_total_seconds_hex", self.candidate_total_seconds_hex, positive=True)
        _sha256("source_digest", self.source_digest)
        if self.source_digest != _v2_digest(self.digest_payload()):
            raise ValueError("placement cost source digest mismatch")

    @property
    def candidate_total_seconds(self) -> float:
        return _parse_float_hex("candidate_total_seconds_hex", self.candidate_total_seconds_hex, positive=True)

    def digest_payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "channel_schema": self.channel_schema,
            "proposal_id": self.proposal_id,
            "prefix_fingerprint": self.prefix_fingerprint,
            "structure_digest": self.structure_digest,
            "action_digest": self.action_digest,
            "model_seed": self.model_seed,
            "data_seed": self.data_seed,
            "candidate_estimator": self.candidate_estimator,
            "estimator_context_digest": self.estimator_context_digest,
            "candidate_total_seconds_hex": self.candidate_total_seconds_hex,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.digest_payload(), "source_digest": self.source_digest}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PlacementCostSourceV1:
        values = dict(payload)
        _exact_keys(values, set(cls.__dataclass_fields__), scope="placement cost source")
        return cls(**values)


@dataclass(frozen=True, slots=True)
class WeightedPlacementCostContractV2:
    schema: str
    schema_version: int
    placement_cost_channel_schema: str
    candidate_estimator: str
    reference_estimator: str
    reference_anchor_rule: str
    reference_epochs: int
    phase_a_epochs: int
    continuation_epochs: int
    expected_continuation_source: str
    expected_continuation_ratio_hex: str
    weights_hex: Mapping[str, str]
    task_order_id: str
    worker_selection_id: str
    replica_transfer_contract: str
    candidate_state_transfer_contract: str
    estimator_contract_digest: str
    weight_contract_digest: str
    expected_continuation_contract_digest: str
    contract_digest: str
    baseline_placement_policy: str = BASELINE_PLACEMENT_POLICY_WEIGHTED
    noise_cv_hex: str | None = None
    noise_seed: int | None = None

    def __post_init__(self) -> None:
        if self.schema != WEIGHTED_COST_CONTRACT_SCHEMA or self.schema_version != WEIGHTED_PLACEMENT_SCHEMA_VERSION:
            raise ValueError("unsupported weighted placement cost contract schema")
        if self.placement_cost_channel_schema != "placement_cost_estimate_v1":
            raise ValueError("unsupported weighted placement cost channel")
        if self.candidate_estimator != "candidate_total_seconds_identity_v1":
            raise ValueError("unsupported weighted placement candidate estimator")
        if self.reference_estimator != "canonical_anchor_candidate_total_seconds_v1":
            raise ValueError("unsupported weighted placement reference estimator")
        if self.reference_anchor_rule != "candidate_conditioned_exact_v1":
            raise ValueError("unsupported weighted placement reference anchor rule")
        _positive_int("reference_epochs", self.reference_epochs)
        _positive_int("phase_a_epochs", self.phase_a_epochs)
        if self.expected_continuation_source == RUNTIME_BUDGET_CONTINUATION_SOURCE:
            _non_negative_int("continuation_epochs", self.continuation_epochs)
            if self.phase_a_epochs != 1:
                raise ValueError("runtime budget placement requires phase_a_epochs=1")
            ratio = _parse_float_hex(
                "expected_continuation_ratio_hex", self.expected_continuation_ratio_hex, positive=True
            )
            if ratio != 1.0:
                raise ValueError("runtime budget placement upper-bound ratio must be exactly one")
        elif self.expected_continuation_source == "preset.c3.downsample_target.ratio_v1":
            _positive_int("continuation_epochs", self.continuation_epochs)
            ratio = _parse_float_hex(
                "expected_continuation_ratio_hex", self.expected_continuation_ratio_hex, positive=True
            )
            if ratio >= 1.0:
                raise ValueError("expected continuation ratio must be less than one")
        else:
            raise ValueError("unsupported expected continuation source")
        weights = dict(self.weights_hex)
        expected_weight_names = {"reference_materialization", "phase_a_candidate", "expected_continuation"}
        if set(weights) != expected_weight_names:
            raise ValueError("weighted placement weights are incomplete or contain unknown fields")
        for name in sorted(weights):
            _parse_float_hex(f"weights_hex.{name}", weights[name], positive=True)
        object.__setattr__(self, "weights_hex", weights)
        if self.task_order_id != "weighted_total_desc_prefix_chunk_task_digest_v1":
            raise ValueError("unsupported weighted placement task order")
        if self.worker_selection_id != "predicted_finish_then_ready_then_worker_id_v1":
            raise ValueError("unsupported weighted placement worker selection")
        if self.replica_transfer_contract != "telemetry_only_v1":
            raise ValueError("unsupported weighted placement replica transfer contract")
        if self.candidate_state_transfer_contract != "forbidden_v1":
            raise ValueError("unsupported weighted placement candidate-state transfer contract")
        from swiftgnas.plan.placement_noise import noise_contract

        noise_contract(
            None if self.noise_cv_hex is None else _parse_float_hex("noise_cv_hex", self.noise_cv_hex), self.noise_seed
        )
        if self.noise_cv_hex is not None and (
            self.baseline_placement_policy != BASELINE_PLACEMENT_POLICY_WEIGHTED
            or self.expected_continuation_source != RUNTIME_BUDGET_CONTINUATION_SOURCE
        ):
            raise ValueError("placement noise requires a weighted runtime-budget contract")
        if self.baseline_placement_policy not in BASELINE_PLACEMENT_POLICIES:
            raise ValueError("unsupported baseline placement policy")
        if self.baseline_placement_policy == BASELINE_PLACEMENT_POLICY_COUNT:
            if self.expected_continuation_source != RUNTIME_BUDGET_CONTINUATION_SOURCE:
                raise ValueError("candidate_count_v1 baseline placement requires the runtime-budget contract")
            if self.weight("phase_a_candidate") != 1.0:
                raise ValueError("candidate_count_v1 baseline placement requires a unit phase-a candidate weight")
        if self.baseline_placement_policy == BASELINE_PLACEMENT_POLICY_FULL_TRAIN_EQUAL_COUNT:
            if self.expected_continuation_source != RUNTIME_BUDGET_CONTINUATION_SOURCE:
                raise ValueError("full_train_equal_count_v1 baseline placement requires the runtime-budget contract")
            if any(
                (
                    self.weight(name) != 1.0
                    for name in ("reference_materialization", "phase_a_candidate", "expected_continuation")
                )
            ):
                raise ValueError("full_train_equal_count_v1 baseline placement requires unit placement weights")
        for name in (
            "estimator_contract_digest",
            "weight_contract_digest",
            "expected_continuation_contract_digest",
            "contract_digest",
        ):
            _sha256(name, getattr(self, name))
        if self.estimator_contract_digest != _v2_digest(self.estimator_contract_payload()):
            raise ValueError("weighted placement estimator contract digest mismatch")
        if self.weight_contract_digest != _v2_digest(self.weight_contract_payload()):
            raise ValueError("weighted placement weight contract digest mismatch")
        if self.expected_continuation_contract_digest != _v2_digest(self.expected_continuation_payload()):
            raise ValueError("expected continuation contract digest mismatch")
        if self.contract_digest != _v2_digest(self.contract_digest_payload()):
            raise ValueError("weighted placement cost contract digest mismatch")

    @property
    def expected_continuation_ratio(self) -> float:
        return _parse_float_hex("expected_continuation_ratio_hex", self.expected_continuation_ratio_hex, positive=True)

    def weight(self, name: str) -> float:
        return _parse_float_hex(f"weights_hex.{name}", self.weights_hex[name], positive=True)

    def estimator_contract_payload(self) -> dict[str, Any]:
        return {
            "schema": "WeightedPlacementEstimatorContractV1",
            "placement_cost_channel_schema": self.placement_cost_channel_schema,
            "candidate_estimator": self.candidate_estimator,
            "reference_estimator": self.reference_estimator,
            "reference_anchor_rule": self.reference_anchor_rule,
            "reference_epochs": self.reference_epochs,
            "phase_a_epochs": self.phase_a_epochs,
            "replica_transfer_contract": self.replica_transfer_contract,
            "candidate_state_transfer_contract": self.candidate_state_transfer_contract,
        }

    def weight_contract_payload(self) -> dict[str, Any]:
        from swiftgnas.plan.placement_noise import noise_contract

        noise = noise_contract(None if self.noise_cv_hex is None else float.fromhex(self.noise_cv_hex), self.noise_seed)
        return {
            **({"placement_noise": noise} if noise is not None else {}),
            "schema": "WeightedPlacementWeightContractV1",
            "reference_materialization_weight_hex": self.weights_hex["reference_materialization"],
            "phase_a_candidate_weight_hex": self.weights_hex["phase_a_candidate"],
            "expected_continuation_weight_hex": self.weights_hex["expected_continuation"],
        }

    def expected_continuation_payload(self) -> dict[str, Any]:
        return {
            "schema": "ExpectedContinuationEstimateContractV1",
            "continuation_epochs": self.continuation_epochs,
            "expected_continuation_source": self.expected_continuation_source,
            "expected_continuation_ratio_hex": self.expected_continuation_ratio_hex,
        }

    def contract_digest_payload(self) -> dict[str, Any]:
        payload = {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "estimator_contract_digest": self.estimator_contract_digest,
            "weight_contract_digest": self.weight_contract_digest,
            "expected_continuation_contract_digest": self.expected_continuation_contract_digest,
            "task_order_id": self.task_order_id,
            "worker_selection_id": self.worker_selection_id,
        }
        if self.baseline_placement_policy != BASELINE_PLACEMENT_POLICY_WEIGHTED:
            payload["baseline_placement_policy"] = self.baseline_placement_policy
        return payload

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "placement_cost_channel_schema": self.placement_cost_channel_schema,
            "candidate_estimator": self.candidate_estimator,
            "reference_estimator": self.reference_estimator,
            "reference_anchor_rule": self.reference_anchor_rule,
            "reference_epochs": self.reference_epochs,
            "phase_a_epochs": self.phase_a_epochs,
            "continuation_epochs": self.continuation_epochs,
            "expected_continuation_source": self.expected_continuation_source,
            "expected_continuation_ratio_hex": self.expected_continuation_ratio_hex,
            "weights_hex": dict(self.weights_hex),
            "task_order_id": self.task_order_id,
            "worker_selection_id": self.worker_selection_id,
            "replica_transfer_contract": self.replica_transfer_contract,
            "candidate_state_transfer_contract": self.candidate_state_transfer_contract,
            "estimator_contract_digest": self.estimator_contract_digest,
            "weight_contract_digest": self.weight_contract_digest,
            "expected_continuation_contract_digest": self.expected_continuation_contract_digest,
            "contract_digest": self.contract_digest,
            **(
                {"noise_cv_hex": self.noise_cv_hex, "noise_seed": self.noise_seed}
                if self.noise_cv_hex is not None
                else {}
            ),
        }
        if self.baseline_placement_policy != BASELINE_PLACEMENT_POLICY_WEIGHTED:
            payload["baseline_placement_policy"] = self.baseline_placement_policy
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> WeightedPlacementCostContractV2:
        values = dict(payload)
        values.setdefault("baseline_placement_policy", BASELINE_PLACEMENT_POLICY_WEIGHTED)
        values.setdefault("noise_cv_hex", None)
        values.setdefault("noise_seed", None)
        _exact_keys(values, set(cls.__dataclass_fields__), scope="weighted placement cost contract")
        return cls(**values)


@dataclass(frozen=True, slots=True)
class WeightedChunkCostV2:
    schema: str
    schema_version: int
    task_digest: str
    ordered_proposal_ids: tuple[str, ...]
    source_vector_digest: str
    reference_materialization_estimate_hex: str
    phase_a_candidate_estimate_hex: str
    expected_continuation_estimate_hex: str
    weighted_total_hex: str
    cost_digest: str
    noise_factor_hex: str | None = None
    noise_group_key: str | None = None

    def __post_init__(self) -> None:
        if self.schema != WEIGHTED_CHUNK_COST_SCHEMA or self.schema_version != WEIGHTED_PLACEMENT_SCHEMA_VERSION:
            raise ValueError("unsupported weighted chunk cost schema")
        _sha256("task_digest", self.task_digest)
        object.__setattr__(self, "ordered_proposal_ids", tuple(self.ordered_proposal_ids))
        if not self.ordered_proposal_ids or len(set(self.ordered_proposal_ids)) != len(self.ordered_proposal_ids):
            raise ValueError("weighted chunk cost requires unique proposal membership")
        _sha256("source_vector_digest", self.source_vector_digest)
        _parse_float_hex("reference_materialization_estimate_hex", self.reference_materialization_estimate_hex)
        _parse_float_hex("phase_a_candidate_estimate_hex", self.phase_a_candidate_estimate_hex, positive=True)
        _parse_float_hex("expected_continuation_estimate_hex", self.expected_continuation_estimate_hex)
        _parse_float_hex("weighted_total_hex", self.weighted_total_hex, positive=True)
        _sha256("cost_digest", self.cost_digest)
        if self.noise_factor_hex is not None:
            _parse_float_hex("noise_factor_hex", self.noise_factor_hex, positive=True)
            _sha256("noise_group_key", self.noise_group_key)
        elif self.noise_group_key is not None:
            raise ValueError("noise group key without a factor")

    @property
    def weighted_total(self) -> float:
        return _parse_float_hex("weighted_total_hex", self.weighted_total_hex, positive=True)

    def digest_payload(self, *, contract_digest: str) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "task_digest": self.task_digest,
            "ordered_proposal_ids": list(self.ordered_proposal_ids),
            "source_vector_digest": self.source_vector_digest,
            "reference_materialization_estimate_hex": self.reference_materialization_estimate_hex,
            "phase_a_candidate_estimate_hex": self.phase_a_candidate_estimate_hex,
            "expected_continuation_estimate_hex": self.expected_continuation_estimate_hex,
            "weighted_total_hex": self.weighted_total_hex,
            **(
                {"noise_factor_hex": self.noise_factor_hex, "noise_group_key": self.noise_group_key}
                if self.noise_factor_hex is not None
                else {}
            ),
            "contract_digest": contract_digest,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "task_digest": self.task_digest,
            "ordered_proposal_ids": list(self.ordered_proposal_ids),
            "source_vector_digest": self.source_vector_digest,
            "reference_materialization_estimate_hex": self.reference_materialization_estimate_hex,
            "phase_a_candidate_estimate_hex": self.phase_a_candidate_estimate_hex,
            "expected_continuation_estimate_hex": self.expected_continuation_estimate_hex,
            "weighted_total_hex": self.weighted_total_hex,
            **(
                {"noise_factor_hex": self.noise_factor_hex, "noise_group_key": self.noise_group_key}
                if self.noise_factor_hex is not None
                else {}
            ),
            "cost_digest": self.cost_digest,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> WeightedChunkCostV2:
        values = dict(payload)
        values.setdefault("noise_factor_hex", None)
        values.setdefault("noise_group_key", None)
        _exact_keys(values, set(cls.__dataclass_fields__), scope="weighted chunk cost")
        values["ordered_proposal_ids"] = tuple(values["ordered_proposal_ids"])
        return cls(**values)


@dataclass(frozen=True, slots=True)
class ChunkPlacementV2:
    schema_version: int
    task_digest: str
    task_cost_digest: str
    worker_count: int
    assigned_worker_id: int
    assignment_order: int
    predicted_start_cost_hex: str
    predicted_finish_cost_hex: str
    placement_digest: str

    def __post_init__(self) -> None:
        if self.schema_version != WEIGHTED_PLACEMENT_SCHEMA_VERSION:
            raise ValueError("unsupported weighted chunk placement schema version")
        _sha256("task_digest", self.task_digest)
        _sha256("task_cost_digest", self.task_cost_digest)
        _positive_int("worker_count", self.worker_count)
        _non_negative_int("assigned_worker_id", self.assigned_worker_id)
        if self.assigned_worker_id >= self.worker_count:
            raise ValueError("assigned_worker_id must be within worker_count")
        _non_negative_int("assignment_order", self.assignment_order)
        start = _parse_float_hex("predicted_start_cost_hex", self.predicted_start_cost_hex)
        finish = _parse_float_hex("predicted_finish_cost_hex", self.predicted_finish_cost_hex, positive=True)
        if finish <= start:
            raise ValueError("predicted finish cost must be greater than predicted start cost")
        _sha256("placement_digest", self.placement_digest)

    def assignment_payload(self) -> dict[str, Any]:
        return {
            "task_digest": self.task_digest,
            "task_cost_digest": self.task_cost_digest,
            "assigned_worker_id": self.assigned_worker_id,
            "assignment_order": self.assignment_order,
            "predicted_start_cost_hex": self.predicted_start_cost_hex,
            "predicted_finish_cost_hex": self.predicted_finish_cost_hex,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            **self.assignment_payload(),
            "worker_count": self.worker_count,
            "placement_digest": self.placement_digest,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ChunkPlacementV2:
        values = dict(payload)
        _exact_keys(values, set(cls.__dataclass_fields__), scope="weighted chunk placement")
        return cls(**values)


@dataclass(frozen=True, slots=True)
class WeightedPlacementPlanV2:
    schema: str
    schema_version: int
    planner_id: str
    cost_contract: WeightedPlacementCostContractV2
    proposal_cost_sources: tuple[PlacementCostSourceV1, ...]
    tasks: tuple[ChunkTaskV1, ...]
    task_costs: tuple[WeightedChunkCostV2, ...]
    placements: tuple[ChunkPlacementV2, ...]
    effective_worker_count: int
    idle_worker_reasons: Mapping[int, str]
    cost_vector_digest: str
    placement_contract_digest: str
    runtime_effective_digest: str
    placement_digest: str
    placement_execution_digest: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "proposal_cost_sources", tuple(self.proposal_cost_sources))
        object.__setattr__(self, "tasks", tuple(self.tasks))
        object.__setattr__(self, "task_costs", tuple(self.task_costs))
        object.__setattr__(self, "placements", tuple(self.placements))
        object.__setattr__(self, "idle_worker_reasons", dict(self.idle_worker_reasons))
        self.verify()

    def verify(self, *, expected_prefix_proposals: Mapping[str, Sequence[str]] | None = None) -> None:
        if self.schema != WEIGHTED_PLACEMENT_PLAN_SCHEMA or self.schema_version != WEIGHTED_PLACEMENT_SCHEMA_VERSION:
            raise ValueError("unsupported weighted placement plan schema")
        if self.planner_id != WEIGHTED_PLANNER_ID:
            raise ValueError("unsupported weighted placement planner")
        if type(self.cost_contract) is not WeightedPlacementCostContractV2:
            raise ValueError("weighted placement plan requires an exact cost contract type")
        WeightedPlacementCostContractV2.from_dict(self.cost_contract.to_dict())
        if any((type(item) is not PlacementCostSourceV1 for item in self.proposal_cost_sources)):
            raise ValueError("weighted placement plan contains a malformed source")
        if any((type(item) is not ChunkTaskV1 for item in self.tasks)):
            raise ValueError("weighted placement plan contains a malformed task")
        if any((type(item) is not WeightedChunkCostV2 for item in self.task_costs)):
            raise ValueError("weighted placement plan contains a malformed task cost")
        if any((type(item) is not ChunkPlacementV2 for item in self.placements)):
            raise ValueError("weighted placement plan contains a malformed placement")
        for name in (
            "cost_vector_digest",
            "placement_contract_digest",
            "runtime_effective_digest",
            "placement_digest",
            "placement_execution_digest",
        ):
            _sha256(name, getattr(self, name))
        if len(self.tasks) != len(self.task_costs) or len(self.tasks) != len(self.placements) or (not self.tasks):
            raise ValueError("weighted placement plan requires one cost and placement per task")
        worker_counts = {item.worker_count for item in self.placements}
        if len(worker_counts) != 1:
            raise ValueError("weighted placement plan requires one common worker count")
        expected = _weighted_plan_semantics(
            self.tasks,
            self.proposal_cost_sources,
            cost_contract=self.cost_contract,
            worker_count=next(iter(worker_counts)),
            placement_contract_digest=self.placement_contract_digest,
            runtime_effective_digest=self.runtime_effective_digest,
        )
        observed = {
            "sources": self.proposal_cost_sources,
            "tasks": self.tasks,
            "task_costs": self.task_costs,
            "placements": self.placements,
            "effective_worker_count": self.effective_worker_count,
            "idle_worker_reasons": self.idle_worker_reasons,
            "cost_vector_digest": self.cost_vector_digest,
            "placement_digest": self.placement_digest,
            "placement_execution_digest": self.placement_execution_digest,
        }
        if observed != expected:
            raise ValueError("weighted placement plan semantic recomputation mismatch")
        if expected_prefix_proposals is not None:
            validate_chunk_partition(self.tasks, expected_prefix_proposals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "planner_id": self.planner_id,
            "cost_contract": self.cost_contract.to_dict(),
            "proposal_cost_sources": [item.to_dict() for item in self.proposal_cost_sources],
            "tasks": [item.to_dict() for item in self.tasks],
            "task_costs": [item.to_dict() for item in self.task_costs],
            "placements": [item.to_dict() for item in self.placements],
            "effective_worker_count": self.effective_worker_count,
            "idle_worker_reasons": {str(key): value for key, value in sorted(self.idle_worker_reasons.items())},
            "cost_vector_digest": self.cost_vector_digest,
            "placement_contract_digest": self.placement_contract_digest,
            "runtime_effective_digest": self.runtime_effective_digest,
            "placement_digest": self.placement_digest,
            "placement_execution_digest": self.placement_execution_digest,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> WeightedPlacementPlanV2:
        values = dict(payload)
        _exact_keys(values, set(cls.__dataclass_fields__), scope="weighted placement plan")
        values["cost_contract"] = WeightedPlacementCostContractV2.from_dict(values["cost_contract"])
        values["proposal_cost_sources"] = tuple(
            (PlacementCostSourceV1.from_dict(item) for item in values["proposal_cost_sources"])
        )
        values["tasks"] = tuple((ChunkTaskV1(**dict(item)) for item in values["tasks"]))
        values["task_costs"] = tuple((WeightedChunkCostV2.from_dict(item) for item in values["task_costs"]))
        values["placements"] = tuple((ChunkPlacementV2.from_dict(item) for item in values["placements"]))
        idle = values["idle_worker_reasons"]
        if not isinstance(idle, Mapping):
            raise ValueError("weighted placement idle reasons must be a mapping")
        values["idle_worker_reasons"] = {int(worker_id): reason for worker_id, reason in idle.items()}
        return cls(**values)


def registry_identity_payload(registry: Any) -> dict[str, Any]:
    operators = []
    for op in sorted(registry.operators, key=lambda item: (item.name, tuple(item.supported_domains))):
        params = []
        for name, param in sorted(op.params.items()):
            params.append(
                {
                    "name": name,
                    "source": param.source,
                    "default": param.default,
                    "values": list(param.values),
                    "value_type": param.value_type,
                }
            )
        operators.append(
            {
                "name": op.name,
                "tags": list(op.tags),
                "builtin": op.builtin,
                "supported_domains": list(op.supported_domains),
                "io_signature": op.io_signature,
                "description": op.description,
                "factory_key": op.factory_key,
                "cost_kind": op.cost_kind,
                "cost_formula": op.cost_formula,
                "params": params,
            }
        )
    return {
        "schema_version": registry.schema_version,
        "mode": registry.mode,
        "io_types": {key: registry.io_types[key] for key in sorted(registry.io_types)},
        "operators": operators,
    }


def placement_estimator_context_payload(*, graph_stats: Any, input_dim: int, registry: Any) -> dict[str, Any]:
    from swiftgnas.ir.cost.formulas import COST_FORMULA_REVISION

    if graph_stats is None or registry is None:
        raise ValueError("weighted placement requires graph stats and registry identity")
    dimension = _positive_int("input_dim", input_dim)
    return {
        "schema": "PlacementEstimatorContextV1",
        "strategy": "static_khop",
        "calibration": None,
        "cost_formula_revision": COST_FORMULA_REVISION,
        "input_dim": dimension,
        "graph_stats": {
            "num_nodes": _non_negative_int("graph_stats.num_nodes", getattr(graph_stats, "num_nodes", None)),
            "num_edges": _non_negative_int("graph_stats.num_edges", getattr(graph_stats, "num_edges", None)),
            "num_halo_rows": _non_negative_int(
                "graph_stats.num_halo_rows", getattr(graph_stats, "num_halo_rows", None)
            ),
            "num_local_source_rows": None
            if getattr(graph_stats, "num_local_source_rows", None) is None
            else _non_negative_int("graph_stats.num_local_source_rows", getattr(graph_stats, "num_local_source_rows")),
            "bytes_per_element": _positive_int(
                "graph_stats.bytes_per_element", getattr(graph_stats, "bytes_per_element", None)
            ),
            "row_stats_available": getattr(graph_stats, "row_stats_available", None),
            "edge_source": _non_empty_string("graph_stats.edge_source", getattr(graph_stats, "edge_source", None)),
        },
        "registry_identity": registry_identity_payload(registry),
    }


def _value(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def build_placement_cost_sources(
    proposals: Sequence[Any], *, graph_stats: Any, input_dim: int, registry: Any
) -> tuple[PlacementCostSourceV1, ...]:
    context_digest = _v2_digest(
        placement_estimator_context_payload(graph_stats=graph_stats, input_dim=input_dim, registry=registry)
    )
    result: list[PlacementCostSourceV1] = []
    seen: set[str] = set()
    for proposal in proposals:
        proposal_id = _non_empty_string("proposal_id", _value(proposal, "proposal_id"))
        if proposal_id in seen:
            raise ValueError("weighted placement proposal sources contain duplicates")
        seen.add(proposal_id)
        candidate = _value(proposal, "candidate")
        if candidate is None:
            raise ValueError("weighted placement requires an authenticated candidate estimate")
        prefix = _non_empty_string("prefix_fingerprint", _value(proposal, "runtime_prefix_fingerprint"))
        candidate_prefix = _value(_value(candidate, "prefix"), "fingerprint")
        if candidate_prefix != prefix:
            raise ValueError("weighted placement candidate prefix identity mismatch")
        payload = {
            "schema": PLACEMENT_COST_SOURCE_SCHEMA,
            "channel_schema": "placement_cost_estimate_v1",
            "proposal_id": proposal_id,
            "prefix_fingerprint": prefix,
            "structure_digest": _sha256("structure_digest", _value(proposal, "structure_digest")),
            "action_digest": _sha256("action_digest", _value(proposal, "action_digest")),
            "model_seed": _non_negative_int("model_seed", _value(proposal, "model_seed")),
            "data_seed": _non_negative_int("data_seed", _value(proposal, "data_seed")),
            "candidate_estimator": "candidate_total_seconds_identity_v1",
            "estimator_context_digest": context_digest,
            "candidate_total_seconds_hex": _float_hex(
                "candidate.total_seconds", _value(candidate, "total_seconds"), positive=True
            ),
        }
        result.append(PlacementCostSourceV1(**payload, source_digest=_v2_digest(payload)))
    return tuple(sorted(result, key=lambda item: item.proposal_id))


def build_weighted_cost_contract(
    effective_payload: Mapping[str, Any],
    *,
    emax: int | None = None,
    baseline_placement_policy: str = BASELINE_PLACEMENT_POLICY_WEIGHTED,
    noise_cv: float | None = None,
    noise_seed: int | None = None,
) -> WeightedPlacementCostContractV2:
    from swiftgnas.plan.placement_noise import noise_contract

    noise = noise_contract(noise_cv, noise_seed)
    placement = dict(effective_payload.get("placement", {}))
    if baseline_placement_policy not in BASELINE_PLACEMENT_POLICIES:
        raise ValueError(f"unsupported baseline placement policy {baseline_placement_policy!r}")
    runtime_budget = placement.get("expected_continuation_source") == RUNTIME_BUDGET_CONTINUATION_SOURCE
    expected_static = {
        "planner_id": WEIGHTED_PLANNER_ID,
        "schema_version": WEIGHTED_PLACEMENT_SCHEMA_VERSION,
        "placement_cost_channel_schema": "placement_cost_estimate_v1",
        "candidate_estimator": "candidate_total_seconds_identity_v1",
        "reference_estimator": "canonical_anchor_candidate_total_seconds_v1",
        "reference_anchor_rule": "candidate_conditioned_exact_v1",
        "reference_materialization_epochs_source": "preset.reference.epochs",
        "phase_a_epochs": 1,
        "continuation_epochs": 0 if runtime_budget else 2,
        "expected_continuation_source": RUNTIME_BUDGET_CONTINUATION_SOURCE
        if runtime_budget
        else "preset.c3.downsample_target.ratio_v1",
        "task_order": "weighted_total_desc_prefix_chunk_task_digest_v1",
        "worker_selection": "predicted_finish_then_ready_then_worker_id_v1",
        "replica_transfer": "telemetry_only_v1",
        "candidate_state_transfer": "forbidden_v1",
    }
    observed_static = {name: placement.get(name) for name in expected_static}
    if observed_static != expected_static or set(placement) != {*expected_static, "weights"}:
        raise ValueError("weighted strategy receipt names an unsupported placement contract")
    weights = dict(placement.get("weights", {}))
    if set(weights) != {"reference_materialization", "phase_a_candidate", "expected_continuation"}:
        raise ValueError("weighted strategy placement weights are incomplete or unknown")
    weights_hex = {
        name: _float_hex(f"placement.weights.{name}", weights[name], positive=True) for name in sorted(weights)
    }
    if runtime_budget:
        if isinstance(emax, bool) or not isinstance(emax, int) or emax < 1:
            raise ValueError("runtime budget placement cost contract requires an explicit Emax >= 1")
        ratio_hex = float.hex(1.0)
        continuation_epochs = int(emax) - 1
    else:
        c3_target = effective_payload.get("c3", {}).get("downsample_target", {})
        if c3_target.get("kind") != "ratio":
            raise ValueError("weighted placement requires a verified ratio downsample target")
        ratio_hex = _float_hex("c3.downsample_target.value", c3_target.get("value"), positive=True)
        if float.fromhex(ratio_hex) >= 1.0:
            raise ValueError("weighted placement expected continuation ratio must be less than one")
        continuation_epochs = placement["continuation_epochs"]
    values: dict[str, Any] = {
        "schema": WEIGHTED_COST_CONTRACT_SCHEMA,
        "schema_version": WEIGHTED_PLACEMENT_SCHEMA_VERSION,
        "placement_cost_channel_schema": placement["placement_cost_channel_schema"],
        "candidate_estimator": placement["candidate_estimator"],
        "reference_estimator": placement["reference_estimator"],
        "reference_anchor_rule": placement["reference_anchor_rule"],
        "reference_epochs": _positive_int("reference.epochs", effective_payload.get("reference", {}).get("epochs")),
        "phase_a_epochs": placement["phase_a_epochs"],
        "continuation_epochs": continuation_epochs,
        "expected_continuation_source": placement["expected_continuation_source"],
        "expected_continuation_ratio_hex": ratio_hex,
        "weights_hex": weights_hex,
        "task_order_id": placement["task_order"],
        "worker_selection_id": placement["worker_selection"],
        "replica_transfer_contract": placement["replica_transfer"],
        "candidate_state_transfer_contract": placement["candidate_state_transfer"],
        "baseline_placement_policy": baseline_placement_policy,
        "noise_cv_hex": None if noise is None else noise["cv_hex"],
        "noise_seed": noise_seed,
    }
    estimator_payload = {
        "schema": "WeightedPlacementEstimatorContractV1",
        "placement_cost_channel_schema": values["placement_cost_channel_schema"],
        "candidate_estimator": values["candidate_estimator"],
        "reference_estimator": values["reference_estimator"],
        "reference_anchor_rule": values["reference_anchor_rule"],
        "reference_epochs": values["reference_epochs"],
        "phase_a_epochs": values["phase_a_epochs"],
        "replica_transfer_contract": values["replica_transfer_contract"],
        "candidate_state_transfer_contract": values["candidate_state_transfer_contract"],
    }
    weight_payload = {
        **({"placement_noise": noise} if noise is not None else {}),
        "schema": "WeightedPlacementWeightContractV1",
        "reference_materialization_weight_hex": weights_hex["reference_materialization"],
        "phase_a_candidate_weight_hex": weights_hex["phase_a_candidate"],
        "expected_continuation_weight_hex": weights_hex["expected_continuation"],
    }
    continuation_payload = {
        "schema": "ExpectedContinuationEstimateContractV1",
        "continuation_epochs": values["continuation_epochs"],
        "expected_continuation_source": values["expected_continuation_source"],
        "expected_continuation_ratio_hex": values["expected_continuation_ratio_hex"],
    }
    values.update(
        estimator_contract_digest=_v2_digest(estimator_payload),
        weight_contract_digest=_v2_digest(weight_payload),
        expected_continuation_contract_digest=_v2_digest(continuation_payload),
    )
    contract_digest_payload = {
        "schema": WEIGHTED_COST_CONTRACT_SCHEMA,
        "schema_version": WEIGHTED_PLACEMENT_SCHEMA_VERSION,
        "estimator_contract_digest": values["estimator_contract_digest"],
        "weight_contract_digest": values["weight_contract_digest"],
        "expected_continuation_contract_digest": values["expected_continuation_contract_digest"],
        "task_order_id": values["task_order_id"],
        "worker_selection_id": values["worker_selection_id"],
    }
    if baseline_placement_policy != BASELINE_PLACEMENT_POLICY_WEIGHTED:
        contract_digest_payload["baseline_placement_policy"] = baseline_placement_policy
    values["contract_digest"] = _v2_digest(contract_digest_payload)
    return WeightedPlacementCostContractV2(**values)


def _weighted_plan_semantics(
    tasks: Sequence[ChunkTaskV1],
    sources: Sequence[PlacementCostSourceV1],
    *,
    cost_contract: WeightedPlacementCostContractV2,
    worker_count: int,
    placement_contract_digest: str,
    runtime_effective_digest: str,
) -> dict[str, Any]:
    workers = _positive_int("worker_count", worker_count)
    if type(cost_contract) is not WeightedPlacementCostContractV2:
        raise ValueError("weighted placement requires an exact cost contract type")
    if any((type(task) is not ChunkTaskV1 for task in tasks)):
        raise ValueError("weighted placement contains a malformed logical task")
    if any((type(source) is not PlacementCostSourceV1 for source in sources)):
        raise ValueError("weighted placement contains a malformed source")
    _sha256("placement_contract_digest", placement_contract_digest)
    _sha256("runtime_effective_digest", runtime_effective_digest)
    canonical_sources = tuple(sorted(sources, key=lambda item: item.proposal_id))
    if len(canonical_sources) != len({item.proposal_id for item in canonical_sources}):
        raise ValueError("weighted placement source vector contains duplicate proposal IDs")
    source_by_id = {item.proposal_id: item for item in canonical_sources}
    task_groups: dict[str, list[ChunkTaskV1]] = defaultdict(list)
    for task in tasks:
        task_groups[task.prefix_fingerprint].append(task)
    canonical_membership = {
        prefix: tuple(
            (
                proposal_id
                for task in sorted(prefix_tasks, key=lambda item: item.chunk_ordinal)
                for proposal_id in task.ordered_proposal_ids
            )
        )
        for prefix, prefix_tasks in task_groups.items()
    }
    validate_chunk_partition(tasks, canonical_membership)
    for name in ("round_id", "attempt_id", "phase", "logical_action_digest"):
        if len({getattr(task, name) for task in tasks}) != 1:
            raise ValueError(f"weighted placement tasks disagree on {name}")
    task_ids = [proposal_id for task in tasks for proposal_id in task.ordered_proposal_ids]
    if len(task_ids) != len(set(task_ids)) or set(task_ids) != set(source_by_id):
        raise ValueError("weighted placement task/source coverage is missing, duplicate, or unknown")
    by_prefix: dict[str, list[PlacementCostSourceV1]] = defaultdict(list)
    for source in canonical_sources:
        by_prefix[source.prefix_fingerprint].append(source)
    anchors = {
        prefix: min(
            values, key=lambda item: (item.structure_digest, item.action_digest, item.model_seed, item.data_seed)
        )
        for prefix, values in by_prefix.items()
    }
    cost_by_task: dict[str, WeightedChunkCostV2] = {}
    task_by_digest: dict[str, ChunkTaskV1] = {}
    for task in tasks:
        if task.task_digest in task_by_digest:
            raise ValueError("weighted placement contains duplicate logical tasks")
        task_by_digest[task.task_digest] = task
        task_sources = tuple((source_by_id[proposal_id] for proposal_id in task.ordered_proposal_ids))
        if any((source.prefix_fingerprint != task.prefix_fingerprint for source in task_sources)):
            raise ValueError("weighted placement source prefix differs from task membership")
        source_vector_digest = _v2_digest(
            {
                "schema": "PlacementCostSourceVectorV1",
                "task_digest": task.task_digest,
                "sources": [source.to_dict() for source in task_sources],
            }
        )
        if cost_contract.baseline_placement_policy == BASELINE_PLACEMENT_POLICY_COUNT:
            reference = 0.0
            phase_a = float(task.candidate_count)
            continuation = 0.0
        elif cost_contract.baseline_placement_policy == BASELINE_PLACEMENT_POLICY_FULL_TRAIN_EQUAL_COUNT:
            candidate_sum = math.fsum((source.candidate_total_seconds for source in task_sources))
            reference = 0.0
            phase_a = float(cost_contract.continuation_epochs + 1) * candidate_sum
            continuation = 0.0
        else:
            reference = (
                cost_contract.reference_epochs * anchors[task.prefix_fingerprint].candidate_total_seconds
                if task.chunk_ordinal == 0
                else 0.0
            )
            candidate_sum = math.fsum((source.candidate_total_seconds for source in task_sources))
            phase_a = cost_contract.phase_a_epochs * candidate_sum
            continuation = cost_contract.continuation_epochs * cost_contract.expected_continuation_ratio * candidate_sum
        weighted_total = math.fsum(
            (
                cost_contract.weight("reference_materialization") * reference,
                cost_contract.weight("phase_a_candidate") * phase_a,
                cost_contract.weight("expected_continuation") * continuation,
            )
        )
        factor, group_key = (1.0, None)
        if cost_contract.noise_cv_hex is not None:
            from swiftgnas.plan.placement_noise import group_factor

            factor, group_key = group_factor(task, float.fromhex(cost_contract.noise_cv_hex), cost_contract.noise_seed)
            weighted_total *= factor
        values: dict[str, Any] = {
            **({"noise_factor_hex": factor.hex(), "noise_group_key": group_key} if group_key is not None else {}),
            "schema": WEIGHTED_CHUNK_COST_SCHEMA,
            "schema_version": WEIGHTED_PLACEMENT_SCHEMA_VERSION,
            "task_digest": task.task_digest,
            "ordered_proposal_ids": task.ordered_proposal_ids,
            "source_vector_digest": source_vector_digest,
            "reference_materialization_estimate_hex": _float_hex("reference estimate", reference),
            "phase_a_candidate_estimate_hex": _float_hex("Phase-A estimate", phase_a, positive=True),
            "expected_continuation_estimate_hex": _float_hex("expected continuation estimate", continuation),
            "weighted_total_hex": _float_hex("weighted total", weighted_total, positive=True),
        }
        provisional = WeightedChunkCostV2(**values, cost_digest="0" * 64)
        cost_by_task[task.task_digest] = WeightedChunkCostV2(
            **values, cost_digest=_v2_digest(provisional.digest_payload(contract_digest=cost_contract.contract_digest))
        )
    ordered_tasks = tuple(
        sorted(
            tasks,
            key=lambda task: (
                -cost_by_task[task.task_digest].weighted_total,
                task.prefix_fingerprint,
                task.chunk_ordinal,
                task.task_digest,
            ),
        )
    )
    ordered_costs = tuple((cost_by_task[task.task_digest] for task in ordered_tasks))
    cost_vector_digest = _v2_digest(
        {
            "schema": "WeightedPlacementCostVectorV2",
            "cost_contract_digest": cost_contract.contract_digest,
            "task_costs": [cost.to_dict() for cost in ordered_costs],
        }
    )
    equal_count_quota: int | None = None
    equal_count_assignments: list[int] | None = None
    if cost_contract.baseline_placement_policy == BASELINE_PLACEMENT_POLICY_FULL_TRAIN_EQUAL_COUNT:
        if any((task.candidate_count != 1 for task in ordered_tasks)):
            raise ValueError("full_train_equal_count_v1 baseline placement requires singleton tasks")
        if len(ordered_tasks) % workers != 0:
            raise ValueError(
                "full_train_equal_count_v1 baseline placement requires a task count divisible by the worker count"
            )
        equal_count_quota = len(ordered_tasks) // workers
        equal_count_assignments = [0] * workers
    ready = [0.0] * workers
    raw: list[dict[str, Any]] = []
    for assignment_order, (task, cost) in enumerate(zip(ordered_tasks, ordered_costs, strict=True)):
        if equal_count_quota is None:
            eligible: Sequence[int] = range(workers)
        else:
            assert equal_count_assignments is not None
            eligible = [
                worker_id for worker_id in range(workers) if equal_count_assignments[worker_id] < equal_count_quota
            ]
            if not eligible:
                raise ValueError("full_train_equal_count_v1 baseline placement has no worker below its quota")
        worker = min(
            eligible,
            key=lambda worker_id: (math.fsum((ready[worker_id], cost.weighted_total)), ready[worker_id], worker_id),
        )
        if equal_count_assignments is not None:
            equal_count_assignments[worker] += 1
        start = ready[worker]
        finish = math.fsum((start, cost.weighted_total))
        raw.append(
            {
                "task_digest": task.task_digest,
                "task_cost_digest": cost.cost_digest,
                "worker_count": workers,
                "assigned_worker_id": worker,
                "assignment_order": assignment_order,
                "predicted_start_cost_hex": _float_hex("predicted start", start),
                "predicted_finish_cost_hex": _float_hex("predicted finish", finish, positive=True),
            }
        )
        ready[worker] = finish
    if equal_count_quota is not None:
        assert equal_count_assignments is not None
        if any((count != equal_count_quota for count in equal_count_assignments)):
            raise ValueError("full_train_equal_count_v1 baseline placement produced an unequal per-worker assignment")
    placement_digest = _v2_digest(
        {
            "schema": WEIGHTED_PLACEMENT_PLAN_SCHEMA,
            "schema_version": WEIGHTED_PLACEMENT_SCHEMA_VERSION,
            "planner_id": WEIGHTED_PLANNER_ID,
            "placement_cost_channel_schema": cost_contract.placement_cost_channel_schema,
            "estimator_contract_digest": cost_contract.estimator_contract_digest,
            "weight_contract_digest": cost_contract.weight_contract_digest,
            "expected_continuation_contract_digest": cost_contract.expected_continuation_contract_digest,
            "task_order_id": cost_contract.task_order_id,
            "worker_selection_id": cost_contract.worker_selection_id,
            "worker_count": workers,
            "cost_vector_digest": cost_vector_digest,
            "ordered_assignments": [
                {key: value for key, value in item.items() if key != "worker_count"} for item in raw
            ],
        }
    )
    placements = tuple(
        (
            ChunkPlacementV2(
                schema_version=WEIGHTED_PLACEMENT_SCHEMA_VERSION, **item, placement_digest=placement_digest
            )
            for item in raw
        )
    )
    active = {item.assigned_worker_id for item in placements}
    execution_digest = _v2_digest(
        {
            "schema": "PlacementExecutionDigestV1",
            "runtime_effective_digest": runtime_effective_digest,
            "placement_contract_digest": placement_contract_digest,
            "cost_vector_digest": cost_vector_digest,
            "worker_count": workers,
            "placement_digest": placement_digest,
        }
    )
    return {
        "sources": canonical_sources,
        "tasks": ordered_tasks,
        "task_costs": ordered_costs,
        "placements": placements,
        "effective_worker_count": len(active),
        "idle_worker_reasons": {
            worker_id: IDLE_REASON_NO_ASSIGNABLE_CHUNK for worker_id in range(workers) if worker_id not in active
        },
        "cost_vector_digest": cost_vector_digest,
        "placement_digest": placement_digest,
        "placement_execution_digest": execution_digest,
    }


def place_chunk_tasks_weighted(
    tasks: Sequence[ChunkTaskV1],
    *,
    proposal_cost_sources: Sequence[PlacementCostSourceV1],
    cost_contract: WeightedPlacementCostContractV2,
    worker_count: int,
    placement_contract_digest: str,
    runtime_effective_digest: str,
) -> WeightedPlacementPlanV2:
    expected = _weighted_plan_semantics(
        tasks,
        proposal_cost_sources,
        cost_contract=cost_contract,
        worker_count=worker_count,
        placement_contract_digest=placement_contract_digest,
        runtime_effective_digest=runtime_effective_digest,
    )
    return WeightedPlacementPlanV2(
        schema=WEIGHTED_PLACEMENT_PLAN_SCHEMA,
        schema_version=WEIGHTED_PLACEMENT_SCHEMA_VERSION,
        planner_id=WEIGHTED_PLANNER_ID,
        cost_contract=cost_contract,
        proposal_cost_sources=expected["sources"],
        tasks=expected["tasks"],
        task_costs=expected["task_costs"],
        placements=expected["placements"],
        effective_worker_count=expected["effective_worker_count"],
        idle_worker_reasons=expected["idle_worker_reasons"],
        cost_vector_digest=expected["cost_vector_digest"],
        placement_contract_digest=placement_contract_digest,
        runtime_effective_digest=runtime_effective_digest,
        placement_digest=expected["placement_digest"],
        placement_execution_digest=expected["placement_execution_digest"],
    )


def verify_placement_plan_for_dispatch(
    plan: Any,
    *,
    proposals: Sequence[Any],
    attempt_id: str,
    expected_schema_version: int,
    expected_estimator_context_digest: str | None = None,
    expected_placement_contract_digest: str | None = None,
    expected_runtime_effective_digest: str | None = None,
    expected_cost_contract_digest: str | None = None,
) -> None:
    if expected_schema_version != WEIGHTED_PLACEMENT_SCHEMA_VERSION:
        raise ValueError("unsupported expected placement schema version")
    if type(plan) is not WeightedPlacementPlanV2:
        raise ValueError("dispatch requires an exact WeightedPlacementPlanV2")
    proposal_rows: list[tuple[int, str, str]] = []
    for proposal in proposals:
        proposal_id = _non_empty_string("proposal_id", _value(proposal, "proposal_id"))
        planned_slot = _non_negative_int("planned_slot", _value(proposal, "planned_slot"))
        prefix = _non_empty_string("runtime_prefix_fingerprint", _value(proposal, "runtime_prefix_fingerprint"))
        proposal_rows.append((planned_slot, proposal_id, prefix))
    if len({item[0] for item in proposal_rows}) != len(proposal_rows):
        raise ValueError("weighted dispatch planned slots must be unique")
    expected_prefix_proposals: dict[str, list[str]] = defaultdict(list)
    for _, proposal_id, prefix in sorted(proposal_rows):
        expected_prefix_proposals[prefix].append(proposal_id)
    plan.verify(expected_prefix_proposals=expected_prefix_proposals)
    if expected_estimator_context_digest is None:
        raise ValueError("weighted dispatch requires the authenticated estimator context digest")
    _sha256("expected_estimator_context_digest", expected_estimator_context_digest)
    if {item.estimator_context_digest for item in plan.proposal_cost_sources} != {expected_estimator_context_digest}:
        raise ValueError("weighted dispatch estimator context digest mismatch")
    if (
        expected_placement_contract_digest is None
        or expected_runtime_effective_digest is None
        or expected_cost_contract_digest is None
    ):
        raise ValueError("weighted dispatch requires authenticated placement/runtime/cost-contract digests")
    _sha256("expected_placement_contract_digest", expected_placement_contract_digest)
    _sha256("expected_runtime_effective_digest", expected_runtime_effective_digest)
    _sha256("expected_cost_contract_digest", expected_cost_contract_digest)
    if plan.cost_contract.contract_digest != expected_cost_contract_digest:
        raise ValueError("weighted dispatch cost contract digest mismatch")
    if plan.placement_contract_digest != expected_placement_contract_digest:
        raise ValueError("weighted dispatch placement contract digest mismatch")
    if plan.runtime_effective_digest != expected_runtime_effective_digest:
        raise ValueError("weighted dispatch runtime effective digest mismatch")
    sources = {item.proposal_id: item for item in plan.proposal_cost_sources}
    if set(sources) != {_non_empty_string("proposal_id", _value(item, "proposal_id")) for item in proposals}:
        raise ValueError("weighted dispatch proposal/source coverage mismatch")
    for proposal in proposals:
        proposal_id = _value(proposal, "proposal_id")
        source = sources[proposal_id]
        candidate = _value(proposal, "candidate")
        if candidate is None:
            raise ValueError("weighted dispatch proposal lacks its authenticated candidate")
        expected = (
            _value(proposal, "runtime_prefix_fingerprint"),
            _value(proposal, "structure_digest"),
            _value(proposal, "action_digest"),
            _value(proposal, "model_seed"),
            _value(proposal, "data_seed"),
            _float_hex("candidate.total_seconds", _value(candidate, "total_seconds"), positive=True),
        )
        actual = (
            source.prefix_fingerprint,
            source.structure_digest,
            source.action_digest,
            source.model_seed,
            source.data_seed,
            source.candidate_total_seconds_hex,
        )
        if actual != expected:
            raise ValueError("weighted dispatch source differs from the prepared proposal")
    if any((task.attempt_id != attempt_id for task in plan.tasks)):
        raise ValueError("placement task uses a different attempt id")


def placement_runtime_metadata(plan: WeightedPlacementPlanV2) -> dict[str, Any]:
    if type(plan) is not WeightedPlacementPlanV2:
        raise ValueError("placement metadata requires an exact WeightedPlacementPlanV2")
    plan.verify()
    metadata = {
        "plan_schema": plan.schema,
        "plan_schema_version": plan.schema_version,
        "planner_id": plan.planner_id,
        "placement_contract_digest": plan.placement_contract_digest,
        "runtime_effective_digest": plan.runtime_effective_digest,
        "cost_vector_digest": plan.cost_vector_digest,
        "placement_digest": plan.placement_digest,
        "placement_execution_digest": plan.placement_execution_digest,
    }
    if plan.cost_contract.noise_cv_hex is not None:
        metadata["placement_noise_v1"] = {
            "cv_hex": plan.cost_contract.noise_cv_hex,
            "seed": plan.cost_contract.noise_seed,
            "groups": [
                {
                    "task_digest": cost.task_digest,
                    "group_key": cost.noise_group_key,
                    "factor_hex": cost.noise_factor_hex,
                }
                for cost in plan.task_costs
            ],
            "scope": "placement weights only; proposal costs and rewards unchanged",
        }
    if plan.cost_contract.baseline_placement_policy != BASELINE_PLACEMENT_POLICY_WEIGHTED:
        metadata["baseline_placement_policy"] = plan.cost_contract.baseline_placement_policy
    return metadata


def derive_chunk_tasks(
    *,
    round_id: int,
    attempt_id: str,
    phase: str,
    logical_action_digest: str,
    prefix_proposals: Mapping[str, Sequence[str]],
    min_chunk_size: int,
    max_chunk_size: int,
) -> tuple[ChunkTaskV1, ...]:
    min_size = _positive_int("min_chunk_size", min_chunk_size)
    max_size = _positive_int("max_chunk_size", max_chunk_size)
    if min_size > max_size:
        raise ValueError("min_chunk_size must be <= max_chunk_size")
    if not prefix_proposals:
        raise ValueError("prefix_proposals must be non-empty")
    seen: set[str] = set()
    tasks: list[ChunkTaskV1] = []
    for prefix_fingerprint, raw_ids in prefix_proposals.items():
        proposal_ids = tuple(raw_ids)
        if not prefix_fingerprint or not proposal_ids:
            raise ValueError("each prefix requires non-empty ordered proposal membership")
        if any((not item or item in seen for item in proposal_ids)):
            raise ValueError("proposal membership must be globally unique and non-empty")
        seen.update(proposal_ids)
        count = len(proposal_ids)
        chunk_count = math.ceil(count / max_size)
        if count // chunk_count < min_size:
            chunk_count = 1
        q, r = divmod(count, chunk_count)
        offset = 0
        for ordinal in range(chunk_count):
            size = q + int(ordinal < r)
            members = proposal_ids[offset : offset + size]
            offset += size
            payload = {
                "schema_version": CHUNK_TASK_SCHEMA_VERSION,
                "round_id": round_id,
                "attempt_id": attempt_id,
                "phase": phase,
                "logical_action_digest": logical_action_digest,
                "prefix_fingerprint": prefix_fingerprint,
                "chunk_ordinal": ordinal,
                "chunk_count": chunk_count,
                "ordered_proposal_ids": list(members),
                "candidate_count": len(members),
                "parent_prefix_candidate_count": count,
            }
            tasks.append(ChunkTaskV1(**payload, membership_digest=_digest(payload)))
    return tuple(tasks)


def validate_chunk_partition(tasks: Sequence[ChunkTaskV1], prefix_proposals: Mapping[str, Sequence[str]]) -> None:
    by_prefix: dict[str, list[ChunkTaskV1]] = defaultdict(list)
    for task in tasks:
        if not isinstance(task, ChunkTaskV1):
            raise ValueError("chunk partition contains a malformed task")
        by_prefix[task.prefix_fingerprint].append(task)
    if set(by_prefix) != set(prefix_proposals):
        raise ValueError("chunk partition prefix set mismatch")
    all_expected = [item for values in prefix_proposals.values() for item in values]
    all_actual: list[str] = []
    for prefix, expected_raw in prefix_proposals.items():
        expected = tuple(expected_raw)
        ordered = sorted(by_prefix[prefix], key=lambda item: item.chunk_ordinal)
        if tuple((item.chunk_ordinal for item in ordered)) != tuple(range(len(ordered))):
            raise ValueError("chunk ordinals must be contiguous")
        if any((item.chunk_count != len(ordered) for item in ordered)):
            raise ValueError("chunk_count disagrees with partition")
        if any((item.parent_prefix_candidate_count != len(expected) for item in ordered)):
            raise ValueError("parent prefix candidate count mismatch")
        actual = tuple((proposal for item in ordered for proposal in item.ordered_proposal_ids))
        if actual != expected:
            raise ValueError("chunk membership is not the exact ordered parent partition")
        all_actual.extend(actual)
    if Counter(all_actual) != Counter(all_expected) or len(all_actual) != len(set(all_actual)):
        raise ValueError("chunk partition has missing, duplicate, unknown, or cross-prefix proposals")


def expected_owner_claims(plan: WeightedPlacementPlanV2) -> dict[str, dict[str, Any]]:
    claims: dict[str, dict[str, Any]] = {}
    for task, placement in zip(plan.tasks, plan.placements, strict=True):
        for proposal_id in task.ordered_proposal_ids:
            claims[proposal_id] = {
                "round_id": task.round_id,
                "attempt_id": task.attempt_id,
                "proposal_id": proposal_id,
                "assigned_worker_id": placement.assigned_worker_id,
                "placement_digest": placement.placement_digest,
            }
    return claims


def accept_owner_tokens(
    *, outcomes: Sequence[Any], expected_claims: Mapping[str, Mapping[str, Any]]
) -> dict[str, CandidateOwnerTokenV1]:
    accepted: dict[str, CandidateOwnerTokenV1] = {}
    for outcome in outcomes:
        proposal_id = _non_empty_string("outcome proposal_id", getattr(outcome, "proposal_id", None))
        if outcome.phase_a_completed is not True:
            continue
        expected = expected_claims.get(proposal_id)
        metadata = getattr(outcome, "metadata", {})
        raw_claim = metadata.get("candidate_owner_claim_v1") if isinstance(metadata, Mapping) else None
        claim = dict(raw_claim) if isinstance(raw_claim, Mapping) else {}
        required_keys = {"round_id", "attempt_id", "proposal_id", "assigned_worker_id", "placement_digest"}
        if expected is None or set(claim) != required_keys:
            raise ValueError(f"candidate owner claim mismatch for proposal {proposal_id}")
        _non_negative_int("claim round_id", claim["round_id"])
        _non_empty_string("claim attempt_id", claim["attempt_id"])
        _non_empty_string("claim proposal_id", claim["proposal_id"])
        _non_negative_int("claim assigned_worker_id", claim["assigned_worker_id"])
        _sha256("claim placement_digest", claim["placement_digest"])
        if any((type(claim[key]) is not type(expected[key]) for key in required_keys)) or claim != dict(expected):
            raise ValueError(f"candidate owner claim mismatch for proposal {proposal_id}")
        if proposal_id in accepted:
            raise ValueError(f"duplicate candidate owner claim for proposal {proposal_id}")
        accepted[proposal_id] = CandidateOwnerTokenV1(
            round_id=claim["round_id"],
            attempt_id=claim["attempt_id"],
            proposal_id=proposal_id,
            worker_id=claim["assigned_worker_id"],
            placement_digest=claim["placement_digest"],
        )
    return accepted


__all__ = [
    "CHUNK_TASK_SCHEMA_VERSION",
    "CHUNK_PLACEMENT_SCHEMA_VERSION",
    "OWNER_TOKEN_SCHEMA_VERSION",
    "WEIGHTED_PLACEMENT_SCHEMA_VERSION",
    "IDLE_REASON_NO_ASSIGNABLE_CHUNK",
    "BASELINE_PLACEMENT_POLICY_WEIGHTED",
    "BASELINE_PLACEMENT_POLICY_COUNT",
    "BASELINE_PLACEMENT_POLICY_FULL_TRAIN_EQUAL_COUNT",
    "BASELINE_PLACEMENT_POLICIES",
    "ChunkTaskV1",
    "ChunkPlacementV1",
    "CandidateOwnerTokenV1",
    "PlacementCostSourceV1",
    "WeightedPlacementCostContractV2",
    "WeightedChunkCostV2",
    "ChunkPlacementV2",
    "WeightedPlacementPlanV2",
    "placement_estimator_context_payload",
    "build_placement_cost_sources",
    "build_weighted_cost_contract",
    "place_chunk_tasks_weighted",
    "verify_placement_plan_for_dispatch",
    "placement_runtime_metadata",
    "derive_chunk_tasks",
    "validate_chunk_partition",
    "expected_owner_claims",
    "accept_owner_tokens",
]
