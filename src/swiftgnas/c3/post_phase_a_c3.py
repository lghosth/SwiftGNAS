from __future__ import annotations
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, ClassVar
from swiftgnas.c3.c3_budgeting import (
    ACTION_DOWNSAMPLE,
    ACTION_INACTIVE,
    ACTION_KEEP_FULL,
    ACTION_PRUNE,
    C3Policy,
    format_context,
    select_c3_policy,
)
from swiftgnas.evidence.prefix_policy_artifacts import digest_json

POST_PHASE_A_C3_SCHEMA_VERSION = 1
POST_PHASE_A_C3_ALGORITHM = "PostPhaseAC3V1"
C3_COST_SIGNAL_SCHEMA = "c3_cost_signal_v1"
PLACEMENT_COST_ESTIMATE_SCHEMA = "placement_cost_estimate_v1"
C3_FIDELITY_ARTIFACT_SCHEMA = "C3FidelityArtifactV1"


def _finite(value: Any, name: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return result


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _get(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


@dataclass(frozen=True, slots=True)
class C3CostSignalV1:
    value: float
    transform: str = "identity_nonnegative_v1"
    schema: str = C3_COST_SIGNAL_SCHEMA
    signal_digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != C3_COST_SIGNAL_SCHEMA or self.transform != "identity_nonnegative_v1":
            raise ValueError("unsupported C3 cost signal contract")
        object.__setattr__(self, "value", _finite(self.value, "c3_cost_signal.value", minimum=0.0))
        payload = {"schema": self.schema, "transform": self.transform, "value": self.value}
        expected = digest_json(payload)
        if self.signal_digest and self.signal_digest != expected:
            raise ValueError("C3 cost signal digest mismatch")
        object.__setattr__(self, "signal_digest", expected)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "transform": self.transform,
            "value": self.value,
            "signal_digest": self.signal_digest,
        }

    @classmethod
    def from_value(cls, value: C3CostSignalV1 | Mapping[str, Any] | int | float) -> C3CostSignalV1:
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            return cls(**dict(value))
        return cls(value=float(value))


@dataclass(frozen=True, slots=True)
class PlacementCostEstimateV1:
    proposal_id: str
    value: float
    estimator: str = "candidate_total_seconds_identity_v1"
    schema: str = PLACEMENT_COST_ESTIMATE_SCHEMA
    estimate_digest: str = ""

    def __post_init__(self) -> None:
        if not self.proposal_id:
            raise ValueError("placement cost estimate requires proposal_id")
        if self.schema != PLACEMENT_COST_ESTIMATE_SCHEMA:
            raise ValueError("unsupported placement cost estimate schema")
        if self.estimator != "candidate_total_seconds_identity_v1":
            raise ValueError("unsupported placement cost estimator")
        object.__setattr__(self, "value", _finite(self.value, "placement_cost_estimate.value", minimum=0.0))
        payload = {
            "schema": self.schema,
            "estimator": self.estimator,
            "proposal_id": self.proposal_id,
            "value": self.value,
        }
        expected = digest_json(payload)
        if self.estimate_digest and self.estimate_digest != expected:
            raise ValueError("placement cost estimate digest mismatch")
        object.__setattr__(self, "estimate_digest", expected)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "estimator": self.estimator,
            "proposal_id": self.proposal_id,
            "value": self.value,
            "estimate_digest": self.estimate_digest,
        }


@dataclass(frozen=True, slots=True)
class PolicyHistoryProvenanceV1:
    source_metric: str
    split_role: str
    producing_stage: str
    committed_round_start: int
    committed_round_end: int
    sample_count: int
    schema: str = "PolicyHistoryProvenanceV1"
    history_digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != "PolicyHistoryProvenanceV1":
            raise ValueError("unsupported policy history provenance schema")
        if not self.source_metric or not self.producing_stage:
            raise ValueError("policy history provenance requires metric and producing stage")
        if self.split_role not in {"training", "validation", "tuning"}:
            raise ValueError("policy history split role must be training, validation, or tuning")
        _non_negative_int(self.committed_round_start, "committed_round_start")
        _non_negative_int(self.committed_round_end, "committed_round_end")
        if self.committed_round_end < self.committed_round_start:
            raise ValueError("policy history committed round range is reversed")
        _non_negative_int(self.sample_count, "policy history sample_count")
        payload = {
            "schema": self.schema,
            "source_metric": self.source_metric,
            "split_role": self.split_role,
            "producing_stage": self.producing_stage,
            "committed_round_start": self.committed_round_start,
            "committed_round_end": self.committed_round_end,
            "sample_count": self.sample_count,
        }
        expected = digest_json(payload)
        if self.history_digest and self.history_digest != expected:
            raise ValueError("policy history provenance digest mismatch")
        object.__setattr__(self, "history_digest", expected)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "source_metric": self.source_metric,
            "split_role": self.split_role,
            "producing_stage": self.producing_stage,
            "committed_round_start": self.committed_round_start,
            "committed_round_end": self.committed_round_end,
            "sample_count": self.sample_count,
            "history_digest": self.history_digest,
        }


@dataclass(frozen=True, slots=True)
class DownsampleTargetV1:
    target_kind: str
    value: int | float
    schema: str = "DownsampleTargetV1"

    def __post_init__(self) -> None:
        if self.schema != "DownsampleTargetV1":
            raise ValueError("unsupported downsample target schema")
        if self.target_kind == "count":
            if isinstance(self.value, bool) or not isinstance(self.value, int) or self.value < 1:
                raise ValueError("count downsample target must be a positive integer")
        elif self.target_kind == "ratio":
            object.__setattr__(self, "value", _finite(self.value, "downsample ratio", minimum=0.0, maximum=1.0))
            if not 0.0 < float(self.value) < 1.0:
                raise ValueError("ratio downsample target must satisfy 0 < value < 1")
        else:
            raise ValueError("downsample target_kind must be 'count' or 'ratio'")

    def project(self, eligible_count: int) -> int | None:
        if eligible_count < 2:
            return None
        if self.target_kind == "count":
            target = int(self.value)
            if target >= eligible_count:
                raise ValueError("count downsample target must be smaller than eligible_count")
            return target
        target = math.floor(eligible_count * float(self.value))
        if target <= 0 or target >= eligible_count:
            return None
        return target

    def to_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "target_kind": self.target_kind, "value": self.value}


@dataclass(frozen=True, slots=True)
class PhaseAObservationV1:
    proposal_id: str
    prefix_fingerprint: str
    context: tuple[str, ...]
    proxy_score: float
    c1_cost: float
    state_handle_digest: str
    history_mean_score: float | None = None
    history_sample_count: int = 0
    uncertainty: float | None = None
    history_provenance: PolicyHistoryProvenanceV1 | Mapping[str, Any] | None = None
    c3_cost_signal: C3CostSignalV1 | Mapping[str, Any] | None = None
    schema_version: int = POST_PHASE_A_C3_SCHEMA_VERSION
    FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "schema_version",
            "proposal_id",
            "prefix_fingerprint",
            "context",
            "proxy_score",
            "c1_cost",
            "state_handle_digest",
            "history_mean_score",
            "history_sample_count",
            "uncertainty",
            "history_provenance",
            "c3_cost_signal",
        }
    )

    def __post_init__(self) -> None:
        if self.schema_version != POST_PHASE_A_C3_SCHEMA_VERSION:
            raise ValueError("unsupported PhaseAObservationV1 schema_version")
        if not self.proposal_id or not self.prefix_fingerprint or (not self.state_handle_digest):
            raise ValueError("Phase-A observation requires proposal, prefix, and state identities")
        if not self.context or not all((isinstance(part, str) and part for part in self.context)):
            raise ValueError("Phase-A context must be a non-empty tuple of strings")
        if self.context[0] != self.prefix_fingerprint:
            raise ValueError("Phase-A context must start with prefix_fingerprint")
        object.__setattr__(self, "proxy_score", _finite(self.proxy_score, "proxy_score", minimum=0.0, maximum=1.0))
        object.__setattr__(self, "c1_cost", _finite(self.c1_cost, "c1_cost", minimum=0.0))
        signal = C3CostSignalV1.from_value(self.c1_cost if self.c3_cost_signal is None else self.c3_cost_signal)
        if signal.value != self.c1_cost:
            raise ValueError("c1_cost and c3_cost_signal value differ")
        object.__setattr__(self, "c3_cost_signal", signal)
        object.__setattr__(
            self, "history_sample_count", _non_negative_int(self.history_sample_count, "history_sample_count")
        )
        if self.history_mean_score is not None:
            object.__setattr__(
                self,
                "history_mean_score",
                _finite(self.history_mean_score, "history_mean_score", minimum=0.0, maximum=1.0),
            )
        if self.uncertainty is not None:
            object.__setattr__(self, "uncertainty", _finite(self.uncertainty, "uncertainty", minimum=0.0))
        provenance = self.history_provenance
        if provenance is not None and (not isinstance(provenance, PolicyHistoryProvenanceV1)):
            provenance = PolicyHistoryProvenanceV1(**dict(provenance))
        if self.history_mean_score is not None or self.history_sample_count:
            if provenance is None:
                raise ValueError("online history values require PolicyHistoryProvenanceV1")
            if provenance.sample_count != self.history_sample_count:
                raise ValueError("history sample count differs from provenance")
        elif provenance is not None:
            raise ValueError("history provenance requires online history values")
        object.__setattr__(self, "history_provenance", provenance)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> PhaseAObservationV1:
        unknown = set(value) - cls.FIELDS
        if unknown:
            raise ValueError(f"unknown or forbidden Phase-A observation fields: {sorted(unknown)!r}")
        required = {"proposal_id", "prefix_fingerprint", "context", "proxy_score", "c1_cost", "state_handle_digest"}
        missing = required - set(value)
        if missing:
            raise ValueError(f"missing Phase-A observation fields: {sorted(missing)!r}")
        payload = dict(value)
        payload["context"] = tuple(payload["context"])
        return cls(**payload)

    def ranking_key(self) -> tuple[float, float, str]:
        assert isinstance(self.c3_cost_signal, C3CostSignalV1)
        return (-self.proxy_score, self.c3_cost_signal.value, self.proposal_id)

    def to_dict(self) -> dict[str, Any]:
        assert isinstance(self.c3_cost_signal, C3CostSignalV1)
        return {
            "schema_version": self.schema_version,
            "proposal_id": self.proposal_id,
            "prefix_fingerprint": self.prefix_fingerprint,
            "context": list(self.context),
            "proxy_score": self.proxy_score,
            "c1_cost": self.c1_cost,
            "c3_cost_signal": self.c3_cost_signal.to_dict(),
            "state_handle_digest": self.state_handle_digest,
            "history_mean_score": self.history_mean_score,
            "history_sample_count": self.history_sample_count,
            "uncertainty": self.uncertainty,
            "history_provenance": None if self.history_provenance is None else self.history_provenance.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class C3SurvivorDecisionV1:
    proposal_id: str
    prefix_fingerprint: str
    keep: bool
    reason: str
    policy_action: str
    observation_digest: str
    ranking_context: tuple[str, ...]
    ranking_position: int
    ranking_key: tuple[float, float, str]
    requested_target: Mapping[str, Any] | None = None
    pre_floor_keep: bool = True
    floor_rescued: bool = False
    fi_raw_policy_action: str | None = None
    fi_raw_pruned: bool | None = None
    fi_envelope_member: bool | None = None
    fi_safety_restored: bool | None = None
    fi_history_decision_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "proposal_id": self.proposal_id,
            "prefix_fingerprint": self.prefix_fingerprint,
            "keep": self.keep,
            "pre_floor_keep": self.pre_floor_keep,
            "floor_rescued": self.floor_rescued,
            "reason": self.reason,
            "policy_action": self.policy_action,
            "observation_digest": self.observation_digest,
            "ranking_context": list(self.ranking_context),
            "ranking_position": self.ranking_position,
            "ranking_key": list(self.ranking_key),
            "requested_target": None if self.requested_target is None else dict(self.requested_target),
        }
        if self.fi_raw_policy_action is not None:
            payload["fi_raw_policy_action"] = self.fi_raw_policy_action
        if self.fi_raw_pruned is not None:
            payload["fi_raw_pruned"] = self.fi_raw_pruned
        if self.fi_envelope_member is not None:
            payload["fi_envelope_member"] = self.fi_envelope_member
        if self.fi_safety_restored is not None:
            payload["fi_safety_restored"] = self.fi_safety_restored
        if self.fi_history_decision_digest is not None:
            payload["fi_history_decision_digest"] = self.fi_history_decision_digest
        return payload


@dataclass(frozen=True, slots=True)
class C3PrefixCountsV1:
    prefix_fingerprint: str
    planned_count: int
    phase_a_success_count: int
    keep_count: int
    prune_count: int
    downsample_prune_count: int
    floor_applied: bool
    rescued_proposal_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "prefix_fingerprint": self.prefix_fingerprint,
            "planned_count": self.planned_count,
            "phase_a_success_count": self.phase_a_success_count,
            "keep_count": self.keep_count,
            "prune_count": self.prune_count,
            "downsample_prune_count": self.downsample_prune_count,
            "floor_applied": self.floor_applied,
            "rescued_proposal_ids": list(self.rescued_proposal_ids),
        }


@dataclass(frozen=True, slots=True)
class C3RoundDecisionV1:
    decisions: tuple[C3SurvivorDecisionV1, ...]
    per_prefix_counts: tuple[C3PrefixCountsV1, ...]
    per_context_targets: tuple[Mapping[str, Any], ...]
    policy: Mapping[str, Any]
    inactive_reason: str | None
    noop_reason: str | None
    requested_prune_count: int
    achieved_prune_count: int
    requested_downsample_prune_count: int
    achieved_downsample_prune_count: int
    requested_budget_pct: float
    achieved_budget_pct: float
    floor_verdict: str
    floor_rescued_proposal_ids: tuple[str, ...]
    config_digest: str
    input_digest: str
    cost_signal_vector_digest: str
    decision_digest: str
    publication_status: str = "not_required"
    artifact_digest: str | None = None
    schema_version: int = POST_PHASE_A_C3_SCHEMA_VERSION
    algorithm: str = POST_PHASE_A_C3_ALGORITHM

    @property
    def kept_proposal_ids(self) -> tuple[str, ...]:
        return tuple((item.proposal_id for item in self.decisions if item.keep))

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "algorithm": self.algorithm,
            "config_digest": self.config_digest,
            "input_digest": self.input_digest,
            "cost_signal_vector_digest": self.cost_signal_vector_digest,
            "inactive_reason": self.inactive_reason,
            "noop_reason": self.noop_reason,
            "requested_prune_count": self.requested_prune_count,
            "achieved_prune_count": self.achieved_prune_count,
            "requested_downsample_prune_count": self.requested_downsample_prune_count,
            "achieved_downsample_prune_count": self.achieved_downsample_prune_count,
            "requested_budget_pct": self.requested_budget_pct,
            "achieved_budget_pct": self.achieved_budget_pct,
            "floor_verdict": self.floor_verdict,
            "floor_rescued_proposal_ids": list(self.floor_rescued_proposal_ids),
            "decisions": [item.to_dict() for item in self.decisions],
            "per_prefix_counts": [item.to_dict() for item in self.per_prefix_counts],
            "per_context_targets": [dict(item) for item in self.per_context_targets],
            "policy": dict(self.policy),
        }

    def verify(self, *, expected_proposal_ids: Sequence[str] | None = None) -> None:
        ids = [item.proposal_id for item in self.decisions]
        if len(ids) != len(set(ids)):
            raise ValueError("C3 decision contains duplicate proposals")
        if expected_proposal_ids is not None and set(ids) != set(expected_proposal_ids):
            raise ValueError("C3 decision proposal vector mismatch")
        if digest_json(self.semantic_payload()) != self.decision_digest:
            raise ValueError("C3 decision digest mismatch")

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.semantic_payload(),
            "decision_digest": self.decision_digest,
            "publication_status": self.publication_status,
            "artifact_digest": self.artifact_digest,
        }


@dataclass(frozen=True, slots=True)
class C3AttemptContextV1:
    round_id: int
    attempt_id: str
    arm_identity: str
    profile_identity: str
    preset_identity: Mapping[str, Any]
    fidelity_mode: str
    proposal_vector: tuple[Mapping[str, Any], ...]
    placement_cost_estimates: tuple[PlacementCostEstimateV1, ...]

    def __post_init__(self) -> None:
        _non_negative_int(self.round_id, "round_id")
        if not self.attempt_id or not self.arm_identity or (not self.profile_identity) or (not self.fidelity_mode):
            raise ValueError("C3 attempt context requires round/attempt/arm/profile/fidelity identities")
        ids = [str(item.get("proposal_id", "")) for item in self.proposal_vector]
        if any((not value for value in ids)) or len(ids) != len(set(ids)):
            raise ValueError("C3 attempt proposal vector is empty or contains duplicates")
        if {item.proposal_id for item in self.placement_cost_estimates} != set(ids):
            raise ValueError("placement cost estimate vector differs from proposal vector")


def validate_fi_sc_acp_identity_v1(identity: Mapping[str, Any], *, expected_arm: str) -> str:
    if expected_arm not in FI_SC_ACP_ARMS:
        raise ValueError(f"FI canonical identity expected arm is invalid: {expected_arm!r}")
    full_identity = dict(identity)
    recorded_digest = full_identity.pop("identity_digest", None)
    if recorded_digest is None or digest_json(full_identity) != recorded_digest:
        raise ValueError("FI canonical identity payload digest mismatch")
    required_keys = {
        "schema",
        "arm",
        "feedback_mode",
        "failure_penalty_schema",
        "feedback_source_schema",
        "selector_config",
        "fidelity_mode",
        "runtime_profile",
        "strategy_preset_digest",
        "effective_strategy_digest",
        "placement_contract_digest",
        "runtime_effective_digest",
        "cost_contract_digest",
        "placement_estimator_context_digest",
        "registry_identity",
        "registry_identity_digest",
        "prefix_operator_mapping_rule",
        "prefix_operator_mapping_rule_source",
        "prefix_operator_mapping_rule_version",
        "prefix_operator_mapping_rule_digest",
        "adapter_algorithm",
        "history_payload_schema",
        "c3_artifact_schema",
        "validator_identity",
        "code_identity",
        "relevant_source_digests",
        "cpu_synthetic_only",
    }
    if set(full_identity) != required_keys or full_identity.get("schema") != "fi_sc_acp_identity_v1":
        raise ValueError("FI canonical identity payload has an unexpected schema")
    if str(full_identity.get("arm")) != expected_arm:
        raise ValueError("FI canonical identity payload arm mismatch")
    legacy_observe = expected_arm == "a_legacy_observe"
    if full_identity["feedback_mode"] != ("legacy" if legacy_observe else "phase_a_all"):
        raise ValueError("FI canonical identity feedback mode differs from the arm")
    if full_identity["feedback_source_schema"] != (
        "legacy_complete_fidelity_s5_v1" if legacy_observe else "phase_a_proxy_all_v1"
    ):
        raise ValueError("FI canonical identity feedback source differs from the arm")
    if full_identity["failure_penalty_schema"] != (
        "legacy_typed_failure_reward_v1" if legacy_observe else "phase_a_failure_penalty_v1"
    ):
        raise ValueError("FI canonical identity failure penalty differs from the arm")
    if (
        full_identity["fidelity_mode"] != "post_phase_a_stateful_coexec_1_plus_2_v1"
        or full_identity["runtime_profile"] != "u_paper_e2e_v1"
        or full_identity["adapter_algorithm"] != FI_SC_ACP_C3_ADAPTER
        or (full_identity["history_payload_schema"] != FI_SC_ACP_HISTORY_PAYLOAD_SCHEMA)
        or (full_identity["c3_artifact_schema"] != C3_FIDELITY_ARTIFACT_SCHEMA)
        or (full_identity["validator_identity"] != "validate_fi_sc_acp_artifact_semantics_v1")
        or (full_identity["cpu_synthetic_only"] is not True)
    ):
        raise ValueError("FI canonical identity runtime/schema contract mismatch")
    selector_defaults = HistoryAdaptiveSafetyC3V1()
    identity_selector_config = dict(full_identity["selector_config"])
    identity_cap = identity_selector_config.get("envelope_prune_cap")
    if isinstance(identity_cap, bool) or not isinstance(identity_cap, int) or identity_cap not in (2, 3):
        raise ValueError("FI canonical identity envelope_prune_cap must be one of {2, 3}")
    expected_selector = {
        "epsilon_regret": selector_defaults.epsilon_regret,
        "min_samples": selector_defaults.min_samples,
        "fine_median_samples": selector_defaults.fine_median_samples,
        "sparse_median_samples": selector_defaults.sparse_median_samples,
        "max_low_sample_ratio": selector_defaults.max_low_sample_ratio,
        "min_quality_spread": selector_defaults.min_quality_spread,
        "guard_pct": selector_defaults.guard_pct,
        "envelope_prune_cap": identity_cap,
        "survivor_floor_per_prefix": selector_defaults.survivor_floor_per_prefix,
        "downsample_ratio": selector_defaults.downsample_ratio,
    }
    if identity_selector_config != expected_selector:
        raise ValueError("FI canonical identity selector config mismatch")
    digest_fields = (
        "strategy_preset_digest",
        "effective_strategy_digest",
        "placement_contract_digest",
        "runtime_effective_digest",
        "cost_contract_digest",
        "placement_estimator_context_digest",
    )
    if any((len(str(full_identity[name])) != 64 for name in digest_fields)):
        raise ValueError("FI canonical identity contains an invalid contract digest")
    if digest_json(full_identity["registry_identity"]) != full_identity["registry_identity_digest"]:
        raise ValueError("FI canonical identity registry digest mismatch")
    mapping_rule = {
        "rule": full_identity["prefix_operator_mapping_rule"],
        "source": full_identity["prefix_operator_mapping_rule_source"],
        "version": full_identity["prefix_operator_mapping_rule_version"],
    }
    if (
        mapping_rule
        != {
            "rule": "canonical_bank_runtime_fingerprint_to_operator_v1",
            "source": "canonical_operator_cover_v1",
            "version": 1,
        }
        or digest_json(mapping_rule) != full_identity["prefix_operator_mapping_rule_digest"]
    ):
        raise ValueError("FI canonical identity mapping rule mismatch")
    code_identity = dict(full_identity["code_identity"])
    if (
        len(str(code_identity.get("commit", ""))) != 40
        or code_identity.get("clean") is not True
        or code_identity.get("dirty") is not False
        or (code_identity.get("source") != "git")
    ):
        raise ValueError("FI canonical code identity is not a clean Git identity")
    source_digests = dict(full_identity["relevant_source_digests"])
    required_sources = {
        "src/swiftgnas/c3/c3_budgeting.py",
        "src/swiftgnas/c3/post_phase_a_c3.py",
        "src/swiftgnas/evidence/prefix_policy_artifacts.py",
        "src/swiftgnas/runtime/method/prefix_policy_feedback.py",
        "src/swiftgnas/runtime/method/prefix_policy_transaction.py",
    }
    if not required_sources <= set(source_digests) or any((len(str(value)) != 64 for value in source_digests.values())):
        raise ValueError("FI canonical identity source digest set is incomplete")
    return str(recorded_digest)


def validate_fi_sc_acp_artifact_semantics_v1(payload: Mapping[str, Any], fi: Mapping[str, Any]) -> None:
    if fi.get("schema") != FI_SC_ACP_HISTORY_PAYLOAD_SCHEMA or int(fi.get("schema_version", 0)) != 1:
        raise ValueError("unsupported FI history payload schema")
    body = dict(fi)
    recorded_digest = body.pop("payload_digest", None)
    if recorded_digest is None or digest_json(body) != recorded_digest:
        raise ValueError("FI history payload digest mismatch")
    arm = str(fi["arm"])
    if arm not in FI_SC_ACP_ARMS:
        raise ValueError(f"FI history payload has an unknown arm {arm!r}")
    observe_only = arm != "c_phasea_active"
    if str(fi["execution_disposition"]) != ("observe_only" if observe_only else "active"):
        raise ValueError("FI execution disposition differs from the arm")
    config = dict(payload["c3_config_payload"])
    decision_payload = dict(payload["c3_decision_payload"])
    if digest_json(config) != decision_payload.get("config_digest"):
        raise ValueError("C3 artifact config digest mismatch")
    if config.get("algorithm") != FI_SC_ACP_C3_ADAPTER or config.get("arm") != arm:
        raise ValueError("FI artifact config differs from the history payload arm")
    if config.get("fi_identity_digest") != fi.get("fi_identity_digest"):
        raise ValueError("FI canonical identity digest differs between config and history payload")
    if payload.get("fi_sc_acp_identity_digest") != fi.get("fi_identity_digest"):
        raise ValueError("FI canonical identity digest differs from the artifact identity")
    preset_fi_digest = dict(payload.get("preset_identity", {})).get("fi_sc_acp_identity_digest", "unavailable")
    if preset_fi_digest != fi.get("fi_identity_digest"):
        raise ValueError("FI canonical identity digest differs from the preset identity")
    if fi.get("fi_identity_digest") != "unavailable":
        validated_identity_digest = validate_fi_sc_acp_identity_v1(
            payload.get("fi_sc_acp_identity_v1", {}), expected_arm=arm
        )
        if validated_identity_digest != fi.get("fi_identity_digest"):
            raise ValueError("FI canonical identity digest differs from the validated payload")
        identity_payload = dict(payload.get("fi_sc_acp_identity_v1", {}))
        recorded_identity_digest = identity_payload.pop("identity_digest", None)
        if (
            recorded_identity_digest != fi.get("fi_identity_digest")
            or digest_json(identity_payload) != recorded_identity_digest
        ):
            raise ValueError("FI canonical identity payload digest mismatch")
        if identity_payload.get("schema") != "fi_sc_acp_identity_v1":
            raise ValueError("FI canonical identity payload schema mismatch")
        if str(identity_payload.get("arm")) != arm:
            raise ValueError("FI canonical identity payload arm mismatch")
        if not bool(identity_payload.get("test_only", False)):
            required_identity_keys = {
                "schema",
                "arm",
                "feedback_mode",
                "failure_penalty_schema",
                "feedback_source_schema",
                "selector_config",
                "fidelity_mode",
                "runtime_profile",
                "strategy_preset_digest",
                "effective_strategy_digest",
                "placement_contract_digest",
                "runtime_effective_digest",
                "cost_contract_digest",
                "placement_estimator_context_digest",
                "registry_identity",
                "registry_identity_digest",
                "prefix_operator_mapping_rule",
                "prefix_operator_mapping_rule_source",
                "prefix_operator_mapping_rule_version",
                "prefix_operator_mapping_rule_digest",
                "adapter_algorithm",
                "history_payload_schema",
                "c3_artifact_schema",
                "validator_identity",
                "code_identity",
                "relevant_source_digests",
                "cpu_synthetic_only",
            }
            if set(identity_payload) != required_identity_keys:
                raise ValueError("FI canonical identity payload has an unexpected schema")
            legacy_observe = arm == "a_legacy_observe"
            if identity_payload["feedback_mode"] != ("legacy" if legacy_observe else "phase_a_all"):
                raise ValueError("FI canonical identity feedback mode differs from the arm")
            if identity_payload["feedback_source_schema"] != (
                "legacy_complete_fidelity_s5_v1" if legacy_observe else "phase_a_proxy_all_v1"
            ):
                raise ValueError("FI canonical identity feedback source differs from the arm")
            if identity_payload["failure_penalty_schema"] != (
                "legacy_typed_failure_reward_v1" if legacy_observe else "phase_a_failure_penalty_v1"
            ):
                raise ValueError("FI canonical identity failure penalty differs from the arm")
            if (
                identity_payload["fidelity_mode"] != "post_phase_a_stateful_coexec_1_plus_2_v1"
                or identity_payload["runtime_profile"] != "u_paper_e2e_v1"
                or identity_payload["adapter_algorithm"] != FI_SC_ACP_C3_ADAPTER
                or (identity_payload["history_payload_schema"] != FI_SC_ACP_HISTORY_PAYLOAD_SCHEMA)
                or (identity_payload["c3_artifact_schema"] != C3_FIDELITY_ARTIFACT_SCHEMA)
                or (identity_payload["validator_identity"] != "validate_fi_sc_acp_artifact_semantics_v1")
                or (identity_payload["cpu_synthetic_only"] is not True)
            ):
                raise ValueError("FI canonical identity runtime/schema contract mismatch")
            selector_defaults = HistoryAdaptiveSafetyC3V1()
            identity_selector_config = dict(identity_payload["selector_config"])
            identity_cap = identity_selector_config.get("envelope_prune_cap")
            if isinstance(identity_cap, bool) or not isinstance(identity_cap, int) or identity_cap not in (2, 3):
                raise ValueError("FI canonical identity envelope_prune_cap must be one of {2, 3}")
            expected_selector_identity = {
                "epsilon_regret": selector_defaults.epsilon_regret,
                "min_samples": selector_defaults.min_samples,
                "fine_median_samples": selector_defaults.fine_median_samples,
                "sparse_median_samples": selector_defaults.sparse_median_samples,
                "max_low_sample_ratio": selector_defaults.max_low_sample_ratio,
                "min_quality_spread": selector_defaults.min_quality_spread,
                "guard_pct": selector_defaults.guard_pct,
                "envelope_prune_cap": identity_cap,
                "survivor_floor_per_prefix": selector_defaults.survivor_floor_per_prefix,
                "downsample_ratio": selector_defaults.downsample_ratio,
            }
            if identity_selector_config != expected_selector_identity:
                raise ValueError("FI canonical identity selector config mismatch")
            digest_fields = (
                "strategy_preset_digest",
                "effective_strategy_digest",
                "placement_contract_digest",
                "runtime_effective_digest",
                "cost_contract_digest",
                "placement_estimator_context_digest",
            )
            if any((len(str(identity_payload[name])) != 64 for name in digest_fields)):
                raise ValueError("FI canonical identity contains an invalid contract digest")
            if digest_json(identity_payload["registry_identity"]) != identity_payload["registry_identity_digest"]:
                raise ValueError("FI canonical identity registry digest mismatch")
            mapping_rule_payload = {
                "rule": identity_payload["prefix_operator_mapping_rule"],
                "source": identity_payload["prefix_operator_mapping_rule_source"],
                "version": identity_payload["prefix_operator_mapping_rule_version"],
            }
            if (
                mapping_rule_payload
                != {
                    "rule": "canonical_bank_runtime_fingerprint_to_operator_v1",
                    "source": "canonical_operator_cover_v1",
                    "version": 1,
                }
                or digest_json(mapping_rule_payload) != identity_payload["prefix_operator_mapping_rule_digest"]
            ):
                raise ValueError("FI canonical identity mapping rule mismatch")
            code_identity = dict(identity_payload["code_identity"])
            if (
                len(str(code_identity.get("commit", ""))) != 40
                or code_identity.get("clean") is not True
                or code_identity.get("dirty") is not False
                or (code_identity.get("source") != "git")
            ):
                raise ValueError("FI canonical code identity is not a clean Git identity")
            source_digests = dict(identity_payload["relevant_source_digests"])
            required_sources = {
                "src/swiftgnas/c3/c3_budgeting.py",
                "src/swiftgnas/c3/post_phase_a_c3.py",
                "src/swiftgnas/evidence/prefix_policy_artifacts.py",
                "src/swiftgnas/runtime/method/prefix_policy_feedback.py",
                "src/swiftgnas/runtime/method/prefix_policy_transaction.py",
            }
            if not required_sources <= set(source_digests) or any(
                (len(str(value)) != 64 for value in source_digests.values())
            ):
                raise ValueError("FI canonical identity source digest set is incomplete")
    observations = tuple((PhaseAObservationV1.from_mapping(item) for item in payload["phase_a_observation_vector"]))
    if not observations:
        raise ValueError("FI artifact has an empty observation vector")
    proposal_rows = {str(row["proposal_id"]): dict(row) for row in payload["proposal_vector"]}
    if len(proposal_rows) != len(payload["proposal_vector"]):
        raise ValueError("FI artifact proposal vector contains duplicate identities")
    prepared_action_payload = dict(fi["prepared_action_payload"])
    prepared_rows = list(prepared_action_payload["proposals"])
    prepared_row_keys = {
        "proposal_id",
        "round_id",
        "planned_slot",
        "policy_version",
        "bank_id",
        "bank_idx",
        "runtime_prefix_fingerprint",
        "structure_digest",
        "action_digest",
        "policy_seed",
        "model_seed",
        "data_seed",
        "suffix_actions",
        "proposal_fingerprint",
        "dag",
        "suffix_log_probs",
        "suffix_entropies",
        "generation_attempts",
    }
    if any((set(row) != prepared_row_keys for row in prepared_rows)):
        raise ValueError("FI prepared action proposal row schema mismatch")
    planned_slots = [int(row["planned_slot"]) for row in prepared_rows]
    if planned_slots != list(range(len(prepared_rows))):
        raise ValueError("FI prepared action proposal order differs from contiguous planned slots")
    prepared_by_id = {str(row["proposal_id"]): dict(row) for row in prepared_rows}
    if len(prepared_by_id) != len(prepared_rows) or set(prepared_by_id) != set(proposal_rows):
        raise ValueError("FI prepared action proposal vector differs from the artifact proposal vector")
    reconstructed_action_digest = digest_json(
        {"plan": prepared_action_payload["logical_action_digest"], "proposals": prepared_rows}
    )
    if reconstructed_action_digest != payload.get("prepared_action_digest"):
        raise ValueError("FI prepared action preimage digest mismatch")
    identity_keys = (
        "proposal_id",
        "round_id",
        "planned_slot",
        "policy_version",
        "bank_id",
        "bank_idx",
        "runtime_prefix_fingerprint",
        "structure_digest",
        "action_digest",
        "policy_seed",
        "model_seed",
        "data_seed",
        "suffix_actions",
    )
    for proposal_id, row in proposal_rows.items():
        prepared_row = prepared_by_id[proposal_id]
        expected_projection = {
            "prefix_fingerprint" if key == "runtime_prefix_fingerprint" else key: prepared_row[key]
            for key in identity_keys
        }
        if row != expected_projection:
            raise ValueError(f"FI proposal identity projection differs for {proposal_id}")
        if row["structure_digest"] != prepared_row["proposal_fingerprint"]:
            raise ValueError(f"FI proposal structure digest differs for {proposal_id}")
        if row["action_digest"] != digest_json(prepared_row["suffix_actions"]):
            raise ValueError(f"FI proposal action digest differs from suffix actions for {proposal_id}")
        if int(row["round_id"]) != int(payload["round_id"]):
            raise ValueError(f"FI proposal round identity differs for {proposal_id}")
    observations_by_id = {item.proposal_id: item for item in observations}
    if not set(observations_by_id) <= set(proposal_rows):
        raise ValueError("FI observation vector contains an unknown proposal")
    for proposal_id, observation in observations_by_id.items():
        if observation.prefix_fingerprint != proposal_rows[proposal_id]["prefix_fingerprint"]:
            raise ValueError(f"FI observation prefix identity differs for {proposal_id}")
    mapping = {str(key): str(value) for key, value in dict(fi["prefix_operator_mapping"]).items()}
    fingerprints = sorted({item.prefix_fingerprint for item in observations})
    if sorted(mapping) != fingerprints:
        raise ValueError("FI prefix operator mapping differs from the observation prefixes")
    if digest_json(mapping) != str(fi["prefix_operator_mapping_digest"]):
        raise ValueError("FI prefix operator mapping digest mismatch")
    selector_config = dict(fi["selector_config_payload"])
    expected_config_keys = {
        "schema",
        "epsilon_regret",
        "min_samples",
        "fine_median_samples",
        "sparse_median_samples",
        "max_low_sample_ratio",
        "min_quality_spread",
        "guard_pct",
        "envelope_prune_cap",
        "survivor_floor_per_prefix",
        "downsample_ratio",
    }
    if set(selector_config) != expected_config_keys:
        raise ValueError("FI selector config payload has unexpected keys")
    if selector_config["schema"] != HISTORY_SAFETY_C3_SCHEMA:
        raise ValueError("FI selector config payload has an unsupported schema")
    selector_probe = HistoryAdaptiveSafetyC3V1()
    recorded_cap = selector_config["envelope_prune_cap"]
    if isinstance(recorded_cap, bool) or not isinstance(recorded_cap, int) or recorded_cap not in (2, 3):
        raise ValueError("FI selector config envelope_prune_cap must be one of {2, 3}")
    canonical_selector_config = {
        "schema": HISTORY_SAFETY_C3_SCHEMA,
        "epsilon_regret": selector_probe.epsilon_regret,
        "min_samples": selector_probe.min_samples,
        "fine_median_samples": selector_probe.fine_median_samples,
        "sparse_median_samples": selector_probe.sparse_median_samples,
        "max_low_sample_ratio": selector_probe.max_low_sample_ratio,
        "min_quality_spread": selector_probe.min_quality_spread,
        "guard_pct": selector_probe.guard_pct,
        "envelope_prune_cap": recorded_cap,
        "survivor_floor_per_prefix": selector_probe.survivor_floor_per_prefix,
        "downsample_ratio": selector_probe.downsample_ratio,
    }
    if selector_config != canonical_selector_config:
        raise ValueError("FI selector config differs from the frozen canonical parameters")
    history_count = int(fi["history_count_before"])
    prior_records = list(fi["prior_history_records"])
    if len(prior_records) != history_count:
        raise ValueError("FI prior history record count differs from history_count_before")
    round_id = int(fi["round_id"])
    if int(fi["round_cursor_before"]) != round_id:
        raise ValueError("FI round cursor differs from the round id (one commit per round)")
    selector = HistoryAdaptiveSafetyC3V1.from_committed_history(
        prior_records, round_cursor=round_id, envelope_prune_cap=recorded_cap
    )
    expected = selector.decide(observations, round_id=round_id, prefix_operators=mapping)
    if expected.decision_digest != str(fi["safety_decision_digest"]):
        raise ValueError("FI history policy reconstruction differs from the recorded safety decision")
    if expected.history_digest_before != str(fi["history_digest_before"]):
        raise ValueError("FI history digest differs from the embedded prior history")
    if str(fi["phase_a_input_digest"]) != expected.input_digest:
        raise ValueError("FI Phase-A input digest differs from the reconstructed input")
    if _thaw_payload(fi["policy"]) != _thaw_payload(expected.policy):
        raise ValueError("FI policy payload differs from the reconstructed policy")
    if fi["inactive_reason"] != expected.inactive_reason:
        raise ValueError("FI inactive reason differs from the reconstructed policy")
    raw_pruned = set(fi["raw_pruned_proposal_ids"])
    envelope = set(fi["envelope_proposal_ids"])
    capped = set(fi["capped_pruned_proposal_ids"])
    floor_rescued = set(fi["floor_rescued_proposal_ids"])
    effective = set(fi["effective_pruned_proposal_ids"])
    if raw_pruned != set(expected.raw_pruned_proposal_ids):
        raise ValueError("FI raw prune set differs from the reconstructed policy")
    if envelope != set(expected.envelope_proposal_ids):
        raise ValueError("FI envelope differs from the reconstructed bottom-2 envelope")
    if capped != raw_pruned & envelope:
        raise ValueError("FI capped prune differs from raw intersected with envelope")
    if floor_rescued != set(expected.floor_rescued_proposal_ids):
        raise ValueError("FI floor rescue differs from the reconstructed floor")
    if observe_only:
        if effective:
            raise ValueError("FI observe-only arm recorded a non-empty effective prune")
    elif effective != capped - floor_rescued:
        raise ValueError("FI effective prune differs from capped minus floor rescue")
    history_policy = _thaw_payload(expected.policy)
    history_granularity = str(history_policy.get("granularity", "inactive"))
    history_actions = dict(history_policy.get("actions", {}))

    def expected_raw_policy_action(item: PhaseAObservationV1) -> str:
        suffix_op = str(item.context[1]) if len(item.context) > 1 else "unknown"
        prefix_op = mapping[item.prefix_fingerprint]
        context_key = {"op_pair": (prefix_op, suffix_op), "prefix_only": (prefix_op,), "suffix_only": (suffix_op,)}.get(
            history_granularity
        )
        if context_key is None or expected.inactive_reason is not None:
            return ACTION_INACTIVE
        return str(history_actions.get(format_context(context_key), ACTION_KEEP_FULL))

    by_prefix: dict[str, list[PhaseAObservationV1]] = defaultdict(list)
    for observation in observations:
        by_prefix[observation.prefix_fingerprint].append(observation)
    ranking_positions: dict[str, int] = {}
    for prefix, cohort in by_prefix.items():
        for position, item in enumerate(sorted(cohort, key=lambda value: value.ranking_key())):
            ranking_positions[item.proposal_id] = position
    floor_rescued_executed = set() if observe_only else floor_rescued
    safety_restored = raw_pruned - capped
    target_payload = {
        "schema": "FiScAcpTargetV1",
        "target_kind": "fi_sc_acp_history_capped",
        "arm": arm,
        "execution_disposition": "observe_only" if observe_only else "active",
        "raw_prune_count": len(raw_pruned),
        "capped_prune_count": len(capped),
        "effective_prune_count": len(effective),
        "floor_rescued_count": len(floor_rescued_executed),
    }
    expected_decisions = tuple(
        (
            C3SurvivorDecisionV1(
                proposal_id=item.proposal_id,
                prefix_fingerprint=item.prefix_fingerprint,
                keep=item.proposal_id not in effective,
                reason="fi_observe_keep_all"
                if observe_only
                else "fi_floor_rescued"
                if item.proposal_id in floor_rescued_executed
                else "fi_safety_envelope_keep"
                if item.proposal_id in safety_restored
                else "fi_history_prune"
                if item.proposal_id in effective
                else "fi_history_keep",
                policy_action=ACTION_PRUNE if item.proposal_id in effective else ACTION_KEEP_FULL,
                observation_digest=digest_json(item.to_dict()),
                ranking_context=(item.prefix_fingerprint,),
                ranking_position=ranking_positions[item.proposal_id],
                ranking_key=item.ranking_key(),
                requested_target=dict(target_payload),
                pre_floor_keep=item.proposal_id not in capped if not observe_only else True,
                floor_rescued=item.proposal_id in floor_rescued_executed,
                fi_raw_policy_action=expected_raw_policy_action(item),
                fi_raw_pruned=item.proposal_id in raw_pruned,
                fi_envelope_member=item.proposal_id in envelope,
                fi_safety_restored=item.proposal_id in safety_restored,
                fi_history_decision_digest=expected.decision_digest,
            )
            for item in observations
        )
    )
    expected_prefix_counts = tuple(
        (
            C3PrefixCountsV1(
                prefix_fingerprint=prefix,
                planned_count=sum((row["prefix_fingerprint"] == prefix for row in proposal_rows.values())),
                phase_a_success_count=len(cohort),
                keep_count=sum((item.keep for item in expected_decisions if item.prefix_fingerprint == prefix)),
                prune_count=sum((not item.keep for item in expected_decisions if item.prefix_fingerprint == prefix)),
                downsample_prune_count=0,
                floor_applied=any(
                    (item.floor_rescued for item in expected_decisions if item.prefix_fingerprint == prefix)
                ),
                rescued_proposal_ids=tuple(
                    (
                        item.proposal_id
                        for item in expected_decisions
                        if item.prefix_fingerprint == prefix and item.floor_rescued
                    )
                ),
            )
            for prefix, cohort in sorted(by_prefix.items())
        )
    )
    expected_context_targets = tuple(
        (
            {
                "context": [prefix],
                "policy_action": ACTION_DOWNSAMPLE if effective else ACTION_KEEP_FULL,
                "eligible_count": len(cohort),
                "requested_target": dict(target_payload),
                "requested_retained_count": len(cohort) - len(capped & {item.proposal_id for item in cohort}),
                "pre_floor_retained_count": len(cohort) - len(capped & {item.proposal_id for item in cohort}),
                "achieved_retained_count": sum(
                    (item.keep for item in expected_decisions if item.prefix_fingerprint == prefix)
                ),
                "achieved_prune_count": sum(
                    (not item.keep for item in expected_decisions if item.prefix_fingerprint == prefix)
                ),
                "floor_rescued_proposal_ids": sorted(
                    (
                        item.proposal_id
                        for item in expected_decisions
                        if item.prefix_fingerprint == prefix and item.floor_rescued
                    )
                ),
            }
            for prefix, cohort in sorted(by_prefix.items())
        )
    )
    expected_policy_view = {
        "granularity": "prefix_only",
        "strategy": str(history_policy.get("strategy", "fi_history_adaptive")),
        "objective": "fi_sc_acp_history_capped",
        "epsilon_regret": canonical_selector_config["epsilon_regret"],
        "min_samples": canonical_selector_config["min_samples"],
        "actions": {},
        "inactive_reason": expected.inactive_reason,
        "fi_history_policy": history_policy,
        "thresholds": {},
    }
    expected_provisional = C3RoundDecisionV1(
        decisions=expected_decisions,
        per_prefix_counts=expected_prefix_counts,
        per_context_targets=expected_context_targets,
        policy=expected_policy_view,
        inactive_reason=expected.inactive_reason,
        noop_reason=None if expected.inactive_reason is None else f"fi_sc_acp:{expected.inactive_reason}",
        requested_prune_count=len(raw_pruned),
        achieved_prune_count=len(effective),
        requested_downsample_prune_count=0,
        achieved_downsample_prune_count=0,
        requested_budget_pct=100.0 * len(raw_pruned) / max(1, len(expected_decisions)),
        achieved_budget_pct=100.0 * len(effective) / max(1, len(expected_decisions)),
        floor_verdict="applied" if floor_rescued_executed else "satisfied",
        floor_rescued_proposal_ids=tuple(sorted(floor_rescued_executed)),
        config_digest=digest_json(config),
        input_digest=expected.input_digest,
        cost_signal_vector_digest=digest_json([item.c3_cost_signal.to_dict() for item in observations]),
        decision_digest="",
    )
    expected_decision_payload = expected_provisional.semantic_payload()
    expected_decision_digest = digest_json(expected_decision_payload)
    if decision_payload != expected_decision_payload:
        raise ValueError("FI C3 decision semantic payload differs from the reconstructed decision")
    if str(payload["c3_decision_digest"]) != expected_decision_digest:
        raise ValueError("FI C3 decision digest differs from the reconstructed decision")
    if list(payload["decision_vector"]) != [item.to_dict() for item in expected_decisions]:
        raise ValueError("FI decision vector differs from the reconstructed decision")
    if list(payload["per_prefix_counts"]) != [item.to_dict() for item in expected_prefix_counts]:
        raise ValueError("FI per-prefix counts differ from the reconstructed decision")
    if list(payload["per_context_targets"]) != [dict(item) for item in expected_context_targets]:
        raise ValueError("FI per-context targets differ from the reconstructed decision")
    expected_survivors = sorted((item.proposal_id for item in expected_decisions if item.keep))
    if sorted(payload["final_survivor_vector"]) != expected_survivors:
        raise ValueError("FI final survivor vector differs from the reconstructed decision")
    decision_rows = {str(row["proposal_id"]): dict(row) for row in payload["decision_vector"]}
    if set(decision_rows) != {item.proposal_id for item in observations}:
        raise ValueError("FI decision rows differ from the observation vector")
    expected_policy = _thaw_payload(expected.policy)
    expected_granularity = str(expected_policy.get("granularity", "inactive"))
    expected_actions = dict(expected_policy.get("actions", {}))
    for observation in observations:
        row = decision_rows[observation.proposal_id]
        if bool(row["keep"]) != (observation.proposal_id not in effective):
            raise ValueError(f"FI decision keep flag differs for {observation.proposal_id}")
        expected_pre_floor = True if observe_only else observation.proposal_id not in capped
        if bool(row["pre_floor_keep"]) != expected_pre_floor:
            raise ValueError(f"FI pre-floor keep differs for {observation.proposal_id}")
        expected_floor_rescued = not observe_only and observation.proposal_id in floor_rescued
        if bool(row["floor_rescued"]) != expected_floor_rescued:
            raise ValueError(f"FI floor rescue flag differs for {observation.proposal_id}")
        suffix_op = str(observation.context[1]) if len(observation.context) > 1 else "unknown"
        prefix_op = mapping[observation.prefix_fingerprint]
        expected_context = {
            "op_pair": (prefix_op, suffix_op),
            "prefix_only": (prefix_op,),
            "suffix_only": (suffix_op,),
        }.get(expected_granularity)
        expected_raw_action = (
            ACTION_INACTIVE
            if expected_context is None or expected.inactive_reason is not None
            else str(expected_actions.get(format_context(expected_context), ACTION_KEEP_FULL))
        )
        if str(row["fi_raw_policy_action"]) != expected_raw_action:
            raise ValueError(f"FI raw policy action differs for {observation.proposal_id}")
        if bool(row["fi_raw_pruned"]) != (observation.proposal_id in raw_pruned):
            raise ValueError(f"FI raw flag differs for {observation.proposal_id}")
        if bool(row["fi_envelope_member"]) != (observation.proposal_id in envelope):
            raise ValueError(f"FI envelope flag differs for {observation.proposal_id}")
        expected_safety_restored = observation.proposal_id in raw_pruned - capped
        if bool(row["fi_safety_restored"]) != expected_safety_restored:
            raise ValueError(f"FI safety-restored flag differs for {observation.proposal_id}")
        if str(row["fi_history_decision_digest"]) != str(fi["safety_decision_digest"]):
            raise ValueError(f"FI history decision digest differs for {observation.proposal_id}")
    if int(decision_payload["requested_prune_count"]) != len(raw_pruned):
        raise ValueError("FI requested prune count differs from the raw prune set")
    if int(payload["requested"]["prune_count"]) != len(raw_pruned):
        raise ValueError("FI artifact requested prune count differs from the raw prune set")
    if int(decision_payload["achieved_prune_count"]) != len(effective):
        raise ValueError("FI achieved prune count differs from the effective prune set")
    if int(payload["achieved"]["prune_count"]) != len(effective):
        raise ValueError("FI artifact achieved prune count differs from the effective prune set")
    if (
        int(decision_payload["requested_downsample_prune_count"]) != 0
        or int(decision_payload["achieved_downsample_prune_count"]) != 0
    ):
        raise ValueError("FI arms never record downsample prunes")
    if sorted(decision_payload["floor_rescued_proposal_ids"]) != sorted(floor_rescued if not observe_only else set()):
        raise ValueError("FI decision floor rescue differs from the history payload")
    binding = dict(fi["expected_token_binding"])
    if binding.get("schema") != FI_SC_ACP_TOKEN_BINDING_SCHEMA:
        raise ValueError("FI expected token binding has an unsupported schema")
    if int(binding["round_id"]) != round_id or str(binding["attempt_id"]) != str(payload["attempt_id"]):
        raise ValueError("FI expected token binding differs from the attempt identity")
    if str(binding["decision_digest"]) != str(payload["c3_decision_digest"]):
        raise ValueError("FI expected token binding differs from the published decision digest")
    if str(binding["phase_a_input_digest"]) != str(decision_payload["input_digest"]):
        raise ValueError("FI expected token binding differs from the Phase-A input digest")
    if str(binding["history_digest_before"]) != str(fi["history_digest_before"]):
        raise ValueError("FI expected token binding differs from the history digest")
    artifact_proposal_ids = sorted((str(item["proposal_id"]) for item in payload["proposal_vector"]))
    if sorted((str(value) for value in binding["prepared_proposal_ids"])) != artifact_proposal_ids:
        raise ValueError("FI expected token binding differs from the artifact proposal vector")
    if str(binding["prepared_action_digest"]) != str(payload.get("prepared_action_digest", "")):
        raise ValueError("FI expected token binding differs from the prepared action digest")
    if str(binding["prepared_logical_action_digest"]) != str(prepared_action_payload["logical_action_digest"]):
        raise ValueError("FI expected token binding differs from the logical action digest")
    if str(fi["historical_policy_reconstructability"]) != "development-only":
        raise ValueError("FI history payload must mark development-only reconstructability")


def validate_c3_artifact_semantics_v1(payload: Mapping[str, Any]) -> None:
    if payload.get("inactive_or_noop_reason") == "c3_disabled_by_preset":
        return
    fi_payload = payload.get("fi_sc_acp_history_decision_v1")
    if fi_payload is not None:
        validate_fi_sc_acp_artifact_semantics_v1(payload, fi_payload)
        return
    observations = tuple((PhaseAObservationV1.from_mapping(item) for item in payload["phase_a_observation_vector"]))
    by_id = {item.proposal_id: item for item in observations}
    decision_payload = dict(payload["c3_decision_payload"])
    config = dict(payload["c3_config_payload"])
    if digest_json(config) != decision_payload.get("config_digest"):
        raise ValueError("C3 artifact config digest mismatch")
    target = DownsampleTargetV1(**dict(config["downsample_target"]))
    floor = int(config["survivor_floor_per_prefix"])
    forced_keep = config.get("force_keep_count")
    policy = dict(decision_payload["policy"])
    records = [
        {
            "proposal_id": item.proposal_id,
            "prefix": item.prefix_fingerprint,
            "context": item.context,
            "score": item.proxy_score,
            "cost": item.c3_cost_signal.value,
        }
        for item in observations
    ]
    if forced_keep is not None:
        forced_grouped: dict[tuple[str, ...], list[PhaseAObservationV1]] = defaultdict(list)
        for item in observations:
            forced_grouped[item.prefix_fingerprint,].append(item)
        reconstructed_policy = C3Policy(
            granularity="prefix_only",
            strategy="forced_keep_count",
            objective="fixed_keep",
            epsilon_regret=float(config["epsilon_regret"]),
            min_samples=int(config["min_samples"]),
            actions={format_context(ctx): ACTION_DOWNSAMPLE for ctx in sorted(forced_grouped)},
            inactive_reason=None,
            diagnostics={"forced_keep_count": int(forced_keep), "source": "0816I_phaseb_keep6_production"},
            thresholds={},
        )
    else:
        reconstructed_policy = select_c3_policy(
            records,
            candidate_granularities={
                "full_context": lambda record: tuple(record["context"]),
                "prefix_only": lambda record: (record["prefix"],),
            },
            score_fn=lambda record: float(record["score"]),
            cost_fn=lambda record: float(record["cost"]),
            epsilon_regret=float(config["epsilon_regret"]),
            min_samples=int(config["min_samples"]),
            fine_median_samples=int(config["fine_median_samples"]),
            sparse_median_samples=int(config["sparse_median_samples"]),
            max_low_sample_ratio=float(config["max_low_sample_ratio"]),
            min_quality_spread=float(config["min_quality_spread"]),
            guard_pct=float(config["guard_pct"]),
        )
    if reconstructed_policy.to_dict() != policy:
        raise ValueError("C3 artifact policy selection is not reconstructable")
    granularity = reconstructed_policy.granularity
    inactive_reason = reconstructed_policy.inactive_reason
    actions_payload = reconstructed_policy.actions
    grouped: dict[tuple[str, ...], list[PhaseAObservationV1]] = defaultdict(list)
    actions: dict[str, str] = {}
    ranking_contexts: dict[str, tuple[str, ...]] = {}
    ranking_positions: dict[str, int] = {}
    for item in observations:
        context = (item.prefix_fingerprint,) if granularity == "prefix_only" else item.context
        grouped[context].append(item)
        ranking_contexts[item.proposal_id] = context
        actions[item.proposal_id] = (
            ACTION_INACTIVE
            if inactive_reason is not None
            else str(actions_payload.get("||".join(context), ACTION_KEEP_FULL))
        )
    for context, items in grouped.items():
        for position, item in enumerate(sorted(items, key=lambda value: value.ranking_key())):
            ranking_positions[item.proposal_id] = position
    pre_floor_keep = {item.proposal_id: True for item in observations}
    reasons = {item.proposal_id: f"policy:{actions[item.proposal_id]}" for item in observations}
    requested_targets: dict[str, Mapping[str, Any] | None] = {item.proposal_id: None for item in observations}
    requested_downsample_pruned: set[str] = set()
    if inactive_reason is None:
        for context in sorted(grouped):
            ranked = sorted(grouped[context], key=lambda value: value.ranking_key())
            action = str(actions_payload.get("||".join(context), ACTION_KEEP_FULL))
            if action == ACTION_PRUNE:
                for item in ranked:
                    pre_floor_keep[item.proposal_id] = False
                    reasons[item.proposal_id] = "policy:prune"
            elif action == ACTION_DOWNSAMPLE:
                if forced_keep is not None:
                    projected = min(int(forced_keep), len(ranked))
                    target_payload = {
                        "schema": "ForcedKeepTargetV1",
                        "target_kind": "forced_count",
                        "value": int(forced_keep),
                        "eligible_count": len(ranked),
                        "pre_floor_target": projected,
                    }
                else:
                    projected = target.project(len(ranked))
                    target_payload = {**target.to_dict(), "eligible_count": len(ranked), "pre_floor_target": projected}
                for item in ranked:
                    requested_targets[item.proposal_id] = target_payload
                if projected is None:
                    for item in ranked:
                        reasons[item.proposal_id] = "not_applicable_keep"
                else:
                    for position, item in enumerate(ranked):
                        keep = position < projected
                        pre_floor_keep[item.proposal_id] = keep
                        reasons[item.proposal_id] = "downsample_keep" if keep else "downsample_prune"
                        if not keep:
                            requested_downsample_pruned.add(item.proposal_id)
            elif action != ACTION_KEEP_FULL:
                raise ValueError("C3 artifact contains an unknown policy action")
    else:
        for item in observations:
            reasons[item.proposal_id] = f"inactive:{inactive_reason}"
    final_keep = dict(pre_floor_keep)
    rescued: set[str] = set()
    prefixes = sorted({item.prefix_fingerprint for item in observations})
    for prefix in prefixes:
        prefix_items = [item for item in observations if item.prefix_fingerprint == prefix]
        needed = floor - sum((final_keep[item.proposal_id] for item in prefix_items))
        candidates = sorted(
            (item for item in prefix_items if not final_keep[item.proposal_id]), key=lambda value: value.ranking_key()
        )
        if needed > len(candidates):
            raise ValueError("C3 artifact cannot satisfy the configured prefix floor")
        for item in candidates[: max(0, needed)]:
            final_keep[item.proposal_id] = True
            rescued.add(item.proposal_id)
            reasons[item.proposal_id] = "survivor_floor_rescue"
    decisions = {str(item["proposal_id"]): dict(item) for item in payload["decision_vector"]}
    for proposal_id, observation in by_id.items():
        decision = decisions[proposal_id]
        expected = {
            "keep": final_keep[proposal_id],
            "pre_floor_keep": pre_floor_keep[proposal_id],
            "floor_rescued": proposal_id in rescued,
            "reason": reasons[proposal_id],
            "policy_action": actions[proposal_id],
            "ranking_context": list(ranking_contexts[proposal_id]),
            "ranking_position": ranking_positions[proposal_id],
            "ranking_key": list(observation.ranking_key()),
            "requested_target": requested_targets[proposal_id],
        }
        for key, value in expected.items():
            if decision.get(key) != value:
                raise ValueError(f"C3 artifact decision semantics mismatch for {proposal_id}:{key}")
    context_targets = tuple(
        (
            {
                "context": list(context),
                "policy_action": ACTION_INACTIVE
                if inactive_reason is not None
                else str(actions_payload.get("||".join(context), ACTION_KEEP_FULL)),
                "eligible_count": len(grouped[context]),
                "requested_target": requested_targets[grouped[context][0].proposal_id],
                "requested_retained_count": sum((pre_floor_keep[item.proposal_id] for item in grouped[context])),
                "pre_floor_retained_count": sum((pre_floor_keep[item.proposal_id] for item in grouped[context])),
                "achieved_retained_count": sum((final_keep[item.proposal_id] for item in grouped[context])),
                "achieved_prune_count": sum((not final_keep[item.proposal_id] for item in grouped[context])),
                "floor_rescued_proposal_ids": sorted(
                    (item.proposal_id for item in grouped[context] if item.proposal_id in rescued)
                ),
            }
            for context in sorted(grouped)
        )
    )
    if [dict(item) for item in context_targets] != payload["per_context_targets"]:
        raise ValueError("C3 artifact per-context achieved targets are not reconstructable")
    proposal_vector = {str(item["proposal_id"]): dict(item) for item in payload["proposal_vector"]}
    expected_prefix_counts = []
    for prefix in prefixes:
        prefix_ids = [item.proposal_id for item in observations if item.prefix_fingerprint == prefix]
        expected_prefix_counts.append(
            {
                "prefix_fingerprint": prefix,
                "planned_count": sum(
                    (str(item.get("prefix_fingerprint", "")) == prefix for item in proposal_vector.values())
                ),
                "phase_a_success_count": len(prefix_ids),
                "keep_count": sum((final_keep[item] for item in prefix_ids)),
                "prune_count": sum((not final_keep[item] for item in prefix_ids)),
                "downsample_prune_count": sum(
                    (not final_keep[item] and actions[item] == ACTION_DOWNSAMPLE for item in prefix_ids)
                ),
                "floor_applied": any((item in rescued for item in prefix_ids)),
                "rescued_proposal_ids": sorted((item for item in prefix_ids if item in rescued)),
            }
        )
    if expected_prefix_counts != payload["per_prefix_counts"]:
        raise ValueError("C3 artifact per-prefix counts are not reconstructable")
    requested_prune = sum((not value for value in pre_floor_keep.values()))
    achieved_prune = sum((not value for value in final_keep.values()))
    achieved_downsample = sum(
        (not final_keep[item.proposal_id] and actions[item.proposal_id] == ACTION_DOWNSAMPLE for item in observations)
    )
    requested = dict(payload["requested"])
    achieved = dict(payload["achieved"])
    expected_accounting = {
        "requested_prune": requested_prune,
        "requested_downsample": len(requested_downsample_pruned),
        "achieved_prune": achieved_prune,
        "achieved_downsample": achieved_downsample,
    }
    actual_accounting = {
        "requested_prune": requested.get("prune_count"),
        "requested_downsample": requested.get("downsample_prune_count"),
        "achieved_prune": achieved.get("prune_count"),
        "achieved_downsample": achieved.get("downsample_prune_count"),
    }
    if actual_accounting != expected_accounting:
        raise ValueError("C3 artifact requested/achieved accounting is not reconstructable")
    if set(payload["final_survivor_vector"]) != {item for item, keep in final_keep.items() if keep}:
        raise ValueError("C3 artifact final survivor vector is not reconstructable")


@dataclass(slots=True)
class PostPhaseAC3V1:
    epsilon_regret: float = 0.001
    min_samples: int = 3
    fine_median_samples: int = 10
    sparse_median_samples: int = 5
    max_low_sample_ratio: float = 0.5
    min_quality_spread: float = 0.02
    guard_pct: float = 0.05
    survivor_floor_per_prefix: int = 1
    force_keep_count: int | None = None
    downsample_target: DownsampleTargetV1 = field(
        default_factory=lambda: DownsampleTargetV1(target_kind="ratio", value=0.5)
    )
    preset_identity: Mapping[str, Any] = field(
        default_factory=lambda: {
            "schema": "B5CPreStrategyPresetIdentityV1",
            "status": "pre_b5d_schema_pending",
            "preset_id": "adaptive_tuning_v1",
        }
    )
    artifact_sink: Any | None = field(default=None, repr=False)
    _attempt_context: C3AttemptContextV1 | None = field(default=None, init=False, repr=False)
    _failure_provenance: Mapping[str, Any] | None = field(default=None, init=False, repr=False)
    _last_artifact: Mapping[str, Any] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.epsilon_regret = _finite(self.epsilon_regret, "epsilon_regret", minimum=0.0)
        self.min_samples = _non_negative_int(self.min_samples, "min_samples")
        self.fine_median_samples = _non_negative_int(self.fine_median_samples, "fine_median_samples")
        self.sparse_median_samples = _non_negative_int(self.sparse_median_samples, "sparse_median_samples")
        self.max_low_sample_ratio = _finite(self.max_low_sample_ratio, "max_low_sample_ratio", minimum=0.0, maximum=1.0)
        self.min_quality_spread = _finite(self.min_quality_spread, "min_quality_spread", minimum=0.0)
        self.guard_pct = _finite(self.guard_pct, "guard_pct", minimum=0.0, maximum=1.0)
        if self.survivor_floor_per_prefix != 1:
            raise ValueError("PostPhaseAC3V1 freezes survivor_floor_per_prefix=1")
        if self.min_samples < 1:
            raise ValueError("min_samples must be >= 1")
        if self.force_keep_count is not None:
            if (
                isinstance(self.force_keep_count, bool)
                or not isinstance(self.force_keep_count, int)
                or self.force_keep_count < 1
            ):
                raise ValueError("force_keep_count must be a positive int or None")
        if not isinstance(self.downsample_target, DownsampleTargetV1):
            self.downsample_target = DownsampleTargetV1(**dict(self.downsample_target))
        self.preset_identity = dict(self.preset_identity)

    @property
    def last_artifact(self) -> Mapping[str, Any] | None:
        return self._last_artifact

    @property
    def artifact_path(self) -> Any | None:
        return None if self.artifact_sink is None else getattr(self.artifact_sink, "path", None)

    @property
    def config_payload(self) -> dict[str, Any]:
        return {
            "schema_version": POST_PHASE_A_C3_SCHEMA_VERSION,
            "algorithm": POST_PHASE_A_C3_ALGORITHM,
            "epsilon_regret": self.epsilon_regret,
            "min_samples": self.min_samples,
            "fine_median_samples": self.fine_median_samples,
            "sparse_median_samples": self.sparse_median_samples,
            "max_low_sample_ratio": self.max_low_sample_ratio,
            "min_quality_spread": self.min_quality_spread,
            "guard_pct": self.guard_pct,
            "survivor_floor_per_prefix": self.survivor_floor_per_prefix,
            "downsample_target": self.downsample_target.to_dict(),
            "force_keep_count": self.force_keep_count,
            "granularity_order": ["full_context", "prefix_only"],
            "canonical_ranking": ["-proxy_score", "c3_cost_signal", "proposal_id"],
        }

    @staticmethod
    def _preparation_failure_provenance(
        proposals: Sequence[Any], *, attempt_id: str, arm_identity: str, profile_identity: str, fidelity_mode: str
    ) -> dict[str, Any]:

        def safe_value(proposal: Any, name: str) -> Any:
            try:
                value = _get(proposal, name, None)
            except Exception as exc:
                return {"unavailable_error_type": f"{type(exc).__module__}.{type(exc).__qualname__}"}
            if value is None or isinstance(value, (bool, int, str)):
                return value
            if isinstance(value, float):
                return value if math.isfinite(value) else str(value)
            return str(value)

        vector = tuple(
            (
                {
                    "position": position,
                    **{
                        name: safe_value(proposal, name)
                        for name in (
                            "proposal_id",
                            "round_id",
                            "planned_slot",
                            "bank_id",
                            "bank_idx",
                            "runtime_prefix_fingerprint",
                            "structure_digest",
                            "action_digest",
                            "policy_seed",
                            "model_seed",
                            "data_seed",
                        )
                    },
                }
                for position, proposal in enumerate(proposals)
            )
        )
        round_ids = sorted(
            {
                int(item["round_id"])
                for item in vector
                if isinstance(item["round_id"], int) and (not isinstance(item["round_id"], bool))
            }
        )
        return {
            "attempt_id": str(attempt_id),
            "round_id": round_ids[0] if len(round_ids) == 1 else None,
            "round_id_candidates": round_ids,
            "arm_identity": str(arm_identity),
            "profile_identity": str(profile_identity),
            "fidelity_mode": str(fidelity_mode),
            "proposal_count": len(vector),
            "proposal_vector_digest": digest_json(vector),
        }

    def prepare_attempt(
        self, proposals: Sequence[Any], *, attempt_id: str, arm_identity: str, profile_identity: str, fidelity_mode: str
    ) -> None:
        self._attempt_context = None
        self._last_artifact = None
        self._failure_provenance = self._preparation_failure_provenance(
            proposals,
            attempt_id=attempt_id,
            arm_identity=arm_identity,
            profile_identity=profile_identity,
            fidelity_mode=fidelity_mode,
        )
        vector: list[dict[str, Any]] = []
        estimates: list[PlacementCostEstimateV1] = []
        round_ids: set[int] = set()
        for proposal in proposals:
            proposal_id = str(_get(proposal, "proposal_id", ""))
            if not proposal_id:
                raise ValueError("C3 attempt proposal requires proposal_id")
            round_id = int(_get(proposal, "round_id"))
            round_ids.add(round_id)
            candidate = _get(proposal, "candidate")
            placement_value = float(_get(candidate, "total_seconds", 0.0))
            estimates.append(PlacementCostEstimateV1(proposal_id=proposal_id, value=placement_value))
            vector.append(
                {
                    "proposal_id": proposal_id,
                    "round_id": round_id,
                    "planned_slot": int(_get(proposal, "planned_slot")),
                    "bank_id": str(_get(proposal, "bank_id")),
                    "bank_idx": int(_get(proposal, "bank_idx")),
                    "prefix_fingerprint": str(_get(proposal, "runtime_prefix_fingerprint")),
                    "structure_digest": str(_get(proposal, "structure_digest")),
                    "action_digest": str(_get(proposal, "action_digest")),
                    "policy_seed": int(_get(proposal, "policy_seed")),
                    "model_seed": int(_get(proposal, "model_seed")),
                    "data_seed": int(_get(proposal, "data_seed")),
                }
            )
        if len(round_ids) != 1:
            raise ValueError("C3 attempt proposals must belong to exactly one round")
        self._attempt_context = C3AttemptContextV1(
            round_id=next(iter(round_ids)),
            attempt_id=attempt_id,
            arm_identity=arm_identity,
            profile_identity=profile_identity,
            preset_identity=dict(self.preset_identity),
            fidelity_mode=fidelity_mode,
            proposal_vector=tuple(sorted(vector, key=lambda item: item["proposal_id"])),
            placement_cost_estimates=tuple(sorted(estimates, key=lambda item: item.proposal_id)),
        )

    def select_policy(self, observations: Sequence[PhaseAObservationV1]) -> C3Policy:
        if self.force_keep_count is not None:
            return self._forced_keep_policy(observations)
        records = [
            {
                "proposal_id": item.proposal_id,
                "prefix": item.prefix_fingerprint,
                "context": item.context,
                "score": item.proxy_score,
                "cost": item.c3_cost_signal.value,
            }
            for item in observations
        ]
        return select_c3_policy(
            records,
            candidate_granularities={
                "full_context": lambda record: tuple(record["context"]),
                "prefix_only": lambda record: (record["prefix"],),
            },
            score_fn=lambda record: float(record["score"]),
            cost_fn=lambda record: float(record["cost"]),
            epsilon_regret=self.epsilon_regret,
            min_samples=self.min_samples,
            fine_median_samples=self.fine_median_samples,
            sparse_median_samples=self.sparse_median_samples,
            max_low_sample_ratio=self.max_low_sample_ratio,
            min_quality_spread=self.min_quality_spread,
            guard_pct=self.guard_pct,
        )

    def _forced_keep_policy(self, observations: Sequence[PhaseAObservationV1]) -> C3Policy:
        actions: dict[str, str] = {}
        grouped: dict[tuple[str, ...], list[PhaseAObservationV1]] = defaultdict(list)
        for item in observations:
            grouped[item.prefix_fingerprint,].append(item)
        for context in sorted(grouped):
            actions[format_context(context)] = ACTION_DOWNSAMPLE
        return C3Policy(
            granularity="prefix_only",
            strategy="forced_keep_count",
            objective="fixed_keep",
            epsilon_regret=self.epsilon_regret,
            min_samples=self.min_samples,
            actions=actions,
            inactive_reason=None,
            diagnostics={"forced_keep_count": self.force_keep_count, "source": "0816I_phaseb_keep6_production"},
            thresholds={},
        )

    def _effective_policy(self, observations: Sequence[PhaseAObservationV1]) -> C3Policy:
        return self.select_policy(observations)

    def decide(
        self,
        observations: Sequence[PhaseAObservationV1 | Mapping[str, Any]],
        *,
        expected_proposal_ids: Sequence[str] | None = None,
        planned_count_by_prefix: Mapping[str, int] | None = None,
    ) -> C3RoundDecisionV1:
        typed = tuple(
            (
                value if isinstance(value, PhaseAObservationV1) else PhaseAObservationV1.from_mapping(value)
                for value in observations
            )
        )
        by_id = {item.proposal_id: item for item in typed}
        if len(by_id) != len(typed):
            duplicates = sorted(
                (item for item, count in Counter((value.proposal_id for value in typed)).items() if count > 1)
            )
            raise ValueError(f"duplicate Phase-A proposal ids: {duplicates!r}")
        if expected_proposal_ids is not None:
            expected = tuple((str(value) for value in expected_proposal_ids))
            if len(set(expected)) != len(expected):
                raise ValueError("expected proposal ids contain duplicates")
            missing = sorted(set(expected) - set(by_id))
            unknown = sorted(set(by_id) - set(expected))
            if missing or unknown:
                raise ValueError(f"Phase-A observation coverage mismatch: missing={missing!r}, unknown={unknown!r}")
        canonical = tuple(sorted(typed, key=lambda item: item.proposal_id))
        if not canonical:
            raise ValueError("PostPhaseAC3V1 requires at least one successful Phase-A observation")
        if self.artifact_sink is not None:
            if self._attempt_context is None:
                raise RuntimeError("C3 artifact publication requires prepare_attempt")
            if set(by_id) != {str(item["proposal_id"]) for item in self._attempt_context.proposal_vector}:
                raise ValueError("prepared C3 proposal vector differs from Phase-A observation vector")
        success_counts = Counter((item.prefix_fingerprint for item in canonical))
        planned = {
            key: _non_negative_int(value, f"planned_count_by_prefix[{key!r}]")
            for key, value in (planned_count_by_prefix or {}).items()
        }
        unknown_prefixes = set(planned) - set(success_counts)
        if unknown_prefixes:
            raise ValueError(f"planned_count_by_prefix has no Phase-A success: {sorted(unknown_prefixes)!r}")
        for prefix, success_count in success_counts.items():
            planned.setdefault(prefix, success_count)
            if planned[prefix] < success_count:
                raise ValueError(f"planned count for prefix {prefix!r} is smaller than Phase-A successes")
        policy = self._effective_policy(canonical)
        grouped: dict[tuple[str, ...], list[PhaseAObservationV1]] = defaultdict(list)
        actions: dict[str, str] = {}
        ranking_contexts: dict[str, tuple[str, ...]] = {}
        for item in canonical:
            context = (item.prefix_fingerprint,) if policy.granularity == "prefix_only" else item.context
            grouped[context].append(item)
            actions[item.proposal_id] = policy.action_for(context)
            ranking_contexts[item.proposal_id] = context
        pre_floor_keep = {item.proposal_id: True for item in canonical}
        reasons = {item.proposal_id: f"policy:{actions[item.proposal_id]}" for item in canonical}
        requested_targets: dict[str, Mapping[str, Any] | None] = {item.proposal_id: None for item in canonical}
        ranking_positions: dict[str, int] = {}
        requested_downsample_pruned: set[str] = set()
        for context in sorted(grouped):
            ranked = sorted(grouped[context], key=lambda item: item.ranking_key())
            for position, item in enumerate(ranked):
                ranking_positions[item.proposal_id] = position
        if policy.inactive_reason is None:
            for context in sorted(grouped):
                ranked = sorted(grouped[context], key=lambda item: item.ranking_key())
                action = policy.action_for(context)
                if action == ACTION_PRUNE:
                    for item in ranked:
                        pre_floor_keep[item.proposal_id] = False
                        reasons[item.proposal_id] = "policy:prune"
                elif action == ACTION_DOWNSAMPLE:
                    if self.force_keep_count is not None:
                        target = min(self.force_keep_count, len(ranked))
                        target_payload = {
                            "schema": "ForcedKeepTargetV1",
                            "target_kind": "forced_count",
                            "value": self.force_keep_count,
                            "eligible_count": len(ranked),
                            "pre_floor_target": target,
                        }
                    else:
                        target = self.downsample_target.project(len(ranked))
                        target_payload = {
                            **self.downsample_target.to_dict(),
                            "eligible_count": len(ranked),
                            "pre_floor_target": target,
                        }
                    for item in ranked:
                        requested_targets[item.proposal_id] = target_payload
                    if target is None:
                        for item in ranked:
                            reasons[item.proposal_id] = "not_applicable_keep"
                    else:
                        for position, item in enumerate(ranked):
                            keep = position < target
                            pre_floor_keep[item.proposal_id] = keep
                            reasons[item.proposal_id] = "downsample_keep" if keep else "downsample_prune"
                            if not keep:
                                requested_downsample_pruned.add(item.proposal_id)
        else:
            for item in canonical:
                reasons[item.proposal_id] = f"inactive:{policy.inactive_reason}"
        requested_prune_count = sum((not value for value in pre_floor_keep.values()))
        final_keep = dict(pre_floor_keep)
        rescued: set[str] = set()
        for prefix in sorted(success_counts):
            prefix_items = [item for item in canonical if item.prefix_fingerprint == prefix]
            current = sum((final_keep[item.proposal_id] for item in prefix_items))
            needed = self.survivor_floor_per_prefix - current
            if needed > 0:
                rescue_candidates = sorted(
                    (item for item in prefix_items if not final_keep[item.proposal_id]),
                    key=lambda item: item.ranking_key(),
                )
                if len(rescue_candidates) < needed:
                    raise ValueError("C3 prefix floor cannot be satisfied")
                for item in rescue_candidates[:needed]:
                    final_keep[item.proposal_id] = True
                    rescued.add(item.proposal_id)
                    reasons[item.proposal_id] = "survivor_floor_rescue"
        decisions = tuple(
            (
                C3SurvivorDecisionV1(
                    proposal_id=item.proposal_id,
                    prefix_fingerprint=item.prefix_fingerprint,
                    keep=final_keep[item.proposal_id],
                    pre_floor_keep=pre_floor_keep[item.proposal_id],
                    floor_rescued=item.proposal_id in rescued,
                    reason=reasons[item.proposal_id],
                    policy_action=actions[item.proposal_id],
                    observation_digest=digest_json(item.to_dict()),
                    ranking_context=ranking_contexts[item.proposal_id],
                    ranking_position=ranking_positions[item.proposal_id],
                    ranking_key=item.ranking_key(),
                    requested_target=requested_targets[item.proposal_id],
                )
                for item in canonical
            )
        )
        per_context_targets = tuple(
            (
                {
                    "context": list(context),
                    "policy_action": policy.action_for(context),
                    "eligible_count": len(grouped[context]),
                    "requested_target": requested_targets[grouped[context][0].proposal_id],
                    "requested_retained_count": sum((pre_floor_keep[item.proposal_id] for item in grouped[context])),
                    "pre_floor_retained_count": sum((pre_floor_keep[item.proposal_id] for item in grouped[context])),
                    "achieved_retained_count": sum((final_keep[item.proposal_id] for item in grouped[context])),
                    "achieved_prune_count": sum((not final_keep[item.proposal_id] for item in grouped[context])),
                    "floor_rescued_proposal_ids": sorted(
                        (item.proposal_id for item in grouped[context] if item.proposal_id in rescued)
                    ),
                }
                for context in sorted(grouped)
            )
        )
        per_prefix = tuple(
            (
                C3PrefixCountsV1(
                    prefix_fingerprint=prefix,
                    planned_count=planned[prefix],
                    phase_a_success_count=success_counts[prefix],
                    keep_count=sum((item.keep for item in decisions if item.prefix_fingerprint == prefix)),
                    prune_count=sum((not item.keep for item in decisions if item.prefix_fingerprint == prefix)),
                    downsample_prune_count=sum(
                        (
                            not item.keep and item.policy_action == ACTION_DOWNSAMPLE
                            for item in decisions
                            if item.prefix_fingerprint == prefix
                        )
                    ),
                    floor_applied=any(
                        (item.proposal_id in rescued for item in decisions if item.prefix_fingerprint == prefix)
                    ),
                    rescued_proposal_ids=tuple(
                        (
                            item.proposal_id
                            for item in decisions
                            if item.prefix_fingerprint == prefix and item.floor_rescued
                        )
                    ),
                )
                for prefix in sorted(success_counts)
            )
        )
        achieved_prune_count = sum((not item.keep for item in decisions))
        achieved_downsample_prune_count = sum(
            (not item.keep and item.policy_action == ACTION_DOWNSAMPLE for item in decisions)
        )
        count = len(decisions)
        config_digest = digest_json(self.config_payload)
        input_digest = digest_json([item.to_dict() for item in canonical])
        cost_signal_vector_digest = digest_json([item.c3_cost_signal.to_dict() for item in canonical])
        noop_reason = (
            f"adaptive_noop_after_phase_a:{policy.inactive_reason}" if policy.inactive_reason is not None else None
        )
        provisional = C3RoundDecisionV1(
            decisions=decisions,
            per_prefix_counts=per_prefix,
            per_context_targets=per_context_targets,
            policy=policy.to_dict(),
            inactive_reason=policy.inactive_reason,
            noop_reason=noop_reason,
            requested_prune_count=requested_prune_count,
            achieved_prune_count=achieved_prune_count,
            requested_downsample_prune_count=len(requested_downsample_pruned),
            achieved_downsample_prune_count=achieved_downsample_prune_count,
            requested_budget_pct=100.0 * requested_prune_count / count,
            achieved_budget_pct=100.0 * achieved_prune_count / count,
            floor_verdict="applied" if rescued else "satisfied",
            floor_rescued_proposal_ids=tuple(sorted(rescued)),
            config_digest=config_digest,
            input_digest=input_digest,
            cost_signal_vector_digest=cost_signal_vector_digest,
            decision_digest="",
        )
        decision = replace(provisional, decision_digest=digest_json(provisional.semantic_payload()))
        decision.verify(expected_proposal_ids=tuple(by_id))
        if self.artifact_sink is not None:
            artifact = self._build_artifact(decision=decision, observations=canonical)
            self.artifact_sink.write_artifact(artifact)
            self._last_artifact = artifact
            decision = replace(
                decision, publication_status="published", artifact_digest=str(artifact["artifact_digest"])
            )
        return decision

    def publish_disabled_by_preset(self) -> Mapping[str, Any] | None:
        if self.artifact_sink is None:
            return None
        if self._attempt_context is None:
            raise RuntimeError("disabled C3 artifact publication requires prepare_attempt")
        context = self._attempt_context
        decision_payload = {
            "schema_version": POST_PHASE_A_C3_SCHEMA_VERSION,
            "algorithm": POST_PHASE_A_C3_ALGORITHM,
            "status": "c3_disabled_by_preset",
            "proposal_ids": [item["proposal_id"] for item in context.proposal_vector],
        }
        artifact = self._artifact_payload(
            decision_payload=decision_payload,
            decision_digest=digest_json(decision_payload),
            observations=(),
            canonical_ranking=(),
            decision_vector=(),
            requested={"kind": "disabled", "count": 0, "ratio": 0.0},
            achieved={"prune_count": 0, "downsample_prune_count": 0, "saved_continuation_count": 0},
            per_prefix_counts=(),
            per_context_targets=(),
            floor_rescued=(),
            inactive_reason="c3_disabled_by_preset",
            final_survivors=tuple((item["proposal_id"] for item in context.proposal_vector)),
        )
        self.artifact_sink.write_artifact(artifact)
        self._last_artifact = artifact
        return artifact

    def _build_artifact(
        self, *, decision: C3RoundDecisionV1, observations: Sequence[PhaseAObservationV1]
    ) -> Mapping[str, Any]:
        return self._artifact_payload(
            decision_payload=decision.semantic_payload(),
            decision_digest=decision.decision_digest,
            observations=tuple((item.to_dict() for item in observations)),
            canonical_ranking=tuple(
                (
                    {
                        "proposal_id": item.proposal_id,
                        "ranking_context": list(item.ranking_context),
                        "ranking_position": item.ranking_position,
                        "ranking_key": list(item.ranking_key),
                    }
                    for item in sorted(
                        decision.decisions,
                        key=lambda item: (item.prefix_fingerprint, item.ranking_position, item.proposal_id),
                    )
                )
            ),
            decision_vector=tuple((item.to_dict() for item in decision.decisions)),
            requested={
                "prune_count": decision.requested_prune_count,
                "downsample_prune_count": decision.requested_downsample_prune_count,
                "budget_ratio": decision.requested_budget_pct / 100.0,
                "downsample_target": self.downsample_target.to_dict(),
            },
            achieved={
                "prune_count": decision.achieved_prune_count,
                "downsample_prune_count": decision.achieved_downsample_prune_count,
                "saved_continuation_count": decision.achieved_prune_count,
                "budget_ratio": decision.achieved_budget_pct / 100.0,
            },
            per_prefix_counts=tuple((item.to_dict() for item in decision.per_prefix_counts)),
            per_context_targets=decision.per_context_targets,
            floor_rescued=decision.floor_rescued_proposal_ids,
            inactive_reason=decision.noop_reason,
            final_survivors=decision.kept_proposal_ids,
        )

    def _artifact_payload(
        self,
        *,
        decision_payload: Mapping[str, Any],
        decision_digest: str,
        observations: Sequence[Mapping[str, Any]],
        canonical_ranking: Sequence[Mapping[str, Any]],
        decision_vector: Sequence[Mapping[str, Any]],
        requested: Mapping[str, Any],
        achieved: Mapping[str, Any],
        per_prefix_counts: Sequence[Mapping[str, Any]],
        per_context_targets: Sequence[Mapping[str, Any]],
        floor_rescued: Sequence[str],
        inactive_reason: str | None,
        final_survivors: Sequence[str],
    ) -> Mapping[str, Any]:
        assert self._attempt_context is not None
        context = self._attempt_context
        placement_vector = [item.to_dict() for item in context.placement_cost_estimates]
        cost_signal_vector = [dict(item["c3_cost_signal"]) for item in observations]
        payload: dict[str, Any] = {
            "schema": C3_FIDELITY_ARTIFACT_SCHEMA,
            "schema_version": POST_PHASE_A_C3_SCHEMA_VERSION,
            "round_id": context.round_id,
            "attempt_id": context.attempt_id,
            "arm_identity": context.arm_identity,
            "profile_identity": context.profile_identity,
            "preset_identity": dict(context.preset_identity),
            "fidelity_mode": context.fidelity_mode,
            "proposal_vector": [dict(item) for item in context.proposal_vector],
            "phase_a_observation_vector": [dict(item) for item in observations],
            "canonical_ranking": [dict(item) for item in canonical_ranking],
            "decision_vector": [dict(item) for item in decision_vector],
            "requested": dict(requested),
            "achieved": dict(achieved),
            "per_prefix_counts": [dict(item) for item in per_prefix_counts],
            "per_context_targets": [dict(item) for item in per_context_targets],
            "floor_rescued_proposal_ids": list(floor_rescued),
            "inactive_or_noop_reason": inactive_reason,
            "c3_config_payload": self.config_payload,
            "c3_decision_payload": dict(decision_payload),
            "c3_decision_digest": decision_digest,
            "c3_cost_signal": {
                "schema": C3_COST_SIGNAL_SCHEMA,
                "vector": cost_signal_vector,
                "vector_digest": digest_json(cost_signal_vector),
            },
            "placement_cost_estimate": {
                "schema": PLACEMENT_COST_ESTIMATE_SCHEMA,
                "vector": placement_vector,
                "vector_digest": digest_json(placement_vector),
                "logical_c3_influence": False,
            },
            "cost_boundaries": {
                "phase_a": "reference_ready_to_complete_phase_a_vector_v1",
                "c3": "complete_phase_a_vector_to_durable_c3_publication_v1",
                "phase_b": "post_publication_owner_local_continue_plus_2_v1",
                "cleanup": "post_complete_phase_b_vector_cleanup_v1",
            },
            "final_survivor_vector": list(final_survivors),
            "publication_status": "published",
        }
        payload["artifact_digest"] = digest_json(payload)
        return payload

    def publish_attempt_failure(self, error: BaseException) -> Mapping[str, Any] | None:
        if self.artifact_sink is None:
            return None
        published = self._last_artifact
        if self._attempt_context is None:
            if self._failure_provenance is None:
                return None
            provenance = dict(self._failure_provenance)
            failure_stage = "preparation_validation"
        else:
            provenance = {
                "attempt_id": self._attempt_context.attempt_id,
                "round_id": self._attempt_context.round_id,
                "round_id_candidates": [self._attempt_context.round_id],
                "arm_identity": self._attempt_context.arm_identity,
                "profile_identity": self._attempt_context.profile_identity,
                "fidelity_mode": self._attempt_context.fidelity_mode,
                "proposal_count": len(self._attempt_context.proposal_vector),
                "proposal_vector_digest": digest_json(self._attempt_context.proposal_vector),
            }
            failure_stage = "post_publication" if published is not None else "post_preparation"
        payload: dict[str, Any] = {
            "schema": "C3AttemptFailureV1",
            "schema_version": POST_PHASE_A_C3_SCHEMA_VERSION,
            **provenance,
            "failure_stage": failure_stage,
            "attempt_status": "failed",
            "published_artifact_digest": None if published is None else published["artifact_digest"],
            "c3_decision_digest": None if published is None else published["c3_decision_digest"],
            "error_type": f"{type(error).__module__}.{type(error).__qualname__}",
            "error_digest": digest_json({"type": type(error).__qualname__, "message": str(error)}),
        }
        payload["record_digest"] = digest_json(payload)
        self.artifact_sink.write_attempt_failure(payload)
        return payload

    def close(self) -> None:
        if self.artifact_sink is not None:
            self.artifact_sink.close()


HISTORY_SAFETY_C3_SCHEMA = "HistoryAdaptiveSafetyC3V1"
SAFETY_CAPPED_DECISION_SCHEMA = "SafetyCappedAdaptiveC3DecisionV1"
HISTORY_COMMIT_SCHEMA = "HistoryAdaptiveSafetyCommitV1"


def _freeze_payload(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze_payload(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple((_freeze_payload(item) for item in value))
    return value


def _thaw_payload(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw_payload(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_payload(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class SafetyCappedAdaptiveC3DecisionV1:
    round_id: int
    input_digest: str
    prefix_operator_digest: str
    history_digest_before: str
    kept_proposal_ids: tuple[str, ...]
    pruned_proposal_ids: tuple[str, ...]
    raw_pruned_proposal_ids: tuple[str, ...]
    envelope_proposal_ids: tuple[str, ...]
    policy: Mapping[str, Any]
    inactive_reason: str | None
    envelope_prune_cap: int
    max_pruned_per_prefix: int
    envelope_verified: bool
    committed_history_count: int
    committed_round_count: int
    decision_digest: str = ""
    capped_pruned_proposal_ids: tuple[str, ...] = ()
    floor_rescued_proposal_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "policy", _freeze_payload(self.policy))
        expected = digest_json(self.semantic_payload())
        if self.decision_digest and self.decision_digest != expected:
            raise ValueError("SafetyCappedAdaptiveC3DecisionV1 digest mismatch")
        object.__setattr__(self, "decision_digest", expected)

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "schema": SAFETY_CAPPED_DECISION_SCHEMA,
            "round_id": self.round_id,
            "input_digest": self.input_digest,
            "prefix_operator_digest": self.prefix_operator_digest,
            "history_digest_before": self.history_digest_before,
            "kept_proposal_ids": list(self.kept_proposal_ids),
            "pruned_proposal_ids": list(self.pruned_proposal_ids),
            "raw_pruned_proposal_ids": list(self.raw_pruned_proposal_ids),
            "envelope_proposal_ids": list(self.envelope_proposal_ids),
            "capped_pruned_proposal_ids": list(self.capped_pruned_proposal_ids),
            "floor_rescued_proposal_ids": list(self.floor_rescued_proposal_ids),
            "policy": _thaw_payload(self.policy),
            "inactive_reason": self.inactive_reason,
            "envelope_prune_cap": self.envelope_prune_cap,
            "max_pruned_per_prefix": self.max_pruned_per_prefix,
            "envelope_verified": self.envelope_verified,
            "committed_history_count": self.committed_history_count,
            "committed_round_count": self.committed_round_count,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.semantic_payload(), "decision_digest": self.decision_digest}


@dataclass(frozen=True, slots=True)
class HistoryAdaptiveSafetyCommitV1:
    round_id: int
    input_digest: str
    prefix_operator_digest: str
    history_digest_before: str
    decision_digest: str
    prepared_action_digest: str
    prepared_proposal_ids: tuple[str, ...]
    phase_a_proposal_ids: tuple[str, ...]
    phase_a_projection_digest: str
    records: tuple[Mapping[str, Any], ...]
    token_digest: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "prepared_proposal_ids", tuple(sorted((str(value) for value in self.prepared_proposal_ids)))
        )
        object.__setattr__(
            self, "phase_a_proposal_ids", tuple(sorted((str(value) for value in self.phase_a_proposal_ids)))
        )
        object.__setattr__(self, "records", tuple((_freeze_payload(record) for record in self.records)))
        if not self.prepared_action_digest:
            raise ValueError("HistoryAdaptiveSafetyCommitV1 requires action identity")
        if len(self.prepared_proposal_ids) != len(set(self.prepared_proposal_ids)):
            raise ValueError("HistoryAdaptiveSafetyCommitV1 prepared proposal ids contain duplicates")
        if not set(self.phase_a_proposal_ids) <= set(self.prepared_proposal_ids):
            raise ValueError("HistoryAdaptiveSafetyCommitV1 Phase-A ids are outside prepared proposals")
        expected = digest_json(self.semantic_payload())
        if self.token_digest and self.token_digest != expected:
            raise ValueError("HistoryAdaptiveSafetyCommitV1 digest mismatch")
        object.__setattr__(self, "token_digest", expected)

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "schema": HISTORY_COMMIT_SCHEMA,
            "round_id": self.round_id,
            "input_digest": self.input_digest,
            "prefix_operator_digest": self.prefix_operator_digest,
            "history_digest_before": self.history_digest_before,
            "decision_digest": self.decision_digest,
            "prepared_action_digest": self.prepared_action_digest,
            "prepared_proposal_ids": list(self.prepared_proposal_ids),
            "phase_a_proposal_ids": list(self.phase_a_proposal_ids),
            "phase_a_projection_digest": self.phase_a_projection_digest,
            "records": [_thaw_payload(record) for record in self.records],
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.semantic_payload(), "token_digest": self.token_digest}


class HistoryAdaptiveSafetyC3V1:
    def __init__(
        self,
        *,
        epsilon_regret: float = 0.001,
        min_samples: int = 3,
        fine_median_samples: int = 10,
        sparse_median_samples: int = 5,
        max_low_sample_ratio: float = 0.5,
        min_quality_spread: float = 0.02,
        guard_pct: float = 0.05,
        envelope_prune_cap: int = 2,
        survivor_floor_per_prefix: int = 1,
        downsample_ratio: float = 0.5,
    ) -> None:
        self.epsilon_regret = _finite(epsilon_regret, "epsilon_regret", minimum=0.0)
        self.min_samples = _non_negative_int(min_samples, "min_samples")
        if self.min_samples < 1:
            raise ValueError("min_samples must be >= 1")
        self.fine_median_samples = _non_negative_int(fine_median_samples, "fine_median_samples")
        self.sparse_median_samples = _non_negative_int(sparse_median_samples, "sparse_median_samples")
        self.max_low_sample_ratio = _finite(max_low_sample_ratio, "max_low_sample_ratio", minimum=0.0, maximum=1.0)
        self.min_quality_spread = _finite(min_quality_spread, "min_quality_spread", minimum=0.0)
        self.guard_pct = _finite(guard_pct, "guard_pct", minimum=0.0, maximum=1.0)
        if (
            isinstance(envelope_prune_cap, bool)
            or not isinstance(envelope_prune_cap, int)
            or envelope_prune_cap not in (2, 3)
        ):
            raise ValueError("HistoryAdaptiveSafetyC3V1 supports envelope_prune_cap in {2, 3} (0822A)")
        self.envelope_prune_cap = int(envelope_prune_cap)
        if (
            isinstance(survivor_floor_per_prefix, bool)
            or not isinstance(survivor_floor_per_prefix, int)
            or survivor_floor_per_prefix != 1
        ):
            raise ValueError("HistoryAdaptiveSafetyC3V1 freezes survivor_floor_per_prefix=1")
        self.survivor_floor_per_prefix = 1
        self.downsample_ratio = _finite(downsample_ratio, "downsample_ratio", minimum=0.0, maximum=1.0)
        if self.downsample_ratio != 0.5:
            raise ValueError("HistoryAdaptiveSafetyC3V1 freezes downsample_ratio=0.5")
        self._history: list[dict[str, Any]] = []
        self._next_round_id = 0
        self._issued_tokens: dict[int, HistoryAdaptiveSafetyCommitV1] = {}

    @property
    def committed_history_count(self) -> int:
        return len(self._history)

    @property
    def committed_history_view(self) -> tuple[Mapping[str, Any], ...]:
        return tuple((MappingProxyType(dict(record)) for record in self._history))

    @property
    def committed_history(self) -> tuple[Mapping[str, Any], ...]:
        return self.committed_history_view

    @property
    def next_round_id(self) -> int:
        return self._next_round_id

    @property
    def committed_round_count(self) -> int:
        return self._next_round_id

    @property
    def committed_history_digest(self) -> str:
        return self._history_digest()

    @property
    def state_digest(self) -> str:
        return digest_json(
            {
                "schema": HISTORY_SAFETY_C3_SCHEMA,
                "next_round_id": self._next_round_id,
                "history": self._history,
                "issued_token_digests": sorted((token.token_digest for token in self._issued_tokens.values())),
            }
        )

    def _history_digest(self) -> str:
        return digest_json(self._history)

    @staticmethod
    def _prefix_operator_digest(
        observations: Sequence[PhaseAObservationV1], prefix_operators: Mapping[str, str]
    ) -> str:
        fingerprints = sorted({item.prefix_fingerprint for item in observations})
        missing = [fingerprint for fingerprint in fingerprints if fingerprint not in prefix_operators]
        if missing:
            raise ValueError(f"prefix operator mapping is missing runtime prefixes {missing!r}")
        payload = {fingerprint: str(prefix_operators[fingerprint]) for fingerprint in fingerprints}
        return digest_json(payload)

    @staticmethod
    def _phase_a_projection_digest(observations: Sequence[PhaseAObservationV1]) -> str:
        payload = [
            {
                "proposal_id": item.proposal_id,
                "prefix_fingerprint": item.prefix_fingerprint,
                "proxy_accuracy": float(item.proxy_score),
            }
            for item in sorted(observations, key=lambda item: item.proposal_id)
        ]
        return digest_json(payload)

    @classmethod
    def from_committed_history(
        cls, records: Sequence[Mapping[str, Any]], *, round_cursor: int, envelope_prune_cap: int = 2
    ) -> HistoryAdaptiveSafetyC3V1:
        selector = cls(envelope_prune_cap=envelope_prune_cap)
        selector._history = [dict(record) for record in records]
        selector._next_round_id = _non_negative_int(round_cursor, "round_cursor")
        return selector

    def _observation_records(
        self, observations: Sequence[PhaseAObservationV1], prefix_operators: Mapping[str, str]
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for item in observations:
            operator = prefix_operators.get(item.prefix_fingerprint)
            if operator is None:
                raise ValueError(f"prefix operator mapping is missing runtime prefix {item.prefix_fingerprint!r}")
            context = list(item.context)
            assert isinstance(item.c3_cost_signal, C3CostSignalV1)
            records.append(
                {
                    "prefix_op": str(operator),
                    "suffix_op": str(context[1]) if len(context) > 1 else "unknown",
                    "score": float(item.proxy_score),
                    "cost": float(item.c3_cost_signal.value),
                }
            )
        return records

    def _select_policy(self) -> C3Policy:
        return select_c3_policy(
            self._history,
            candidate_granularities={
                "op_pair": lambda record: (record["prefix_op"], record["suffix_op"]),
                "prefix_only": lambda record: (record["prefix_op"],),
                "suffix_only": lambda record: (record["suffix_op"],),
            },
            score_fn=lambda record: float(record["score"]),
            cost_fn=lambda record: float(record["cost"]),
            epsilon_regret=self.epsilon_regret,
            min_samples=self.min_samples,
            fine_median_samples=self.fine_median_samples,
            sparse_median_samples=self.sparse_median_samples,
            max_low_sample_ratio=self.max_low_sample_ratio,
            min_quality_spread=self.min_quality_spread,
            guard_pct=self.guard_pct,
        )

    def _current_context(
        self, observation: PhaseAObservationV1, granularity: str, prefix_operators: Mapping[str, str]
    ) -> tuple[str, ...]:
        operator = prefix_operators.get(observation.prefix_fingerprint)
        if operator is None:
            raise ValueError(f"prefix operator mapping is missing runtime prefix {observation.prefix_fingerprint!r}")
        suffix_op = str(list(observation.context)[1]) if len(observation.context) > 1 else "unknown"
        if granularity == "op_pair":
            return (str(operator), suffix_op)
        if granularity == "prefix_only":
            return (str(operator),)
        if granularity == "suffix_only":
            return (suffix_op,)
        raise ValueError(f"unsupported history policy granularity: {granularity!r}")

    def _raw_pruned_ids(
        self, observations: Sequence[PhaseAObservationV1], policy: C3Policy, prefix_operators: Mapping[str, str]
    ) -> set[str]:
        grouped: dict[tuple[str, ...], list[PhaseAObservationV1]] = defaultdict(list)
        for observation in observations:
            grouped[self._current_context(observation, policy.granularity, prefix_operators)].append(observation)
        pruned: set[str] = set()
        for context in sorted(grouped):
            ranked = sorted(grouped[context], key=lambda item: item.ranking_key())
            action = policy.action_for(context)
            if action == ACTION_PRUNE:
                pruned.update((item.proposal_id for item in ranked))
            elif action == ACTION_DOWNSAMPLE:
                target = int(len(ranked) * self.downsample_ratio)
                if 0 < target < len(ranked):
                    pruned.update((item.proposal_id for item in ranked[target:]))
            elif action not in {ACTION_KEEP_FULL, ACTION_INACTIVE}:
                raise ValueError(f"history policy produced unknown action {action!r}")
        return pruned

    def _envelope_ids(self, observations: Sequence[PhaseAObservationV1]) -> set[str]:
        by_prefix: dict[str, list[PhaseAObservationV1]] = defaultdict(list)
        for observation in observations:
            by_prefix[observation.prefix_fingerprint].append(observation)
        envelope: set[str] = set()
        for cohort in by_prefix.values():
            ranked = sorted(cohort, key=lambda item: item.ranking_key())
            keep = len(ranked) - min(self.envelope_prune_cap, len(ranked))
            envelope.update((item.proposal_id for item in ranked[keep:]))
        return envelope

    def decide(
        self,
        observations: Sequence[PhaseAObservationV1 | Mapping[str, Any]],
        *,
        round_id: int,
        prefix_operators: Mapping[str, str],
    ) -> SafetyCappedAdaptiveC3DecisionV1:
        _non_negative_int(round_id, "round_id")
        if round_id != self._next_round_id:
            raise ValueError(f"history selector expected round {self._next_round_id}, got {round_id}")
        typed = tuple(
            (
                value if isinstance(value, PhaseAObservationV1) else PhaseAObservationV1.from_mapping(value)
                for value in observations
            )
        )
        if not typed:
            raise ValueError("HistoryAdaptiveSafetyC3V1.decide requires at least one Phase-A observation")
        ids = [item.proposal_id for item in typed]
        if len(ids) != len(set(ids)):
            raise ValueError("HistoryAdaptiveSafetyC3V1.decide received duplicate proposal ids")
        input_digest = digest_json([item.to_dict() for item in sorted(typed, key=lambda item: item.proposal_id)])
        prefix_operator_digest = self._prefix_operator_digest(typed, prefix_operators)
        history_digest_before = self._history_digest()
        if not self._history:
            return SafetyCappedAdaptiveC3DecisionV1(
                round_id=round_id,
                input_digest=input_digest,
                prefix_operator_digest=prefix_operator_digest,
                history_digest_before=history_digest_before,
                kept_proposal_ids=tuple(sorted(ids)),
                pruned_proposal_ids=(),
                raw_pruned_proposal_ids=(),
                envelope_proposal_ids=(),
                capped_pruned_proposal_ids=(),
                floor_rescued_proposal_ids=(),
                policy={"granularity": "inactive", "strategy": "inactive", "inactive_reason": "no_prior_history"},
                inactive_reason="no_prior_history",
                envelope_prune_cap=self.envelope_prune_cap,
                max_pruned_per_prefix=0,
                envelope_verified=True,
                committed_history_count=0,
                committed_round_count=0,
            )
        policy = self._select_policy()
        if policy.inactive_reason is not None:
            return SafetyCappedAdaptiveC3DecisionV1(
                round_id=round_id,
                input_digest=input_digest,
                prefix_operator_digest=prefix_operator_digest,
                history_digest_before=history_digest_before,
                kept_proposal_ids=tuple(sorted(ids)),
                pruned_proposal_ids=(),
                raw_pruned_proposal_ids=(),
                envelope_proposal_ids=(),
                capped_pruned_proposal_ids=(),
                floor_rescued_proposal_ids=(),
                policy=policy.to_dict(),
                inactive_reason=policy.inactive_reason,
                envelope_prune_cap=self.envelope_prune_cap,
                max_pruned_per_prefix=0,
                envelope_verified=True,
                committed_history_count=len(self._history),
                committed_round_count=self._next_round_id,
            )
        raw_pruned = self._raw_pruned_ids(typed, policy, prefix_operators)
        envelope = self._envelope_ids(typed)
        final_pruned = raw_pruned & envelope
        capped_pruned = set(final_pruned)
        by_prefix: dict[str, list[PhaseAObservationV1]] = defaultdict(list)
        for observation in typed:
            by_prefix[observation.prefix_fingerprint].append(observation)
        floor_rescued: set[str] = set()
        for cohort in by_prefix.values():
            kept_count = sum((item.proposal_id not in final_pruned for item in cohort))
            needed = self.survivor_floor_per_prefix - kept_count
            if needed > 0:
                rescued = sorted(cohort, key=lambda item: item.ranking_key())[:needed]
                for item in rescued:
                    if item.proposal_id in final_pruned:
                        floor_rescued.add(item.proposal_id)
                final_pruned.difference_update((item.proposal_id for item in rescued))
        pruned_by_prefix: dict[str, set[str]] = defaultdict(set)
        for observation in typed:
            if observation.proposal_id in final_pruned:
                pruned_by_prefix[observation.prefix_fingerprint].add(observation.proposal_id)
        max_pruned = max((len(values) for values in pruned_by_prefix.values()), default=0)
        verified = final_pruned <= envelope and max_pruned <= self.envelope_prune_cap
        if not verified:
            raise ValueError("safety envelope verification failed: prune set escaped the bottom-cap envelope")
        return SafetyCappedAdaptiveC3DecisionV1(
            round_id=round_id,
            input_digest=input_digest,
            prefix_operator_digest=prefix_operator_digest,
            history_digest_before=history_digest_before,
            kept_proposal_ids=tuple(sorted(set(ids) - final_pruned)),
            pruned_proposal_ids=tuple(sorted(final_pruned)),
            raw_pruned_proposal_ids=tuple(sorted(raw_pruned)),
            envelope_proposal_ids=tuple(sorted(envelope)),
            capped_pruned_proposal_ids=tuple(sorted(capped_pruned)),
            floor_rescued_proposal_ids=tuple(sorted(floor_rescued)),
            policy=policy.to_dict(),
            inactive_reason=None,
            envelope_prune_cap=self.envelope_prune_cap,
            max_pruned_per_prefix=max_pruned,
            envelope_verified=True,
            committed_history_count=len(self._history),
            committed_round_count=self._next_round_id,
        )

    def prepare_history_commit(
        self,
        observations: Sequence[PhaseAObservationV1 | Mapping[str, Any]],
        *,
        round_id: int,
        decision: SafetyCappedAdaptiveC3DecisionV1,
        prefix_operators: Mapping[str, str],
        prepared_action_digest: str,
        prepared_proposal_ids: Sequence[str],
    ) -> HistoryAdaptiveSafetyCommitV1:
        _non_negative_int(round_id, "round_id")
        if round_id != self._next_round_id:
            raise ValueError(f"history selector expected commit round {self._next_round_id}, got {round_id}")
        typed = tuple(
            (
                value if isinstance(value, PhaseAObservationV1) else PhaseAObservationV1.from_mapping(value)
                for value in observations
            )
        )
        if not typed:
            raise ValueError("prepare_history_commit requires at least one Phase-A observation")
        expected_decision = self.decide(typed, round_id=round_id, prefix_operators=prefix_operators)
        if expected_decision != decision:
            raise ValueError("history commit decision differs from the current history/input decision")
        prepared_ids = tuple((str(value) for value in prepared_proposal_ids))
        phase_a_ids = tuple(sorted((item.proposal_id for item in typed)))
        if not set(phase_a_ids) <= set(prepared_ids):
            raise ValueError("history observations are outside the prepared proposal vector")
        records = tuple(self._observation_records(typed, prefix_operators))
        token = HistoryAdaptiveSafetyCommitV1(
            round_id=round_id,
            input_digest=decision.input_digest,
            prefix_operator_digest=decision.prefix_operator_digest,
            history_digest_before=decision.history_digest_before,
            decision_digest=decision.decision_digest,
            prepared_action_digest=str(prepared_action_digest),
            prepared_proposal_ids=prepared_ids,
            phase_a_proposal_ids=phase_a_ids,
            phase_a_projection_digest=self._phase_a_projection_digest(typed),
            records=records,
        )
        self._issued_tokens[id(token)] = token
        return token

    def owns_prepared_history(self, token: HistoryAdaptiveSafetyCommitV1) -> bool:
        return self._issued_tokens.get(id(token)) is token

    def discard_prepared_history(self, token: HistoryAdaptiveSafetyCommitV1) -> None:
        if self._issued_tokens.get(id(token)) is token:
            self._issued_tokens.pop(id(token), None)

    def commit_prepared_history(self, token: HistoryAdaptiveSafetyCommitV1) -> int:
        if not self.owns_prepared_history(token):
            raise ValueError("history commit token was not issued by this selector")
        if token.round_id != self._next_round_id:
            raise ValueError(f"history selector expected commit round {self._next_round_id}, got {token.round_id}")
        if token.history_digest_before != self._history_digest():
            raise ValueError("history commit token was prepared from a different committed history")
        self._history.extend((dict(_thaw_payload(record)) for record in token.records))
        self._next_round_id += 1
        self._issued_tokens.pop(id(token), None)
        return len(self._history)

    def commit_history(
        self,
        observations: Sequence[PhaseAObservationV1 | Mapping[str, Any]],
        *,
        round_id: int,
        decision: SafetyCappedAdaptiveC3DecisionV1,
        prefix_operators: Mapping[str, str],
        prepared_action_digest: str,
        prepared_proposal_ids: Sequence[str],
    ) -> int:
        token = self.prepare_history_commit(
            observations,
            round_id=round_id,
            decision=decision,
            prefix_operators=prefix_operators,
            prepared_action_digest=prepared_action_digest,
            prepared_proposal_ids=prepared_proposal_ids,
        )
        return self.commit_prepared_history(token)

    def abort_decision(self, *, round_id: int, token: HistoryAdaptiveSafetyCommitV1 | None = None) -> None:
        _non_negative_int(round_id, "round_id")
        if round_id != self._next_round_id:
            raise ValueError(f"history selector expected abort round {self._next_round_id}, got {round_id}")
        if token is not None:
            self.discard_prepared_history(token)
        return None


FI_SC_ACP_C3_ADAPTER = "FiScAcpHistoryC3AdapterV1"
FI_SC_ACP_HISTORY_PAYLOAD_SCHEMA = "FiScAcpHistoryDecisionV1"
FI_SC_ACP_TOKEN_BINDING_SCHEMA = "FiScAcpExpectedTokenBindingV1"
FI_SC_ACP_SMOKE_ARMS = frozenset({"off", "a_legacy_observe", "b_phasea_observe", "c_phasea_active"})
FI_SC_ACP_ARMS = frozenset(FI_SC_ACP_SMOKE_ARMS - {"off"})
FI_SC_ACP_FEEDBACK_FOR_ARM = {
    "a_legacy_observe": "legacy",
    "b_phasea_observe": "phase_a_all",
    "c_phasea_active": "phase_a_all",
}


def _fi_sc_acp_token_binding_payload(
    *,
    round_id: int,
    attempt_id: str,
    prepared_action_digest: str,
    prepared_logical_action_digest: str,
    prepared_proposal_ids: Sequence[str],
    decision_digest: str,
    phase_a_input_digest: str,
    history_digest_before: str,
) -> dict[str, Any]:
    return {
        "schema": FI_SC_ACP_TOKEN_BINDING_SCHEMA,
        "round_id": int(round_id),
        "attempt_id": str(attempt_id),
        "prepared_action_digest": str(prepared_action_digest),
        "prepared_logical_action_digest": str(prepared_logical_action_digest),
        "prepared_proposal_ids": sorted((str(value) for value in prepared_proposal_ids)),
        "decision_digest": str(decision_digest),
        "phase_a_input_digest": str(phase_a_input_digest),
        "history_digest_before": str(history_digest_before),
    }


class FiScAcpHistoryC3AdapterV1:
    def __init__(
        self,
        *,
        arm: str,
        prefix_operators: Mapping[str, str],
        preset_identity: Mapping[str, Any],
        artifact_sink: Any = None,
        fi_identity: Mapping[str, Any] | None = None,
        assembly_context: Any = None,
        fi_gpu_layer1_receipt_digest: str | None = None,
        gpu_authorized_execution_identity_digest: str | None = None,
        fi_gpu_launch_instance_digest: str | None = None,
        selector: HistoryAdaptiveSafetyC3V1 | None = None,
    ) -> None:
        if arm not in FI_SC_ACP_ARMS:
            raise ValueError(f"FiScAcpHistoryC3AdapterV1 requires an explicit FI arm, got {arm!r}")
        self.arm = str(arm)
        self.observe_only = self.arm != "c_phasea_active"
        self.assembly_context = assembly_context
        self.fi_gpu_layer1_receipt_digest = (
            None if fi_gpu_layer1_receipt_digest is None else str(fi_gpu_layer1_receipt_digest)
        )
        self.gpu_authorized_execution_identity_digest = (
            None if gpu_authorized_execution_identity_digest is None else str(gpu_authorized_execution_identity_digest)
        )
        self.fi_gpu_launch_instance_digest = (
            None if fi_gpu_launch_instance_digest is None else str(fi_gpu_launch_instance_digest)
        )
        self.prefix_operators = {str(key): str(value) for key, value in prefix_operators.items()}
        if not self.prefix_operators:
            raise ValueError("FiScAcpHistoryC3AdapterV1 requires a non-empty prefix operator mapping")
        self.selector = selector if selector is not None else HistoryAdaptiveSafetyC3V1()
        self.preset_identity = dict(preset_identity)
        self.artifact_sink = artifact_sink
        self.fi_identity = None
        if self.fi_identity is not None:
            identity_body = dict(self.fi_identity)
            identity_digest = identity_body.pop("identity_digest", None)
            if identity_digest is None or digest_json(identity_body) != identity_digest:
                raise ValueError("FI canonical identity digest mismatch")
        self._attempt_context: C3AttemptContextV1 | None = None
        self._failure_provenance: Mapping[str, Any] | None = None
        self._last_artifact: Mapping[str, Any] | None = None
        self._pending_binding: dict[str, Any] | None = None
        self._last_decision: SafetyCappedAdaptiveC3DecisionV1 | None = None
        self._last_observations: tuple[PhaseAObservationV1, ...] = ()
        self._last_binding_payload: dict[str, Any] | None = None
        self._last_history_payload: dict[str, Any] | None = None
        self._prepared_action_payload: dict[str, Any] | None = None

    @property
    def last_artifact(self) -> Mapping[str, Any] | None:
        return self._last_artifact

    @property
    def artifact_path(self) -> Any | None:
        return None if self.artifact_sink is None else getattr(self.artifact_sink, "path", None)

    @property
    def fi_identity_digest(self) -> str:
        return "unavailable" if self.fi_identity is None else str(self.fi_identity["identity_digest"])

    @property
    def selector_config_payload(self) -> dict[str, Any]:
        selector = self.selector
        return {
            "schema": HISTORY_SAFETY_C3_SCHEMA,
            "epsilon_regret": selector.epsilon_regret,
            "min_samples": selector.min_samples,
            "fine_median_samples": selector.fine_median_samples,
            "sparse_median_samples": selector.sparse_median_samples,
            "max_low_sample_ratio": selector.max_low_sample_ratio,
            "min_quality_spread": selector.min_quality_spread,
            "guard_pct": selector.guard_pct,
            "envelope_prune_cap": selector.envelope_prune_cap,
            "survivor_floor_per_prefix": selector.survivor_floor_per_prefix,
            "downsample_ratio": selector.downsample_ratio,
        }

    @property
    def config_payload(self) -> dict[str, Any]:
        return {
            "schema_version": POST_PHASE_A_C3_SCHEMA_VERSION,
            "algorithm": FI_SC_ACP_C3_ADAPTER,
            "arm": self.arm,
            "execution_disposition": "observe_only" if self.observe_only else "active",
            "selector_config": self.selector_config_payload,
            "prefix_operator_mapping_digest": digest_json(self.prefix_operators),
            "fi_identity_digest": self.fi_identity_digest,
            "granularity_order": ["fi_history_adaptive", "prefix_only"],
            "canonical_ranking": ["-proxy_score", "c3_cost_signal", "proposal_id"],
        }

    def prepare_attempt(
        self, proposals: Sequence[Any], *, attempt_id: str, arm_identity: str, profile_identity: str, fidelity_mode: str
    ) -> None:
        self._attempt_context = None
        self._last_artifact = None
        self._last_decision = None
        self._last_observations = ()
        self._last_binding_payload = None
        self._last_history_payload = None
        self._prepared_action_payload = None
        self._failure_provenance = PostPhaseAC3V1._preparation_failure_provenance(
            proposals,
            attempt_id=attempt_id,
            arm_identity=arm_identity,
            profile_identity=profile_identity,
            fidelity_mode=fidelity_mode,
        )
        vector: list[dict[str, Any]] = []
        estimates: list[PlacementCostEstimateV1] = []
        round_ids: set[int] = set()
        for proposal in proposals:
            proposal_id = str(_get(proposal, "proposal_id", ""))
            if not proposal_id:
                raise ValueError("C3 attempt proposal requires proposal_id")
            round_id = int(_get(proposal, "round_id"))
            round_ids.add(round_id)
            candidate = _get(proposal, "candidate")
            placement_value = float(_get(candidate, "total_seconds", 0.0))
            estimates.append(PlacementCostEstimateV1(proposal_id=proposal_id, value=placement_value))
            identity = _get(proposal, "identity", None)
            vector.append(
                {
                    "proposal_id": proposal_id,
                    "round_id": round_id,
                    "planned_slot": int(_get(proposal, "planned_slot")),
                    "policy_version": int(_get(identity, "policy_version", 0)),
                    "bank_id": str(_get(proposal, "bank_id")),
                    "bank_idx": int(_get(proposal, "bank_idx")),
                    "prefix_fingerprint": str(_get(proposal, "runtime_prefix_fingerprint")),
                    "structure_digest": str(_get(proposal, "structure_digest")),
                    "action_digest": str(_get(proposal, "action_digest")),
                    "policy_seed": int(_get(proposal, "policy_seed")),
                    "model_seed": int(_get(proposal, "model_seed")),
                    "data_seed": int(_get(proposal, "data_seed")),
                    "suffix_actions": [dict(item) for item in _get(identity, "suffix_actions", ())],
                }
            )
        if self._pending_binding is None:
            raise ValueError("FI attempt preparation requires a transaction action binding")
        prepared_rows = []
        for proposal in proposals:
            serializer = getattr(proposal, "to_dict", None)
            if callable(serializer):
                prepared_rows.append(serializer())
                continue
            identity = _get(proposal, "identity", None)
            prepared_rows.append(
                {
                    "proposal_id": str(_get(proposal, "proposal_id")),
                    "round_id": int(_get(proposal, "round_id")),
                    "planned_slot": int(_get(proposal, "planned_slot")),
                    "policy_version": int(_get(identity, "policy_version", 0)),
                    "bank_id": str(_get(proposal, "bank_id")),
                    "bank_idx": int(_get(proposal, "bank_idx")),
                    "runtime_prefix_fingerprint": str(_get(proposal, "runtime_prefix_fingerprint")),
                    "structure_digest": str(_get(proposal, "structure_digest")),
                    "action_digest": str(_get(proposal, "action_digest")),
                    "policy_seed": int(_get(proposal, "policy_seed")),
                    "model_seed": int(_get(proposal, "model_seed")),
                    "data_seed": int(_get(proposal, "data_seed")),
                    "suffix_actions": [dict(item) for item in _get(identity, "suffix_actions", ())],
                    "proposal_fingerprint": str(_get(proposal, "structure_digest")),
                    "dag": {},
                    "suffix_log_probs": [],
                    "suffix_entropies": [],
                    "generation_attempts": [],
                }
            )
        prepared_action_payload = {
            "logical_action_digest": self._pending_binding["prepared_logical_action_digest"],
            "proposals": prepared_rows,
        }
        if (
            digest_json(
                {
                    "plan": prepared_action_payload["logical_action_digest"],
                    "proposals": prepared_action_payload["proposals"],
                }
            )
            != self._pending_binding["prepared_action_digest"]
        ):
            raise ValueError("FI prepared action preimage differs from the transaction action digest")
        self._prepared_action_payload = prepared_action_payload
        if len(round_ids) != 1:
            raise ValueError("C3 attempt proposals must belong to exactly one round")
        self._attempt_context = C3AttemptContextV1(
            round_id=next(iter(round_ids)),
            attempt_id=attempt_id,
            arm_identity=arm_identity,
            profile_identity=profile_identity,
            preset_identity=dict(self.preset_identity),
            fidelity_mode=fidelity_mode,
            proposal_vector=tuple(sorted(vector, key=lambda item: item["proposal_id"])),
            placement_cost_estimates=tuple(sorted(estimates, key=lambda item: item.proposal_id)),
        )

    def begin_round_binding(
        self,
        *,
        round_id: int,
        attempt_id: str,
        prepared_action_digest: str,
        prepared_logical_action_digest: str,
        prepared_proposal_ids: Sequence[str],
    ) -> None:
        _non_negative_int(round_id, "round_id")
        if not prepared_action_digest or not prepared_logical_action_digest:
            raise ValueError("FI round binding requires non-empty prepared and logical action digests")
        ids = tuple(sorted((str(value) for value in prepared_proposal_ids)))
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("FI round binding requires unique non-empty proposal ids")
        self._pending_binding = {
            "round_id": int(round_id),
            "attempt_id": str(attempt_id),
            "prepared_action_digest": str(prepared_action_digest),
            "prepared_logical_action_digest": str(prepared_logical_action_digest),
            "prepared_proposal_ids": ids,
        }

    def decide(
        self,
        observations: Sequence[PhaseAObservationV1 | Mapping[str, Any]],
        *,
        expected_proposal_ids: Sequence[str] | None = None,
        planned_count_by_prefix: Mapping[str, int] | None = None,
    ) -> C3RoundDecisionV1:
        if self._attempt_context is None:
            raise RuntimeError("FI adapter decision requires prepare_attempt")
        if self._pending_binding is None:
            raise RuntimeError("FI adapter decision requires a transaction round binding before dispatch")
        context = self._attempt_context
        binding = self._pending_binding
        if binding["round_id"] != context.round_id or binding["attempt_id"] != context.attempt_id:
            raise ValueError("FI round binding differs from the prepared C3 attempt context")
        typed = tuple(
            (
                value if isinstance(value, PhaseAObservationV1) else PhaseAObservationV1.from_mapping(value)
                for value in observations
            )
        )
        by_id = {item.proposal_id: item for item in typed}
        if len(by_id) != len(typed):
            raise ValueError("FI adapter received duplicate Phase-A observations")
        if expected_proposal_ids is not None and set(by_id) != {str(value) for value in expected_proposal_ids}:
            raise ValueError("FI adapter observation coverage differs from the proposal vector")
        if set(binding["prepared_proposal_ids"]) != set(by_id):
            raise ValueError("FI round binding proposal vector differs from the Phase-A observations")
        canonical = tuple(sorted(typed, key=lambda item: item.proposal_id))
        safety = self.selector.decide(canonical, round_id=context.round_id, prefix_operators=self.prefix_operators)
        raw_pruned = set(safety.raw_pruned_proposal_ids)
        envelope = set(safety.envelope_proposal_ids)
        capped = set(safety.capped_pruned_proposal_ids)
        floor_rescued = set(safety.floor_rescued_proposal_ids)
        safety_restored = raw_pruned - capped
        effective = set(safety.pruned_proposal_ids) if not self.observe_only else set()
        if not self.observe_only and effective != capped - floor_rescued:
            raise ValueError("FI adapter effective prune differs from capped minus floor rescue")
        floor_rescued_executed: set[str] = set() if self.observe_only else floor_rescued
        mapping_receipt = {
            fingerprint: self.prefix_operators[fingerprint]
            for fingerprint in sorted({item.prefix_fingerprint for item in canonical})
        }
        history_policy = _thaw_payload(safety.policy)
        history_granularity = str(history_policy.get("granularity", "inactive"))
        history_actions = dict(history_policy.get("actions", {}))

        def raw_policy_action(item: PhaseAObservationV1) -> str:
            suffix_op = str(item.context[1]) if len(item.context) > 1 else "unknown"
            prefix_op = mapping_receipt[item.prefix_fingerprint]
            context_key = {
                "op_pair": (prefix_op, suffix_op),
                "prefix_only": (prefix_op,),
                "suffix_only": (suffix_op,),
            }.get(history_granularity)
            if context_key is None or safety.inactive_reason is not None:
                return ACTION_INACTIVE
            return str(history_actions.get(format_context(context_key), ACTION_KEEP_FULL))

        by_prefix: dict[str, list[PhaseAObservationV1]] = defaultdict(list)
        for observation in canonical:
            by_prefix[observation.prefix_fingerprint].append(observation)
        ranking_positions: dict[str, int] = {}
        ranking_contexts: dict[str, tuple[str, ...]] = {}
        for prefix, cohort in by_prefix.items():
            ranked = sorted(cohort, key=lambda item: item.ranking_key())
            for position, item in enumerate(ranked):
                ranking_positions[item.proposal_id] = position
                ranking_contexts[item.proposal_id] = (prefix,)
        input_digest = digest_json([item.to_dict() for item in canonical])
        target_payload = {
            "schema": "FiScAcpTargetV1",
            "target_kind": "fi_sc_acp_history_capped",
            "arm": self.arm,
            "execution_disposition": "observe_only" if self.observe_only else "active",
            "raw_prune_count": len(raw_pruned),
            "capped_prune_count": len(capped),
            "effective_prune_count": len(effective),
            "floor_rescued_count": len(floor_rescued_executed),
        }
        noop_reason = None if safety.inactive_reason is None else f"fi_sc_acp:{safety.inactive_reason}"
        decisions = tuple(
            (
                C3SurvivorDecisionV1(
                    proposal_id=item.proposal_id,
                    prefix_fingerprint=item.prefix_fingerprint,
                    keep=item.proposal_id not in effective,
                    reason="fi_observe_keep_all"
                    if self.observe_only
                    else "fi_floor_rescued"
                    if item.proposal_id in floor_rescued_executed
                    else "fi_safety_envelope_keep"
                    if item.proposal_id in safety_restored
                    else "fi_history_prune"
                    if item.proposal_id in effective
                    else "fi_history_keep",
                    policy_action=ACTION_PRUNE if item.proposal_id in effective else ACTION_KEEP_FULL,
                    observation_digest=digest_json(item.to_dict()),
                    ranking_context=ranking_contexts[item.proposal_id],
                    ranking_position=ranking_positions[item.proposal_id],
                    ranking_key=item.ranking_key(),
                    requested_target=dict(target_payload),
                    pre_floor_keep=item.proposal_id not in capped if not self.observe_only else True,
                    floor_rescued=item.proposal_id in floor_rescued_executed,
                    fi_raw_policy_action=raw_policy_action(item),
                    fi_raw_pruned=item.proposal_id in raw_pruned,
                    fi_envelope_member=item.proposal_id in envelope,
                    fi_safety_restored=item.proposal_id in safety_restored,
                    fi_history_decision_digest=safety.decision_digest,
                )
                for item in canonical
            )
        )
        per_prefix = tuple(
            (
                C3PrefixCountsV1(
                    prefix_fingerprint=prefix,
                    planned_count=(planned_count_by_prefix or {}).get(prefix, sum((1 for item in cohort))),
                    phase_a_success_count=len(cohort),
                    keep_count=sum((item.keep for item in decisions if item.prefix_fingerprint == prefix)),
                    prune_count=sum((not item.keep for item in decisions if item.prefix_fingerprint == prefix)),
                    downsample_prune_count=0,
                    floor_applied=any((item.floor_rescued for item in decisions if item.prefix_fingerprint == prefix)),
                    rescued_proposal_ids=tuple(
                        (
                            item.proposal_id
                            for item in decisions
                            if item.prefix_fingerprint == prefix and item.floor_rescued
                        )
                    ),
                )
                for prefix, cohort in sorted(by_prefix.items())
            )
        )
        per_context_targets = tuple(
            (
                {
                    "context": [prefix],
                    "policy_action": ACTION_DOWNSAMPLE if effective else ACTION_KEEP_FULL,
                    "eligible_count": len(cohort),
                    "requested_target": dict(target_payload),
                    "requested_retained_count": len(cohort) - len(capped & {i.proposal_id for i in cohort}),
                    "pre_floor_retained_count": len(cohort) - len(capped & {i.proposal_id for i in cohort}),
                    "achieved_retained_count": sum(
                        (item.keep for item in decisions if item.prefix_fingerprint == prefix)
                    ),
                    "achieved_prune_count": sum(
                        (not item.keep for item in decisions if item.prefix_fingerprint == prefix)
                    ),
                    "floor_rescued_proposal_ids": sorted(
                        (
                            item.proposal_id
                            for item in decisions
                            if item.prefix_fingerprint == prefix and item.floor_rescued
                        )
                    ),
                }
                for prefix, cohort in sorted(by_prefix.items())
            )
        )
        config_digest = digest_json(self.config_payload)
        cost_signal_vector_digest = digest_json([item.c3_cost_signal.to_dict() for item in canonical])
        requested_prune = len(raw_pruned)
        achieved_prune = len(effective)
        policy_view = {
            "granularity": "prefix_only",
            "strategy": str(_thaw_payload(safety.policy).get("strategy", "fi_history_adaptive")),
            "objective": "fi_sc_acp_history_capped",
            "epsilon_regret": self.selector.epsilon_regret,
            "min_samples": self.selector.min_samples,
            "actions": {},
            "inactive_reason": safety.inactive_reason,
            "fi_history_policy": _thaw_payload(safety.policy),
            "thresholds": {},
        }
        provisional = C3RoundDecisionV1(
            decisions=decisions,
            per_prefix_counts=per_prefix,
            per_context_targets=per_context_targets,
            policy=policy_view,
            inactive_reason=safety.inactive_reason,
            noop_reason=noop_reason,
            requested_prune_count=requested_prune,
            achieved_prune_count=achieved_prune,
            requested_downsample_prune_count=0,
            achieved_downsample_prune_count=0,
            requested_budget_pct=100.0 * requested_prune / max(1, len(decisions)),
            achieved_budget_pct=100.0 * achieved_prune / max(1, len(decisions)),
            floor_verdict="applied" if floor_rescued_executed else "satisfied",
            floor_rescued_proposal_ids=tuple(sorted(floor_rescued_executed)),
            config_digest=config_digest,
            input_digest=input_digest,
            cost_signal_vector_digest=cost_signal_vector_digest,
            decision_digest="",
        )
        decision = replace(provisional, decision_digest=digest_json(provisional.semantic_payload()))
        decision.verify(expected_proposal_ids=tuple(by_id))
        binding_payload = _fi_sc_acp_token_binding_payload(
            round_id=context.round_id,
            attempt_id=context.attempt_id,
            prepared_action_digest=binding["prepared_action_digest"],
            prepared_logical_action_digest=binding["prepared_logical_action_digest"],
            prepared_proposal_ids=binding["prepared_proposal_ids"],
            decision_digest=decision.decision_digest,
            phase_a_input_digest=input_digest,
            history_digest_before=safety.history_digest_before,
        )
        if self._prepared_action_payload is None:
            raise RuntimeError("FI decision requires the prepared action preimage")
        history_payload = {
            "schema": FI_SC_ACP_HISTORY_PAYLOAD_SCHEMA,
            "schema_version": 1,
            "arm": self.arm,
            "execution_disposition": "observe_only" if self.observe_only else "active",
            "round_id": context.round_id,
            "attempt_id": context.attempt_id,
            "fi_identity_digest": self.fi_identity_digest,
            "selector_config_payload": self.selector_config_payload,
            "history_digest_before": safety.history_digest_before,
            "history_count_before": safety.committed_history_count,
            "round_cursor_before": safety.committed_round_count,
            "prefix_operator_mapping": mapping_receipt,
            "prefix_operator_mapping_digest": digest_json(mapping_receipt),
            "phase_a_input_digest": input_digest,
            "policy": _thaw_payload(safety.policy),
            "inactive_reason": safety.inactive_reason,
            "raw_pruned_proposal_ids": sorted(raw_pruned),
            "envelope_proposal_ids": sorted(envelope),
            "capped_pruned_proposal_ids": sorted(capped),
            "floor_rescued_proposal_ids": sorted(floor_rescued),
            "effective_pruned_proposal_ids": sorted(effective),
            "safety_decision_digest": safety.decision_digest,
            "prior_history_records": [dict(record) for record in self.selector.committed_history],
            "expected_token_binding": binding_payload,
            "prepared_action_payload": _thaw_payload(self._prepared_action_payload),
            "historical_policy_reconstructability": "development-only",
        }
        history_payload["payload_digest"] = digest_json(history_payload)
        if self.artifact_sink is not None:
            artifact = self._build_artifact(decision=decision, observations=canonical, history_payload=history_payload)
            self.artifact_sink.write_artifact(artifact)
            self._last_artifact = artifact
            decision = replace(
                decision, publication_status="published", artifact_digest=str(artifact["artifact_digest"])
            )
        self._last_decision = safety
        self._last_observations = canonical
        self._last_binding_payload = binding_payload
        self._last_history_payload = history_payload
        return decision

    def _build_artifact(
        self,
        *,
        decision: C3RoundDecisionV1,
        observations: Sequence[PhaseAObservationV1],
        history_payload: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        assert self._attempt_context is not None
        context = self._attempt_context
        placement_vector = [item.to_dict() for item in context.placement_cost_estimates]
        cost_signal_vector = [item.c3_cost_signal.to_dict() for item in observations]
        payload: dict[str, Any] = {
            "schema": C3_FIDELITY_ARTIFACT_SCHEMA,
            "schema_version": POST_PHASE_A_C3_SCHEMA_VERSION,
            "round_id": context.round_id,
            "attempt_id": context.attempt_id,
            "prepared_action_digest": history_payload["expected_token_binding"]["prepared_action_digest"],
            "fi_sc_acp_identity_digest": self.fi_identity_digest,
            "arm_identity": context.arm_identity,
            "profile_identity": context.profile_identity,
            "preset_identity": dict(context.preset_identity),
            "fidelity_mode": context.fidelity_mode,
            "proposal_vector": [dict(item) for item in context.proposal_vector],
            "phase_a_observation_vector": [item.to_dict() for item in observations],
            "canonical_ranking": [dict(item) for item in self._canonical_ranking(decision)],
            "decision_vector": [item.to_dict() for item in decision.decisions],
            "requested": {
                "prune_count": decision.requested_prune_count,
                "downsample_prune_count": decision.requested_downsample_prune_count,
                "budget_ratio": decision.requested_budget_pct / 100.0,
                "fi_sc_acp_target": "history_adaptive_raw",
            },
            "achieved": {
                "prune_count": decision.achieved_prune_count,
                "downsample_prune_count": decision.achieved_downsample_prune_count,
                "saved_continuation_count": decision.achieved_prune_count,
                "budget_ratio": decision.achieved_budget_pct / 100.0,
            },
            "per_prefix_counts": [item.to_dict() for item in decision.per_prefix_counts],
            "per_context_targets": [dict(item) for item in decision.per_context_targets],
            "floor_rescued_proposal_ids": list(decision.floor_rescued_proposal_ids),
            "inactive_or_noop_reason": decision.noop_reason,
            "c3_config_payload": self.config_payload,
            "c3_decision_payload": dict(decision.semantic_payload()),
            "c3_decision_digest": decision.decision_digest,
            "c3_cost_signal": {
                "schema": C3_COST_SIGNAL_SCHEMA,
                "vector": cost_signal_vector,
                "vector_digest": digest_json(cost_signal_vector),
            },
            "placement_cost_estimate": {
                "schema": PLACEMENT_COST_ESTIMATE_SCHEMA,
                "vector": placement_vector,
                "vector_digest": digest_json(placement_vector),
                "logical_c3_influence": False,
            },
            "cost_boundaries": {
                "phase_a": "reference_ready_to_complete_phase_a_vector_v1",
                "c3": "complete_phase_a_vector_to_durable_c3_publication_v1",
                "phase_b": "post_publication_owner_local_continue_plus_2_v1",
                "cleanup": "post_complete_phase_b_vector_cleanup_v1",
            },
            "final_survivor_vector": list(decision.kept_proposal_ids),
            "publication_status": "published",
            "fi_sc_acp_history_decision_v1": dict(history_payload),
        }
        if self.fi_identity is not None:
            payload["fi_sc_acp_identity_v1"] = _thaw_payload(self.fi_identity)
        payload["artifact_digest"] = digest_json(payload)
        return payload

    @staticmethod
    def _canonical_ranking(decision: C3RoundDecisionV1) -> tuple[dict[str, Any], ...]:
        return tuple(
            (
                {
                    "proposal_id": item.proposal_id,
                    "ranking_context": list(item.ranking_context),
                    "ranking_position": item.ranking_position,
                    "ranking_key": list(item.ranking_key),
                }
                for item in sorted(
                    decision.decisions,
                    key=lambda item: (item.prefix_fingerprint, item.ranking_position, item.proposal_id),
                )
            )
        )

    def prepare_history_binding(
        self, *, round_id: int, prepared_action_digest: str, prepared_proposal_ids: Sequence[str]
    ) -> tuple[HistoryAdaptiveSafetyC3V1, HistoryAdaptiveSafetyCommitV1, Mapping[str, Any]] | None:
        if self._last_decision is None or self._pending_binding is None or self._attempt_context is None:
            return None
        context = self._attempt_context
        binding = self._pending_binding
        if int(round_id) != context.round_id or int(round_id) != int(binding["round_id"]):
            raise ValueError("history binding round differs from the executed attempt")
        if str(prepared_action_digest) != str(binding["prepared_action_digest"]):
            raise ValueError("history binding action digest differs from the pre-dispatch round binding")
        if sorted((str(value) for value in prepared_proposal_ids)) != list(binding["prepared_proposal_ids"]):
            raise ValueError("history binding proposal vector differs from the pre-dispatch round binding")
        decision = self.selector.decide(
            self._last_observations, round_id=int(round_id), prefix_operators=self.prefix_operators
        )
        if decision.decision_digest != self._last_decision.decision_digest:
            raise ValueError("history binding decision differs from the published attempt decision")
        token = self.selector.prepare_history_commit(
            self._last_observations,
            round_id=int(round_id),
            decision=decision,
            prefix_operators=self.prefix_operators,
            prepared_action_digest=str(prepared_action_digest),
            prepared_proposal_ids=prepared_proposal_ids,
        )
        receipt = {
            "schema": "FiScAcpPrecommitReceiptV1",
            "round_id": int(round_id),
            "attempt_id": context.attempt_id,
            "arm": self.arm,
            "artifact_digest": "unpublished"
            if self._last_artifact is None
            else str(self._last_artifact["artifact_digest"]),
            "history_decision_digest": self._last_decision.decision_digest,
            "expected_token_binding": dict(self._last_binding_payload),
            "history_digest_before": decision.history_digest_before,
            "history_count_before": decision.committed_history_count,
            "round_cursor_before": decision.committed_round_count,
        }
        return (self.selector, token, receipt)

    @property
    def committed_history(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(self.selector.committed_history_view)

    def publish_round_failure(self, *, error: BaseException) -> Mapping[str, Any] | None:
        if self.artifact_sink is None or self._attempt_context is None:
            return None
        published = self._last_artifact
        if published is None:
            return None
        context = self._attempt_context
        payload = {
            "schema": "C3AttemptFailureV1",
            "schema_version": 1,
            "attempt_id": context.attempt_id,
            "round_id": context.round_id,
            "round_id_candidates": [context.round_id],
            "arm_identity": context.arm_identity,
            "profile_identity": context.profile_identity,
            "fidelity_mode": context.fidelity_mode,
            "proposal_count": len(context.proposal_vector),
            "proposal_vector_digest": digest_json([dict(item) for item in context.proposal_vector]),
            "failure_stage": "post_publication",
            "attempt_status": "failed",
            "published_artifact_digest": published["artifact_digest"],
            "c3_decision_digest": published["c3_decision_digest"],
            "error_type": f"{type(error).__module__}.{type(error).__qualname__}",
            "error_digest": digest_json({"type": type(error).__qualname__, "message": str(error)}),
        }
        payload["record_digest"] = digest_json(payload)
        self.artifact_sink.write_attempt_failure(payload)
        return payload

    def publish_disabled_by_preset(self) -> Mapping[str, Any] | None:
        raise RuntimeError("FI-SC-ACP arms never disable C3")

    def publish_attempt_failure(self, error: BaseException) -> Mapping[str, Any] | None:
        if self.artifact_sink is None:
            return None
        published = self._last_artifact
        if self._attempt_context is None:
            if self._failure_provenance is None:
                return None
            provenance = dict(self._failure_provenance)
            failure_stage = "preparation_validation"
        else:
            provenance = {
                "attempt_id": self._attempt_context.attempt_id,
                "round_id": self._attempt_context.round_id,
                "round_id_candidates": [self._attempt_context.round_id],
                "arm_identity": self._attempt_context.arm_identity,
                "profile_identity": self._attempt_context.profile_identity,
                "fidelity_mode": self._attempt_context.fidelity_mode,
                "proposal_count": len(self._attempt_context.proposal_vector),
                "proposal_vector_digest": digest_json([dict(item) for item in self._attempt_context.proposal_vector]),
            }
            failure_stage = "post_preparation" if published is None else "post_publication"
        payload = {
            "schema": "C3AttemptFailureV1",
            "schema_version": 1,
            **provenance,
            "failure_stage": failure_stage,
            "attempt_status": "failed",
            "published_artifact_digest": None if published is None else published["artifact_digest"],
            "c3_decision_digest": None if published is None else published["c3_decision_digest"],
            "error_type": f"{type(error).__module__}.{type(error).__qualname__}",
            "error_digest": digest_json({"type": type(error).__qualname__, "message": str(error)}),
        }
        payload["record_digest"] = digest_json(payload)
        self.artifact_sink.write_attempt_failure(payload)
        return payload

    def close(self) -> None:
        if self.artifact_sink is not None:
            self.artifact_sink.close()


__all__ = [
    "POST_PHASE_A_C3_ALGORITHM",
    "POST_PHASE_A_C3_SCHEMA_VERSION",
    "C3_COST_SIGNAL_SCHEMA",
    "PLACEMENT_COST_ESTIMATE_SCHEMA",
    "C3_FIDELITY_ARTIFACT_SCHEMA",
    "C3CostSignalV1",
    "PlacementCostEstimateV1",
    "PolicyHistoryProvenanceV1",
    "DownsampleTargetV1",
    "PhaseAObservationV1",
    "C3SurvivorDecisionV1",
    "C3PrefixCountsV1",
    "C3RoundDecisionV1",
    "validate_c3_artifact_semantics_v1",
    "PostPhaseAC3V1",
    "HistoryAdaptiveSafetyC3V1",
    "SafetyCappedAdaptiveC3DecisionV1",
    "HistoryAdaptiveSafetyCommitV1",
    "FiScAcpHistoryC3AdapterV1",
    "validate_fi_sc_acp_artifact_semantics_v1",
    "validate_fi_sc_acp_identity_v1",
    "HISTORY_SAFETY_C3_SCHEMA",
    "SAFETY_CAPPED_DECISION_SCHEMA",
    "HISTORY_COMMIT_SCHEMA",
    "FI_SC_ACP_C3_ADAPTER",
    "FI_SC_ACP_HISTORY_PAYLOAD_SCHEMA",
    "FI_SC_ACP_ARMS",
]
