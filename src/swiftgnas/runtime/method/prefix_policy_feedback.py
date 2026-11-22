from __future__ import annotations
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import Any, ClassVar, Protocol, runtime_checkable
from swiftgnas.evidence.prefix_policy_artifacts import digest_json

CUMULATIVE_FROZEN_3 = "cumulative_frozen_3"
PROXY_1 = "proxy_1"
DIRECT_FROZEN_COEXEC_3_V1 = "direct_frozen_coexec_3_v1"
RUNTIME_CALIBRATED_FROZEN_V1 = "runtime_calibrated_frozen_v1"
STAGED_EXIT_FROZEN_V1 = "staged_exit_frozen_v1"
FULL_TRAIN_ONLINE_V1 = "full_train_online_v1"
_TRUSTED_COMPLETE_FIDELITIES = frozenset(
    {CUMULATIVE_FROZEN_3, RUNTIME_CALIBRATED_FROZEN_V1, STAGED_EXIT_FROZEN_V1, FULL_TRAIN_ONLINE_V1}
)
STAGED_FEEDBACK_MODES = frozenset({"uniform_at1", "survivors_censored", "mixed"})
_DIRECT_C3_DISABLED_REASON = "c3_disabled_by_preset"
_PAPER_RUNTIME_SCHEMA_VERSION = 1
_DIRECT_OWNER_CLAIM_KEYS = {"round_id", "attempt_id", "proposal_id", "assigned_worker_id", "placement_digest"}
_DIRECT_TRANSPORT_METADATA_KEYS = {
    "candidate_owner_claim_v1",
    "state_handle_digest",
    "fidelity_mode",
    "c3_artifact_digest",
    "c3_artifact_publication_status",
    "c3_inactive_or_noop_reason",
    "paper_runtime_schema_version",
}
_BUDGET_TRANSPORT_METADATA_KEYS = {
    "fidelity_mode",
    "state_handle_digest",
    "budget_stage",
    "trained_epochs",
    "score_epochs",
    "target_epoch",
    "eval_depths",
}
_STAGED_TRANSPORT_METADATA_KEYS = _BUDGET_TRANSPORT_METADATA_KEYS | {
    "screen_epoch",
    "survivor_count",
    "budget_exit",
    "feedback_mode",
}
_FULL_TRAIN_TRANSPORT_METADATA_KEYS = {
    "fidelity_mode",
    "budget_stage",
    "trained_epochs",
    "score_epochs",
    "worker_id",
    "wall_seconds",
    "eval_seconds",
    "checkpoint_identity",
}
_DIRECT_LOGICAL_COMMIT_STAGE = "logical_commit_v1"
_DIRECT_LOGICAL_COMMIT_METADATA_KEYS = {
    "direct_success_envelope_stage",
    "state_handle_digest",
    "fidelity_mode",
    "c3_artifact_digest",
    "c3_artifact_publication_status",
    "c3_inactive_or_noop_reason",
    "paper_runtime_schema_version",
}


def _is_lower_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and (value == value.lower())
        and all((character in "0123456789abcdef" for character in value))
    )


def _is_non_negative_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and (value >= 0)


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


NUMERICAL_FAILURE_PROTOCOL_V1 = "numerical_failure_v1"
NUMERICAL_FAILURE_OUTCOME = "numerical_failure"
_BUDGET_FAMILY_FIDELITIES = frozenset({RUNTIME_CALIBRATED_FROZEN_V1, STAGED_EXIT_FROZEN_V1, FULL_TRAIN_ONLINE_V1})
_NUMERICAL_FAILURE_METADATA_KEYS = frozenset(
    {
        "numerical_failure_protocol",
        "fidelity_mode",
        "kind",
        "instance",
        "phase",
        "worker_id",
        "location",
        "completed_batches",
        "seed_exposures",
        "completed_epochs",
        "elapsed_seconds",
    }
)
_NUMERICAL_FAILURE_KINDS = frozenset({"non_finite_loss", "non_finite_state", "non_finite_logits"})


class OutcomeKind(str, Enum):
    COMPLETE_SUCCESS = "complete_success"
    PRUNED_CENSORED = "pruned_censored"
    OOM = "oom"
    RUNTIME_FAILURE = "runtime_failure"
    STATE_RESTORE_FAILURE = "state_restore_failure"
    IDENTITY_FAILURE = "identity_failure"
    NUMERICAL_FAILURE = "numerical_failure"
    COMPLETE = "complete_success"
    PRUNED = "pruned_censored"


HierarchicalOutcomeKind = OutcomeKind


class FeedbackError(ValueError):
    pass


class RetryableFeedbackError(FeedbackError):
    def __init__(self, message: str, *, reason: str, missing: Iterable[str] = ()) -> None:
        super().__init__(message)
        self.reason = reason
        self.missing = tuple(sorted((str(item) for item in missing)))


class FatalFeedbackError(FeedbackError):
    pass


@dataclass(frozen=True, slots=True)
class HierarchicalOutcome:
    proposal_id: str
    round_id: int
    attempt_id: str
    planned_slot: int
    bank_id: str
    bank_idx: int
    runtime_prefix_fingerprint: str
    structure_digest: str
    action_digest: str
    policy_seed: int
    model_seed: int
    data_seed: int
    kind: OutcomeKind | str
    phase_a_completed: bool
    failure_phase: str | None = None
    fidelity: str | None = None
    validation_accuracy: float | None = None
    prune_reason: str | None = None
    proxy_accuracy: float | None = None
    consumed_cost: float | None = None
    failure_detail: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    score_epochs: int | None = None
    trained_epochs: int | None = None
    budget_stage: str | None = None
    budget_exit: str | None = None
    feedback_mode: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", OutcomeKind(self.kind))
        object.__setattr__(self, "metadata", dict(self.metadata))
        if not self.proposal_id or not self.bank_id or (not self.runtime_prefix_fingerprint):
            raise ValueError("typed outcome requires proposal, bank, and prefix identities")
        if not self.attempt_id:
            raise ValueError("typed outcome requires a non-empty attempt_id")
        for name in ("round_id", "planned_slot", "bank_idx", "policy_seed", "model_seed", "data_seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"outcome {name} must be a non-negative integer")
        if not isinstance(self.phase_a_completed, bool):
            raise ValueError("phase_a_completed must be a boolean")
        if self.failure_phase not in {None, "phase_a", "phase_b"}:
            raise ValueError("failure_phase must be None, 'phase_a', or 'phase_b'")
        if self.validation_accuracy is not None:
            value = float(self.validation_accuracy)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError("validation_accuracy must be finite and in [0, 1]")
            object.__setattr__(self, "validation_accuracy", value)
        if self.proxy_accuracy is not None:
            value = float(self.proxy_accuracy)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError("proxy_accuracy must be finite and in [0, 1]")
            object.__setattr__(self, "proxy_accuracy", value)
        if self.consumed_cost is not None:
            value = float(self.consumed_cost)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError("consumed_cost must be finite and non-negative")
            object.__setattr__(self, "consumed_cost", value)
        kind = self.kind
        budget_success = kind is OutcomeKind.COMPLETE_SUCCESS and self.fidelity in {
            RUNTIME_CALIBRATED_FROZEN_V1,
            STAGED_EXIT_FROZEN_V1,
        }
        staged_success = budget_success and self.fidelity == STAGED_EXIT_FROZEN_V1
        staged_pruned = kind is OutcomeKind.PRUNED_CENSORED and self.fidelity == STAGED_EXIT_FROZEN_V1
        if budget_success:
            if self.phase_a_completed:
                raise ValueError("budget complete_success requires phase_a_completed=False")
            if self.validation_accuracy is None:
                raise ValueError("budget complete_success requires validation_accuracy")
            for name in ("score_epochs", "trained_epochs"):
                value = getattr(self, name)
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"budget complete_success requires a positive integer {name}")
            if not isinstance(self.budget_stage, str) or not self.budget_stage:
                raise ValueError("budget complete_success requires a non-empty budget_stage")
            if self.prune_reason is not None or self.failure_detail is not None or self.failure_phase is not None:
                raise ValueError("budget complete_success cannot carry prune/failure fields")
            if not staged_success:
                for name in ("budget_exit", "feedback_mode"):
                    if getattr(self, name) is not None:
                        raise ValueError(f"runtime-budget complete_success must not carry the staged field {name}")
            else:
                if self.budget_exit not in {"survivor", "pruned"}:
                    raise ValueError("staged complete_success requires budget_exit survivor|pruned")
                if self.feedback_mode not in STAGED_FEEDBACK_MODES:
                    raise ValueError("staged complete_success requires a known feedback_mode")
            if self.metadata:
                expected_keys = _STAGED_TRANSPORT_METADATA_KEYS if staged_success else _BUDGET_TRANSPORT_METADATA_KEYS
                if set(self.metadata) != expected_keys:
                    raise ValueError("budget complete_success has invalid transport metadata schema")
                if self.metadata.get("fidelity_mode") != self.fidelity:
                    raise ValueError("budget complete_success metadata fidelity mismatch")
                if (
                    self.metadata.get("budget_stage") != self.budget_stage
                    or self.metadata.get("trained_epochs") != self.trained_epochs
                    or self.metadata.get("score_epochs") != self.score_epochs
                ):
                    raise ValueError("budget complete_success metadata differs from top-level fields")
                if staged_success and (
                    self.metadata.get("budget_exit") != self.budget_exit
                    or self.metadata.get("feedback_mode") != self.feedback_mode
                ):
                    raise ValueError("staged complete_success metadata exit/feedback mismatch")
        elif kind is OutcomeKind.COMPLETE_SUCCESS and self.fidelity == FULL_TRAIN_ONLINE_V1:
            if self.phase_a_completed:
                raise ValueError("full-train complete_success requires phase_a_completed=False")
            if self.validation_accuracy is None:
                raise ValueError("full-train complete_success requires validation_accuracy")
            for name in ("score_epochs", "trained_epochs"):
                value = getattr(self, name)
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"full-train complete_success requires a positive integer {name}")
            if self.score_epochs != self.trained_epochs:
                raise ValueError("full-train complete_success scores exactly at its trained depth")
            if not isinstance(self.budget_stage, str) or not self.budget_stage:
                raise ValueError("full-train complete_success requires a non-empty budget_stage")
            if self.prune_reason is not None or self.failure_detail is not None or self.failure_phase is not None:
                raise ValueError("full-train complete_success cannot carry prune/failure fields")
            for name in ("budget_exit", "feedback_mode"):
                if getattr(self, name) is not None:
                    raise ValueError(f"full-train complete_success must not carry the staged field {name}")
            if self.metadata:
                if set(self.metadata) != _FULL_TRAIN_TRANSPORT_METADATA_KEYS:
                    raise ValueError("full-train complete_success has invalid transport metadata schema")
                if self.metadata.get("fidelity_mode") != self.fidelity:
                    raise ValueError("full-train complete_success metadata fidelity mismatch")
                if (
                    self.metadata.get("budget_stage") != self.budget_stage
                    or self.metadata.get("trained_epochs") != self.trained_epochs
                    or self.metadata.get("score_epochs") != self.score_epochs
                ):
                    raise ValueError("full-train complete_success metadata differs from top-level fields")
        elif staged_pruned:
            if self.phase_a_completed:
                raise ValueError("staged pruned_censored requires phase_a_completed=False")
            if not self.prune_reason:
                raise ValueError("staged pruned_censored requires an explicit prune_reason")
            if self.failure_phase is not None or self.failure_detail is not None:
                raise ValueError("staged pruned_censored cannot carry failure fields")
            if self.validation_accuracy is not None:
                raise ValueError("staged pruned_censored cannot carry validation_accuracy")
            if self.proxy_accuracy is None:
                raise ValueError("staged pruned_censored requires the @screen proxy_accuracy record")
            for name in ("score_epochs", "trained_epochs"):
                value = getattr(self, name)
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"staged pruned_censored requires a positive integer {name}")
            if not isinstance(self.budget_stage, str) or not self.budget_stage:
                raise ValueError("staged pruned_censored requires a non-empty budget_stage")
            if self.budget_exit != "pruned":
                raise ValueError("staged pruned_censored requires budget_exit=pruned")
            if self.feedback_mode not in STAGED_FEEDBACK_MODES:
                raise ValueError("staged pruned_censored requires a known feedback_mode")
            if self.metadata:
                if set(self.metadata) != _STAGED_TRANSPORT_METADATA_KEYS:
                    raise ValueError("staged pruned_censored has invalid transport metadata schema")
                if self.metadata.get("fidelity_mode") != STAGED_EXIT_FROZEN_V1:
                    raise ValueError("staged pruned_censored metadata fidelity mismatch")
                if (
                    self.metadata.get("budget_stage") != self.budget_stage
                    or self.metadata.get("trained_epochs") != self.trained_epochs
                    or self.metadata.get("score_epochs") != self.score_epochs
                    or (self.metadata.get("budget_exit") != self.budget_exit)
                    or (self.metadata.get("feedback_mode") != self.feedback_mode)
                ):
                    raise ValueError("staged pruned_censored metadata differs from top-level fields")
        elif kind is OutcomeKind.COMPLETE_SUCCESS and self.fidelity == CUMULATIVE_FROZEN_3:
            for name in ("score_epochs", "trained_epochs", "budget_stage", "budget_exit", "feedback_mode"):
                if getattr(self, name) is not None:
                    raise ValueError(f"legacy outcomes must not carry the budget field {name}")
        direct_success = (
            kind is OutcomeKind.COMPLETE_SUCCESS and self.metadata.get("fidelity_mode") == DIRECT_FROZEN_COEXEC_3_V1
        )
        if direct_success:
            if self.phase_a_completed:
                raise ValueError("direct complete_success requires phase_a_completed=False")
            envelope_stage = self.metadata.get("direct_success_envelope_stage")
            if envelope_stage is None:
                if set(self.metadata) != _DIRECT_TRANSPORT_METADATA_KEYS:
                    raise ValueError("direct complete_success has invalid transport metadata schema")
            elif envelope_stage == _DIRECT_LOGICAL_COMMIT_STAGE:
                if set(self.metadata) != _DIRECT_LOGICAL_COMMIT_METADATA_KEYS:
                    raise ValueError("direct complete_success has invalid logical-commit metadata schema")
            else:
                raise ValueError("direct complete_success has unknown envelope stage")
            if self.metadata.get("c3_inactive_or_noop_reason") != _DIRECT_C3_DISABLED_REASON:
                raise ValueError("direct complete_success requires disabled-C3 reason")
            if self.metadata.get("c3_artifact_publication_status") != "published":
                raise ValueError("direct complete_success requires published disabled-C3 artifact")
            schema_version = self.metadata.get("paper_runtime_schema_version")
            if not _is_non_negative_int(schema_version) or schema_version != _PAPER_RUNTIME_SCHEMA_VERSION:
                raise ValueError("direct complete_success has invalid paper runtime schema version")
            for digest_name in ("c3_artifact_digest", "state_handle_digest"):
                if not _is_lower_sha256(self.metadata.get(digest_name)):
                    raise ValueError(f"direct complete_success has invalid {digest_name}")
            if envelope_stage is None:
                raw_claim = self.metadata.get("candidate_owner_claim_v1")
                if not isinstance(raw_claim, Mapping) or set(raw_claim) != _DIRECT_OWNER_CLAIM_KEYS:
                    raise ValueError("direct complete_success has invalid candidate owner claim schema")
                claim = dict(raw_claim)
                if not _is_non_negative_int(claim["round_id"]) or not _is_non_negative_int(claim["assigned_worker_id"]):
                    raise ValueError("direct complete_success has invalid candidate owner claim integer")
                if not _is_non_empty_string(claim["attempt_id"]) or not _is_non_empty_string(claim["proposal_id"]):
                    raise ValueError("direct complete_success has invalid candidate owner claim identity")
                if (
                    claim["round_id"] != self.round_id
                    or claim["attempt_id"] != self.attempt_id
                    or claim["proposal_id"] != self.proposal_id
                ):
                    raise ValueError("direct complete_success candidate owner claim identity mismatch")
                if not _is_lower_sha256(claim["placement_digest"]):
                    raise ValueError("direct complete_success has invalid owner placement digest")
        elif kind in {OutcomeKind.COMPLETE_SUCCESS, OutcomeKind.PRUNED_CENSORED, OutcomeKind.STATE_RESTORE_FAILURE}:
            full_train_success = kind is OutcomeKind.COMPLETE_SUCCESS and self.fidelity == FULL_TRAIN_ONLINE_V1
            if (
                not budget_success
                and (not staged_pruned)
                and (not full_train_success)
                and (not (kind is OutcomeKind.COMPLETE_SUCCESS and direct_success))
            ):
                if not self.phase_a_completed:
                    raise ValueError(f"{kind.value} requires phase_a_completed=True")
        if kind in {OutcomeKind.OOM, OutcomeKind.RUNTIME_FAILURE} and self.failure_phase is None:
            raise ValueError(f"{kind.value} requires an explicit failure_phase")
        if kind is OutcomeKind.NUMERICAL_FAILURE:
            if self.failure_phase is not None:
                raise ValueError("numerical_failure cannot carry failure_phase")
            if self.phase_a_completed:
                raise ValueError("numerical_failure requires phase_a_completed=False")
            if self.fidelity not in _BUDGET_FAMILY_FIDELITIES:
                raise ValueError("numerical_failure requires a runtime-budget family fidelity label")
            if self.validation_accuracy is not None or self.proxy_accuracy is not None:
                raise ValueError("numerical_failure cannot carry success telemetry")
            if self.prune_reason is not None:
                raise ValueError("numerical_failure cannot carry a prune reason")
            if not self.failure_detail:
                raise ValueError("numerical_failure requires an explicit failure_detail")
            if isinstance(self.trained_epochs, bool) or not isinstance(self.trained_epochs, int):
                raise ValueError("numerical_failure requires an integer trained_epochs")
            if self.trained_epochs < 0:
                raise ValueError("numerical_failure trained_epochs must be non-negative")
            if self.score_epochs is not None:
                raise ValueError("numerical_failure cannot carry score_epochs")
            if not isinstance(self.budget_stage, str) or not self.budget_stage:
                raise ValueError("numerical_failure requires a non-empty budget_stage")
            if self.budget_exit is not None or self.feedback_mode is not None:
                raise ValueError("numerical_failure cannot carry the staged fields")
            if not self.metadata:
                raise ValueError("numerical_failure requires the transport failure envelope")
            if set(self.metadata) != _NUMERICAL_FAILURE_METADATA_KEYS:
                raise ValueError("numerical_failure has an invalid transport metadata schema")
            if self.metadata.get("numerical_failure_protocol") != NUMERICAL_FAILURE_PROTOCOL_V1:
                raise ValueError("numerical_failure metadata names an unknown protocol")
            if self.metadata.get("fidelity_mode") != self.fidelity:
                raise ValueError("numerical_failure metadata fidelity mismatch")
            if self.metadata.get("kind") not in _NUMERICAL_FAILURE_KINDS:
                raise ValueError("numerical_failure metadata has an unknown failure kind")
            if str(self.metadata.get("instance", "")) != self.proposal_id:
                raise ValueError("numerical_failure metadata instance mismatch")
            if self.metadata.get("phase") != "search" or not _is_non_empty_string(self.metadata.get("location")):
                raise ValueError("numerical_failure requires search phase and a detection location")
            if self.metadata.get("completed_epochs") != self.trained_epochs:
                raise ValueError("numerical_failure completed_epochs disagrees with trained_epochs")
            for name in ("completed_batches", "seed_exposures", "completed_epochs", "worker_id"):
                value = self.metadata.get(name)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"numerical_failure metadata {name} must be a non-negative integer")
            elapsed = self.metadata.get("elapsed_seconds")
            if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)):
                raise ValueError("numerical_failure metadata elapsed_seconds must be a number")
            if not math.isfinite(float(elapsed)) or float(elapsed) < 0.0:
                raise ValueError("numerical_failure metadata elapsed_seconds must be finite and non-negative")
        if kind in {OutcomeKind.OOM, OutcomeKind.RUNTIME_FAILURE}:
            expected_phase_a = self.failure_phase == "phase_b"
            if self.phase_a_completed is not expected_phase_a:
                raise ValueError(
                    f"{kind.value} phase_a_completed is inconsistent with failure_phase={self.failure_phase!r}"
                )
        if kind is OutcomeKind.COMPLETE_SUCCESS:
            if self.failure_phase is not None:
                raise ValueError("complete_success cannot carry failure_phase")
            if self.fidelity not in _TRUSTED_COMPLETE_FIDELITIES:
                raise ValueError("complete_success requires a trusted fidelity label")
            if self.validation_accuracy is None:
                raise ValueError("complete_success requires validation_accuracy")
            if self.prune_reason is not None or self.failure_detail is not None:
                raise ValueError("complete_success cannot carry prune/failure fields")
        elif kind is OutcomeKind.PRUNED_CENSORED:
            if not self.prune_reason:
                raise ValueError("pruned_censored requires an explicit prune_reason")
            if self.failure_phase is not None:
                raise ValueError("pruned_censored cannot carry failure_phase")
            if self.fidelity not in {PROXY_1, STAGED_EXIT_FROZEN_V1}:
                raise ValueError("pruned_censored requires proxy_1 fidelity")
            if self.validation_accuracy is not None or self.failure_detail is not None:
                raise ValueError("pruned_censored cannot carry validation/failure fields")
            if self.proxy_accuracy is None:
                raise ValueError("pruned_censored requires proxy_accuracy telemetry")
        elif kind is OutcomeKind.STATE_RESTORE_FAILURE:
            if self.failure_phase != "phase_b":
                raise ValueError("state_restore_failure must occur in phase_b")
            if self.fidelity not in {None, CUMULATIVE_FROZEN_3}:
                raise ValueError("state_restore_failure has unsupported fidelity")
            if self.validation_accuracy is not None or self.prune_reason is not None:
                raise ValueError("state_restore_failure cannot carry success/prune fields")
        elif kind in {OutcomeKind.OOM, OutcomeKind.RUNTIME_FAILURE}:
            expected_fidelities = {None, PROXY_1} if self.failure_phase == "phase_a" else {None, CUMULATIVE_FROZEN_3}
            if self.fidelity not in expected_fidelities:
                raise ValueError(f"{kind.value} has fidelity inconsistent with its failure phase")
            if self.validation_accuracy is not None or self.prune_reason is not None:
                raise ValueError(f"{kind.value} cannot carry success/prune fields")
            if not self.phase_a_completed and self.proxy_accuracy is not None:
                raise ValueError(f"{kind.value} cannot carry proxy_accuracy before phase-A completion")
        elif kind is OutcomeKind.IDENTITY_FAILURE:
            if self.failure_phase is None:
                raise ValueError("identity_failure requires an explicit failure_phase")
            expected_phase_a = self.failure_phase == "phase_b"
            if self.phase_a_completed is not expected_phase_a:
                raise ValueError("identity_failure phase fields are inconsistent")
            if self.fidelity is not None:
                raise ValueError("identity_failure cannot claim a trusted fidelity")
            if self.validation_accuracy is not None or self.proxy_accuracy is not None or self.prune_reason is not None:
                raise ValueError("identity_failure cannot carry success/prune telemetry")

    @property
    def direct_complete_success(self) -> bool:
        return (
            self.kind is OutcomeKind.COMPLETE_SUCCESS
            and self.phase_a_completed is False
            and (self.metadata.get("fidelity_mode") == DIRECT_FROZEN_COEXEC_3_V1)
        )

    @property
    def direct_logical_commit(self) -> bool:
        return (
            self.direct_complete_success
            and self.metadata.get("direct_success_envelope_stage") == _DIRECT_LOGICAL_COMMIT_STAGE
        )

    def for_logical_commit(self) -> HierarchicalOutcome:
        if not self.direct_complete_success:
            raise ValueError("logical direct commit redaction requires direct complete_success")
        metadata = {
            "direct_success_envelope_stage": _DIRECT_LOGICAL_COMMIT_STAGE,
            "state_handle_digest": self.metadata["state_handle_digest"],
            "fidelity_mode": self.metadata["fidelity_mode"],
            "c3_artifact_digest": self.metadata["c3_artifact_digest"],
            "c3_artifact_publication_status": self.metadata["c3_artifact_publication_status"],
            "c3_inactive_or_noop_reason": self.metadata["c3_inactive_or_noop_reason"],
            "paper_runtime_schema_version": self.metadata["paper_runtime_schema_version"],
        }
        return replace(self, consumed_cost=None, metadata=metadata)

    @property
    def committable(self) -> bool:
        return self.kind is not OutcomeKind.IDENTITY_FAILURE

    @property
    def complete_fidelity(self) -> bool:
        return self.kind is OutcomeKind.COMPLETE_SUCCESS and self.fidelity in _TRUSTED_COMPLETE_FIDELITIES

    @property
    def failure(self) -> bool:
        return self.kind in {OutcomeKind.OOM, OutcomeKind.RUNTIME_FAILURE, OutcomeKind.STATE_RESTORE_FAILURE}

    @property
    def candidate_reward(self) -> float | None:
        if self.kind is OutcomeKind.COMPLETE_SUCCESS:
            return float(self.validation_accuracy)
        if self.failure:
            return -1.0
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "round_id": self.round_id,
            "attempt_id": self.attempt_id,
            "planned_slot": self.planned_slot,
            "bank_id": self.bank_id,
            "bank_idx": self.bank_idx,
            "runtime_prefix_fingerprint": self.runtime_prefix_fingerprint,
            "structure_digest": self.structure_digest,
            "action_digest": self.action_digest,
            "policy_seed": self.policy_seed,
            "model_seed": self.model_seed,
            "data_seed": self.data_seed,
            "outcome": self.kind.value,
            "phase_a_completed": self.phase_a_completed,
            "failure_phase": self.failure_phase,
            "fidelity": self.fidelity,
            "validation_accuracy": self.validation_accuracy,
            "proxy_accuracy": self.proxy_accuracy,
            "prune_reason": self.prune_reason,
            "consumed_cost": self.consumed_cost,
            "failure_detail": self.failure_detail,
            "metadata": dict(self.metadata),
            "score_epochs": self.score_epochs,
            "trained_epochs": self.trained_epochs,
            "budget_stage": self.budget_stage,
            "budget_exit": self.budget_exit,
            "feedback_mode": self.feedback_mode,
        }

    @property
    def excluded_from_prefix_quality(self) -> bool:
        return (
            self.kind is OutcomeKind.COMPLETE_SUCCESS
            and self.fidelity == STAGED_EXIT_FROZEN_V1
            and (self.budget_exit == "pruned")
            and (self.feedback_mode == "mixed")
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> HierarchicalOutcome:
        values = dict(payload)
        outcome = values.pop("outcome", values.pop("kind", None))
        if outcome is None:
            raise ValueError("typed outcome record requires outcome")
        return cls(kind=outcome, **values)


@dataclass(frozen=True, slots=True)
class RewardSummary:
    prefix_rewards: Mapping[int, float]
    prefix_failure_counts: Mapping[int, int]
    prefix_phase_a_counts: Mapping[int, int]
    prefix_survivor_counts: Mapping[int, int]
    prefix_candidate_rewards: Mapping[int, tuple[float, ...]]
    candidate_rewards: Mapping[str, float | None]
    prefix_advantages: Mapping[int, float]
    suffix_advantages: Mapping[str, float]
    prefix_baseline_before: float
    suffix_baseline_before: float
    prefix_baseline_after: float
    suffix_baseline_after: float
    prefix_credit_mean: float
    suffix_credit_mean: float
    planned_count_by_prefix: Mapping[int, int]
    complete_count: int
    failure_count: int
    pruned_count: int
    numerical_failure_count: int = 0
    prefix_without_success: Mapping[int, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prefix_rewards": {str(k): v for k, v in self.prefix_rewards.items()},
            "prefix_failure_counts": {str(k): v for k, v in self.prefix_failure_counts.items()},
            "prefix_phase_a_counts": {str(k): v for k, v in self.prefix_phase_a_counts.items()},
            "prefix_survivor_counts": {str(k): v for k, v in self.prefix_survivor_counts.items()},
            "prefix_candidate_rewards": {str(k): list(v) for k, v in self.prefix_candidate_rewards.items()},
            "candidate_rewards": dict(self.candidate_rewards),
            "prefix_advantages": {str(k): v for k, v in self.prefix_advantages.items()},
            "suffix_advantages": dict(self.suffix_advantages),
            "prefix_baseline_before": self.prefix_baseline_before,
            "suffix_baseline_before": self.suffix_baseline_before,
            "prefix_baseline_after": self.prefix_baseline_after,
            "suffix_baseline_after": self.suffix_baseline_after,
            "prefix_credit_mean": self.prefix_credit_mean,
            "suffix_credit_mean": self.suffix_credit_mean,
            "planned_count_by_prefix": {str(k): v for k, v in self.planned_count_by_prefix.items()},
            "complete_count": self.complete_count,
            "failure_count": self.failure_count,
            "pruned_count": self.pruned_count,
            **(
                {
                    "numerical_failure_count": self.numerical_failure_count,
                    "prefix_without_success": {str(k): v for k, v in self.prefix_without_success.items()},
                }
                if self.numerical_failure_count
                else {}
            ),
        }


@dataclass(frozen=True, slots=True)
class PrefixRoundFeedback:
    round_id: int
    attempt_id: str
    fidelity: str
    outcomes: tuple[HierarchicalOutcome, ...]
    provider_name: str = ""
    transport_interrupted: bool = False

    def __post_init__(self) -> None:
        if self.fidelity not in _TRUSTED_COMPLETE_FIDELITIES:
            raise ValueError("PrefixRoundFeedback requires a trusted fidelity label")
        if isinstance(self.round_id, bool) or not isinstance(self.round_id, int) or self.round_id < 0:
            raise ValueError("feedback round_id must be a non-negative integer")
        if not self.attempt_id:
            raise ValueError("feedback attempt_id must be non-empty")
        object.__setattr__(
            self,
            "outcomes",
            tuple(
                (
                    item if isinstance(item, HierarchicalOutcome) else HierarchicalOutcome.from_dict(item)
                    for item in self.outcomes
                )
            ),
        )
        if not isinstance(self.transport_interrupted, bool):
            raise ValueError("feedback transport_interrupted must be boolean")

    @property
    def outcome_vector(self) -> tuple[HierarchicalOutcome, ...]:
        return self.outcomes


def _get_attr(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _identity_mismatch(expected: Any, outcome: HierarchicalOutcome) -> str | None:
    fields = (
        "proposal_id",
        "round_id",
        "attempt_id",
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
    for field_name in fields:
        expected_value = _get_attr(expected, field_name)
        actual_value = getattr(outcome, field_name)
        if field_name == "attempt_id" and expected_value is None:
            continue
        if expected_value != actual_value:
            return f"{field_name} mismatch: expected {expected_value!r}, got {actual_value!r}"
    return None


@dataclass(frozen=True, slots=True)
class VectorValidation:
    outcomes: tuple[HierarchicalOutcome, ...]
    missing: tuple[str, ...] = ()
    retry_reason: str | None = None
    prefix_phase_a_counts: Mapping[int, int] = field(default_factory=dict)
    prefix_survivor_counts: Mapping[int, int] = field(default_factory=dict)

    @property
    def needs_retry(self) -> bool:
        return bool(self.retry_reason)


def validate_outcome_vector(
    expected: Sequence[Any] | Mapping[str, Any],
    outcomes: Sequence[HierarchicalOutcome | Mapping[str, Any]],
    *,
    attempt_index: int = 0,
    transport_interrupted: bool = False,
    require_phase_a_count: int = 3,
    expected_attempt_id: str | None = None,
    numerical_failure_protocol: str | None = None,
) -> VectorValidation:
    from swiftgnas.execution.numerical_failure import normalize_numerical_failure_protocol

    normalize_numerical_failure_protocol(numerical_failure_protocol)
    expected_map = (
        dict(expected)
        if isinstance(expected, Mapping)
        else {str(_get_attr(item, "proposal_id")): item for item in expected}
    )
    if any((not key for key in expected_map)):
        raise FatalFeedbackError("expected proposal set contains an empty proposal id")
    parsed: list[HierarchicalOutcome] = []
    seen: set[str] = set()
    for raw in outcomes:
        try:
            item = raw if isinstance(raw, HierarchicalOutcome) else HierarchicalOutcome.from_dict(raw)
        except Exception as exc:
            raise FatalFeedbackError(f"malformed typed outcome: {exc}") from exc
        if item.proposal_id in seen:
            raise FatalFeedbackError(f"duplicate proposal_id in outcome vector: {item.proposal_id}")
        seen.add(item.proposal_id)
        if item.proposal_id not in expected_map:
            raise FatalFeedbackError(f"unknown proposal_id in outcome vector: {item.proposal_id}")
        if expected_attempt_id is not None and item.attempt_id != expected_attempt_id:
            raise FatalFeedbackError(
                f"attempt_id mismatch for {item.proposal_id}: expected {expected_attempt_id!r}, got {item.attempt_id!r}"
            )
        mismatch = _identity_mismatch(expected_map[item.proposal_id], item)
        if mismatch:
            raise FatalFeedbackError(f"typed outcome identity failure for {item.proposal_id}: {mismatch}")
        if item.kind is OutcomeKind.IDENTITY_FAILURE:
            raise FatalFeedbackError(f"identity_failure is non-committable for {item.proposal_id}")
        if item.kind is OutcomeKind.NUMERICAL_FAILURE and numerical_failure_protocol is None:
            raise FatalFeedbackError(
                f"numerical_failure outcome for {item.proposal_id} requires the {NUMERICAL_FAILURE_PROTOCOL_V1!r} protocol opt-in"
            )
        parsed.append(item)
    missing = tuple(sorted(set(expected_map) - seen))
    if missing or transport_interrupted:
        if attempt_index >= 1:
            raise FatalFeedbackError("second hierarchical execution attempt is incomplete; refusing another retry")
        raise RetryableFeedbackError(
            "hierarchical execution vector is incomplete",
            reason="transport_interruption" if transport_interrupted else "missing_expected_subset",
            missing=missing,
        )
    if any((item.direct_logical_commit for item in parsed)):
        raise FatalFeedbackError("logical-commit direct outcomes are not executable provider feedback")
    direct_count = sum((item.direct_complete_success for item in parsed))
    if direct_count not in {0, len(parsed)}:
        raise FatalFeedbackError("direct complete-success outcomes must form a homogeneous complete vector")
    direct_vector = bool(parsed) and direct_count == len(parsed)
    budget_count = sum((item.fidelity == RUNTIME_CALIBRATED_FROZEN_V1 for item in parsed))
    if budget_count not in {0, len(parsed)}:
        raise FatalFeedbackError("runtime-budget outcomes must form a homogeneous complete vector")
    budget_vector = bool(parsed) and budget_count == len(parsed)
    staged_count = sum((item.fidelity == STAGED_EXIT_FROZEN_V1 for item in parsed))
    if staged_count not in {0, len(parsed)}:
        raise FatalFeedbackError("staged-exit outcomes must form a homogeneous vector by fidelity")
    staged_vector = bool(parsed) and staged_count == len(parsed)
    if staged_vector and any(
        (
            item.kind not in {OutcomeKind.COMPLETE_SUCCESS, OutcomeKind.PRUNED_CENSORED, OutcomeKind.NUMERICAL_FAILURE}
            for item in parsed
        )
    ):
        raise FatalFeedbackError(
            "staged-exit vectors may only mix complete_success, staged pruned_censored and numerical_failure"
        )
    full_train_count = sum((item.fidelity == FULL_TRAIN_ONLINE_V1 for item in parsed))
    if full_train_count not in {0, len(parsed)}:
        raise FatalFeedbackError("online full-train outcomes must form a homogeneous complete vector")
    full_train_vector = bool(parsed) and full_train_count == len(parsed)
    if full_train_vector and any(
        (item.kind not in {OutcomeKind.COMPLETE_SUCCESS, OutcomeKind.NUMERICAL_FAILURE} for item in parsed)
    ):
        raise FatalFeedbackError("online full-train vectors may only contain complete_success rows")
    budget_family_vector = budget_vector or staged_vector or full_train_vector
    phase_a_counts: Counter[int] = Counter()
    survivor_counts: Counter[int] = Counter()
    for item in parsed:
        if item.phase_a_completed:
            phase_a_counts[item.bank_idx] += 1
        if item.kind is OutcomeKind.COMPLETE_SUCCESS and item.fidelity in _TRUSTED_COMPLETE_FIDELITIES:
            survivor_counts[item.bank_idx] += 1
    active_bank_indices = {int(_get_attr(item, "bank_idx")) for item in expected_map.values()}
    effective_phase_a_floor = 0 if direct_vector or budget_family_vector else require_phase_a_count
    low_phase_a = sorted((index for index in active_bank_indices if phase_a_counts[index] < effective_phase_a_floor))
    numerical_failure_prefixes = {
        item.bank_idx
        for item in parsed
        if item.kind is OutcomeKind.NUMERICAL_FAILURE and numerical_failure_protocol is not None
    }
    empty_survivor = sorted(
        (
            index
            for index in active_bank_indices
            if survivor_counts[index] < 1 and index not in numerical_failure_prefixes
        )
    )
    if low_phase_a or empty_survivor:
        if attempt_index >= 1:
            raise FatalFeedbackError(
                f"hierarchical execution remained below phase-A/survivor floor after one exact-action retry: phase_a={low_phase_a}, empty_survivor={empty_survivor}"
            )
        reason = "phase_a_floor" if low_phase_a else "empty_trusted_survivor"
        raise RetryableFeedbackError("hierarchical execution did not meet the frozen coverage floor", reason=reason)
    return VectorValidation(
        outcomes=tuple(sorted(parsed, key=lambda item: (item.round_id, item.planned_slot, item.proposal_id))),
        prefix_phase_a_counts=dict(phase_a_counts),
        prefix_survivor_counts=dict(survivor_counts),
    )


def compute_reward_summary(
    expected: Sequence[Any] | Mapping[str, Any],
    outcomes: Sequence[HierarchicalOutcome],
    *,
    prefix_baseline_before: float = 0.0,
    suffix_baseline_before: float = 0.0,
    baseline_decay: float = 0.9,
    numerical_failure_protocol: str | None = None,
) -> RewardSummary:
    if not 0.0 <= float(baseline_decay) <= 1.0:
        raise ValueError("baseline_decay must be in [0, 1]")
    expected_items = list(expected.values()) if isinstance(expected, Mapping) else list(expected)
    planned_by_prefix: Counter[int] = Counter((int(_get_attr(item, "bank_idx")) for item in expected_items))
    by_prefix: dict[int, list[HierarchicalOutcome]] = defaultdict(list)
    candidate_rewards: dict[str, float | None] = {}
    prefix_candidate_rewards: dict[int, list[float]] = defaultdict(list)
    failure_counts: Counter[int] = Counter()
    phase_a_counts: Counter[int] = Counter()
    survivor_counts: Counter[int] = Counter()
    numerical_failure_count = 0
    prefix_numerical_failures: Counter[int] = Counter()
    for item in outcomes:
        by_prefix[item.bank_idx].append(item)
        candidate_rewards[item.proposal_id] = item.candidate_reward
        if item.phase_a_completed:
            phase_a_counts[item.bank_idx] += 1
        if item.complete_fidelity:
            survivor_counts[item.bank_idx] += 1
        if item.kind is OutcomeKind.NUMERICAL_FAILURE:
            numerical_failure_count += 1
            prefix_numerical_failures[item.bank_idx] += 1
            failure_counts[item.bank_idx] += 1
            continue
        if item.failure:
            failure_counts[item.bank_idx] += 1
        reward = item.candidate_reward
        if reward is not None:
            prefix_candidate_rewards[item.bank_idx].append(float(reward))
    prefix_rewards: dict[int, float] = {}
    prefix_without_success: dict[int, str] = {}
    for bank_idx, planned_count in sorted(planned_by_prefix.items()):
        group = by_prefix.get(bank_idx, [])
        quality = [
            float(item.validation_accuracy)
            for item in group
            if item.complete_fidelity and (not item.excluded_from_prefix_quality)
        ]
        if not quality:
            if numerical_failure_protocol is None:
                raise FatalFeedbackError(f"prefix {bank_idx} has no trusted cumulative-frozen@3 survivor")
            prefix_without_success[bank_idx] = (
                "all_numerical_failure"
                if prefix_numerical_failures[bank_idx] == planned_count
                else "no_success_feedback"
            )
            continue
        failure_rate = (failure_counts[bank_idx] - prefix_numerical_failures[bank_idx]) / max(1, planned_count)
        prefix_rewards[bank_idx] = sum(quality) / len(quality) - failure_rate
    prefix_credit_mean = sum(prefix_rewards.values()) / max(1, len(prefix_rewards))
    prefix_advantages = {
        bank_idx: reward - float(prefix_baseline_before) for bank_idx, reward in prefix_rewards.items()
    }
    prefix_means = {
        bank_idx: sum(rewards) / len(rewards) for bank_idx, rewards in prefix_candidate_rewards.items() if rewards
    }
    suffix_credit_mean = sum(prefix_means.values()) / max(1, len(prefix_means))
    suffix_advantages: dict[str, float] = {}
    for item in outcomes:
        reward = item.candidate_reward
        if reward is None:
            continue
        suffix_advantages[item.proposal_id] = float(reward) - float(suffix_baseline_before)
    if prefix_rewards:
        prefix_baseline_after = (
            float(baseline_decay) * float(prefix_baseline_before) + (1.0 - float(baseline_decay)) * prefix_credit_mean
        )
    else:
        prefix_baseline_after = float(prefix_baseline_before)
    if prefix_means:
        suffix_baseline_after = (
            float(baseline_decay) * float(suffix_baseline_before) + (1.0 - float(baseline_decay)) * suffix_credit_mean
        )
    else:
        suffix_baseline_after = float(suffix_baseline_before)
    return RewardSummary(
        prefix_rewards=prefix_rewards,
        prefix_failure_counts=dict(failure_counts),
        prefix_phase_a_counts=dict(phase_a_counts),
        prefix_survivor_counts=dict(survivor_counts),
        prefix_candidate_rewards={key: tuple(value) for key, value in prefix_candidate_rewards.items()},
        candidate_rewards=candidate_rewards,
        prefix_advantages=prefix_advantages,
        suffix_advantages=suffix_advantages,
        prefix_baseline_before=float(prefix_baseline_before),
        suffix_baseline_before=float(suffix_baseline_before),
        prefix_baseline_after=prefix_baseline_after,
        suffix_baseline_after=suffix_baseline_after,
        prefix_credit_mean=prefix_credit_mean,
        suffix_credit_mean=suffix_credit_mean,
        planned_count_by_prefix=dict(planned_by_prefix),
        complete_count=sum((item.complete_fidelity for item in outcomes)),
        failure_count=sum((item.failure for item in outcomes)) + numerical_failure_count,
        pruned_count=sum((item.kind is OutcomeKind.PRUNED_CENSORED for item in outcomes)),
        numerical_failure_count=numerical_failure_count,
        prefix_without_success=dict(prefix_without_success),
    )


FEEDBACK_VIEW_SCHEMA = "FeedbackViewV1"
FEEDBACK_SOURCE_PHASE_A_PROXY = "phase_a_proxy_all_v1"
FEEDBACK_SOURCE_PHASE_A_FAILURE = "phase_a_failure_penalty_v1"
CONTROLLER_FEEDBACK_SUMMARY_SCHEMA = "ControllerFeedbackSummaryV1"
_PHASE_A_FAILURE_PENALTY = -1.0


def _feedback_row_for_outcome(outcome: HierarchicalOutcome) -> tuple[Any, ...]:
    if outcome.direct_complete_success:
        raise FatalFeedbackError(
            f"phase_a_all feedback mode requires split-path outcomes; direct complete outcome {outcome.proposal_id!r} carries no uniform Phase-A proxy"
        )
    if outcome.kind in {OutcomeKind.OOM, OutcomeKind.RUNTIME_FAILURE} and outcome.failure_phase == "phase_a":
        return (
            outcome.proposal_id,
            outcome.round_id,
            outcome.attempt_id,
            outcome.planned_slot,
            outcome.bank_id,
            outcome.bank_idx,
            outcome.runtime_prefix_fingerprint,
            outcome.structure_digest,
            outcome.action_digest,
            outcome.policy_seed,
            outcome.model_seed,
            outcome.data_seed,
            True,
            _PHASE_A_FAILURE_PENALTY,
            FEEDBACK_SOURCE_PHASE_A_FAILURE,
        )
    if outcome.proxy_accuracy is None:
        raise FatalFeedbackError(
            f"phase_a_all feedback mode requires a Phase-A proxy for {outcome.proposal_id!r} (kind={OutcomeKind(outcome.kind).value!r}, phase_a_completed={outcome.phase_a_completed!r})"
        )
    return (
        outcome.proposal_id,
        outcome.round_id,
        outcome.attempt_id,
        outcome.planned_slot,
        outcome.bank_id,
        outcome.bank_idx,
        outcome.runtime_prefix_fingerprint,
        outcome.structure_digest,
        outcome.action_digest,
        outcome.policy_seed,
        outcome.model_seed,
        outcome.data_seed,
        True,
        float(outcome.proxy_accuracy),
        FEEDBACK_SOURCE_PHASE_A_PROXY,
    )


@dataclass(frozen=True, slots=True)
class FeedbackViewRowV1:
    proposal_id: str
    round_id: int
    attempt_id: str
    planned_slot: int
    bank_id: str
    bank_idx: int
    runtime_prefix_fingerprint: str
    structure_digest: str
    action_digest: str
    policy_seed: int
    model_seed: int
    data_seed: int
    eligible: bool
    feedback_score: float
    feedback_source: str

    def __post_init__(self) -> None:
        for name in (
            "proposal_id",
            "attempt_id",
            "bank_id",
            "runtime_prefix_fingerprint",
            "structure_digest",
            "action_digest",
        ):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"FeedbackViewRowV1 {name} must be a non-empty string")
        for name in ("round_id", "planned_slot", "bank_idx", "policy_seed", "model_seed", "data_seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"FeedbackViewRowV1 {name} must be a non-negative integer")
        if self.eligible is not True:
            raise ValueError("FeedbackViewRowV1 eligible must be true in phase_a_all_v1")
        score = float(self.feedback_score)
        if not math.isfinite(score):
            raise ValueError("FeedbackViewRowV1 feedback_score must be finite")
        if self.feedback_source == FEEDBACK_SOURCE_PHASE_A_PROXY:
            if not 0.0 <= score <= 1.0:
                raise ValueError("Phase-A proxy feedback_score must be in [0, 1]")
        elif self.feedback_source == FEEDBACK_SOURCE_PHASE_A_FAILURE:
            if score != _PHASE_A_FAILURE_PENALTY:
                raise ValueError("Phase-A failure feedback_score must equal the frozen penalty")
        else:
            raise ValueError("FeedbackViewRowV1 has an unsupported feedback_source")
        object.__setattr__(self, "feedback_score", score)

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "round_id": self.round_id,
            "attempt_id": self.attempt_id,
            "planned_slot": self.planned_slot,
            "bank_id": self.bank_id,
            "bank_idx": self.bank_idx,
            "runtime_prefix_fingerprint": self.runtime_prefix_fingerprint,
            "structure_digest": self.structure_digest,
            "action_digest": self.action_digest,
            "policy_seed": self.policy_seed,
            "model_seed": self.model_seed,
            "data_seed": self.data_seed,
            "eligible": self.eligible,
            "feedback_score": self.feedback_score,
            "feedback_source": self.feedback_source,
        }


@dataclass(frozen=True, slots=True)
class FeedbackViewV1:
    rows: tuple[FeedbackViewRowV1, ...]
    view_digest: str

    def __post_init__(self) -> None:
        ordered = tuple(sorted(self.rows, key=lambda row: (row.round_id, row.planned_slot, row.proposal_id)))
        if ordered != self.rows:
            raise ValueError("FeedbackViewV1 rows must be in canonical (round_id, planned_slot, proposal_id) order")
        ids = [row.proposal_id for row in self.rows]
        if len(ids) != len(set(ids)):
            raise ValueError("FeedbackViewV1 contains duplicate proposal ids")
        if len({row.round_id for row in self.rows}) != 1 or len({row.attempt_id for row in self.rows}) != 1:
            raise ValueError("FeedbackViewV1 rows must belong to one round and attempt")
        expected = digest_json([row.to_dict() for row in self.rows])
        if self.view_digest != expected:
            raise ValueError("FeedbackViewV1 digest mismatch")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": FEEDBACK_VIEW_SCHEMA,
            "rows": [row.to_dict() for row in self.rows],
            "view_digest": self.view_digest,
        }


def build_feedback_view(
    outcomes: Sequence[HierarchicalOutcome], *, expected_proposal_ids: Sequence[str] | None = None
) -> FeedbackViewV1:
    rows = [
        FeedbackViewRowV1(*_feedback_row_for_outcome(outcome))
        for outcome in sorted(outcomes, key=lambda item: (item.round_id, item.planned_slot, item.proposal_id))
    ]
    if expected_proposal_ids is not None:
        expected_values = tuple((str(value) for value in expected_proposal_ids))
        if len(expected_values) != len(set(expected_values)):
            raise FatalFeedbackError("feedback view expected proposal ids contain duplicates")
        expected = set(expected_values)
        actual = {row.proposal_id for row in rows}
        if actual != expected:
            raise FatalFeedbackError(
                f"feedback view coverage mismatch: missing={sorted(expected - actual)!r}, unknown={sorted(actual - expected)!r}"
            )
    return FeedbackViewV1(rows=tuple(rows), view_digest=digest_json([row.to_dict() for row in rows]))


@dataclass(frozen=True, slots=True)
class ControllerFeedbackSummaryV1:
    controller_feedback_summary_v1: ClassVar[bool] = True
    candidate_rewards: Mapping[str, float]
    eligible_ids: tuple[str, ...]
    prefix_candidate_rewards: Mapping[int, tuple[float, ...]]
    prefix_rewards: Mapping[int, float]
    prefix_advantages: Mapping[int, float]
    suffix_advantages: Mapping[str, float]
    prefix_planned_counts: Mapping[int, int]
    prefix_phase_a_failure_counts: Mapping[int, int]
    prefix_baseline_before: float
    suffix_baseline_before: float
    prefix_baseline_after: float
    suffix_baseline_after: float
    prefix_credit_mean: float
    suffix_credit_mean: float
    feedback_view_digest: str
    summary_digest: str

    def __post_init__(self) -> None:
        candidate_rewards = {str(key): float(value) for key, value in self.candidate_rewards.items()}
        eligible_ids = tuple((str(value) for value in self.eligible_ids))
        object.__setattr__(self, "eligible_ids", eligible_ids)
        if set(candidate_rewards) != set(eligible_ids) or len(eligible_ids) != len(set(eligible_ids)):
            raise ValueError("ControllerFeedbackSummaryV1 eligible ids differ from candidate rewards")
        prefix_candidate_rewards = {
            int(key): tuple((float(value) for value in values)) for key, values in self.prefix_candidate_rewards.items()
        }
        prefix_rewards = {int(key): float(value) for key, value in self.prefix_rewards.items()}
        prefix_advantages = {int(key): float(value) for key, value in self.prefix_advantages.items()}
        suffix_advantages = {str(key): float(value) for key, value in self.suffix_advantages.items()}
        prefix_planned_counts = {int(key): int(value) for key, value in self.prefix_planned_counts.items()}
        prefix_failure_counts = {int(key): int(value) for key, value in self.prefix_phase_a_failure_counts.items()}
        prefix_keys = set(prefix_planned_counts)
        if (
            not set(prefix_candidate_rewards)
            == set(prefix_rewards)
            == set(prefix_advantages)
            == set(prefix_failure_counts)
            == prefix_keys
        ):
            raise ValueError("ControllerFeedbackSummaryV1 prefix mappings have inconsistent keys")
        if set(suffix_advantages) != set(candidate_rewards):
            raise ValueError("ControllerFeedbackSummaryV1 suffix advantages differ from candidate rewards")
        numeric_values = [
            *candidate_rewards.values(),
            *prefix_rewards.values(),
            *prefix_advantages.values(),
            *suffix_advantages.values(),
            self.prefix_baseline_before,
            self.suffix_baseline_before,
            self.prefix_baseline_after,
            self.suffix_baseline_after,
            self.prefix_credit_mean,
            self.suffix_credit_mean,
        ]
        if not all((math.isfinite(float(value)) for value in numeric_values)):
            raise ValueError("ControllerFeedbackSummaryV1 numeric values must be finite")
        object.__setattr__(self, "candidate_rewards", MappingProxyType(candidate_rewards))
        object.__setattr__(self, "prefix_candidate_rewards", MappingProxyType(prefix_candidate_rewards))
        object.__setattr__(self, "prefix_rewards", MappingProxyType(prefix_rewards))
        object.__setattr__(self, "prefix_advantages", MappingProxyType(prefix_advantages))
        object.__setattr__(self, "suffix_advantages", MappingProxyType(suffix_advantages))
        object.__setattr__(self, "prefix_planned_counts", MappingProxyType(prefix_planned_counts))
        object.__setattr__(self, "prefix_phase_a_failure_counts", MappingProxyType(prefix_failure_counts))
        expected = digest_json(self.semantic_payload())
        if self.summary_digest and self.summary_digest != expected:
            raise ValueError("ControllerFeedbackSummaryV1 digest mismatch")
        object.__setattr__(self, "summary_digest", expected)

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "schema": CONTROLLER_FEEDBACK_SUMMARY_SCHEMA,
            "candidate_rewards": dict(self.candidate_rewards),
            "eligible_ids": list(self.eligible_ids),
            "prefix_candidate_rewards": {str(k): list(v) for k, v in self.prefix_candidate_rewards.items()},
            "prefix_rewards": {str(k): v for k, v in self.prefix_rewards.items()},
            "prefix_advantages": {str(k): v for k, v in self.prefix_advantages.items()},
            "suffix_advantages": dict(self.suffix_advantages),
            "prefix_planned_counts": {str(k): v for k, v in self.prefix_planned_counts.items()},
            "prefix_phase_a_failure_counts": {str(k): v for k, v in self.prefix_phase_a_failure_counts.items()},
            "prefix_baseline_before": self.prefix_baseline_before,
            "suffix_baseline_before": self.suffix_baseline_before,
            "prefix_baseline_after": self.prefix_baseline_after,
            "suffix_baseline_after": self.suffix_baseline_after,
            "prefix_credit_mean": self.prefix_credit_mean,
            "suffix_credit_mean": self.suffix_credit_mean,
            "feedback_view_digest": self.feedback_view_digest,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.semantic_payload(), "summary_digest": self.summary_digest}


def build_controller_feedback_summary(
    view: FeedbackViewV1,
    *,
    prefix_baseline_before: float = 0.0,
    suffix_baseline_before: float = 0.0,
    baseline_decay: float = 0.9,
) -> ControllerFeedbackSummaryV1:
    if not 0.0 <= float(baseline_decay) <= 1.0:
        raise ValueError("baseline_decay must be in [0, 1]")
    if not view.rows:
        raise FatalFeedbackError("controller feedback summary requires at least one feedback row")
    prefix_scores: dict[int, list[float]] = defaultdict(list)
    prefix_success_scores: dict[int, list[float]] = defaultdict(list)
    prefix_planned: Counter[int] = Counter()
    prefix_phase_a_failures: Counter[int] = Counter()
    candidate_rewards: dict[str, float] = {}
    eligible_ids: list[str] = []
    for row in view.rows:
        prefix_planned[row.bank_idx] += 1
        prefix_scores[row.bank_idx].append(float(row.feedback_score))
        if row.feedback_source == FEEDBACK_SOURCE_PHASE_A_FAILURE:
            prefix_phase_a_failures[row.bank_idx] += 1
        else:
            prefix_success_scores[row.bank_idx].append(float(row.feedback_score))
        candidate_rewards[row.proposal_id] = float(row.feedback_score)
        if row.eligible:
            eligible_ids.append(row.proposal_id)
    prefix_rewards: dict[int, float] = {}
    for bank_idx, planned_count in sorted(prefix_planned.items()):
        success_scores = prefix_success_scores[bank_idx]
        if not success_scores:
            raise FatalFeedbackError(f"prefix {bank_idx} has no successful Phase-A proxy feedback")
        failure_rate = prefix_phase_a_failures[bank_idx] / max(1, planned_count)
        prefix_rewards[bank_idx] = sum(success_scores) / len(success_scores) - failure_rate
    phase_a_failure_counts = {bank_idx: prefix_phase_a_failures[bank_idx] for bank_idx in sorted(prefix_planned)}
    prefix_credit_mean = sum(prefix_rewards.values()) / max(1, len(prefix_rewards))
    prefix_advantages = {
        bank_idx: reward - float(prefix_baseline_before) for bank_idx, reward in prefix_rewards.items()
    }
    prefix_means = {bank_idx: sum(scores) / len(scores) for bank_idx, scores in prefix_scores.items() if scores}
    suffix_credit_mean = sum(prefix_means.values()) / max(1, len(prefix_means))
    suffix_advantages = {
        row.proposal_id: float(row.feedback_score) - float(suffix_baseline_before) for row in view.rows
    }
    return ControllerFeedbackSummaryV1(
        candidate_rewards=candidate_rewards,
        eligible_ids=tuple(eligible_ids),
        prefix_candidate_rewards={bank_idx: tuple(scores) for bank_idx, scores in prefix_scores.items()},
        prefix_rewards=prefix_rewards,
        prefix_advantages=prefix_advantages,
        suffix_advantages=suffix_advantages,
        prefix_planned_counts=dict(prefix_planned),
        prefix_phase_a_failure_counts=phase_a_failure_counts,
        prefix_baseline_before=float(prefix_baseline_before),
        suffix_baseline_before=float(suffix_baseline_before),
        prefix_baseline_after=float(baseline_decay) * float(prefix_baseline_before)
        + (1.0 - float(baseline_decay)) * prefix_credit_mean,
        suffix_baseline_after=float(baseline_decay) * float(suffix_baseline_before)
        + (1.0 - float(baseline_decay)) * suffix_credit_mean,
        prefix_credit_mean=prefix_credit_mean,
        suffix_credit_mean=suffix_credit_mean,
        feedback_view_digest=view.view_digest,
        summary_digest="",
    )


@runtime_checkable
class CumulativeFrozenProvider(Protocol):
    fidelity: str
    provider_name: str
    registered_production: bool
    test_only: bool

    def evaluate(self, proposals: Sequence[Any], *, round_id: int, attempt_id: str) -> Sequence[Any]: ...


def _production_provider_types() -> tuple[type[Any], ...]:
    from baselines.ap.executor import OnlineFullTrainProviderV1
    from swiftgnas.runtime.method.paper_runtime import S3PaperRuntimeProviderV1

    return (S3PaperRuntimeProviderV1, OnlineFullTrainProviderV1)


def validate_provider_capability(provider: Any, *, production: bool = False) -> None:
    if provider is None:
        raise FatalFeedbackError("hierarchical mode requires an injected cumulative-frozen@3 provider")
    fidelity = getattr(provider, "fidelity", None)
    if fidelity not in _TRUSTED_COMPLETE_FIDELITIES:
        raise FatalFeedbackError("provider does not provide a trusted fidelity label")
    if production and bool(getattr(provider, "test_only", False)):
        raise FatalFeedbackError("test-only provider cannot be used by a production hierarchical run")
    if production and (not isinstance(provider, _production_provider_types())):
        raise FatalFeedbackError(
            "no trusted S3 cumulative-frozen@3 provider implementation is registered in this phase"
        )


class SyntheticCumulativeFrozenProvider:
    fidelity = CUMULATIVE_FROZEN_3
    provider_name = "synthetic_cumulative_frozen_test"
    registered_production = False
    test_only = True

    def __init__(self, scores: Mapping[str, float] | None = None, *, default_score: float = 0.5) -> None:
        if isinstance(scores, (int, float)) and (not isinstance(scores, bool)):
            default_score = float(scores)
            scores = None
        if not math.isfinite(float(default_score)) or not 0.0 <= float(default_score) <= 1.0:
            raise ValueError("default_score must be in [0, 1]")
        self.scores = dict(scores or {})
        self.default_score = float(default_score)

    def evaluate(self, proposals: Sequence[Any], *, round_id: int, attempt_id: str) -> tuple[HierarchicalOutcome, ...]:
        result: list[HierarchicalOutcome] = []
        for proposal in proposals:
            score = self.scores.get(str(_get_attr(proposal, "proposal_id")), self.default_score)
            result.append(
                HierarchicalOutcome(
                    proposal_id=str(_get_attr(proposal, "proposal_id")),
                    round_id=int(_get_attr(proposal, "round_id", round_id)),
                    attempt_id=attempt_id,
                    planned_slot=int(_get_attr(proposal, "planned_slot")),
                    bank_id=str(_get_attr(proposal, "bank_id")),
                    bank_idx=int(_get_attr(proposal, "bank_idx")),
                    runtime_prefix_fingerprint=str(_get_attr(proposal, "runtime_prefix_fingerprint")),
                    structure_digest=str(_get_attr(proposal, "structure_digest")),
                    action_digest=str(_get_attr(proposal, "action_digest")),
                    policy_seed=int(_get_attr(proposal, "policy_seed")),
                    model_seed=int(_get_attr(proposal, "model_seed")),
                    data_seed=int(_get_attr(proposal, "data_seed")),
                    kind=OutcomeKind.COMPLETE_SUCCESS,
                    phase_a_completed=True,
                    fidelity=CUMULATIVE_FROZEN_3,
                    validation_accuracy=float(score),
                )
            )
        return tuple(result)


OutcomeVector = tuple[HierarchicalOutcome, ...]
TypedFeedbackCapability = CumulativeFrozenProvider
S3CumulativeFrozenProviderV1 = CumulativeFrozenProvider
HierarchicalOutcomeRecord = HierarchicalOutcome
TypedOutcome = HierarchicalOutcome
__all__ = [
    "CUMULATIVE_FROZEN_3",
    "PROXY_1",
    "DIRECT_FROZEN_COEXEC_3_V1",
    "RUNTIME_CALIBRATED_FROZEN_V1",
    "STAGED_EXIT_FROZEN_V1",
    "FULL_TRAIN_ONLINE_V1",
    "STAGED_FEEDBACK_MODES",
    "OutcomeKind",
    "HierarchicalOutcomeKind",
    "HierarchicalOutcome",
    "HierarchicalOutcomeRecord",
    "TypedOutcome",
    "RewardSummary",
    "PrefixRoundFeedback",
    "FeedbackViewRowV1",
    "FeedbackViewV1",
    "ControllerFeedbackSummaryV1",
    "FEEDBACK_SOURCE_PHASE_A_PROXY",
    "FEEDBACK_SOURCE_PHASE_A_FAILURE",
    "build_feedback_view",
    "build_controller_feedback_summary",
    "OutcomeVector",
    "TypedFeedbackCapability",
    "S3CumulativeFrozenProviderV1",
    "VectorValidation",
    "FeedbackError",
    "RetryableFeedbackError",
    "FatalFeedbackError",
    "validate_outcome_vector",
    "compute_reward_summary",
    "CumulativeFrozenProvider",
    "SyntheticCumulativeFrozenProvider",
    "validate_provider_capability",
]
