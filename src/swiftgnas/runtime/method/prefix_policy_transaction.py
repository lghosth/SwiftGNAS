from __future__ import annotations
import copy
import inspect
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any
import torch
from swiftgnas.c3.post_phase_a_c3 import (
    FI_SC_ACP_FEEDBACK_FOR_ARM,
    FI_SC_ACP_SMOKE_ARMS,
    HistoryAdaptiveSafetyC3V1,
    HistoryAdaptiveSafetyCommitV1,
)
from swiftgnas.controllers.base import Proposal
from swiftgnas.evidence.prefix_policy_artifacts import digest_json
from swiftgnas.runtime.method.prefix_policy_feedback import (
    FEEDBACK_SOURCE_PHASE_A_PROXY,
    ControllerFeedbackSummaryV1,
    CumulativeFrozenProvider,
    FatalFeedbackError,
    FeedbackError,
    FeedbackViewV1,
    HierarchicalOutcome,
    OutcomeKind,
    RetryableFeedbackError,
    RewardSummary,
    build_controller_feedback_summary,
    build_feedback_view,
    compute_reward_summary,
    validate_outcome_vector,
    validate_provider_capability,
)
from swiftgnas.plan.prefix_chunk_planner import (
    BASELINE_PLACEMENT_POLICY_FULL_TRAIN_EQUAL_COUNT,
    CandidateOwnerTokenV1,
    WeightedPlacementCostContractV2,
    WeightedPlacementPlanV2,
    accept_owner_tokens,
    build_placement_cost_sources,
    build_weighted_cost_contract,
    derive_chunk_tasks,
    expected_owner_claims,
    place_chunk_tasks_weighted,
    validate_chunk_partition,
)

RAW_DRAWS_PER_SLOT = 32
FEEDBACK_MODE_LEGACY = "legacy"
FEEDBACK_MODE_PHASE_A_ALL = "phase_a_all"
FEEDBACK_MODES = frozenset({FEEDBACK_MODE_LEGACY, FEEDBACK_MODE_PHASE_A_ALL})


def _phase_a_feedback_projection(view: FeedbackViewV1) -> tuple[tuple[str, ...], str]:
    rows = [
        {
            "proposal_id": row.proposal_id,
            "prefix_fingerprint": row.runtime_prefix_fingerprint,
            "proxy_accuracy": row.feedback_score,
        }
        for row in view.rows
        if row.feedback_source == FEEDBACK_SOURCE_PHASE_A_PROXY
    ]
    return (
        tuple(sorted((row["proposal_id"] for row in rows))),
        digest_json(sorted(rows, key=lambda row: row["proposal_id"])),
    )


_LOGICAL_OUTCOME_FIELDS = (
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
    "outcome",
    "phase_a_completed",
    "failure_phase",
    "fidelity",
    "validation_accuracy",
    "proxy_accuracy",
    "prune_reason",
    "failure_detail",
    "score_epochs",
    "trained_epochs",
    "budget_stage",
)
_LOGICAL_ATTEMPT_FIELDS = ("attempt_id", "status", "disposition")
PlacementPlan = WeightedPlacementPlanV2


class ProposalGenerationError(RuntimeError):
    pass


class RoundAbortedError(RuntimeError):
    pass


def _committed_outcome(outcome: HierarchicalOutcome, *, logical_v2: bool) -> HierarchicalOutcome:
    if not logical_v2:
        return outcome
    if outcome.direct_complete_success:
        return outcome.for_logical_commit()
    if outcome.kind is OutcomeKind.NUMERICAL_FAILURE:
        return replace(outcome, consumed_cost=None)
    return replace(outcome, consumed_cost=None, metadata={})


def _logical_outcome_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {name: copy.deepcopy(payload[name]) for name in _LOGICAL_OUTCOME_FIELDS if name in payload}


def _logical_attempt_chain(value: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    projected: list[dict[str, Any]] = []
    for raw in value:
        item = {name: copy.deepcopy(raw[name]) for name in _LOGICAL_ATTEMPT_FIELDS if name in raw}
        outcome = raw.get("outcome")
        item["outcome"] = None if outcome is None else _logical_outcome_payload(outcome)
        projected.append(item)
    return projected


def _logical_outcome_dict(outcome: HierarchicalOutcome, *, strip_physical: bool) -> dict[str, Any]:
    payload = outcome.to_dict()
    return _logical_outcome_payload(payload) if strip_physical else payload


@dataclass(frozen=True, slots=True)
class HierarchicalProposalIdentity:
    proposal_id: str
    round_id: int
    planned_slot: int
    policy_version: int
    bank_id: str
    bank_idx: int
    runtime_prefix_fingerprint: str
    structure_digest: str
    action_digest: str
    policy_seed: int
    model_seed: int
    data_seed: int
    suffix_actions: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not self.proposal_id or not self.bank_id or (not self.runtime_prefix_fingerprint):
            raise ValueError("proposal identity requires proposal, bank, and prefix identities")
        for name in (
            "round_id",
            "planned_slot",
            "policy_version",
            "bank_idx",
            "policy_seed",
            "model_seed",
            "data_seed",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"proposal identity {name} must be a non-negative integer")
        object.__setattr__(self, "suffix_actions", tuple((dict(action) for action in self.suffix_actions)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "round_id": self.round_id,
            "planned_slot": self.planned_slot,
            "policy_version": self.policy_version,
            "bank_id": self.bank_id,
            "bank_idx": self.bank_idx,
            "runtime_prefix_fingerprint": self.runtime_prefix_fingerprint,
            "structure_digest": self.structure_digest,
            "action_digest": self.action_digest,
            "policy_seed": self.policy_seed,
            "model_seed": self.model_seed,
            "data_seed": self.data_seed,
            "suffix_actions": [dict(action) for action in self.suffix_actions],
        }


@dataclass(frozen=True, slots=True)
class PreparedHierarchicalProposal:
    identity: HierarchicalProposalIdentity
    proposal: Proposal
    suffix_log_probs: tuple[torch.Tensor, ...] = ()
    suffix_entropies: tuple[torch.Tensor, ...] = ()
    candidate: Any = None
    attempt_records: tuple[Mapping[str, Any], ...] = ()

    @property
    def proposal_id(self) -> str:
        return self.identity.proposal_id

    @property
    def round_id(self) -> int:
        return self.identity.round_id

    @property
    def planned_slot(self) -> int:
        return self.identity.planned_slot

    @property
    def bank_idx(self) -> int:
        return self.identity.bank_idx

    @property
    def policy_seed(self) -> int:
        return self.identity.policy_seed

    @property
    def model_seed(self) -> int:
        return self.identity.model_seed

    @property
    def data_seed(self) -> int:
        return self.identity.data_seed

    @property
    def bank_id(self) -> str:
        return self.identity.bank_id

    @property
    def runtime_prefix_fingerprint(self) -> str:
        return self.identity.runtime_prefix_fingerprint

    @property
    def structure_digest(self) -> str:
        return self.identity.structure_digest

    @property
    def action_digest(self) -> str:
        return self.identity.action_digest

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.identity.to_dict(),
            "proposal_fingerprint": self.proposal.fingerprint,
            "dag": _resolved_dag_payload(self.proposal.dag),
            "suffix_log_probs": [float(value.detach().cpu()) for value in self.suffix_log_probs],
            "suffix_entropies": [float(value.detach().cpu()) for value in self.suffix_entropies],
            "generation_attempts": [dict(record) for record in self.attempt_records],
        }


@dataclass(frozen=True, slots=True)
class ProposalAttempt:
    planned_slot: int
    draw_index: int
    status: str
    reason: str | None = None
    proposal_id: str | None = None
    structure_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "planned_slot": self.planned_slot,
            "draw_index": self.draw_index,
            "status": self.status,
            "reason": self.reason,
            "proposal_id": self.proposal_id,
            "structure_digest": self.structure_digest,
        }


@dataclass(frozen=True, slots=True)
class PreparedRound:
    plan: Any
    proposals: tuple[PreparedHierarchicalProposal, ...]
    attempts: tuple[ProposalAttempt, ...]
    action_digest: str
    generation_counter_before: int
    generation_counter_after: int
    prepare_sub_spans: dict[str, float] | None = None

    @property
    def expected(self) -> Mapping[str, PreparedHierarchicalProposal]:
        return {item.proposal_id: item for item in self.proposals}

    @property
    def planned_count(self) -> int:
        return sum((int(count) for count in self.plan.counts))

    @property
    def proposal_ids(self) -> tuple[str, ...]:
        return tuple((item.proposal_id for item in self.proposals))


@dataclass(frozen=True, slots=True)
class ExecutionAttempt:
    attempt_id: str
    outcomes: tuple[HierarchicalOutcome, ...]
    transport_interrupted: bool = False
    provider_name: str | None = None
    placement: PlacementPlan | None = None


@dataclass(frozen=True, slots=True)
class CommittedRound:
    round_id: int
    attempt_count: int
    prepared: PreparedRound
    outcomes: tuple[HierarchicalOutcome, ...]
    rewards: RewardSummary
    placement: PlacementPlan | None = None
    status: str = "committed"
    commit_sub_spans: dict[str, float] | None = None


def _resolved_dag_payload(dag: Any) -> dict[str, Any]:
    return {
        "template": {
            "input_node": dag.template.input_node,
            "output_node": dag.template.output_node,
            "domain": dag.template.domain,
        },
        "nodes": [
            {"id": node.id, "op_name": node.op_name, "params": dict(node.params), "merge": node.merge}
            for node in dag.nodes
        ],
    }


def _action_payload(actions: Sequence[Any]) -> tuple[dict[str, Any], ...]:
    result: list[dict[str, Any]] = []
    for action in actions:
        if hasattr(action, "node_id"):
            result.append(
                {
                    "node_id": action.node_id,
                    "kind": action.kind,
                    "name": action.name,
                    "value": action.value,
                    "log_prob": float(action.log_prob),
                    "entropy": float(action.entropy),
                }
            )
        elif isinstance(action, Mapping):
            result.append(dict(action))
        else:
            result.append({"value": str(action)})
    return tuple(result)


def _structure_digest(proposal: Proposal) -> str:
    fingerprint = str(getattr(proposal, "fingerprint", ""))
    if fingerprint:
        return fingerprint
    return digest_json(_resolved_dag_payload(proposal.dag))


def _call_provider(
    provider: Any, proposals: Sequence[PreparedHierarchicalProposal], *, round_id: int, attempt_id: str
) -> ExecutionAttempt:
    try:
        if hasattr(provider, "evaluate"):
            raw = provider.evaluate(proposals, round_id=round_id, attempt_id=attempt_id)
        elif hasattr(provider, "execute"):
            raw = provider.execute(proposals, round_id=round_id, attempt_id=attempt_id)
        else:
            raise TypeError("provider must expose evaluate() or execute()")
    except FeedbackError:
        raise
    except (ConnectionError, TimeoutError, BrokenPipeError, EOFError) as exc:
        raise RetryableFeedbackError(
            f"provider transport interruption: {exc}", reason="transport_interruption"
        ) from exc
    except Exception as exc:
        raise FatalFeedbackError(f"provider execution failed: {exc}") from exc
    transport = False
    if isinstance(raw, ExecutionAttempt):
        return raw
    if isinstance(raw, Mapping) and "outcomes" in raw:
        transport = bool(raw.get("transport_interrupted", False))
        raw = raw["outcomes"]
    return ExecutionAttempt(
        attempt_id=attempt_id,
        outcomes=tuple(raw or ()),
        transport_interrupted=transport,
        provider_name=str(getattr(provider, "provider_name", provider.__class__.__name__)),
    )


class HierarchicalRoundTransaction:
    def __init__(
        self,
        *,
        controller: Any,
        policy: Any,
        bank: Any,
        provider: CumulativeFrozenProvider | None = None,
        registry: Any = None,
        graph_stats: Any = None,
        input_dim: int = 0,
        prefix_depth: int = 1,
        model_seed: int = 0,
        data_seed: int = 0,
        config_identity: str = "",
        max_raw_draws_per_slot: int = RAW_DRAWS_PER_SLOT,
        production: bool = False,
        worker_count: int | None = None,
        min_chunk_size: int | None = None,
        max_chunk_size: int | None = None,
        weighted_strategy_receipt: Mapping[str, Any] | None = None,
        calibration: Any = None,
        feedback_mode: str = FEEDBACK_MODE_LEGACY,
        fi_sc_acp_arm: str = "off",
        fi_assembly_context: Any = None,
        fi_gpu_layer1_receipt_digest: str | None = None,
        fi_gpu_launch_instance_digest: str | None = None,
        partial_anytime_backfill_protocol: Any = None,
        execution_retry_disabled: bool = False,
        budget_cost_contract: Any = None,
        numerical_failure_protocol: str | None = None,
    ) -> None:
        self.execution_retry_disabled = bool(execution_retry_disabled)
        self.controller = controller
        self.policy = policy
        self.bank = bank
        self.calibration = calibration
        self.provider = provider
        self.feedback_mode = str(feedback_mode)
        if self.feedback_mode not in FEEDBACK_MODES:
            raise ValueError(f"feedback_mode must be one of {sorted(FEEDBACK_MODES)}; got {self.feedback_mode!r}")
        self.fi_sc_acp_arm = str(fi_sc_acp_arm)
        if self.fi_sc_acp_arm not in FI_SC_ACP_SMOKE_ARMS:
            raise ValueError(f"fi_sc_acp_arm must be one of {sorted(FI_SC_ACP_SMOKE_ARMS)}; got {self.fi_sc_acp_arm!r}")
        if self.feedback_mode == FEEDBACK_MODE_PHASE_A_ALL and self.fi_sc_acp_arm == "off":
            raise ValueError("phase_a_all feedback requires an explicit FI smoke arm")
        if (
            self.feedback_mode == FEEDBACK_MODE_PHASE_A_ALL
            and FI_SC_ACP_FEEDBACK_FOR_ARM.get(self.fi_sc_acp_arm) != FEEDBACK_MODE_PHASE_A_ALL
        ):
            raise ValueError("FI smoke arm and feedback mode disagree")
        if self.feedback_mode == FEEDBACK_MODE_LEGACY and self.fi_sc_acp_arm not in {"off", "a_legacy_observe"}:
            raise ValueError("FI smoke arm and feedback mode disagree")
        self.fi_assembly_context = fi_assembly_context
        self.fi_gpu_layer1_receipt_digest = (
            None if fi_gpu_layer1_receipt_digest is None else str(fi_gpu_layer1_receipt_digest)
        )
        self.fi_gpu_launch_instance_digest = (
            None if fi_gpu_launch_instance_digest is None else str(fi_gpu_launch_instance_digest)
        )
        self.partial_anytime_backfill_protocol = partial_anytime_backfill_protocol
        if partial_anytime_backfill_protocol is not None and self.fi_sc_acp_arm != "c_phasea_active":
            raise ValueError("partial-anytime backfill capture requires fi_sc_acp_arm='c_phasea_active'")
        self._last_partial_anytime_receipt: dict[str, Any] | None = None
        if bool(production) and self.fi_sc_acp_arm != "off":
            raise ValueError("production FI smoke arm requires the shared assembly context")
        self.registry = registry
        self.graph_stats = graph_stats
        self.input_dim = int(input_dim)
        self.prefix_depth = int(prefix_depth)
        self.model_seed = int(model_seed)
        self.data_seed = int(data_seed)
        self.config_identity = config_identity
        self.max_raw_draws_per_slot = int(max_raw_draws_per_slot)
        self.production = bool(production)
        from swiftgnas.execution.numerical_failure import normalize_numerical_failure_protocol

        explicit_protocol = normalize_numerical_failure_protocol(numerical_failure_protocol)
        policy_protocol = normalize_numerical_failure_protocol(getattr(policy, "numerical_failure_protocol", None))
        if explicit_protocol is not None and policy_protocol is not None and (explicit_protocol != policy_protocol):
            raise ValueError("numerical_failure_protocol disagrees between the policy and the explicit argument")
        self.numerical_failure_protocol = explicit_protocol or policy_protocol
        strategy_identity = getattr(policy, "strategy_identity", None)
        self._placement_schema_version = 2
        self._weighted_cost_contract: WeightedPlacementCostContractV2 | None = None
        self._weighted_placement_contract_digest: str | None = None
        self._weighted_runtime_effective_digest: str | None = None
        placement_enabled = getattr(policy, "active_prefix_count_mode", "fixed_gpu") == "fixed_logical_v2"
        if self.production and (not placement_enabled):
            raise ValueError("production hierarchical transaction requires fixed_logical_v2 weighted placement")
        if placement_enabled:
            if (
                not isinstance(strategy_identity, Mapping)
                or strategy_identity.get("schema") != "PrefixControlStrategyIdentityV2"
            ):
                raise ValueError("prefix placement runtime requires a weighted V2 strategy identity")
            if not isinstance(weighted_strategy_receipt, Mapping):
                raise ValueError("weighted prefix strategy requires a verified StrategyPresetReceiptV2")
            from swiftgnas.policy.strategy_presets import (
                prefix_control_strategy_identity,
                resolve_strategy_preset,
                verify_strategy_runtime_contract,
            )

            receipt = dict(weighted_strategy_receipt)
            reconstructed = resolve_strategy_preset(
                str(receipt.get("preset_id", "")),
                yaml_overrides=[(item["path"], item["value"]) for item in receipt.get("yaml_overrides", ())],
                cli_overrides=[(item["path"], item["value"]) for item in receipt.get("cli_overrides", ())],
            )
            if reconstructed != receipt:
                raise ValueError("weighted strategy receipt provenance or digest mismatch")
            from swiftgnas.policy.strategy_presets import is_runtime_budget_preset

            budget_receipt = is_runtime_budget_preset(str(receipt.get("preset_id", "")))
            if budget_receipt:
                if budget_cost_contract is None:
                    raise ValueError("runtime-budget strategy requires the prebuilt budget cost contract")
                effective = verify_strategy_runtime_contract(receipt, emax=budget_cost_contract.continuation_epochs + 1)
                if budget_cost_contract.expected_continuation_source != "fidelity_budget.emax_upper_bound_v1":
                    raise ValueError("budget cost contract names an unsupported continuation source")
            else:
                if budget_cost_contract is not None:
                    raise ValueError("budget_cost_contract requires the runtime-budget preset")
                effective = verify_strategy_runtime_contract(receipt)
            if prefix_control_strategy_identity(receipt) != strategy_identity:
                raise ValueError("weighted strategy receipt differs from the policy logical identity")
            self._weighted_cost_contract = (
                budget_cost_contract if budget_receipt else build_weighted_cost_contract(effective)
            )
            self._weighted_placement_contract_digest = str(receipt["placement_contract_digest"])
            self._weighted_runtime_effective_digest = str(receipt["runtime_effective_digest"])
        elif weighted_strategy_receipt is not None:
            raise ValueError("weighted strategy receipt requires fixed_logical_v2 placement")
        is_v2 = getattr(policy, "active_prefix_count_mode", "fixed_gpu") == "fixed_logical_v2"
        if is_v2:
            for name, value in (
                ("worker_count", worker_count),
                ("min_chunk_size", min_chunk_size),
                ("max_chunk_size", max_chunk_size),
            ):
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(f"fixed_logical_v2 requires explicit integer {name}")
            if worker_count < 1:
                raise ValueError("worker_count must be an integer >= 1")
            if min_chunk_size < 1 or max_chunk_size < 1 or min_chunk_size > max_chunk_size:
                raise ValueError("fixed_logical_v2 chunk bounds require 1 <= min_chunk_size <= max_chunk_size")
            self.worker_count = worker_count
            self.min_chunk_size = min_chunk_size
            self.max_chunk_size = max_chunk_size
        else:
            self.worker_count = int(worker_count if worker_count is not None else getattr(policy, "gpu_count", 1))
            self.min_chunk_size = 3 if min_chunk_size is None else int(min_chunk_size)
            self.max_chunk_size = 8 if max_chunk_size is None else int(max_chunk_size)
        if self.max_raw_draws_per_slot != RAW_DRAWS_PER_SLOT:
            raise ValueError("Phase 2 freezes one combined raw-draw budget of exactly 32 per slot")
        if self.prefix_depth != 1:
            raise ValueError("hierarchical_v1 Phase 2 supports prefix_depth=1 only")
        if not hasattr(bank, "entries") or not hasattr(bank, "bank_id"):
            raise TypeError("hierarchical transaction requires a typed CanonicalPrefixBank")
        required_prefixes = int(getattr(policy, "active_prefix_count", getattr(policy, "gpu_count", 1)))
        if int(getattr(bank, "bank_size", len(bank.entries))) < required_prefixes:
            raise ValueError("canonical prefix bank must contain at least the configured active prefix count")
        controller_bank = getattr(controller, "_prefix_bank", None)
        if controller_bank is None or len(controller_bank) != len(bank.entries):
            raise ValueError("hierarchical controller prefix bank does not match the canonical bank size")
        for entry, actual in zip(bank.entries, controller_bank, strict=True):
            if dict(actual) != dict(entry.prefix_nodes):
                raise ValueError(
                    f"hierarchical controller prefix bank payload differs from canonical entry {entry.bank_idx}"
                )
        if provider is not None:
            validate_provider_capability(provider, production=self.production)
        if self.production and (not config_identity):
            raise ValueError("production hierarchical transaction requires config identity")
        self.prefix_baseline = 0.0
        self.suffix_baseline = 0.0
        self.baseline_decay = 0.9
        self._tentative_duplicate_structures: set[str] = set()
        self._duplicate_structure_archive: set[str] = set()
        self._evaluation_ledger: list[dict[str, Any]] = []
        self._quality_view: list[dict[str, Any]] = []
        self._numerical_failure_ledger: list[dict[str, Any]] = []
        self._committed_counter = int(getattr(controller, "committed_proposal_counter", 0))
        self._current_round: PreparedRound | None = None
        self._round_snapshots: dict[int, Any] = {}
        self._forget_once: set[str] = set()
        self._dispositions: dict[str, dict[str, Any]] = {}
        self._execution_attempt_chains: dict[str, list[dict[str, Any]]] = {}
        self._validated_vector_digest: str | None = None
        self._validated_action_digest: str | None = None
        self._validated_attempt_count: int | None = None
        self._current_placement: PlacementPlan | None = None
        self._last_placement: PlacementPlan | None = None
        self._last_execute_subspans: dict[str, float] | None = None
        self._accepted_owner_tokens: dict[str, CandidateOwnerTokenV1] = {}
        self._diagnostic_owner_tokens: dict[str, CandidateOwnerTokenV1] = {}
        self._diagnostic_placement: PlacementPlan | None = None
        self._history_commit_binding: tuple[HistoryAdaptiveSafetyC3V1, HistoryAdaptiveSafetyCommitV1] | None = None
        self._last_history_precommit_receipt: Mapping[str, Any] | None = None
        self._last_history_commit_receipt: Mapping[str, Any] | None = None
        self._last_reference_commit_receipt: dict[str, Any] | None = None
        self._fi_seam_owner_ref: Any | None = None
        self._next_round_id = 0
        self.last_committed_round: CommittedRound | None = None
        self._last_feedback_view: FeedbackViewV1 | None = None
        self._last_controller_feedback_summary: ControllerFeedbackSummaryV1 | None = None
        self.last_status = "idle"

    @property
    def committed_proposal_counter(self) -> int:
        return self._committed_counter

    @property
    def duplicate_structure_archive(self) -> frozenset[str]:
        return frozenset(self._duplicate_structure_archive)

    @property
    def evaluation_ledger(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(self._evaluation_ledger)

    @property
    def numerical_failure_ledger(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(self._numerical_failure_ledger)

    @property
    def next_round_id(self) -> int:
        return self._next_round_id

    @property
    def current_placement(self) -> PlacementPlan | None:
        return self._current_placement

    @property
    def last_placement(self) -> PlacementPlan | None:
        return self._last_placement

    @property
    def accepted_owner_tokens(self) -> Mapping[str, CandidateOwnerTokenV1]:
        return dict(self._accepted_owner_tokens)

    @property
    def diagnostic_owner_tokens(self) -> Mapping[str, CandidateOwnerTokenV1]:
        return dict(self._diagnostic_owner_tokens)

    @property
    def diagnostic_placement(self) -> PlacementPlan | None:
        return self._diagnostic_placement

    @property
    def last_feedback_view(self) -> FeedbackViewV1 | None:
        return self._last_feedback_view

    @property
    def last_controller_feedback_summary(self) -> ControllerFeedbackSummaryV1 | None:
        return self._last_controller_feedback_summary

    @property
    def last_history_precommit_receipt(self) -> Mapping[str, Any] | None:
        return self._last_history_precommit_receipt

    @property
    def last_history_commit_receipt(self) -> Mapping[str, Any] | None:
        return self._last_history_commit_receipt

    @property
    def last_reference_commit_receipt(self) -> Mapping[str, Any] | None:
        return None if self._last_reference_commit_receipt is None else dict(self._last_reference_commit_receipt)

    def bind_history_commit(self, selector: HistoryAdaptiveSafetyC3V1, token: HistoryAdaptiveSafetyCommitV1) -> None:
        if self.fi_sc_acp_arm == "off":
            raise ValueError("history safety binding requires an explicit FI smoke arm")
        expected_feedback = "legacy" if self.fi_sc_acp_arm == "off" else FI_SC_ACP_FEEDBACK_FOR_ARM[self.fi_sc_acp_arm]
        if self.feedback_mode != expected_feedback:
            raise ValueError("history safety binding disagrees with the FI arm feedback mode")
        if self._current_round is None:
            raise RuntimeError("history safety binding requires a prepared round")
        if not selector.owns_prepared_history(token):
            raise ValueError("history commit token was not issued by this selector")
        if token.round_id != int(self._current_round.plan.round_id):
            raise ValueError("history commit token round differs from the prepared transaction round")
        if token.prepared_action_digest != self._current_round.action_digest:
            raise ValueError("history commit token action differs from the prepared transaction")
        if set(token.prepared_proposal_ids) != set(self._current_round.proposal_ids):
            raise ValueError("history commit token proposal vector differs from the prepared transaction")
        if self._history_commit_binding is not None:
            raise RuntimeError("history commit token is already bound for this round")
        self._history_commit_binding = (selector, token)

    def _discard_history_binding(self) -> None:
        if self._history_commit_binding is not None:
            selector, token = self._history_commit_binding
            selector.discard_prepared_history(token)
            self._history_commit_binding = None

    @staticmethod
    def _fi_history_seam_owner(active_provider: Any, dispatch: Callable[..., Any] | None) -> Any | None:
        owner = getattr(dispatch, "__self__", None)
        if owner is None:
            owner = active_provider
        if owner is None:
            return None
        if callable(getattr(owner, "prepare_history_binding", None)) and callable(
            getattr(owner, "begin_round_binding", None)
        ):
            return owner
        return None

    def _bind_provider_history(
        self, *, seam_owner: Any, round_id: int, attempt_id: str, action_digest: str, proposal_ids: Sequence[str]
    ) -> None:
        prepared = seam_owner.prepare_history_binding(
            round_id=round_id, prepared_action_digest=action_digest, prepared_proposal_ids=proposal_ids
        )
        if prepared is None:
            raise FatalFeedbackError("FI provider returned no history binding for the executed round")
        selector, token, receipt = prepared
        if not isinstance(selector, HistoryAdaptiveSafetyC3V1):
            raise FatalFeedbackError("FI history binding returned an unexpected selector type")
        self.bind_history_commit(selector, token)
        self._last_history_precommit_receipt = dict(receipt)

    def _publish_fi_round_failure(
        self, error: BaseException, active_provider: Any, dispatch: Callable[..., Any] | None
    ) -> None:
        if self.fi_sc_acp_arm == "off":
            return
        owner = self._fi_history_seam_owner(active_provider, dispatch)
        if owner is None:
            return
        publisher = getattr(owner, "publish_round_failure", None)
        if not callable(publisher):
            return
        try:
            publisher(error=error)
        except Exception as publication_error:
            error.add_note(f"FI failure-record publication also failed: {publication_error}")
            return

    def _snapshot(self) -> dict[str, Any]:
        controller_snapshot = (
            self.controller.snapshot_hierarchical_state()
            if hasattr(self.controller, "snapshot_hierarchical_state")
            else copy.deepcopy(getattr(self.controller, "__dict__", {}))
        )
        policy_snapshot = (
            self.policy.snapshot_hierarchical_state()
            if hasattr(self.policy, "snapshot_hierarchical_state")
            else copy.deepcopy(getattr(self.policy, "__dict__", {}))
        )
        return {
            "controller": controller_snapshot,
            "policy": policy_snapshot,
            "prefix_baseline": self.prefix_baseline,
            "suffix_baseline": self.suffix_baseline,
            "duplicate_structures": set(self._duplicate_structure_archive),
            "tentative_structures": set(self._tentative_duplicate_structures),
            "evaluation_ledger": copy.deepcopy(self._evaluation_ledger),
            "quality_view": copy.deepcopy(self._quality_view),
            "numerical_failure_ledger": copy.deepcopy(self._numerical_failure_ledger),
            "committed_counter": self._committed_counter,
            "forget_once": set(self._forget_once),
            "dispositions": copy.deepcopy(self._dispositions),
            "execution_attempt_chains": copy.deepcopy(self._execution_attempt_chains),
            "validated_vector_digest": self._validated_vector_digest,
            "validated_action_digest": self._validated_action_digest,
            "validated_attempt_count": self._validated_attempt_count,
            "current_placement": self._current_placement,
            "last_placement": self._last_placement,
            "accepted_owner_tokens": dict(self._accepted_owner_tokens),
            "diagnostic_owner_tokens": dict(self._diagnostic_owner_tokens),
            "diagnostic_placement": self._diagnostic_placement,
            "current_round": self._current_round,
            "round_snapshots": copy.deepcopy(self._round_snapshots),
            "next_round_id": self._next_round_id,
            "last_committed_round": self.last_committed_round,
            "last_feedback_view": self._last_feedback_view,
            "last_controller_feedback_summary": self._last_controller_feedback_summary,
            "last_history_precommit_receipt": self._last_history_precommit_receipt,
            "last_history_commit_receipt": self._last_history_commit_receipt,
            "last_reference_commit_receipt": self._last_reference_commit_receipt,
            "last_status": self.last_status,
            "python_random_state": random.getstate(),
            "torch_rng_state": torch.random.get_rng_state().clone(),
        }

    def _restore(self, snapshot: Mapping[str, Any]) -> None:
        if hasattr(self.controller, "restore_hierarchical_state"):
            self.controller.restore_hierarchical_state(snapshot["controller"])
        if hasattr(self.policy, "restore_hierarchical_state"):
            self.policy.restore_hierarchical_state(snapshot["policy"])
        self.prefix_baseline = float(snapshot["prefix_baseline"])
        self.suffix_baseline = float(snapshot["suffix_baseline"])
        self._duplicate_structure_archive = set(snapshot["duplicate_structures"])
        self._tentative_duplicate_structures = set(snapshot["tentative_structures"])
        self._evaluation_ledger = copy.deepcopy(snapshot["evaluation_ledger"])
        self._quality_view = copy.deepcopy(snapshot["quality_view"])
        self._numerical_failure_ledger = copy.deepcopy(snapshot.get("numerical_failure_ledger", []))
        self._committed_counter = int(snapshot["committed_counter"])
        self._forget_once = set(snapshot["forget_once"])
        self._dispositions = copy.deepcopy(snapshot.get("dispositions", {}))
        self._execution_attempt_chains = copy.deepcopy(snapshot.get("execution_attempt_chains", {}))
        self._validated_vector_digest = snapshot.get("validated_vector_digest")
        self._validated_action_digest = snapshot.get("validated_action_digest")
        self._validated_attempt_count = snapshot.get("validated_attempt_count")
        self._current_placement = snapshot.get("current_placement")
        self._last_placement = snapshot.get("last_placement")
        self._accepted_owner_tokens = dict(snapshot.get("accepted_owner_tokens", {}))
        self._diagnostic_owner_tokens = dict(snapshot.get("diagnostic_owner_tokens", {}))
        self._diagnostic_placement = snapshot.get("diagnostic_placement")
        self._current_round = snapshot.get("current_round")
        self._round_snapshots = copy.deepcopy(snapshot.get("round_snapshots", {}))
        self._next_round_id = int(snapshot.get("next_round_id", 0))
        self.last_committed_round = snapshot.get("last_committed_round")
        self._last_feedback_view = snapshot.get("last_feedback_view")
        self._last_controller_feedback_summary = snapshot.get("last_controller_feedback_summary")
        self._last_history_precommit_receipt = snapshot.get("last_history_precommit_receipt")
        self._last_history_commit_receipt = snapshot.get("last_history_commit_receipt")
        self._last_reference_commit_receipt = snapshot.get("last_reference_commit_receipt")
        self.last_status = str(snapshot.get("last_status", "idle"))
        random.setstate(snapshot["python_random_state"])
        torch.random.set_rng_state(snapshot["torch_rng_state"].clone())

    def _abort_policy_plan(self, plan: Any) -> None:
        if hasattr(self.policy, "abort_plan"):
            self.policy.abort_plan(plan)

    @staticmethod
    def _outcome_vector_digest(outcomes: Sequence[HierarchicalOutcome]) -> str:
        return digest_json([item.to_dict() for item in outcomes])

    def _abort_current_round(
        self,
        current: PreparedRound,
        snapshot: Mapping[str, Any],
        *,
        diagnostic_placement: PlacementPlan | None = None,
        diagnostic_tokens: Mapping[str, CandidateOwnerTokenV1] | None = None,
    ) -> None:
        self._restore(snapshot)
        self.last_status = "ROUND_ABORTED"
        try:
            self._abort_policy_plan(current.plan)
        finally:
            self._current_round = None
            self._round_snapshots.pop(int(current.plan.round_id), None)
            self._validated_vector_digest = None
            self._validated_action_digest = None
            self._validated_attempt_count = None
            self._current_placement = None
            self._accepted_owner_tokens = {}
            self._discard_history_binding()
            self._last_history_precommit_receipt = None
            self._fi_seam_owner_ref = None
            self._last_reference_commit_receipt = None
            if diagnostic_placement is not None:
                self._diagnostic_placement = diagnostic_placement
                self._diagnostic_owner_tokens = dict(diagnostic_tokens or {})

    def _bank_entry(self, bank_idx: int) -> Any:
        if bank_idx < 0 or bank_idx >= len(self.bank.entries):
            raise ProposalGenerationError(f"planned bank index {bank_idx} is outside canonical bank")
        return self.bank.entries[bank_idx]

    def _proposal_from_controller(
        self, *, plan: Any, bank_idx: int, planned_slot: int, draw_budget: int
    ) -> tuple[Proposal, Any]:
        if hasattr(self.controller, "propose_hierarchical"):
            raw = self.controller.propose_hierarchical(
                bank_idx=bank_idx,
                bank_entry=self._bank_entry(bank_idx),
                round_id=int(plan.round_id),
                planned_slot=planned_slot,
                policy_version=int(plan.policy_version),
                policy_seed=int(plan.policy_seed),
                model_seed=self.model_seed,
                data_seed=self.data_seed,
                raw_draw_budget=draw_budget,
                duplicate_structure_digests=tuple(
                    self._tentative_duplicate_structures | self._duplicate_structure_archive
                ),
            )
        else:
            try:
                raw = self.controller.propose(1, bank_plan=None)
            except TypeError:
                raw = self.controller.propose(1)
        if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], (list, tuple)):
            proposals, attempts = raw
        else:
            proposals, attempts = (raw, ())
        proposals = list(proposals or ())
        if len(proposals) != 1:
            raise ProposalGenerationError(
                f"hierarchical slot {planned_slot} produced {len(proposals)} proposals; expected exactly one"
            )
        return (proposals[0], attempts)

    def _prepare_proposal(
        self, proposal: Proposal, *, plan: Any, bank_idx: int, planned_slot: int
    ) -> PreparedHierarchicalProposal:
        metadata = dict(getattr(proposal, "metadata", {}) or {})
        metadata_bank_idx = metadata.get("bank_idx", bank_idx)
        if int(metadata_bank_idx) != bank_idx:
            raise ProposalGenerationError(f"proposal {proposal.proposal_id} bank_idx identity mismatch")
        entry = self._bank_entry(bank_idx)
        runtime_fp = str(metadata.get("runtime_prefix_fingerprint", metadata.get("prefix_fingerprint", "")))
        if not runtime_fp:
            raise ProposalGenerationError(f"proposal {proposal.proposal_id} has no runtime prefix fingerprint")
        if runtime_fp != entry.runtime_prefix_fingerprint:
            raise ProposalGenerationError(
                f"proposal {proposal.proposal_id} runtime prefix fingerprint does not match bank entry {bank_idx}"
            )
        from swiftgnas.search.probe import runtime_prefix_identity

        actual_runtime_fp, actual_prefix_nodes, _ = runtime_prefix_identity(
            proposal.dag, prefix_depth=self.prefix_depth
        )
        if actual_runtime_fp != entry.runtime_prefix_fingerprint or actual_prefix_nodes != entry.prefix_node_ids:
            raise ProposalGenerationError(
                f"proposal {proposal.proposal_id} actual runtime prefix identity does not match bank entry {bank_idx}"
            )
        actions = tuple(metadata.get("suffix_actions", ()))
        derived_action_digest = digest_json(actions)
        metadata_action_digest = metadata.get("action_digest")
        if metadata_action_digest is not None and str(metadata_action_digest) != derived_action_digest:
            raise ProposalGenerationError(f"proposal {proposal.proposal_id} action digest differs from suffix actions")
        action_digest = derived_action_digest
        structure_digest = _structure_digest(proposal)
        policy_version = int(metadata.get("policy_version", plan.policy_version))
        policy_seed = int(metadata.get("policy_seed", plan.policy_seed))
        model_seed = int(metadata.get("model_seed", self.model_seed))
        data_seed = int(metadata.get("data_seed", self.data_seed))
        if policy_version != int(plan.policy_version) or policy_seed != int(plan.policy_seed):
            raise ProposalGenerationError(f"proposal {proposal.proposal_id} policy identity mismatch")
        suffix_log_probs = tuple(metadata.get("suffix_log_probs", ()))
        suffix_entropies = tuple(metadata.get("suffix_entropies", ()))
        if not suffix_log_probs or not all((isinstance(value, torch.Tensor) for value in suffix_log_probs)):
            pending = getattr(self.controller, "_pending", {}).get(proposal.proposal_id)
            if pending is not None:
                suffix_log_probs = tuple(pending.log_probs)
                suffix_entropies = tuple(pending.entropies)
        suffix_log_probs = tuple((value.detach().clone() for value in suffix_log_probs))
        suffix_entropies = tuple((value.detach().clone() for value in suffix_entropies))
        candidate = None
        if self.registry is not None and self.graph_stats is not None and (self.input_dim > 0):
            from swiftgnas.search import candidates_from_proposals

            candidates = candidates_from_proposals(
                [proposal],
                registry=self.registry,
                graph_stats=self.graph_stats,
                input_dim=self.input_dim,
                prefix_depth=self.prefix_depth,
                round_id=int(plan.round_id),
                planned_slots={proposal.proposal_id: planned_slot},
                bank_entries={bank_idx: entry},
                policy_seed=policy_seed,
                model_seed=model_seed,
                data_seed=data_seed,
                calibration=self.calibration,
            )
            if len(candidates) != 1:
                raise ProposalGenerationError(f"proposal {proposal.proposal_id} could not convert to a candidate")
            candidate = candidates[0]
            if candidate.prefix.fingerprint != entry.runtime_prefix_fingerprint:
                raise ProposalGenerationError(
                    f"candidate {proposal.proposal_id} PrefixSpec.fingerprint does not match selected bank entry"
                )
        identity = HierarchicalProposalIdentity(
            proposal_id=str(proposal.proposal_id),
            round_id=int(plan.round_id),
            planned_slot=planned_slot,
            policy_version=policy_version,
            bank_id=str(self.bank.bank_id),
            bank_idx=bank_idx,
            runtime_prefix_fingerprint=runtime_fp,
            structure_digest=structure_digest,
            action_digest=action_digest,
            policy_seed=policy_seed,
            model_seed=model_seed,
            data_seed=data_seed,
            suffix_actions=actions,
        )
        return PreparedHierarchicalProposal(
            identity=identity,
            proposal=proposal,
            suffix_log_probs=tuple(suffix_log_probs),
            suffix_entropies=tuple(suffix_entropies),
            candidate=candidate,
        )

    def prepare(self, plan: Any) -> PreparedRound:
        pre: dict[str, float] = {}
        _t = time.perf_counter()
        if self._current_round is not None:
            raise ProposalGenerationError("cannot prepare a new hierarchical round while another is active")
        if hasattr(self.policy, "verify_recorded_plan"):
            self.policy.verify_recorded_plan(plan)
        if plan.bank_id != self.bank.bank_id:
            raise ProposalGenerationError("PrefixRoundPlan bank identity does not match CanonicalPrefixBank")
        expected_prefixes = int(
            getattr(
                self.policy, "active_prefix_count", getattr(self.policy, "gpu_count", len(plan.selected_bank_indices))
            )
        )
        if len(plan.selected_bank_indices) != expected_prefixes:
            raise ProposalGenerationError("hierarchical plan active-prefix count does not match configured mode")
        snapshot = self._snapshot()
        self._round_snapshots[int(plan.round_id)] = snapshot
        self._tentative_duplicate_structures = set(self._duplicate_structure_archive)
        pre["validate_seconds"] = time.perf_counter() - _t
        _t = time.perf_counter()
        prepared: list[PreparedHierarchicalProposal] = []
        attempts: list[ProposalAttempt] = []
        counter_before = int(getattr(self.controller, "committed_proposal_counter", self._committed_counter))
        try:
            slot = 0
            for selected_position, bank_idx in enumerate(plan.selected_bank_indices):
                for _ in range(plan.counts[selected_position]):
                    proposal, controller_attempts = self._proposal_from_controller(
                        plan=plan, bank_idx=int(bank_idx), planned_slot=slot, draw_budget=RAW_DRAWS_PER_SLOT
                    )
                    structure = _structure_digest(proposal)
                    if structure in self._tentative_duplicate_structures:
                        attempts.append(
                            ProposalAttempt(
                                planned_slot=slot,
                                draw_index=RAW_DRAWS_PER_SLOT,
                                status="duplicate",
                                reason="duplicate_structure",
                                proposal_id=proposal.proposal_id,
                                structure_digest=structure,
                            )
                        )
                        raise ProposalGenerationError(
                            f"hierarchical slot {slot} exhausted its single 32-draw budget on duplicate structure"
                        )
                    item = self._prepare_proposal(proposal, plan=plan, bank_idx=int(bank_idx), planned_slot=slot)
                    self._tentative_duplicate_structures.add(structure)
                    item_attempts: list[ProposalAttempt] = []
                    if controller_attempts:
                        for raw_attempt in controller_attempts:
                            if isinstance(raw_attempt, ProposalAttempt):
                                item_attempts.append(raw_attempt)
                            elif isinstance(raw_attempt, Mapping):
                                item_attempts.append(ProposalAttempt(**dict(raw_attempt)))
                    else:
                        item_attempts.append(
                            ProposalAttempt(
                                planned_slot=slot,
                                draw_index=1,
                                status="accepted",
                                proposal_id=item.proposal_id,
                                structure_digest=structure,
                            )
                        )
                    attempts.extend(item_attempts)
                    item = replace(item, attempt_records=tuple((attempt.to_dict() for attempt in item_attempts)))
                    prepared.append(item)
                    if hasattr(self.controller, "dispose_hierarchical_proposal_graph"):
                        self.controller.dispose_hierarchical_proposal_graph(item.proposal_id)
                    slot += 1
            if len(prepared) != plan.total_count:
                raise ProposalGenerationError(
                    f"hierarchical proposal shortfall: expected {plan.total_count}, got {len(prepared)}"
                )
            pre["proposal_loop_seconds"] = time.perf_counter() - _t
            _t = time.perf_counter()
            action_digest = digest_json(
                {"plan": plan.logical_action_digest, "proposals": [item.to_dict() for item in prepared]}
            )
            pre["action_digest_seconds"] = time.perf_counter() - _t
            result = PreparedRound(
                plan=plan,
                proposals=tuple(prepared),
                attempts=tuple(attempts),
                action_digest=action_digest,
                generation_counter_before=counter_before,
                generation_counter_after=int(
                    getattr(self.controller, "committed_proposal_counter", counter_before + len(prepared))
                ),
                prepare_sub_spans=pre,
            )
            self._current_round = result
            self._execution_attempt_chains = {item.proposal_id: [] for item in result.proposals}
            self._validated_vector_digest = None
            self._validated_action_digest = None
            self._validated_attempt_count = None
            self._current_placement = None
            self._accepted_owner_tokens = {}
            self._diagnostic_placement = None
            self._diagnostic_owner_tokens = {}
            self.last_status = "proposals_ready"
            return result
        except Exception as exc:
            self.last_status = "ROUND_ABORTED"
            self._restore(snapshot)
            self._abort_policy_plan(plan)
            self._round_snapshots.pop(int(plan.round_id), None)
            self._current_round = None
            if isinstance(exc, ProposalGenerationError):
                raise
            raise ProposalGenerationError(str(exc)) from exc

    prepare_round = prepare
    propose = prepare

    def _record_attempt(self, prepared: PreparedRound, attempt: ExecutionAttempt, *, status: str) -> None:
        by_id = {item.proposal_id: item for item in attempt.outcomes}
        for item in prepared.proposals:
            outcome = by_id.get(item.proposal_id)
            attempt_record = {
                "attempt_id": attempt.attempt_id,
                "status": status,
                "provider_name": attempt.provider_name,
                "transport_interrupted": attempt.transport_interrupted,
                "disposition": "outcome" if outcome is not None else "missing",
                "outcome": None if outcome is None else outcome.to_dict(),
            }
            self._execution_attempt_chains.setdefault(item.proposal_id, []).append(attempt_record)

    def _record_execution_error(
        self, prepared: PreparedRound, *, attempt_id: str, error: Exception, retryable: bool
    ) -> None:
        for item in prepared.proposals:
            attempt_record = {
                "attempt_id": attempt_id,
                "status": "execution_error",
                "disposition": "transport_interruption" if retryable else "fatal_provider_error",
                "error_type": type(error).__name__,
                "error": str(error),
            }
            self._execution_attempt_chains.setdefault(item.proposal_id, []).append(attempt_record)

    def execute(
        self,
        prepared: PreparedRound | None = None,
        *,
        provider: CumulativeFrozenProvider | None = None,
        dispatch: Callable[..., Any] | None = None,
    ) -> tuple[tuple[HierarchicalOutcome, ...], int]:
        current = prepared or self._current_round
        if current is None:
            raise RuntimeError("execute requires a prepared hierarchical round")
        if self._current_round is None or current.action_digest != self._current_round.action_digest:
            raise FatalFeedbackError("execute requires the transaction's current prepared round")
        snapshot = self._round_snapshots.get(int(current.plan.round_id))
        if snapshot is None:
            raise RuntimeError("execute requires a pre-round transaction snapshot")
        active_provider = provider or self.provider
        if active_provider is not None:
            try:
                validate_provider_capability(active_provider, production=self.production)
            except Exception:
                self._abort_current_round(current, snapshot)
                raise
        attempt_count = 0
        _exec_placement_seconds = 0.0
        _exec_dispatch_seconds = 0.0
        _exec_validate_seconds = 0.0
        self._last_execute_subspans = None
        fi_seam_owner = self._fi_history_seam_owner(active_provider, dispatch) if self.fi_sc_acp_arm != "off" else None
        prebound = self._history_commit_binding is not None and self._history_commit_binding[1].round_id == int(
            current.plan.round_id
        )
        if self.fi_sc_acp_arm != "off" and fi_seam_owner is None and (not prebound):
            self._abort_current_round(current, snapshot)
            raise FatalFeedbackError("FI smoke arms require a provider exposing the history seam or a pre-bound token")
        self._fi_seam_owner_ref = fi_seam_owner
        self._last_history_precommit_receipt = None
        try:
            while True:
                attempt_count += 1
                attempt_id = f"attempt-{attempt_count}"
                if fi_seam_owner is not None:
                    fi_seam_owner.begin_round_binding(
                        round_id=int(current.plan.round_id),
                        attempt_id=attempt_id,
                        prepared_action_digest=current.action_digest,
                        prepared_logical_action_digest=current.plan.logical_action_digest,
                        prepared_proposal_ids=list(current.proposal_ids),
                    )
                _exec_placement_started = time.perf_counter()
                placement: PlacementPlan | None = None
                expected_claim_map: dict[str, dict[str, Any]] = {}
                if getattr(self.policy, "active_prefix_count_mode", "fixed_gpu") == "fixed_logical_v2":
                    prefix_proposals: dict[str, list[str]] = {}
                    for item in current.proposals:
                        prefix_proposals.setdefault(item.runtime_prefix_fingerprint, []).append(item.proposal_id)
                    task_min_chunk_size = self.min_chunk_size
                    task_max_chunk_size = self.max_chunk_size
                    if (
                        self._weighted_cost_contract is not None
                        and self._weighted_cost_contract.baseline_placement_policy
                        == BASELINE_PLACEMENT_POLICY_FULL_TRAIN_EQUAL_COUNT
                    ):
                        task_min_chunk_size = 1
                        task_max_chunk_size = 1
                    tasks = derive_chunk_tasks(
                        round_id=int(current.plan.round_id),
                        attempt_id=attempt_id,
                        phase="phase_a",
                        logical_action_digest=current.plan.logical_action_digest,
                        prefix_proposals=prefix_proposals,
                        min_chunk_size=task_min_chunk_size,
                        max_chunk_size=task_max_chunk_size,
                    )
                    validate_chunk_partition(tasks, prefix_proposals)
                    assert self._weighted_cost_contract is not None
                    assert self._weighted_placement_contract_digest is not None
                    assert self._weighted_runtime_effective_digest is not None
                    sources = build_placement_cost_sources(
                        current.proposals,
                        graph_stats=self.graph_stats,
                        input_dim=self.input_dim,
                        registry=self.registry,
                    )
                    placement = place_chunk_tasks_weighted(
                        tasks,
                        proposal_cost_sources=sources,
                        cost_contract=self._weighted_cost_contract,
                        worker_count=self.worker_count,
                        placement_contract_digest=self._weighted_placement_contract_digest,
                        runtime_effective_digest=self._weighted_runtime_effective_digest,
                    )
                    expected_claim_map = expected_owner_claims(placement)
                    self._current_placement = placement
                    self._accepted_owner_tokens = {}
                _exec_placement_seconds += time.perf_counter() - _exec_placement_started
                _exec_dispatch_started = time.perf_counter()
                if dispatch is not None:
                    try:
                        signature = inspect.signature(dispatch)
                        if placement is not None:
                            try:
                                signature.bind(
                                    current.proposals,
                                    attempt_id=attempt_id,
                                    placement=placement,
                                    expected_owner_claims=expected_claim_map,
                                )
                            except TypeError as exc:
                                raise FatalFeedbackError(
                                    "fixed_logical_v2 execution requires an owner-aware dispatch callback"
                                ) from exc
                            raw = dispatch(
                                current.proposals,
                                attempt_id=attempt_id,
                                placement=placement,
                                expected_owner_claims=expected_claim_map,
                            )
                        else:
                            kwargs: dict[str, Any] = {}
                            if "attempt_id" in signature.parameters:
                                kwargs["attempt_id"] = attempt_id
                            raw = (
                                dispatch(current.proposals, **kwargs)
                                if kwargs
                                else dispatch(current.proposals, attempt_id)
                            )
                        if isinstance(raw, ExecutionAttempt):
                            attempt = raw
                        elif isinstance(raw, Mapping) and "outcomes" in raw:
                            attempt = ExecutionAttempt(
                                attempt_id=attempt_id,
                                outcomes=tuple(raw.get("outcomes") or ()),
                                transport_interrupted=bool(raw.get("transport_interrupted", False)),
                            )
                        else:
                            attempt = ExecutionAttempt(
                                attempt_id=attempt_id, outcomes=tuple(raw or ()), placement=placement
                            )
                    except RetryableFeedbackError as exc:
                        self._record_execution_error(current, attempt_id=attempt_id, error=exc, retryable=True)
                        if self.fi_sc_acp_arm != "off":
                            raise FatalFeedbackError("FI smoke arms do not permit execution retry") from exc
                        if self.execution_retry_disabled:
                            raise FatalFeedbackError("execution retry is disabled for this profile") from exc
                        if attempt_count == 1:
                            continue
                        raise FatalFeedbackError("second execution transport attempt failed") from exc
                    except FatalFeedbackError as exc:
                        self._record_execution_error(current, attempt_id=attempt_id, error=exc, retryable=False)
                        raise
                    except (ConnectionError, TimeoutError, BrokenPipeError, EOFError) as exc:
                        self._record_execution_error(current, attempt_id=attempt_id, error=exc, retryable=True)
                        if self.fi_sc_acp_arm != "off":
                            raise FatalFeedbackError("FI smoke arms do not permit execution retry") from exc
                        if self.execution_retry_disabled:
                            raise FatalFeedbackError("execution retry is disabled for this profile") from exc
                        if attempt_count == 1:
                            continue
                        raise FatalFeedbackError("second execution transport attempt failed") from exc
                    except Exception as exc:
                        self._record_execution_error(current, attempt_id=attempt_id, error=exc, retryable=False)
                        raise FatalFeedbackError(f"execution dispatch failed: {exc}") from exc
                elif active_provider is not None:
                    if placement is not None:
                        raise FatalFeedbackError("fixed_logical_v2 execution requires an owner-aware dispatch callback")
                    try:
                        attempt = _call_provider(
                            active_provider, current.proposals, round_id=current.plan.round_id, attempt_id=attempt_id
                        )
                    except RetryableFeedbackError as exc:
                        self._record_execution_error(current, attempt_id=attempt_id, error=exc, retryable=True)
                        if self.fi_sc_acp_arm != "off":
                            raise FatalFeedbackError("FI smoke arms do not permit execution retry") from exc
                        if self.execution_retry_disabled:
                            raise FatalFeedbackError("execution retry is disabled for this profile") from exc
                        if attempt_count == 1:
                            continue
                        raise FatalFeedbackError("second execution transport attempt failed") from exc
                    except FatalFeedbackError as exc:
                        self._record_execution_error(current, attempt_id=attempt_id, error=exc, retryable=False)
                        raise
                else:
                    raise FatalFeedbackError("hierarchical execution requires a typed provider or dispatch callback")
                _exec_dispatch_seconds += time.perf_counter() - _exec_dispatch_started
                _exec_validate_started = time.perf_counter()
                if attempt.attempt_id != attempt_id:
                    raise FatalFeedbackError(
                        f"provider attempt_id mismatch: expected {attempt_id!r}, got {attempt.attempt_id!r}"
                    )
                try:
                    typed_outcomes = tuple(
                        (
                            outcome
                            if isinstance(outcome, HierarchicalOutcome)
                            else HierarchicalOutcome.from_dict(outcome)
                            for outcome in attempt.outcomes
                        )
                    )
                except Exception as exc:
                    raise FatalFeedbackError(f"malformed typed outcome: {exc}") from exc
                attempt = replace(attempt, outcomes=typed_outcomes)
                self._record_attempt(current, attempt, status="execution_attempt")
                phase_b_failure = any((outcome.failure_phase == "phase_b" for outcome in attempt.outcomes))
                validation_input = attempt.outcomes
                if phase_b_failure:
                    from swiftgnas.runtime.method.prefix_policy_feedback import CUMULATIVE_FROZEN_3

                    validation_input = tuple(
                        (
                            replace(
                                outcome,
                                kind=OutcomeKind.COMPLETE_SUCCESS,
                                failure_phase=None,
                                fidelity=CUMULATIVE_FROZEN_3,
                                validation_accuracy=0.0,
                                failure_detail=None,
                            )
                            if outcome.failure_phase == "phase_b"
                            else outcome
                            for outcome in attempt.outcomes
                        )
                    )
                try:
                    structural_validation = validate_outcome_vector(
                        current.expected,
                        validation_input,
                        attempt_index=attempt_count - 1,
                        transport_interrupted=attempt.transport_interrupted,
                        require_phase_a_count=0,
                        expected_attempt_id=attempt_id,
                        numerical_failure_protocol=self.numerical_failure_protocol,
                    )
                except RetryableFeedbackError as exc:
                    if self.fi_sc_acp_arm != "off":
                        raise FatalFeedbackError("FI smoke arms do not permit execution retry") from exc
                    if self.execution_retry_disabled:
                        raise FatalFeedbackError("execution retry is disabled for this profile") from exc
                    if attempt_count == 1:
                        self._current_placement = None
                        self._accepted_owner_tokens = {}
                        continue
                    raise
                if phase_b_failure and placement is None and (self.feedback_mode == FEEDBACK_MODE_PHASE_A_ALL):
                    self._abort_current_round(current, snapshot)
                    raise FatalFeedbackError("Phase-B failure invalidates a phase_a_all matched pair")
                if placement is not None:
                    try:
                        tentative_tokens = accept_owner_tokens(
                            outcomes=structural_validation.outcomes, expected_claims=expected_claim_map
                        )
                    except ValueError as exc:
                        raise FatalFeedbackError(str(exc)) from exc
                    expected_phase_a = {
                        outcome.proposal_id
                        for outcome in structural_validation.outcomes
                        if outcome.phase_a_completed is True
                    }
                    if set(tentative_tokens) != expected_phase_a:
                        raise FatalFeedbackError("candidate owner claims are not a complete Phase-A success vector")
                    if phase_b_failure:
                        self._abort_current_round(
                            current,
                            snapshot,
                            diagnostic_placement=self._current_placement,
                            diagnostic_tokens=tentative_tokens,
                        )
                        raise FatalFeedbackError("Phase-B failure aborts the round without commit")
                try:
                    validation = validate_outcome_vector(
                        current.expected,
                        attempt.outcomes,
                        attempt_index=attempt_count - 1,
                        transport_interrupted=attempt.transport_interrupted,
                        expected_attempt_id=attempt_id,
                        numerical_failure_protocol=self.numerical_failure_protocol,
                    )
                except RetryableFeedbackError as exc:
                    if self.fi_sc_acp_arm != "off":
                        raise FatalFeedbackError("FI smoke arms do not permit execution retry") from exc
                    if self.execution_retry_disabled:
                        raise FatalFeedbackError("execution retry is disabled for this profile") from exc
                    if attempt_count == 1:
                        self._current_placement = None
                        self._accepted_owner_tokens = {}
                        continue
                    raise
                if placement is not None:
                    self._accepted_owner_tokens = tentative_tokens
                self._validated_vector_digest = self._outcome_vector_digest(validation.outcomes)
                self._validated_action_digest = current.action_digest
                self._validated_attempt_count = attempt_count
                self.last_status = "commit_ready"
                _exec_validate_seconds += time.perf_counter() - _exec_validate_started
                self._last_execute_subspans = {
                    "exec_placement_seconds": _exec_placement_seconds,
                    "exec_dispatch_seconds": _exec_dispatch_seconds,
                    "exec_validate_seconds": _exec_validate_seconds,
                }
                if fi_seam_owner is not None:
                    self._bind_provider_history(
                        seam_owner=fi_seam_owner,
                        round_id=int(current.plan.round_id),
                        attempt_id=attempt_id,
                        action_digest=current.action_digest,
                        proposal_ids=list(current.proposal_ids),
                    )
                return (validation.outcomes, attempt_count)
        except Exception as exc:
            self._publish_fi_round_failure(exc, active_provider, dispatch)
            if self._current_round is not None:
                self._abort_current_round(current, snapshot)
            raise

    run_execution = execute

    def _prepare_feedback(
        self,
        prepared: PreparedRound,
        outcomes: Sequence[HierarchicalOutcome],
        rewards: RewardSummary | ControllerFeedbackSummaryV1,
    ) -> Any:
        suffix_token = None
        suffix_enabled = getattr(self.policy, "suffix_learning_enabled", None)
        suffix_frozen = callable(suffix_enabled) and (not suffix_enabled(prepared.plan))
        if hasattr(self.controller, "prepare_hierarchical_feedback") and (not suffix_frozen):
            suffix_token = self.controller.prepare_hierarchical_feedback(
                prepared=prepared,
                outcomes=outcomes,
                rewards=rewards,
                baseline_before=self.suffix_baseline,
                numerical_failure_protocol=self.numerical_failure_protocol,
            )
            if suffix_token is None:
                suffix_token = {
                    "suffix_skipped_reason": "no_eligible_numerical_failure_feedback",
                    "suffix_skipped_proposal_ids": tuple((item.proposal_id for item in prepared.proposals)),
                }
        policy_token = None
        if hasattr(self.policy, "prepare_typed_feedback"):
            policy_token = self.policy.prepare_typed_feedback(prepared.plan, rewards)
        return {
            "suffix": suffix_token,
            "policy": policy_token,
            **(
                {"suffix_frozen_proposal_ids": tuple((item.proposal_id for item in prepared.proposals))}
                if suffix_frozen
                else {}
            ),
        }

    def _apply_feedback(
        self,
        token: Any,
        prepared: PreparedRound,
        outcomes: Sequence[HierarchicalOutcome],
        rewards: RewardSummary | ControllerFeedbackSummaryV1,
    ) -> dict[str, Any]:
        suffix_step = False
        if token.get("suffix") is not None:
            if "suffix_skipped_reason" in token["suffix"]:
                forget = getattr(self.controller, "forget_hierarchical_proposals", None)
                if not callable(forget):
                    raise RoundAbortedError("controller cannot release skipped-round suffix proposals")
                forget(token["suffix"]["suffix_skipped_proposal_ids"])
            elif not hasattr(self.controller, "apply_prepared_hierarchical_feedback"):
                raise RoundAbortedError("controller cannot apply prepared hierarchical feedback")
            else:
                self.controller.apply_prepared_hierarchical_feedback(token["suffix"])
                suffix_step = True
        elif token.get("suffix_frozen_proposal_ids") is not None:
            forget = getattr(self.controller, "forget_hierarchical_proposals", None)
            if not callable(forget):
                raise RoundAbortedError("controller cannot release frozen-round suffix proposals")
            forget(token["suffix_frozen_proposal_ids"])
        policy_result: dict[str, Any] = {}
        if token.get("policy") is not None:
            if not hasattr(self.policy, "apply_prepared_typed_feedback"):
                raise RoundAbortedError("policy cannot apply prepared typed feedback")
            policy_result = self.policy.apply_prepared_typed_feedback(
                token["policy"], optimizer_already_stepped=suffix_step
            )
        elif hasattr(self.policy, "commit_typed_feedback"):
            policy_result = self.policy.commit_typed_feedback(prepared.plan, rewards, suffix_step=suffix_step)
        return {"suffix_step": suffix_step, "policy": policy_result}

    def _capture_partial_anytime(
        self,
        prepared: PreparedRound,
        outcomes: Sequence[HierarchicalOutcome],
        attempt_count: int,
        outcome_vector_digest: str,
        sub: dict[str, float],
    ) -> None:
        protocol = self.partial_anytime_backfill_protocol
        self._last_partial_anytime_receipt = None
        if protocol is None:
            return
        raise RuntimeError("Research-only execution is not distributed")

    @property
    def last_partial_anytime_backfill_receipt(self) -> dict[str, Any] | None:
        return None if self._last_partial_anytime_receipt is None else dict(self._last_partial_anytime_receipt)

    def _apply_reference_commit(self, pending: Any) -> None:
        if pending is None:
            self._last_reference_commit_receipt = None
            return
        applier = getattr(self.policy, "apply_prepared_reference_commit", None)
        if not callable(applier):
            raise RoundAbortedError("policy cannot apply the prepared reference commit")
        receipt = applier(pending)
        if not isinstance(receipt, Mapping):
            raise RoundAbortedError("policy reference commit returned no receipt mapping")
        self._last_reference_commit_receipt = dict(receipt)

    def _mark_and_forget_pruned(self, prepared: PreparedRound, outcomes: Sequence[HierarchicalOutcome]) -> None:
        for outcome in outcomes:
            if outcome.kind is not OutcomeKind.PRUNED_CENSORED:
                continue
            self._dispositions[outcome.proposal_id] = {"status": "pruned_censored", "reason": outcome.prune_reason}
            if outcome.proposal_id in self._forget_once:
                continue
            if hasattr(self.controller, "forget"):
                self.controller.forget([outcome.proposal_id])
            self._forget_once.add(outcome.proposal_id)

    def commit(
        self,
        prepared: PreparedRound | None = None,
        outcomes: Sequence[HierarchicalOutcome] | None = None,
        *,
        attempt_count: int = 1,
        reference_commit: Any = None,
    ) -> CommittedRound:
        current = prepared or self._current_round
        if current is None:
            raise RuntimeError("commit requires a prepared hierarchical round")
        if outcomes is None:
            raise RuntimeError("commit requires a complete typed outcome vector")
        sub: dict[str, float] = {}
        _t0 = time.perf_counter()
        snapshot = self._round_snapshots.get(int(current.plan.round_id))
        if snapshot is None:
            snapshot = self._snapshot()
        try:
            if self._current_round is None or current.action_digest != self._current_round.action_digest:
                raise FatalFeedbackError("commit requires the transaction's current prepared round")
            expected_attempt_id = f"attempt-{attempt_count}"
            validated = validate_outcome_vector(
                current.expected,
                outcomes,
                attempt_index=max(0, attempt_count - 1),
                expected_attempt_id=expected_attempt_id,
                numerical_failure_protocol=self.numerical_failure_protocol,
            ).outcomes
            vector_digest = self._outcome_vector_digest(validated)
            if (
                self._validated_vector_digest is None
                or self._validated_action_digest != current.action_digest
                or self._validated_attempt_count != attempt_count
                or (self._validated_vector_digest != vector_digest)
            ):
                raise FatalFeedbackError(
                    "commit outcome vector was not the exact successfully validated execution result"
                )
            outcomes = validated
            is_v2 = getattr(self.policy, "active_prefix_count_mode", "fixed_gpu") == "fixed_logical_v2"
            if is_v2:
                if self._current_placement is None:
                    raise FatalFeedbackError("commit requires the validated v2 placement")
                expected_claim_map = expected_owner_claims(self._current_placement)
                try:
                    tokens = accept_owner_tokens(outcomes=outcomes, expected_claims=expected_claim_map)
                except ValueError as exc:
                    raise FatalFeedbackError(str(exc)) from exc
                if tokens != self._accepted_owner_tokens:
                    raise FatalFeedbackError("commit owner tokens differ from the validated execution attempt")
                if any((outcome.failure_phase == "phase_b" for outcome in outcomes)):
                    raise FatalFeedbackError("Phase-B failure cannot be committed")
            if self.feedback_mode == FEEDBACK_MODE_PHASE_A_ALL and any(
                (outcome.failure_phase == "phase_b" for outcome in outcomes)
            ):
                raise FatalFeedbackError("Phase-B failure invalidates a phase_a_all matched pair")
            sub["commit_validate_seconds"] = time.perf_counter() - _t0
            _t0 = time.perf_counter()
            rewards = compute_reward_summary(
                current.expected,
                outcomes,
                prefix_baseline_before=self.prefix_baseline,
                suffix_baseline_before=self.suffix_baseline,
                baseline_decay=self.baseline_decay,
                numerical_failure_protocol=self.numerical_failure_protocol,
            )
            feedback_view: FeedbackViewV1 | None = None
            controller_feedback_summary: ControllerFeedbackSummaryV1 | None = None
            controller_rewards: RewardSummary | ControllerFeedbackSummaryV1 = rewards
            if self.feedback_mode == FEEDBACK_MODE_PHASE_A_ALL:
                feedback_view = build_feedback_view(outcomes, expected_proposal_ids=tuple(current.expected))
                controller_feedback_summary = build_controller_feedback_summary(
                    feedback_view,
                    prefix_baseline_before=self.prefix_baseline,
                    suffix_baseline_before=self.suffix_baseline,
                    baseline_decay=self.baseline_decay,
                )
                controller_rewards = controller_feedback_summary
            if self._history_commit_binding is not None:
                _selector, history_token = self._history_commit_binding
                history_validation_view = feedback_view or build_feedback_view(
                    outcomes, expected_proposal_ids=tuple(current.expected)
                )
                phase_a_ids, phase_a_digest = _phase_a_feedback_projection(history_validation_view)
                if phase_a_ids != history_token.phase_a_proposal_ids:
                    raise FatalFeedbackError(
                        "history commit token Phase-A proposal set differs from validated feedback"
                    )
                if phase_a_digest != history_token.phase_a_projection_digest:
                    raise FatalFeedbackError(
                        "history commit token Phase-A proxy vector differs from validated feedback"
                    )
            sub["commit_reward_seconds"] = time.perf_counter() - _t0
            _t0 = time.perf_counter()
            token = self._prepare_feedback(current, outcomes, controller_rewards)
            self._capture_partial_anytime(current, outcomes, attempt_count, vector_digest, sub)
            self._mark_and_forget_pruned(current, outcomes)
            self._apply_feedback(token, current, outcomes, controller_rewards)
            self._apply_reference_commit(reference_commit)
            sub["commit_feedback_seconds"] = time.perf_counter() - _t0
            _t0 = time.perf_counter()
            for outcome in outcomes:
                if outcome.kind is OutcomeKind.PRUNED_CENSORED:
                    self._evaluation_ledger.append(_logical_outcome_dict(outcome, strip_physical=is_v2))
                else:
                    self._evaluation_ledger.append(_logical_outcome_dict(outcome, strip_physical=is_v2))
                if outcome.kind is OutcomeKind.NUMERICAL_FAILURE:
                    self._numerical_failure_ledger.append(
                        {
                            "proposal_id": outcome.proposal_id,
                            "round_id": outcome.round_id,
                            "bank_idx": outcome.bank_idx,
                            "budget_stage": outcome.budget_stage,
                            "trained_epochs": outcome.trained_epochs,
                            "failure_detail": outcome.failure_detail,
                            "numerical_failure": dict(outcome.metadata),
                        }
                    )
                self._duplicate_structure_archive.add(current.expected[outcome.proposal_id].identity.structure_digest)
            self._tentative_duplicate_structures = set(self._duplicate_structure_archive)
            self._quality_view.extend(
                (
                    _logical_outcome_dict(outcome, strip_physical=is_v2)
                    for outcome in outcomes
                    if outcome.kind is OutcomeKind.COMPLETE_SUCCESS
                )
            )
            self.prefix_baseline = controller_rewards.prefix_baseline_after
            self.suffix_baseline = controller_rewards.suffix_baseline_after
            self.policy.prefix_baseline = self.prefix_baseline
            self.policy.suffix_baseline = self.suffix_baseline
            self.controller.baseline = self.suffix_baseline
            self._committed_counter = max(
                self._committed_counter,
                current.generation_counter_after,
                int(getattr(self.controller, "committed_proposal_counter", current.generation_counter_after)),
            )
            sub["commit_ledger_seconds"] = time.perf_counter() - _t0
            _t0 = time.perf_counter()
            self.last_status = "ROUND_COMMITTED"
            committed_placement = self._current_placement
            self._last_placement = committed_placement
            self._next_round_id = int(current.plan.round_id) + 1
            self._current_round = None
            self._round_snapshots.pop(int(current.plan.round_id), None)
            self._validated_vector_digest = None
            self._validated_action_digest = None
            self._validated_attempt_count = None
            self._current_placement = None
            self._accepted_owner_tokens = {}
            sub["commit_tail_seconds"] = time.perf_counter() - _t0
            committed_round = CommittedRound(
                round_id=int(current.plan.round_id),
                attempt_count=attempt_count,
                prepared=current,
                outcomes=tuple((_committed_outcome(outcome, logical_v2=is_v2) for outcome in outcomes)),
                rewards=rewards,
                placement=committed_placement,
                commit_sub_spans=sub,
            )
            if self._history_commit_binding is not None:
                selector, history_token = self._history_commit_binding
                history_digest_before = selector.committed_history_digest
                history_count_before = selector.committed_history_count
                round_cursor_before = selector.committed_round_count
                selector.commit_prepared_history(history_token)
                self._history_commit_binding = None
                self._last_history_commit_receipt = {
                    "schema": "FiScAcpHistoryCommitReceiptV1",
                    "round_id": int(history_token.round_id),
                    "attempt_id": f"attempt-{attempt_count}",
                    "token_digest": history_token.token_digest,
                    "decision_digest": history_token.decision_digest,
                    "prepared_action_digest": history_token.prepared_action_digest,
                    "history_digest_before": history_digest_before,
                    "history_count_before": history_count_before,
                    "round_cursor_before": round_cursor_before,
                    "history_digest_after": selector.committed_history_digest,
                    "history_count_after": selector.committed_history_count,
                    "round_cursor_after": selector.committed_round_count,
                    "selector_state_digest": selector.state_digest,
                }
                self._last_history_precommit_receipt = None
                self._fi_seam_owner_ref = None
            self._last_feedback_view = feedback_view
            self._last_controller_feedback_summary = controller_feedback_summary
            self.last_committed_round = committed_round
            if self.partial_anytime_backfill_protocol is not None:
                self.partial_anytime_backfill_protocol.confirm_last_capture()
            return committed_round
        except Exception as exc:
            rollback_error: Exception | None = None
            if self.partial_anytime_backfill_protocol is not None:
                try:
                    self.partial_anytime_backfill_protocol.rollback_last_capture()
                    self._last_partial_anytime_receipt = self.partial_anytime_backfill_protocol.last_receipt_view
                except Exception as cleanup_exc:
                    rollback_error = cleanup_exc
            if self.fi_sc_acp_arm != "off" and self._fi_seam_owner_ref is not None:
                try:
                    self._publish_fi_round_failure(exc, self._fi_seam_owner_ref, None)
                except Exception as publication_exc:
                    exc.add_note(f"FI round failure publication also failed: {publication_exc}")
            try:
                self._abort_current_round(current, snapshot)
            except Exception as abort_exc:
                exc.add_note(f"transaction abort/restore also failed: {abort_exc}")
            if rollback_error is not None:
                exc.add_note(f"partial-anytime durable rollback also failed: {rollback_error}")
            if isinstance(exc, (FeedbackError, RoundAbortedError)):
                raise
            raise RoundAbortedError(str(exc)) from exc

    commit_round = commit

    def abort(self) -> None:
        if self._current_round is None:
            return
        current = self._current_round
        snapshot = self._round_snapshots.get(int(current.plan.round_id))
        if (
            self.fi_sc_acp_arm != "off"
            and self._last_history_precommit_receipt is not None
            and (self._fi_seam_owner_ref is not None)
        ):
            self._publish_fi_round_failure(
                RoundAbortedError("explicit FI abort after published C3 decision"), self._fi_seam_owner_ref, None
            )
        if snapshot is not None:
            self._abort_current_round(current, snapshot)
            return
        self._current_round = None
        self._validated_vector_digest = None
        self._validated_action_digest = None
        self._validated_attempt_count = None
        self._current_placement = None
        self._accepted_owner_tokens = {}
        self._discard_history_binding()
        self._last_history_precommit_receipt = None
        self._fi_seam_owner_ref = None
        self.last_status = "ROUND_ABORTED"


PrefixPolicyTransaction = HierarchicalRoundTransaction
RoundTransaction = HierarchicalRoundTransaction
ProposalIdentity = HierarchicalProposalIdentity
PreparedProposal = PreparedHierarchicalProposal
__all__ = [
    "RAW_DRAWS_PER_SLOT",
    "FEEDBACK_MODE_LEGACY",
    "FEEDBACK_MODE_PHASE_A_ALL",
    "FEEDBACK_MODES",
    "ProposalGenerationError",
    "RoundAbortedError",
    "HierarchicalProposalIdentity",
    "PreparedHierarchicalProposal",
    "ProposalAttempt",
    "PreparedRound",
    "ExecutionAttempt",
    "CommittedRound",
    "HierarchicalRoundTransaction",
    "PrefixPolicyTransaction",
    "RoundTransaction",
    "ProposalIdentity",
    "PreparedProposal",
]
