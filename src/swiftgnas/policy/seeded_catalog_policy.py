from __future__ import annotations
import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any
import torch
from torch import Tensor, nn
from swiftgnas.policy.seeded_catalog import SEEDED_CATALOG_INITIAL_ENTRY_COUNT, seeded_catalog_entries

SEEDED_POLICY_SCHEMA_VERSION = 1
SELECTION_MODE_FIXED_RULE = "seeded_fixed_rule_v1"
SELECTION_MODE_SAMPLED_RL = "seeded_sampled_rl_v1"
SELECTION_MODES = frozenset({SELECTION_MODE_FIXED_RULE, SELECTION_MODE_SAMPLED_RL})
SEEDED_POLICY_ACTIVE_PREFIX_COUNT_MODE = "fixed_logical_v2"
SEEDED_TYPED_FEEDBACK_TOKEN_SCHEMA = "SeededTypedFeedbackTokenV1"
PREFIX_EXPANSION_ENABLED_KEY: str = "prefix_expansion_enabled"
DEFAULT_EXPANSION_BATCH_SIZE = 8
DEFAULT_FIRST_EXPANSION_ROUND_HUMAN = 4
DEFAULT_EXPANSION_INTERVAL_ROUNDS = 3
DEFAULT_EXPANSION_MAX_NEW_ENTRIES = 8
LEGAL_EXPANSION_MAX_NEW_ENTRIES = frozenset({8, 16, 24})
POLICY_HIDDEN_WIDTH = 32
POLICY_LEARNING_RATE = 0.0003
POLICY_MAX_GRAD_NORM = 5.0
ROUND_KIND_INITIAL_COVERAGE = "initial_coverage"
ROUND_KIND_REUSE_SAMPLED = "reuse_sampled"
ROUND_KIND_REUSE_FIXED = "reuse_fixed"
ROUND_KIND_EXPANSION_SAMPLED = "expansion_sampled"
_CATALOG_OPERATORS = ("gcn", "gat", "sage", "gin")
_CATALOG_FAMILIES = ("attention", "message_passing")
_FAMILY_BY_OPERATOR = {
    "gat": "attention",
    "gcn": "message_passing",
    "sage": "message_passing",
    "gin": "message_passing",
}
_CATALOG_ACTIVATIONS = ("relu", "elu")


def _softmax(values: Sequence[float]) -> list[float]:
    raw = [float(value) for value in values]
    if not raw:
        raise ValueError("softmax requires a non-empty logit set")
    if any((not math.isfinite(value) for value in raw)):
        raise ValueError("softmax logits must be finite")
    top = max(raw)
    exps = [math.exp(value - top) for value in raw]
    total = sum(exps)
    return [value / total for value in exps]


@dataclass(frozen=True)
class SeededExpansionConfig:
    enabled: bool = False
    batch_size: int = DEFAULT_EXPANSION_BATCH_SIZE
    first_round_human: int = DEFAULT_FIRST_EXPANSION_ROUND_HUMAN
    interval_rounds: int = DEFAULT_EXPANSION_INTERVAL_ROUNDS
    max_new_entries: int = DEFAULT_EXPANSION_MAX_NEW_ENTRIES

    def __post_init__(self) -> None:
        for name in ("batch_size", "first_round_human", "interval_rounds", "max_new_entries"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"expansion {name} must be a positive integer")
        if self.first_round_human < 2:
            raise ValueError("the first exploration round must come after the initial coverage rounds")
        if self.batch_size != DEFAULT_EXPANSION_BATCH_SIZE:
            raise ValueError("the frozen expansion batch size is 8 (resource-logic decoupling)")
        if self.max_new_entries not in LEGAL_EXPANSION_MAX_NEW_ENTRIES:
            raise ValueError(f"expansion max_new_entries must be one of {sorted(LEGAL_EXPANSION_MAX_NEW_ENTRIES)}")
        if not isinstance(self.enabled, bool):
            raise ValueError("expansion enabled must be a boolean")

    @property
    def first_round_zero_indexed(self) -> int:
        return self.first_round_human - 1

    def exploration_rounds_zero_indexed(self) -> tuple[int, ...]:
        rounds: list[int] = []
        current = self.first_round_zero_indexed
        committed_new = 0
        while committed_new < self.max_new_entries:
            rounds.append(current)
            committed_new += self.batch_size
            current += self.interval_rounds
        return tuple(rounds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "batch_size": self.batch_size,
            "first_round_human": self.first_round_human,
            "first_round_zero_indexed": self.first_round_zero_indexed,
            "interval_rounds": self.interval_rounds,
            "max_new_entries": self.max_new_entries,
        }


@dataclass(frozen=True, slots=True)
class SeededEntryState:
    bank_idx: int
    selected_rounds: int = 0
    completed_candidates: int = 0
    rounds_since_selected: int = 0
    last_selected_round: int = -1
    reward_mean: float = 0.0
    reward_std: float = 0.0
    failure_rate: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.bank_idx, bool) or not isinstance(self.bank_idx, int) or self.bank_idx < 0:
            raise ValueError("entry bank_idx must be a non-negative integer")
        for name in ("selected_rounds", "completed_candidates", "rounds_since_selected"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"entry {name} must be a non-negative integer")
        if isinstance(self.last_selected_round, bool) or not isinstance(self.last_selected_round, int):
            raise ValueError("entry last_selected_round must be an integer")
        if self.selected_rounds == 0 and self.last_selected_round != -1:
            raise ValueError("unvisited entries must have last_selected_round=-1")
        if self.selected_rounds > 0 and self.last_selected_round < 0:
            raise ValueError("visited entries must have a non-negative last_selected_round")
        for name in ("reward_mean", "reward_std", "failure_rate"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"entry {name} must be finite")
        if self.reward_std < 0:
            raise ValueError("entry reward_std must be non-negative")
        if not 0.0 <= self.failure_rate <= 1.0:
            raise ValueError("entry failure_rate must be in [0, 1]")

    @property
    def unvisited(self) -> bool:
        return self.selected_rounds == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "bank_idx": self.bank_idx,
            "selected_rounds": self.selected_rounds,
            "completed_candidates": self.completed_candidates,
            "rounds_since_selected": self.rounds_since_selected,
            "last_selected_round": self.last_selected_round,
            "reward_mean": self.reward_mean,
            "reward_std": self.reward_std,
            "failure_rate": self.failure_rate,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SeededEntryState:
        allowed = {
            "bank_idx",
            "selected_rounds",
            "completed_candidates",
            "rounds_since_selected",
            "last_selected_round",
            "reward_mean",
            "reward_std",
            "failure_rate",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(f"unknown entry state fields: {sorted(unknown)}")
        return cls(**dict(payload))


@dataclass(frozen=True)
class SeededStepTrace:
    eligible: tuple[int, ...]
    action: int
    probability: float
    entropy: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "eligible", tuple(self.eligible))
        if self.action not in self.eligible:
            raise ValueError("a sampled action must belong to its eligible set")
        if not 0.0 < self.probability <= 1.0:
            raise ValueError("a sampled probability must be in (0, 1]")
        if not math.isfinite(self.entropy) or self.entropy < 0.0:
            raise ValueError("a step entropy must be finite and non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "eligible": list(self.eligible),
            "action": self.action,
            "probability": self.probability,
            "entropy": self.entropy,
        }


@dataclass(frozen=True)
class SeededRoundPlan:
    schema_version: int
    round_id: int
    policy_version: int
    selection_mode: str
    round_kind: str
    active_prefix_count: int
    selected_bank_indices: tuple[int, ...]
    counts: tuple[int, ...]
    steps: tuple[SeededStepTrace, ...]
    joint_log_prob: float | None
    eligible_digest: str
    logical_action_digest: str
    bank_id: str = ""
    policy_seed: int = 0

    def __post_init__(self) -> None:
        if self.schema_version != SEEDED_POLICY_SCHEMA_VERSION:
            raise ValueError(f"unsupported seeded plan schema {self.schema_version!r}")
        if self.selection_mode not in SELECTION_MODES:
            raise ValueError(f"unknown seeded selection mode {self.selection_mode!r}")
        object.__setattr__(self, "selected_bank_indices", tuple(self.selected_bank_indices))
        object.__setattr__(self, "counts", tuple(self.counts))
        object.__setattr__(self, "steps", tuple(self.steps))
        n = len(self.selected_bank_indices)
        if n <= 0 or n != self.active_prefix_count:
            raise ValueError("a seeded plan must select exactly active_prefix_count entries")
        if len(set(self.selected_bank_indices)) != n:
            raise ValueError("a seeded plan cannot select an entry twice (sampling without replacement)")
        if any((index < 0 for index in self.selected_bank_indices)):
            raise ValueError("seeded plan bank indices must be non-negative")
        if len(self.counts) != n or any((count <= 0 for count in self.counts)):
            raise ValueError("seeded plan counts must be positive and align with the selected entries")
        sampled = self.round_kind in {ROUND_KIND_REUSE_SAMPLED, ROUND_KIND_EXPANSION_SAMPLED}
        if sampled:
            if len(self.steps) != n:
                raise ValueError("a sampled plan must record one step trace per selected entry")
            if self.joint_log_prob is None:
                raise ValueError("a sampled plan must record its joint log-probability")
            if not math.isfinite(self.joint_log_prob) or self.joint_log_prob > 0.0:
                raise ValueError("a joint log-probability must be finite and <= 0")
            if tuple((step.action for step in self.steps)) != self.selected_bank_indices:
                raise ValueError("step trace actions must reproduce the selected order")
            if len({step.action for step in self.steps}) != n:
                raise ValueError("step traces must sample without replacement")
        elif self.steps or self.joint_log_prob is not None:
            raise ValueError("coverage/fixed-rule plans carry no sampled probability metadata")
        if self.selection_mode == SELECTION_MODE_FIXED_RULE and self.round_kind == ROUND_KIND_EXPANSION_SAMPLED:
            raise ValueError("the fixed-rule control never samples extension entries")
        if self.bank_id and (not isinstance(self.bank_id, str)):
            raise ValueError("a seeded plan bank_id must be a string")
        if isinstance(self.policy_seed, bool) or not isinstance(self.policy_seed, int) or self.policy_seed < 0:
            raise ValueError("a seeded plan policy_seed must be a non-negative integer")

    @property
    def total_count(self) -> int:
        return sum((int(count) for count in self.counts))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "round_id": self.round_id,
            "policy_version": self.policy_version,
            "selection_mode": self.selection_mode,
            "round_kind": self.round_kind,
            "active_prefix_count": self.active_prefix_count,
            "selected_bank_indices": list(self.selected_bank_indices),
            "counts": list(self.counts),
            "steps": [step.to_dict() for step in self.steps],
            "joint_log_prob": self.joint_log_prob,
            "eligible_digest": self.eligible_digest,
            "logical_action_digest": self.logical_action_digest,
            "bank_id": self.bank_id,
            "policy_seed": self.policy_seed,
        }


def _digest_payload(plan: Mapping[str, Any]) -> str:
    import hashlib
    import json

    return hashlib.sha256(
        json.dumps(dict(plan), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


class SeededCatalogPolicy:
    def __init__(
        self,
        *,
        policy_seed: int,
        selection_mode: str,
        active_prefix_count: int = 8,
        round_proposal_budget: int = 64,
        expansion: SeededExpansionConfig | None = None,
        entries: Sequence[tuple[str, int, str, int]] | None = None,
        hidden_width: int = POLICY_HIDDEN_WIDTH,
        bank_id: str = "",
        strategy_identity_v1: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(policy_seed, bool) or not isinstance(policy_seed, int) or policy_seed < 0:
            raise ValueError("policy_seed must be a non-negative integer")
        if selection_mode not in SELECTION_MODES:
            raise ValueError(f"unknown seeded selection mode {selection_mode!r}")
        if (
            isinstance(active_prefix_count, bool)
            or not isinstance(active_prefix_count, int)
            or active_prefix_count <= 0
        ):
            raise ValueError("active_prefix_count must be a positive integer")
        if SEEDED_CATALOG_INITIAL_ENTRY_COUNT % active_prefix_count != 0:
            raise ValueError("initial coverage must partition the first 16 entries exactly")
        if isinstance(round_proposal_budget, bool) or not isinstance(round_proposal_budget, int):
            raise ValueError("round_proposal_budget must be an integer")
        if round_proposal_budget < active_prefix_count:
            raise ValueError("round_proposal_budget must cover every active prefix")
        self.policy_seed = policy_seed
        self.selection_mode = selection_mode
        self.active_prefix_count = active_prefix_count
        self.round_proposal_budget = round_proposal_budget
        self.bank_id = str(bank_id)
        if strategy_identity_v1 is not None and (
            not isinstance(strategy_identity_v1, Mapping)
            or strategy_identity_v1.get("schema") != "PrefixControlStrategyIdentityV2"
        ):
            raise ValueError("the seeded catalog policy requires a PrefixControlStrategyIdentityV2 identity")
        self.strategy_identity = None if strategy_identity_v1 is None else dict(strategy_identity_v1)
        self.active_prefix_count_mode = SEEDED_POLICY_ACTIVE_PREFIX_COUNT_MODE
        self.prefix_baseline = 0.0
        self.suffix_baseline = 0.0
        self.catalog = tuple(entries) if entries is not None else seeded_catalog_entries()
        if len(self.catalog) <= SEEDED_CATALOG_INITIAL_ENTRY_COUNT:
            raise ValueError("the seeded catalog must contain extension entries beyond the initial 16")
        self.expansion = expansion or SeededExpansionConfig()
        extension_count = len(self.catalog) - SEEDED_CATALOG_INITIAL_ENTRY_COUNT
        if self.expansion.enabled and self.expansion.batch_size > extension_count:
            raise ValueError("the expansion batch exceeds the extension catalog")
        self._rng = torch.Generator()
        self._rng.manual_seed(policy_seed)
        self._init_seed = policy_seed
        self.selector_mlp = self._build_mlp(hidden_width)
        self.optimizer = torch.optim.Adam(self.selector_mlp.parameters(), lr=POLICY_LEARNING_RATE)
        self._state = self._initial_state()
        self._policy_version = 0
        self._plans: dict[int, SeededRoundPlan] = {}
        self._pre_states: dict[int, tuple[SeededEntryState, ...]] = {}
        self._pre_rng: dict[int, Tensor] = {}
        self._committed_rounds: set[int] = set()
        self._updated_rounds: set[int] = set()
        self._next_round = 0
        self._expansion_batches_committed = 0
        self._committed_rotation = 0

    @staticmethod
    def _entry_feature_names() -> tuple[str, ...]:
        return (
            *(f"operator__{name}" for name in _CATALOG_OPERATORS),
            *(f"family__{name}" for name in _CATALOG_FAMILIES),
            *(f"activation__{name}" for name in _CATALOG_ACTIVATIONS),
            "width_scaled",
            "heads_scaled",
            "heads_applicable",
            "unvisited",
            "materialized",
            "selected_rounds_scaled",
            "rounds_since_selected_scaled",
            "reward_mean_clipped",
            "reward_std_clipped",
            "failure_rate",
        )

    def _entry_features(self, index: int, entries: Sequence[SeededEntryState]) -> list[float]:
        operator, width, activation, heads = self.catalog[index]
        entry = entries[index]
        values = [
            *(1.0 if operator == name else 0.0 for name in _CATALOG_OPERATORS),
            *(1.0 if _FAMILY_BY_OPERATOR[operator] == name else 0.0 for name in _CATALOG_FAMILIES),
            *(1.0 if activation == name else 0.0 for name in _CATALOG_ACTIVATIONS),
            math.log2(width) / 8.0,
            heads / 16.0,
            1.0 if operator == "gat" else 0.0,
            1.0 if entry.unvisited else 0.0,
            1.0 if entry.selected_rounds > 0 else 0.0,
            min(entry.selected_rounds, 16) / 16.0,
            min(entry.rounds_since_selected, 16) / 16.0,
            min(1.0, max(-1.0, entry.reward_mean)),
            min(1.0, max(0.0, entry.reward_std)),
            min(1.0, max(0.0, entry.failure_rate)),
        ]
        if any((not math.isfinite(value) for value in values)):
            raise ValueError("entry features must be finite")
        return values

    def _feature_batch(self, indices: Sequence[int], entries: Sequence[SeededEntryState]) -> Tensor:
        return torch.tensor([self._entry_features(index, entries) for index in indices], dtype=torch.float32)

    def _build_mlp(self, hidden_width: int) -> nn.Sequential:
        generator = torch.Generator().manual_seed(self._init_seed)

        def init_linear(linear: nn.Linear) -> None:
            bound = 1.0 / math.sqrt(linear.in_features)
            with torch.no_grad():
                linear.weight.copy_((torch.rand(linear.weight.shape, generator=generator) * 2 - 1) * bound)
                linear.bias.copy_((torch.rand(linear.bias.shape, generator=generator) * 2 - 1) * bound)

        first = nn.Linear(len(self._entry_feature_names()), hidden_width)
        second = nn.Linear(hidden_width, 1)
        init_linear(first)
        init_linear(second)
        return nn.Sequential(first, nn.Tanh(), second)

    def _logits_for(self, indices: Sequence[int], entries: Sequence[SeededEntryState]) -> Tensor:
        return self.selector_mlp(self._feature_batch(indices, entries)).reshape(-1)

    def _initial_state(self) -> tuple[SeededEntryState, ...]:
        return tuple((SeededEntryState(bank_idx=index) for index in range(len(self.catalog))))

    @property
    def state(self) -> tuple[SeededEntryState, ...]:
        return self._state

    def coverage_complete(self, entries: Sequence[SeededEntryState] | None = None) -> bool:
        current = self._state if entries is None else entries
        return all((current[index].selected_rounds > 0 for index in range(SEEDED_CATALOG_INITIAL_ENTRY_COUNT)))

    def reuse_eligible(self, entries: Sequence[SeededEntryState] | None = None) -> tuple[int, ...]:
        current = self._state if entries is None else entries
        return tuple((index for index, entry in enumerate(current) if entry.selected_rounds > 0))

    def exploration_eligible(self, entries: Sequence[SeededEntryState] | None = None) -> tuple[int, ...]:
        current = self._state if entries is None else entries
        return tuple(
            (
                index
                for index in range(SEEDED_CATALOG_INITIAL_ENTRY_COUNT, len(self.catalog))
                if current[index].selected_rounds == 0
            )
        )

    def _is_exploration_round(self, round_id: int) -> bool:
        if not self.expansion.enabled:
            return False
        if round_id not in self.expansion.exploration_rounds_zero_indexed():
            return False
        committed_new = self._expansion_batches_committed * self.expansion.batch_size
        return committed_new < self.expansion.max_new_entries and bool(self.exploration_eligible())

    def _sample_without_replacement(
        self, eligible: Sequence[int], entries: Sequence[SeededEntryState], count: int
    ) -> tuple[list[int], list[SeededStepTrace], float]:
        available = list(eligible)
        if len(available) < count:
            raise ValueError("masked sampling requires enough eligible entries")
        selected: list[int] = []
        steps: list[SeededStepTrace] = []
        joint = 0.0
        logits_all = self._logits_for(tuple(eligible), entries)
        logits_by_index = {index: float(value) for index, value in zip(eligible, logits_all.tolist(), strict=True)}
        for _ in range(count):
            probabilities = _softmax([logits_by_index[index] for index in available])
            probs = torch.tensor(probabilities, dtype=torch.float32)
            position = int(torch.multinomial(probs, 1, generator=self._rng).item())
            eligible_now = tuple(available)
            chosen = available.pop(position)
            probability = probabilities[position]
            joint += math.log(max(probability, 1e-300))
            entropy = -sum((prob * math.log(max(prob, 1e-300)) for prob in probabilities))
            steps.append(
                SeededStepTrace(eligible=eligible_now, action=chosen, probability=probability, entropy=entropy)
            )
            selected.append(chosen)
        return (selected, steps, joint)

    def plan_round(self, round_id: int) -> SeededRoundPlan:
        if round_id != self._next_round:
            raise ValueError(f"round {round_id} cannot be planned before the cursor {self._next_round}")
        outstanding = [rid for rid in self._plans if rid not in self._committed_rounds]
        if outstanding:
            raise ValueError(
                f"round {min(outstanding)} is planned but not committed; the seeded policy plans strictly one round ahead of the transaction boundary"
            )
        entries = self._state
        self._pre_states[round_id] = entries
        self._pre_rng[round_id] = self._rng.get_state().clone()
        per_prefix = self.round_proposal_budget // self.active_prefix_count
        counts = tuple((per_prefix for _ in range(self.active_prefix_count)))
        if not self.coverage_complete(entries):
            uncommitted_initial = [
                index for index in range(SEEDED_CATALOG_INITIAL_ENTRY_COUNT) if entries[index].selected_rounds == 0
            ]
            selected = uncommitted_initial[: self.active_prefix_count]
            if len(selected) < self.active_prefix_count:
                raise ValueError("initial coverage must partition the first 16 entries exactly")
            round_kind = ROUND_KIND_INITIAL_COVERAGE
            steps: tuple[SeededStepTrace, ...] = ()
            joint: float | None = None
        elif self._is_exploration_round(round_id):
            eligible = self.exploration_eligible(entries)
            remaining_new = (
                self.expansion.max_new_entries - self._expansion_batches_committed * self.expansion.batch_size
            )
            count = min(self.active_prefix_count, self.expansion.batch_size, remaining_new, len(eligible))
            sampled, step_list, joint = self._sample_without_replacement(eligible, entries, count)
            selected = sampled
            steps = tuple(step_list)
            round_kind = ROUND_KIND_EXPANSION_SAMPLED
            counts = tuple((self.round_proposal_budget // len(selected) for _ in selected))
        elif self.selection_mode == SELECTION_MODE_FIXED_RULE:
            eligible = self.reuse_eligible(entries)
            offset = self._committed_rotation % len(eligible)
            selected = [eligible[(offset + position) % len(eligible)] for position in range(self.active_prefix_count)]
            round_kind = ROUND_KIND_REUSE_FIXED
            steps = ()
            joint = None
        else:
            eligible = self.reuse_eligible(entries)
            sampled, step_list, joint = self._sample_without_replacement(eligible, entries, self.active_prefix_count)
            selected = sampled
            steps = tuple(step_list)
            round_kind = ROUND_KIND_REUSE_SAMPLED
        payload = {
            "schema_version": SEEDED_POLICY_SCHEMA_VERSION,
            "round_id": round_id,
            "policy_version": self._policy_version,
            "selection_mode": self.selection_mode,
            "round_kind": round_kind,
            "active_prefix_count": len(selected),
            "selected_bank_indices": list(selected),
            "counts": list(counts),
            "steps": [step.to_dict() for step in steps],
            "joint_log_prob": joint,
        }
        eligible_digest = _digest_payload({"round_id": round_id, "eligible": [step.to_dict() for step in steps]})
        digest = _digest_payload(payload)
        plan = SeededRoundPlan(
            schema_version=SEEDED_POLICY_SCHEMA_VERSION,
            round_id=round_id,
            policy_version=self._policy_version,
            selection_mode=self.selection_mode,
            round_kind=round_kind,
            active_prefix_count=len(selected),
            selected_bank_indices=tuple(selected),
            counts=counts,
            steps=steps,
            joint_log_prob=joint,
            eligible_digest=eligible_digest,
            logical_action_digest=digest,
            bank_id=self.bank_id,
            policy_seed=self.policy_seed,
        )
        self._plans[round_id] = plan
        self._next_round += 1
        return plan

    def commit(self, plan: SeededRoundPlan, *, success: bool) -> dict[str, Any]:
        self._require_plan(plan)
        if plan.round_id in self._committed_rounds:
            raise ValueError(f"round {plan.round_id} has already been committed")
        if not success:
            self._plans.pop(plan.round_id, None)
            self._pre_states.pop(plan.round_id, None)
            rng_state = self._pre_rng.pop(plan.round_id, None)
            if rng_state is not None:
                self._rng.set_state(rng_state.clone())
            self._next_round = plan.round_id
            return {"round_id": plan.round_id, "success": False, "advanced": False}
        entries = [replace(entry, rounds_since_selected=entry.rounds_since_selected + 1) for entry in self._state]
        for position, index in enumerate(plan.selected_bank_indices):
            entry = entries[index]
            entries[index] = replace(
                entry,
                selected_rounds=entry.selected_rounds + 1,
                completed_candidates=entry.completed_candidates + plan.counts[position],
                rounds_since_selected=0,
                last_selected_round=plan.round_id,
            )
        self._state = tuple(entries)
        self._committed_rounds.add(plan.round_id)
        if plan.round_kind == ROUND_KIND_EXPANSION_SAMPLED:
            self._expansion_batches_committed += 1
        if self.selection_mode == SELECTION_MODE_FIXED_RULE and plan.round_kind == ROUND_KIND_REUSE_FIXED:
            self._committed_rotation += self.active_prefix_count
        self._pre_rng.pop(plan.round_id, None)
        return {"round_id": plan.round_id, "success": True, "advanced": True}

    def _require_plan(self, plan: SeededRoundPlan) -> SeededRoundPlan:
        stored = self._plans.get(plan.round_id)
        if stored is None:
            raise ValueError(f"round {plan.round_id} was not produced by this policy")
        if stored.logical_action_digest != plan.logical_action_digest:
            raise ValueError("the plan digest differs from the recorded plan")
        if stored != plan:
            raise ValueError("the plan content differs from the recorded plan")
        return stored

    def joint_log_prob(self, plan: SeededRoundPlan) -> Tensor:
        stored = self._require_plan(plan)
        if stored.round_kind not in {ROUND_KIND_REUSE_SAMPLED, ROUND_KIND_EXPANSION_SAMPLED}:
            raise ValueError("only sampled rounds carry a joint log-probability")
        if plan.round_id in self._updated_rounds:
            raise ValueError(f"round {plan.round_id} has already been updated")
        if stored.policy_version != self._policy_version:
            raise ValueError("the plan predates a selector update; replan before updating")
        pre_state = self._pre_states.get(plan.round_id)
        if pre_state is None:
            raise ValueError("the plan's frozen pre-state is no longer available")
        logit_index = sorted({index for step in stored.steps for index in step.eligible})
        logits_tensor = {index: self._logits_for((index,), pre_state)[0] for index in logit_index}
        terms: list[Tensor] = []
        for step in stored.steps:
            step_logits = torch.stack([logits_tensor[index] for index in step.eligible])
            log_probs = torch.log_softmax(step_logits, dim=0)
            position = step.eligible.index(step.action)
            terms.append(log_probs[position])
            recorded_log_prob = math.log(max(step.probability, 1e-300))
            if not math.isclose(float(log_probs[position].detach()), recorded_log_prob, rel_tol=0.0001, abs_tol=1e-06):
                raise ValueError("the recomputed step probability differs from the frozen plan metadata")
        joint = torch.stack(terms).sum()
        if stored.joint_log_prob is None or not math.isclose(
            float(joint.detach()), float(stored.joint_log_prob), rel_tol=0.0001, abs_tol=0.0001
        ):
            raise ValueError("the recomputed joint log-probability differs from the frozen plan metadata")
        return joint

    def selector_loss(self, plan: SeededRoundPlan, prefix_advantages: Mapping[int, float] | Sequence[float]) -> Tensor:
        stored = self._require_plan(plan)
        joint = self.joint_log_prob(plan)
        if isinstance(prefix_advantages, Mapping):
            advantages = [float(prefix_advantages[index]) for index in stored.selected_bank_indices]
        else:
            advantages = [float(value) for value in prefix_advantages]
        if len(advantages) != len(stored.selected_bank_indices):
            raise ValueError("prefix advantages must align with the selected entries")
        if any((not math.isfinite(value) for value in advantages)):
            raise ValueError("prefix advantages must be finite")
        mean_advantage = torch.tensor(sum(advantages) / len(advantages), dtype=joint.dtype)
        return -mean_advantage.detach() * joint

    def update_selector(
        self, plan: SeededRoundPlan, prefix_advantages: Mapping[int, float] | Sequence[float]
    ) -> dict[str, Any]:
        stored = self._require_plan(plan)
        if self.selection_mode != SELECTION_MODE_SAMPLED_RL:
            raise ValueError("the fixed-rule control arm never updates the selector")
        if stored.round_kind not in {ROUND_KIND_REUSE_SAMPLED, ROUND_KIND_EXPANSION_SAMPLED}:
            raise ValueError("coverage rounds and fixed-rule rounds carry no selector gradient")
        if plan.round_id not in self._committed_rounds:
            raise ValueError("only a successfully committed round can update the selector")
        if plan.round_id in self._updated_rounds:
            raise ValueError(f"round {plan.round_id} has already been updated")
        loss = self.selector_loss(plan, prefix_advantages)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.selector_mlp.parameters(), POLICY_MAX_GRAD_NORM)
        self.optimizer.step()
        self._updated_rounds.add(plan.round_id)
        self._policy_version += 1
        self._pre_states.pop(plan.round_id, None)
        return {
            "round_id": plan.round_id,
            "selector_step": True,
            "loss": float(loss.detach()),
            "policy_version": self._policy_version,
        }

    @property
    def logical_identity(self) -> dict[str, Any]:
        return {
            "schema": "SeededCatalogPolicyLogicalIdentityV1",
            "schema_version": SEEDED_POLICY_SCHEMA_VERSION,
            "bank_id": self.bank_id,
            "policy_seed": self.policy_seed,
            "selection_mode": self.selection_mode,
            "active_prefix_count_mode": self.active_prefix_count_mode,
            "active_prefix_count": self.active_prefix_count,
            "round_proposal_budget": self.round_proposal_budget,
            "expansion": self.expansion.to_dict(),
            "catalog_entry_count": len(self.catalog),
            "strategy_identity_digest": None
            if self.strategy_identity is None
            else _digest_payload(self.strategy_identity),
        }

    def verify_recorded_plan(self, plan: SeededRoundPlan) -> None:
        self._require_plan(plan)

    def abort_plan(self, plan: SeededRoundPlan) -> None:
        self.commit(plan, success=False)

    def _selector_step_eligible(self, plan: SeededRoundPlan) -> bool:
        return self.selection_mode == SELECTION_MODE_SAMPLED_RL and plan.round_kind in {
            ROUND_KIND_REUSE_SAMPLED,
            ROUND_KIND_EXPANSION_SAMPLED,
        }

    def prepare_typed_feedback(self, plan: SeededRoundPlan, rewards: Any) -> dict[str, Any]:
        stored = self._require_plan(plan)
        if plan.round_id in self._committed_rounds:
            raise ValueError(f"round {plan.round_id} has already been committed")
        if plan.round_id in self._updated_rounds:
            raise ValueError(f"round {plan.round_id} has already received typed feedback")
        if self._pre_states.get(plan.round_id) is None:
            raise ValueError("the plan's frozen pre-state is no longer available")
        selector_step = self._selector_step_eligible(stored)
        loss_value: float | None = None
        if selector_step:
            loss_value = float(self.selector_loss(stored, rewards.prefix_advantages).detach())
        return {
            "schema": SEEDED_TYPED_FEEDBACK_TOKEN_SCHEMA,
            "schema_version": SEEDED_POLICY_SCHEMA_VERSION,
            "plan": stored,
            "rewards": rewards,
            "selector_step": selector_step,
            "selector_loss": loss_value,
        }

    def _apply_history_feedback(self, plan: SeededRoundPlan, rewards: Any) -> None:
        entries = list(self._state)
        for position, bank_idx in enumerate(plan.selected_bank_indices):
            entry = entries[bank_idx]
            raw = [float(value) for value in rewards.prefix_candidate_rewards.get(bank_idx, ())]
            planned_count = int(plan.counts[position])
            if raw:
                mean_reward = sum(raw) / len(raw)
                variance = sum(((value - mean_reward) ** 2 for value in raw)) / len(raw)
            else:
                mean_reward = entry.reward_mean
                variance = entry.reward_std**2
            failure_count = int(rewards.prefix_failure_counts.get(bank_idx, 0))
            entries[bank_idx] = replace(
                entry,
                completed_candidates=max(0, entry.completed_candidates + len(raw) - planned_count),
                reward_mean=mean_reward,
                reward_std=math.sqrt(max(0.0, variance)),
                failure_rate=failure_count / max(1, planned_count),
            )
        self._state = tuple(entries)

    def apply_prepared_typed_feedback(
        self, token: Mapping[str, Any], *, optimizer_already_stepped: bool = False
    ) -> dict[str, Any]:
        if dict(token).get("schema") != SEEDED_TYPED_FEEDBACK_TOKEN_SCHEMA:
            raise ValueError("unknown seeded typed-feedback token")
        plan: SeededRoundPlan = token["plan"]
        rewards = token["rewards"]
        stored = self._require_plan(plan)
        if plan.round_id in self._committed_rounds:
            raise ValueError(f"round {plan.round_id} has already been committed")
        if plan.round_id in self._updated_rounds:
            raise ValueError(f"round {plan.round_id} has already received typed feedback")
        selector_step = bool(token.get("selector_step"))
        if selector_step != self._selector_step_eligible(stored):
            raise ValueError("the token's selector-step eligibility differs from the current policy state")
        parameters = tuple(self.selector_mlp.parameters())
        parameter_snapshots = [parameter.detach().clone() for parameter in parameters]
        optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        selector_loss: float | None = None
        try:
            self.commit(plan, success=True)
            if selector_step:
                step = self.update_selector(plan, rewards.prefix_advantages)
                selector_loss = float(step["loss"])
            self._apply_history_feedback(stored, rewards)
            self.prefix_baseline = float(rewards.prefix_baseline_after)
            self.suffix_baseline = float(rewards.suffix_baseline_after)
        except Exception:
            with torch.no_grad():
                for parameter, snapshot in zip(parameters, parameter_snapshots, strict=True):
                    parameter.copy_(snapshot)
            self.optimizer.load_state_dict(optimizer_state)
            self.optimizer.zero_grad(set_to_none=True)
            raise
        return {
            "schema": "SeededTypedFeedbackResultV1",
            "round_id": plan.round_id,
            "selector_step": selector_step,
            "selector_loss": selector_loss,
            "global_step": bool(selector_step or optimizer_already_stepped),
            "policy_version": self._policy_version,
            "history_stats_updated": True,
        }

    def commit_typed_feedback(
        self, plan: SeededRoundPlan, rewards: Any, *, suffix_step: bool = False
    ) -> dict[str, Any]:
        token = self.prepare_typed_feedback(plan, rewards)
        return self.apply_prepared_typed_feedback(token, optimizer_already_stepped=suffix_step)

    def snapshot_hierarchical_state(self) -> dict[str, Any]:
        return {
            "schema": "SeededCatalogPolicySnapshotV1",
            "rng_state": self._rng.get_state().clone(),
            "state": [entry.to_dict() for entry in self._state],
            "policy_version": self._policy_version,
            "next_round": self._next_round,
            "committed_rounds": sorted(self._committed_rounds),
            "updated_rounds": sorted(self._updated_rounds),
            "expansion_batches_committed": self._expansion_batches_committed,
            "committed_rotation": self._committed_rotation,
            "plans": copy.deepcopy(self._plans),
            "pre_states": copy.deepcopy(self._pre_states),
            "pre_rng": {round_id: value.clone() for round_id, value in self._pre_rng.items()},
            "selector_parameters": [parameter.detach().clone() for parameter in self.selector_mlp.parameters()],
            "optimizer_state": copy.deepcopy(self.optimizer.state_dict()),
            "prefix_baseline": float(self.prefix_baseline),
            "suffix_baseline": float(self.suffix_baseline),
        }

    def restore_hierarchical_state(self, snapshot: Mapping[str, Any]) -> None:
        if dict(snapshot).get("schema") != "SeededCatalogPolicySnapshotV1":
            raise ValueError("unknown seeded policy snapshot schema")
        self._rng.set_state(snapshot["rng_state"].clone())
        self._state = tuple((SeededEntryState.from_dict(entry) for entry in snapshot["state"]))
        self._policy_version = int(snapshot["policy_version"])
        self._next_round = int(snapshot["next_round"])
        self._committed_rounds = set((int(round_id) for round_id in snapshot["committed_rounds"]))
        self._updated_rounds = set((int(round_id) for round_id in snapshot["updated_rounds"]))
        self._expansion_batches_committed = int(snapshot["expansion_batches_committed"])
        self._committed_rotation = int(snapshot["committed_rotation"])
        self._plans = copy.deepcopy(snapshot["plans"])
        self._pre_states = copy.deepcopy(snapshot["pre_states"])
        self._pre_rng = {int(round_id): value.clone() for round_id, value in snapshot["pre_rng"].items()}
        with torch.no_grad():
            for parameter, saved in zip(self.selector_mlp.parameters(), snapshot["selector_parameters"], strict=True):
                parameter.copy_(saved)
        self.optimizer.load_state_dict(copy.deepcopy(snapshot["optimizer_state"]))
        self.prefix_baseline = float(snapshot["prefix_baseline"])
        self.suffix_baseline = float(snapshot["suffix_baseline"])

    def expansion_report(self, total_rounds: int | None = None) -> dict[str, Any]:
        if not self.expansion.enabled:
            return {
                "enabled": False,
                "max_new_entries": self.expansion.max_new_entries,
                "batch_size": self.expansion.batch_size,
                "planned_batches": 0,
                "executed_batches": 0,
                "unexecuted_batches": 0,
                "batches": [],
                "total_rounds": total_rounds,
                "reason": "disabled",
            }
        planned = self.expansion.exploration_rounds_zero_indexed()
        executed = self._expansion_batches_committed
        batches: list[dict[str, Any]] = []
        for position, round_id in enumerate(planned):
            executed_flag = position < executed
            reason = "committed" if executed_flag else "not_reached"
            if total_rounds is not None and round_id >= total_rounds and (not executed_flag):
                reason = "insufficient_total_rounds"
            batches.append(
                {
                    "round_id_zero_indexed": round_id,
                    "round_id_human": round_id + 1,
                    "executed": executed_flag,
                    "reason": reason,
                }
            )
        return {
            "enabled": self.expansion.enabled,
            "max_new_entries": self.expansion.max_new_entries,
            "batch_size": self.expansion.batch_size,
            "planned_batches": len(planned),
            "executed_batches": executed,
            "unexecuted_batches": len(planned) - executed,
            "batches": batches,
            "total_rounds": total_rounds,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SEEDED_POLICY_SCHEMA_VERSION,
            "policy_seed": self.policy_seed,
            "selection_mode": self.selection_mode,
            "active_prefix_count": self.active_prefix_count,
            "round_proposal_budget": self.round_proposal_budget,
            "bank_id": self.bank_id,
            "expansion": self.expansion.to_dict(),
            "entries": [entry.to_dict() for entry in self._state],
            "expansion_batches_committed": self._expansion_batches_committed,
            "next_round": self._next_round,
            "committed_rounds": sorted(self._committed_rounds),
            "updated_rounds": sorted(self._updated_rounds),
            "policy_version": self._policy_version,
        }


__all__ = [
    "DEFAULT_EXPANSION_BATCH_SIZE",
    "DEFAULT_EXPANSION_INTERVAL_ROUNDS",
    "DEFAULT_EXPANSION_MAX_NEW_ENTRIES",
    "DEFAULT_FIRST_EXPANSION_ROUND_HUMAN",
    "LEGAL_EXPANSION_MAX_NEW_ENTRIES",
    "PREFIX_EXPANSION_ENABLED_KEY",
    "ROUND_KIND_EXPANSION_SAMPLED",
    "ROUND_KIND_INITIAL_COVERAGE",
    "ROUND_KIND_REUSE_FIXED",
    "ROUND_KIND_REUSE_SAMPLED",
    "SELECTION_MODE_FIXED_RULE",
    "SELECTION_MODE_SAMPLED_RL",
    "SELECTION_MODES",
    "SEEDED_POLICY_ACTIVE_PREFIX_COUNT_MODE",
    "SEEDED_POLICY_SCHEMA_VERSION",
    "SEEDED_TYPED_FEEDBACK_TOKEN_SCHEMA",
    "SeededCatalogPolicy",
    "SeededEntryState",
    "SeededExpansionConfig",
    "SeededRoundPlan",
    "SeededStepTrace",
]
