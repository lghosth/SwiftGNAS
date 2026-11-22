from __future__ import annotations
import copy
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any
import torch
from torch import Tensor, nn
from swiftgnas.ir.dag.per_head import FULL_ACTIVATIONS, FULL_HEADS, FULL_WIDTHS
from swiftgnas.policy.bank24 import DOMAIN_SIZE, INITIAL16_RECIPE_ID, INITIAL_COUNT, SELECTION_MODE, initial_group_order

POLICY_SCHEMA_VERSION = 1
ACTIVE_PREFIX_COUNT_MODE = "fixed_logical_v2"
TYPED_FEEDBACK_TOKEN_SCHEMA = "RoundwiseTypedFeedbackTokenV1"
SNAPSHOT_SCHEMA = "RoundwisePolicySnapshotV1"
CHECKPOINT_SCHEMA = "RoundwisePolicyCheckpointV1"
PREPARED_REFERENCE_COMMIT_SCHEMA = "RoundwisePreparedReferenceCommitV1"
REFERENCE_COMMIT_RECEIPT_SCHEMA = "RoundwiseReferenceCommitReceiptV1"
KIND_INITIAL = "initial_explore"
KIND_REUSE = "reuse"
KIND_SUPPLEMENT = "supplement_explore"
EXPLORE_KINDS = frozenset({KIND_INITIAL, KIND_SUPPLEMENT})
OPERATORS = ("gcn", "gat", "sage")
POLICY_HIDDEN_WIDTH = 32
POLICY_LEARNING_RATE = 0.0003
POLICY_MAX_GRAD_NORM = 5.0


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _softmax(values: Sequence[float]) -> list[float]:
    raw = [float(v) for v in values]
    if not raw or any((not math.isfinite(v) for v in raw)):
        raise ValueError("softmax requires finite non-empty logits")
    top = max(raw)
    exps = [math.exp(v - top) for v in raw]
    total = sum(exps)
    return [v / total for v in exps]


@dataclass(frozen=True)
class RoundSchedule:
    rounds: int
    active_prefix_count: int
    initial_rounds: int
    supplement_rounds_human: tuple[int, ...]
    local_per_supplement: int = 4
    initial_recipe_id: str | None = None
    proposal_budgets: tuple[int, ...] | None = None

    @property
    def initial_count(self) -> int:
        return 16 if self.initial_recipe_id == INITIAL16_RECIPE_ID else INITIAL_COUNT

    def __post_init__(self) -> None:
        object.__setattr__(self, "supplement_rounds_human", tuple(self.supplement_rounds_human))
        for name in ("rounds", "active_prefix_count", "initial_rounds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"round schedule {name} must be a positive integer")
        if self.initial_recipe_id not in (None, INITIAL16_RECIPE_ID):
            raise ValueError("unknown initial recipe identity")
        if self.initial_rounds * self.active_prefix_count != self.initial_count:
            raise ValueError("initial_rounds x active_prefix_count must equal the declared initial recipe count")
        if self.proposal_budgets is not None:
            if not isinstance(self.proposal_budgets, (list, tuple)):
                raise ValueError("proposal_budgets must be a sequence of round budgets")
            budgets = tuple(self.proposal_budgets)
            if len(budgets) != self.rounds or any(
                (
                    type(p) is not int or p < 3 * self.active_prefix_count or p % self.active_prefix_count
                    for p in budgets
                )
            ):
                raise ValueError("proposal_budgets must provide one legal L-divisible budget per round")
            object.__setattr__(self, "proposal_budgets", budgets)
        if self.active_prefix_count != 8:
            raise ValueError("bank24 cost groups are 8 wide; the roundwise policy requires L=8")
        supp = self.supplement_rounds_human
        if len(set(supp)) != len(supp) or list(supp) != sorted(supp):
            raise ValueError("supplement rounds must be strictly increasing")
        for human in supp:
            if isinstance(human, bool) or not isinstance(human, int):
                raise ValueError("supplement rounds must be integers")
            if human <= self.initial_rounds + 1 or human > self.rounds:
                raise ValueError("a supplement round needs >=1 prior reuse round and must lie within the run")
        if (
            isinstance(self.local_per_supplement, bool)
            or not isinstance(self.local_per_supplement, int)
            or (not 0 <= self.local_per_supplement <= self.active_prefix_count)
        ):
            raise ValueError("local_per_supplement must be in [0, L]")
        if self.rounds <= self.initial_rounds:
            raise ValueError("the schedule needs at least one post-initial round")

    @classmethod
    def design_r20_l8(cls) -> RoundSchedule:
        return cls(rounds=20, active_prefix_count=8, initial_rounds=3, supplement_rounds_human=(9,))

    @classmethod
    def resolve(cls, raw: Mapping[str, Any] | None, *, rounds: int, active_prefix_count: int) -> RoundSchedule:
        if raw is None:
            if (rounds, active_prefix_count) != (20, 8):
                raise ValueError(
                    f"roundwise_prefix_explore_reuse_v1 applies the R20/L8 table only to R20/L8; R{rounds}/L{active_prefix_count} requires an explicit prefix_round_schedule"
                )
            return cls.design_r20_l8()
        allowed = {
            "rounds",
            "active_prefix_count",
            "initial_rounds",
            "supplement_rounds_human",
            "local_per_supplement",
            "initial_recipe_id",
            "proposal_budgets",
        }
        if not isinstance(raw, Mapping) or set(raw) - allowed:
            raise ValueError(f"prefix_round_schedule keys must be a subset of {sorted(allowed)}")
        schedule = cls(
            rounds=raw.get("rounds", rounds),
            active_prefix_count=raw.get("active_prefix_count", active_prefix_count),
            initial_rounds=raw["initial_rounds"],
            supplement_rounds_human=tuple(raw.get("supplement_rounds_human", ())),
            local_per_supplement=raw.get("local_per_supplement", 4),
            initial_recipe_id=raw.get("initial_recipe_id"),
            proposal_budgets=raw.get("proposal_budgets"),
        )
        if schedule.rounds != rounds or schedule.active_prefix_count != active_prefix_count:
            raise ValueError("prefix_round_schedule R/L differs from the configured workload")
        return schedule

    def kind(self, round_id: int) -> str:
        if round_id < 0 or round_id >= self.rounds:
            raise ValueError(f"round {round_id} is outside the {self.rounds}-round schedule")
        human = round_id + 1
        if human <= self.initial_rounds:
            return KIND_INITIAL
        if human in self.supplement_rounds_human:
            return KIND_SUPPLEMENT
        return KIND_REUSE

    def table(self) -> list[dict[str, Any]]:
        return [{"round_human": r + 1, "round_id": r, "kind": self.kind(r)} for r in range(self.rounds)]

    def expected_counts(self) -> dict[str, int]:
        kinds = [self.kind(r) for r in range(self.rounds)]
        explore = sum((k in EXPLORE_KINDS for k in kinds)) * self.active_prefix_count
        reuse = kinds.count(KIND_REUSE) * self.active_prefix_count
        return {"first_builds": explore, "reuse_visits": reuse, "group_visits": explore + reuse}

    def to_dict(self) -> dict[str, Any]:
        return {
            "rounds": self.rounds,
            "active_prefix_count": self.active_prefix_count,
            "initial_rounds": self.initial_rounds,
            "supplement_rounds_human": list(self.supplement_rounds_human),
            "local_per_supplement": self.local_per_supplement,
            **({"initial_recipe_id": self.initial_recipe_id} if self.initial_recipe_id else {}),
            **({"proposal_budgets": list(self.proposal_budgets)} if self.proposal_budgets is not None else {}),
        }


@dataclass(frozen=True, slots=True)
class EntryStats:
    bank_idx: int
    published: bool = False
    published_round: int = -1
    selected_rounds: int = 0
    reuse_rounds: int = 0
    completed_candidates: int = 0
    rounds_since_selected: int = 0
    reward_mean: float = 0.0
    reward_std: float = 0.0
    failure_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__slots__}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> EntryStats:
        if set(payload) - set(cls.__slots__):
            raise ValueError("unknown roundwise entry-state fields")
        return cls(**dict(payload))


@dataclass(frozen=True)
class StepTrace:
    eligible: tuple[int, ...]
    action: int
    probability: float

    def to_dict(self) -> dict[str, Any]:
        return {"eligible": list(self.eligible), "action": self.action, "probability": self.probability}


@dataclass(frozen=True, slots=True)
class PreparedReferenceCommit:
    schema: str
    round_id: int
    round_kind: str
    plan_logical_action_digest: str
    expected_delta: int
    bindings: tuple[tuple[int, str, str, str], ...]
    validation_digest: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "bindings", tuple(((int(i), str(a), str(b), str(c)) for i, a, b, c in self.bindings)))
        if not self.validation_digest:
            object.__setattr__(self, "validation_digest", self.payload_digest())

    def payload_digest(self) -> str:
        return _digest(
            {
                "schema": self.schema,
                "round_id": self.round_id,
                "round_kind": self.round_kind,
                "plan_logical_action_digest": self.plan_logical_action_digest,
                "expected_delta": self.expected_delta,
                "bindings": [list(item) for item in self.bindings],
            }
        )


@dataclass(frozen=True)
class RoundwisePlan:
    schema_version: int
    round_id: int
    round_kind: str
    policy_version: int
    selection_mode: str
    active_prefix_count: int
    selected_bank_indices: tuple[int, ...]
    counts: tuple[int, ...]
    steps: tuple[StepTrace, ...]
    joint_log_prob: float | None
    sources: tuple[Mapping[str, Any], ...]
    eligible_digest: str
    logical_action_digest: str
    bank_id: str
    policy_seed: int

    @property
    def total_count(self) -> int:
        return sum((int(c) for c in self.counts))

    @property
    def is_exploration(self) -> bool:
        return self.round_kind in EXPLORE_KINDS

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "round_id": self.round_id,
            "round_kind": self.round_kind,
            "policy_version": self.policy_version,
            "selection_mode": self.selection_mode,
            "active_prefix_count": self.active_prefix_count,
            "selected_bank_indices": list(self.selected_bank_indices),
            "counts": list(self.counts),
            "steps": [s.to_dict() for s in self.steps],
            "joint_log_prob": self.joint_log_prob,
            "sources": [dict(s) for s in self.sources],
            "eligible_digest": self.eligible_digest,
            "logical_action_digest": self.logical_action_digest,
            "bank_id": self.bank_id,
            "policy_seed": self.policy_seed,
        }


class RoundwisePrefixPolicy:
    selection_mode = SELECTION_MODE
    active_prefix_count_mode = ACTIVE_PREFIX_COUNT_MODE

    def __init__(
        self,
        bank: Any,
        *,
        policy_seed: int,
        search_seed: int,
        schedule: RoundSchedule,
        round_proposal_budget: int,
        strategy_identity_v1: Mapping[str, Any] | None = None,
        hidden_width: int = POLICY_HIDDEN_WIDTH,
        numerical_failure_protocol: str | None = None,
    ) -> None:
        if isinstance(policy_seed, bool) or not isinstance(policy_seed, int) or policy_seed < 0:
            raise ValueError("policy_seed must be a non-negative integer")
        if isinstance(search_seed, bool) or not isinstance(search_seed, int) or search_seed < 0:
            raise ValueError("search_seed must be a non-negative integer")
        if not isinstance(schedule, RoundSchedule):
            raise TypeError("schedule must be a RoundSchedule")
        from swiftgnas.execution.numerical_failure import normalize_numerical_failure_protocol

        self.numerical_failure_protocol = normalize_numerical_failure_protocol(numerical_failure_protocol)
        L = schedule.active_prefix_count
        if (
            isinstance(round_proposal_budget, bool)
            or not isinstance(round_proposal_budget, int)
            or round_proposal_budget < L
            or round_proposal_budget % L
        ):
            raise ValueError("round_proposal_budget must be a positive multiple of active_prefix_count")
        entries = tuple(bank.entries)
        initial = tuple((e for e in entries if e.initial))
        if (
            len(entries) != DOMAIN_SIZE
            or len(initial) != schedule.initial_count
            or getattr(bank, "initial_recipe_id", None) != schedule.initial_recipe_id
        ):
            raise ValueError("roundwise policy bank and schedule initial recipe differ")
        need = schedule.initial_count + L * len(schedule.supplement_rounds_human)
        if need > len(entries):
            raise ValueError("schedule exploration demand exceeds the legal domain")
        self.bank = bank
        self.bank_id = str(bank.bank_id)
        self.policy_seed = policy_seed
        self.search_seed = search_seed
        self.schedule = schedule
        self.active_prefix_count = L
        self.round_proposal_budget = round_proposal_budget
        self.strategy_identity = None if strategy_identity_v1 is None else dict(strategy_identity_v1)
        self._meta = tuple(
            ((e.operator, int(e.prefix_width), int(e.prefix_num_heads), str(e.prefix_activation)) for e in entries)
        )
        self._index_by_meta = {m: i for i, m in enumerate(self._meta)}
        self.initial_plan = bank.initial_plan(search_seed)
        self._rng = torch.Generator().manual_seed(policy_seed)
        self._init_seed = policy_seed
        self.selector_mlp = self._build_mlp(hidden_width)
        self.optimizer = torch.optim.Adam(self.selector_mlp.parameters(), lr=POLICY_LEARNING_RATE)
        self.prefix_baseline = 0.0
        self.suffix_baseline = 0.0
        self._state = tuple((EntryStats(i) for i in range(len(entries))))
        self._policy_version = 0
        self._next_round = 0
        self._plans: dict[int, RoundwisePlan] = {}
        self._pre_states: dict[int, tuple[EntryStats, ...]] = {}
        self._pre_rng: dict[int, Tensor] = {}
        self._committed_rounds: set[int] = set()
        self._updated_rounds: set[int] = set()
        self._reference_bindings: dict[int, dict[str, Any]] = {}
        self._round_log: list[dict[str, Any]] = []
        self._pending_selector_skips: dict[int, dict[str, Any]] = {}

    @staticmethod
    def feature_names() -> tuple[str, ...]:
        return (
            *(f"operator__{o}" for o in OPERATORS),
            *(f"activation__{a}" for a in FULL_ACTIVATIONS),
            "width_log_scaled",
            "heads_scaled",
            "effective_dim_log_scaled",
            "selected_rounds_scaled",
            "reuse_rounds_scaled",
            "rounds_since_selected_scaled",
            "reward_mean_clipped",
            "reward_std_clipped",
            "failure_rate",
        )

    def _features(self, index: int, entries: Sequence[EntryStats]) -> list[float]:
        op, width, heads, act = self._meta[index]
        e = entries[index]
        dim = width * (heads if op == "gat" else 1)
        values = [
            *(1.0 if op == o else 0.0 for o in OPERATORS),
            *(1.0 if act == a else 0.0 for a in FULL_ACTIVATIONS),
            math.log2(width) / 8.0,
            heads / 8.0,
            math.log2(dim) / 11.0,
            min(e.selected_rounds, 20) / 20.0,
            min(e.reuse_rounds, 20) / 20.0,
            min(e.rounds_since_selected, 20) / 20.0,
            min(1.0, max(-1.0, e.reward_mean)),
            min(1.0, max(0.0, e.reward_std)),
            min(1.0, max(0.0, e.failure_rate)),
        ]
        if any((not math.isfinite(v) for v in values)):
            raise ValueError("roundwise entry features must be finite")
        return values

    def _build_mlp(self, hidden_width: int) -> nn.Sequential:
        generator = torch.Generator().manual_seed(self._init_seed)
        first = nn.Linear(len(self.feature_names()), hidden_width)
        second = nn.Linear(hidden_width, 1)
        for linear in (first, second):
            bound = 1.0 / math.sqrt(linear.in_features)
            with torch.no_grad():
                linear.weight.copy_((torch.rand(linear.weight.shape, generator=generator) * 2 - 1) * bound)
                linear.bias.copy_((torch.rand(linear.bias.shape, generator=generator) * 2 - 1) * bound)
        return nn.Sequential(first, nn.Tanh(), second)

    def _logits(self, indices: Sequence[int], entries: Sequence[EntryStats]) -> Tensor:
        batch = torch.tensor([self._features(i, entries) for i in indices], dtype=torch.float32)
        return self.selector_mlp(batch).reshape(-1)

    @property
    def state(self) -> tuple[EntryStats, ...]:
        return self._state

    def published(self, entries: Sequence[EntryStats] | None = None) -> tuple[int, ...]:
        current = self._state if entries is None else entries
        return tuple((e.bank_idx for e in current if e.published))

    def round_kind(self, round_id: int) -> str:
        return self.schedule.kind(round_id)

    def suffix_learning_enabled(self, plan: RoundwisePlan) -> bool:
        return plan.round_kind != KIND_INITIAL

    def reference_round_expectation(self, plan: RoundwisePlan) -> dict[str, Any]:
        self._require_plan(plan)
        fingerprints = [self.bank.entries[i].runtime_prefix_fingerprint for i in plan.selected_bank_indices]
        return {
            "schema": "RoundReferenceExpectationV1",
            "round_id": plan.round_id,
            "round_kind": plan.round_kind,
            "requirement": "all_new" if plan.is_exploration else "all_published",
            "prefix_fingerprints": sorted(fingerprints),
        }

    def _sample_masked(
        self, eligible: Sequence[int], entries: Sequence[EntryStats], count: int
    ) -> tuple[list[int], list[StepTrace], float]:
        available = list(eligible)
        if len(available) < count:
            raise ValueError("masked reuse sampling requires >= L published prefixes")
        with torch.no_grad():
            logits = dict(zip(eligible, self._logits(tuple(eligible), entries).tolist(), strict=True))
        selected: list[int] = []
        steps: list[StepTrace] = []
        joint = 0.0
        for _ in range(count):
            probabilities = _softmax([logits[i] for i in available])
            position = int(torch.multinomial(torch.tensor(probabilities), 1, generator=self._rng).item())
            frozen = tuple(available)
            chosen = available.pop(position)
            joint += math.log(max(probabilities[position], 1e-300))
            steps.append(StepTrace(frozen, chosen, probabilities[position]))
            selected.append(chosen)
        return (selected, steps, joint)

    def _uniform(self, count: int) -> int:
        return int(torch.randint(count, (1,), generator=self._rng).item())

    def _neighbours(self, anchor: int, excluded: set[int]) -> list[tuple[int, str]]:
        op, width, heads, act = self._meta[anchor]
        result: list[tuple[int, str]] = []
        for a in FULL_ACTIVATIONS:
            if a != act:
                result.append((self._index_by_meta[op, width, heads, a], "activation"))
        for w in FULL_WIDTHS:
            if w != width:
                result.append((self._index_by_meta[op, w, heads, act], "width"))
        if op == "gat":
            for h in FULL_HEADS:
                if h != heads:
                    result.append((self._index_by_meta[op, width, h, act], "heads"))
        return [(i, axis) for i, axis in result if i not in excluded]

    def _supplement(self, round_id: int, entries: Sequence[EntryStats]) -> tuple[list[int], list[dict[str, Any]]]:
        L = self.active_prefix_count
        excluded = {e.bank_idx for e in entries if e.published}
        chosen: list[int] = []
        sources: list[dict[str, Any]] = []
        anchors = [e.bank_idx for e in entries if e.published and e.reuse_rounds > 0]
        with torch.no_grad():
            scores = dict(zip(anchors, self._logits(tuple(anchors), entries).tolist(), strict=True)) if anchors else {}
        by_op = {
            op: sorted((i for i in anchors if self._meta[i][0] == op), key=lambda i: (-scores[i], i))
            for op in OPERATORS
        }
        used_anchor: set[int] = set()
        target_local = self.schedule.local_per_supplement
        op_cursor = 0
        idle = 0
        while len(chosen) < target_local and idle < len(OPERATORS):
            op = OPERATORS[op_cursor % len(OPERATORS)]
            op_cursor += 1
            picked = False
            for anchor in by_op[op]:
                if anchor in used_anchor:
                    continue
                neighbours = self._neighbours(anchor, excluded | set(chosen))
                if not neighbours:
                    continue
                pos = self._uniform(len(neighbours))
                index, axis = neighbours[pos]
                used_anchor.add(anchor)
                chosen.append(index)
                sources.append(
                    {
                        "source": "local",
                        "bank_idx": index,
                        "anchor": anchor,
                        "anchor_selector_score": scores[anchor],
                        "changed_axis": axis,
                        "neighbour_count": len(neighbours),
                        "probability": 1.0 / len(neighbours),
                    }
                )
                picked = True
                break
            idle = 0 if picked else idle + 1
        fallback_left = target_local - len(chosen)
        while len(chosen) < L:
            taken = excluded | set(chosen)
            ops = [op for op in OPERATORS if any((m[0] == op and i not in taken for i, m in enumerate(self._meta)))]
            if not ops:
                raise ValueError("global exploration found no unpublished legal prefix")
            op = ops[self._uniform(len(ops))]
            pool = [i for i, m in enumerate(self._meta) if m[0] == op and i not in taken]
            index = pool[self._uniform(len(pool))]
            chosen.append(index)
            item = {
                "source": "global",
                "bank_idx": index,
                "operator_probability": 1.0 / len(ops),
                "slot_probability": 1.0 / len(pool),
                "operators_available": ops,
            }
            if fallback_left > 0:
                item.update(source="global_fallback", fallback_reason="insufficient_local_anchor_or_neighbour")
                fallback_left -= 1
            sources.append(item)
        return (chosen, sources)

    def plan_round(self, round_id: int) -> RoundwisePlan:
        if round_id != self._next_round:
            raise ValueError(f"round {round_id} cannot be planned before cursor {self._next_round}")
        if any((r not in self._committed_rounds for r in self._plans)):
            raise ValueError("the roundwise policy plans strictly one round ahead of the commit boundary")
        kind = self.schedule.kind(round_id)
        entries = self._state
        self._pre_states[round_id] = entries
        self._pre_rng[round_id] = self._rng.get_state().clone()
        L = self.active_prefix_count
        steps: tuple[StepTrace, ...] = ()
        joint: float | None = None
        if kind == KIND_INITIAL:
            selected = list(self.initial_plan["round_bank_indices"][round_id])
            group = self.initial_plan["group_execution_order"][round_id]
            sources = [{"source": "initial", "bank_idx": i, "cost_group": group} for i in selected]
        elif kind == KIND_SUPPLEMENT:
            selected, sources = self._supplement(round_id, entries)
        else:
            sampled, trace, joint = self._sample_masked(self.published(entries), entries, L)
            selected, steps = (sampled, tuple(trace))
            sources = [{"source": "reuse_masked_sample", "bank_idx": i} for i in selected]
        if len(set(selected)) != L:
            raise AssertionError("roundwise plan must select L distinct prefixes")
        published = set(self.published(entries))
        if kind in EXPLORE_KINDS and published & set(selected):
            raise AssertionError("exploration round selected an already-published prefix")
        if kind == KIND_REUSE and (not set(selected) <= published):
            raise AssertionError("reuse round selected an unpublished prefix")
        budget = (
            self.round_proposal_budget
            if self.schedule.proposal_budgets is None
            else self.schedule.proposal_budgets[round_id]
        )
        counts = tuple((budget // L for _ in selected))
        payload = {
            "schema_version": POLICY_SCHEMA_VERSION,
            "round_id": round_id,
            "round_kind": kind,
            "policy_version": self._policy_version,
            "selected_bank_indices": list(selected),
            "counts": list(counts),
            "steps": [s.to_dict() for s in steps],
            "joint_log_prob": joint,
            "sources": sources,
        }
        plan = RoundwisePlan(
            schema_version=POLICY_SCHEMA_VERSION,
            round_id=round_id,
            round_kind=kind,
            policy_version=self._policy_version,
            selection_mode=SELECTION_MODE,
            active_prefix_count=L,
            selected_bank_indices=tuple(selected),
            counts=counts,
            steps=steps,
            joint_log_prob=joint,
            sources=tuple(sources),
            eligible_digest=_digest({"round_id": round_id, "published": sorted(published)}),
            logical_action_digest=_digest(payload),
            bank_id=self.bank_id,
            policy_seed=self.policy_seed,
        )
        self._plans[round_id] = plan
        self._next_round += 1
        return plan

    select_round = plan_round

    def _require_plan(self, plan: RoundwisePlan) -> RoundwisePlan:
        stored = self._plans.get(plan.round_id)
        if stored is None or stored != plan:
            raise ValueError("roundwise plan was not produced by this policy or was altered")
        return stored

    def verify_recorded_plan(self, plan: RoundwisePlan) -> None:
        self._require_plan(plan)

    def abort_plan(self, plan: RoundwisePlan) -> None:
        self._require_plan(plan)
        if plan.round_id in self._committed_rounds:
            raise ValueError("cannot abort a committed round")
        self._plans.pop(plan.round_id)
        self._pre_states.pop(plan.round_id, None)
        rng = self._pre_rng.pop(plan.round_id, None)
        if rng is not None:
            self._rng.set_state(rng.clone())
        self._next_round = plan.round_id

    def _commit_selection(self, plan: RoundwisePlan) -> None:
        entries = [replace(e, rounds_since_selected=e.rounds_since_selected + 1) for e in self._state]
        for pos, index in enumerate(plan.selected_bank_indices):
            e = entries[index]
            entries[index] = replace(
                e,
                published=True,
                published_round=e.published_round if e.published else plan.round_id,
                selected_rounds=e.selected_rounds + 1,
                reuse_rounds=e.reuse_rounds + int(plan.round_kind == KIND_REUSE),
                completed_candidates=e.completed_candidates + int(plan.counts[pos]),
                rounds_since_selected=0,
            )
        self._state = tuple(entries)
        self._committed_rounds.add(plan.round_id)

    def _joint_log_prob(self, plan: RoundwisePlan) -> Tensor:
        pre = self._pre_states.get(plan.round_id)
        if pre is None:
            raise ValueError("frozen pre-state unavailable for the selector update")
        if plan.policy_version != self._policy_version:
            raise ValueError("plan predates a selector update")
        involved = sorted({i for s in plan.steps for i in s.eligible})
        logits = dict(zip(involved, self._logits(tuple(involved), pre), strict=True))
        terms = []
        for step in plan.steps:
            log_probs = torch.log_softmax(torch.stack([logits[i] for i in step.eligible]), dim=0)
            value = log_probs[step.eligible.index(step.action)]
            if not math.isclose(float(value.detach()), math.log(max(step.probability, 1e-300)), abs_tol=1e-05):
                raise ValueError("masked reuse probability differs from the frozen plan")
            terms.append(value)
        joint = torch.stack(terms).sum()
        if plan.joint_log_prob is None or not math.isclose(float(joint.detach()), plan.joint_log_prob, abs_tol=0.0001):
            raise ValueError("masked joint log-probability differs from the frozen plan")
        return joint

    def selector_step_eligible(self, plan: RoundwisePlan) -> bool:
        return plan.round_kind == KIND_REUSE

    def prepare_typed_feedback(self, plan: RoundwisePlan, rewards: Any) -> dict[str, Any]:
        stored = self._require_plan(plan)
        if plan.round_id in self._committed_rounds:
            raise ValueError("round already committed")
        loss = None
        selector_skip_reason: str | None = None
        without_success = getattr(rewards, "prefix_without_success", None) or {}
        if self.selector_step_eligible(stored) and without_success:
            blocked = sorted((int(index) for index in without_success if int(index) in stored.selected_bank_indices))
            if blocked:
                selector_skip_reason = "selected_prefix_without_success_feedback"
                self._pending_selector_skips[plan.round_id] = {
                    "reason": selector_skip_reason,
                    "prefixes_without_success": blocked,
                }
        if self.selector_step_eligible(stored) and selector_skip_reason is None:
            adv = [float(rewards.prefix_advantages[i]) for i in stored.selected_bank_indices]
            if any((not math.isfinite(v) for v in adv)):
                raise ValueError("prefix advantages must be finite")
            loss = float((-(sum(adv) / len(adv)) * self._joint_log_prob(stored)).detach())
        return {
            "schema": TYPED_FEEDBACK_TOKEN_SCHEMA,
            "plan": stored,
            "rewards": rewards,
            "selector_step": self.selector_step_eligible(stored) and selector_skip_reason is None,
            "selector_loss": loss,
            "selector_skip_reason": selector_skip_reason,
        }

    def _write_history(self, plan: RoundwisePlan, rewards: Any) -> None:
        entries = list(self._state)
        for pos, index in enumerate(plan.selected_bank_indices):
            e = entries[index]
            raw = [float(v) for v in rewards.prefix_candidate_rewards.get(index, ())]
            planned = int(plan.counts[pos])
            if raw:
                mean = sum(raw) / len(raw)
                std = math.sqrt(sum(((v - mean) ** 2 for v in raw)) / len(raw))
            else:
                mean, std = (e.reward_mean, e.reward_std)
            entries[index] = replace(
                e,
                completed_candidates=max(0, e.completed_candidates + len(raw) - planned),
                reward_mean=mean,
                reward_std=std,
                failure_rate=int(rewards.prefix_failure_counts.get(index, 0)) / max(1, planned),
            )
        self._state = tuple(entries)

    def apply_prepared_typed_feedback(
        self, token: Mapping[str, Any], *, optimizer_already_stepped: bool = False
    ) -> dict[str, Any]:
        if dict(token).get("schema") != TYPED_FEEDBACK_TOKEN_SCHEMA:
            raise ValueError("unknown roundwise typed-feedback token")
        plan = self._require_plan(token["plan"])
        rewards = token["rewards"]
        selector_skip_reason = token.get("selector_skip_reason")
        if bool(token["selector_step"]) != self.selector_step_eligible(plan):
            if not (selector_skip_reason is not None and (not token["selector_step"])):
                raise ValueError("selector-step eligibility changed between prepare and apply")
        if (
            selector_skip_reason is not None
            and self._pending_selector_skips.get(plan.round_id, {}).get("reason") != selector_skip_reason
        ):
            raise ValueError("selector skip reason was not prepared by this policy")
        params = tuple(self.selector_mlp.parameters())
        saved = [p.detach().clone() for p in params]
        saved_opt = copy.deepcopy(self.optimizer.state_dict())
        saved_state = self._state
        loss_value = None
        try:
            if token["selector_step"]:
                adv = [float(rewards.prefix_advantages[i]) for i in plan.selected_bank_indices]
                loss = -torch.tensor(sum(adv) / len(adv)).detach() * self._joint_log_prob(plan)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.selector_mlp.parameters(), POLICY_MAX_GRAD_NORM)
                self.optimizer.step()
                self._updated_rounds.add(plan.round_id)
                self._policy_version += 1
                loss_value = float(loss.detach())
            self._commit_selection(plan)
            self._write_history(plan, rewards)
            self.prefix_baseline = float(rewards.prefix_baseline_after)
            self.suffix_baseline = float(rewards.suffix_baseline_after)
        except Exception:
            with torch.no_grad():
                for p, s in zip(params, saved, strict=True):
                    p.copy_(s)
            self.optimizer.load_state_dict(saved_opt)
            self._state = saved_state
            self._committed_rounds.discard(plan.round_id)
            self._updated_rounds.discard(plan.round_id)
            raise
        self._pre_states.pop(plan.round_id, None)
        self._pre_rng.pop(plan.round_id, None)
        skip_record = self._pending_selector_skips.pop(plan.round_id, None)
        self._round_log.append(
            {
                "round_id": plan.round_id,
                "round_human": plan.round_id + 1,
                "round_kind": plan.round_kind,
                "selected_bank_indices": list(plan.selected_bank_indices),
                "selected_keys": [self.bank.entries[i].stable_key for i in plan.selected_bank_indices],
                "sources": [dict(s) for s in plan.sources],
                "new_prefixes": len(plan.selected_bank_indices) if plan.is_exploration else 0,
                "reused_prefixes": 0 if plan.is_exploration else len(plan.selected_bank_indices),
                "selector_step": bool(token["selector_step"]),
                "suffix_learning_enabled": self.suffix_learning_enabled(plan),
                "published_after": len(self.published()),
                **({"selector_skip": dict(skip_record)} if skip_record is not None else {}),
            }
        )
        return {
            "schema": "RoundwiseTypedFeedbackResultV1",
            "round_id": plan.round_id,
            "selector_step": bool(token["selector_step"]),
            "selector_loss": loss_value,
            "selector_skip_reason": selector_skip_reason,
            "global_step": bool(token["selector_step"] or optimizer_already_stepped),
            "policy_version": self._policy_version,
        }

    def commit_typed_feedback(self, plan: RoundwisePlan, rewards: Any, *, suffix_step: bool = False) -> dict[str, Any]:
        return self.apply_prepared_typed_feedback(
            self.prepare_typed_feedback(plan, rewards), optimizer_already_stepped=suffix_step
        )

    @staticmethod
    def _binding_payload(binding: Mapping[str, Any]) -> tuple[str, str, str]:
        return (
            str(binding["prefix_identity"]),
            str(binding["reference_identity_digest"]),
            str(binding["canonical_warm_state_digest"]),
        )

    def prepare_reference_commit(
        self, plan: RoundwisePlan, records: Sequence[Mapping[str, Any]]
    ) -> PreparedReferenceCommit:
        stored = self._require_plan(plan)
        by_fp: dict[str, dict[str, Any]] = {}
        for position, raw in enumerate(records):
            record = dict(raw)
            fp = str(record.get("prefix_identity", ""))
            if not fp:
                raise ValueError(f"reference record {position} lacks a prefix identity")
            if fp in by_fp:
                raise ValueError(f"reference record vector repeats prefix identity {fp}")
            for key in ("reference_identity_digest", "canonical_warm_state_digest", "materialization_delta"):
                if key not in record:
                    raise ValueError(f"reference record for {fp} lacks {key}")
            delta = record["materialization_delta"]
            if isinstance(delta, bool) or not isinstance(delta, int):
                raise ValueError(f"reference record for {fp} has a non-integer materialization_delta")
            if not str(record["reference_identity_digest"]) or not str(record["canonical_warm_state_digest"]):
                raise ValueError(f"reference record for {fp} lacks an identity digest")
            by_fp[fp] = record
        selected = list(stored.selected_bank_indices)
        selected_fps = {self.bank.entries[index].runtime_prefix_fingerprint for index in selected}
        extra = sorted(set(by_fp) - selected_fps)
        if extra:
            raise ValueError(f"reference record {extra[0]} is outside the round plan")
        expected_delta = 1 if stored.is_exploration else 0
        bindings: list[tuple[int, str, str, str]] = []
        for index in selected:
            fp = self.bank.entries[index].runtime_prefix_fingerprint
            record = by_fp.get(fp)
            if record is None:
                raise ValueError(f"round reference vector lacks the record for slot {index}")
            if int(record["materialization_delta"]) != expected_delta:
                if stored.is_exploration:
                    raise ValueError("exploration round did not build every reference exactly once")
                raise ValueError("reuse round materialized a reference (must be 0)")
            binding = (index, fp, str(record["reference_identity_digest"]), str(record["canonical_warm_state_digest"]))
            previous = self._reference_bindings.get(index)
            if stored.is_exploration:
                if previous is not None:
                    raise ValueError("exploration round rebinds an existing reference")
            elif previous is None:
                raise ValueError(f"reuse round slot {index} has no recorded reference identity")
            elif self._binding_payload(previous) != binding[1:]:
                raise ValueError(f"reuse round reference identity drifted for slot {index}")
            bindings.append(binding)
        return PreparedReferenceCommit(
            schema=PREPARED_REFERENCE_COMMIT_SCHEMA,
            round_id=stored.round_id,
            round_kind=stored.round_kind,
            plan_logical_action_digest=stored.logical_action_digest,
            expected_delta=expected_delta,
            bindings=tuple(bindings),
        )

    def apply_prepared_reference_commit(self, pending: PreparedReferenceCommit) -> dict[str, Any]:
        if not isinstance(pending, PreparedReferenceCommit) or pending.schema != PREPARED_REFERENCE_COMMIT_SCHEMA:
            raise ValueError("unknown roundwise prepared reference commit")
        if pending.payload_digest() != pending.validation_digest:
            raise ValueError("prepared reference commit was altered after validation")
        plan = self._plans.get(pending.round_id)
        if plan is None or pending.round_id not in self._committed_rounds:
            raise ValueError("prepared reference commit applies only to a committed round")
        if plan.logical_action_digest != pending.plan_logical_action_digest or plan.round_kind != pending.round_kind:
            raise ValueError("prepared reference commit differs from the committed round plan")
        merged: dict[int, dict[str, str]] = dict(self._reference_bindings)
        for index, fp, reference_digest, warm_digest in pending.bindings:
            binding = {
                "prefix_identity": fp,
                "reference_identity_digest": reference_digest,
                "canonical_warm_state_digest": warm_digest,
            }
            previous = merged.get(index)
            if plan.is_exploration:
                if previous is not None:
                    raise ValueError("exploration round rebinds an existing reference")
            elif previous is None:
                raise ValueError(f"reuse round slot {index} has no recorded reference identity")
            elif previous != binding:
                raise ValueError(f"reuse round reference identity drifted for slot {index}")
            merged[index] = binding
        self._reference_bindings = merged
        return {
            "schema": REFERENCE_COMMIT_RECEIPT_SCHEMA,
            "round_id": pending.round_id,
            "round_kind": pending.round_kind,
            "expected_delta": pending.expected_delta,
            "bound_slots": [index for index, _fp, _ref, _warm in pending.bindings],
            "published_after": len(self.published()),
        }

    def bind_reference_identities(self, round_id: int, records: Sequence[Mapping[str, Any]]) -> None:
        plan = self._plans.get(round_id)
        if plan is None or round_id not in self._committed_rounds:
            raise ValueError("reference identities bind only to a committed round")
        self.apply_prepared_reference_commit(self.prepare_reference_commit(plan, records))

    def verify_reference_assets(self, registry: Any, arm_identity: str) -> None:
        for index in self.published():
            binding = self._reference_bindings.get(index)
            if binding is None:
                raise RuntimeError(f"published slot {index} has no recorded reference identity")
            try:
                materialized = registry.get(arm_identity, binding["prefix_identity"])
            except KeyError as exc:
                raise RuntimeError(f"published reference asset for slot {index} is missing") from exc
            if (
                materialized.receipt.reference_identity_digest != binding["reference_identity_digest"]
                or materialized.warm_state.snapshot_digest != binding["canonical_warm_state_digest"]
            ):
                raise RuntimeError(f"published reference asset for slot {index} conflicts with its identity")

    def snapshot_hierarchical_state(self) -> dict[str, Any]:
        return {
            "schema": SNAPSHOT_SCHEMA,
            "rng_state": self._rng.get_state().clone(),
            "state": [e.to_dict() for e in self._state],
            "policy_version": self._policy_version,
            "next_round": self._next_round,
            "committed_rounds": sorted(self._committed_rounds),
            "updated_rounds": sorted(self._updated_rounds),
            "plans": copy.deepcopy(self._plans),
            "pre_states": copy.deepcopy(self._pre_states),
            "pre_rng": {k: v.clone() for k, v in self._pre_rng.items()},
            "selector": copy.deepcopy(self.selector_mlp.state_dict()),
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
            "prefix_baseline": self.prefix_baseline,
            "suffix_baseline": self.suffix_baseline,
            "reference_bindings": copy.deepcopy(self._reference_bindings),
            "round_log": copy.deepcopy(self._round_log),
            "pending_selector_skips": copy.deepcopy(self._pending_selector_skips),
        }

    def restore_hierarchical_state(self, snapshot: Mapping[str, Any]) -> None:
        if dict(snapshot).get("schema") != SNAPSHOT_SCHEMA:
            raise ValueError("unknown roundwise policy snapshot")
        self._rng.set_state(snapshot["rng_state"].clone())
        self._state = tuple((EntryStats.from_dict(e) for e in snapshot["state"]))
        self._policy_version = int(snapshot["policy_version"])
        self._next_round = int(snapshot["next_round"])
        self._committed_rounds = set(snapshot["committed_rounds"])
        self._updated_rounds = set(snapshot["updated_rounds"])
        self._plans = copy.deepcopy(snapshot["plans"])
        self._pre_states = copy.deepcopy(snapshot["pre_states"])
        self._pre_rng = {int(k): v.clone() for k, v in snapshot["pre_rng"].items()}
        self.selector_mlp.load_state_dict(copy.deepcopy(snapshot["selector"]))
        self.optimizer.load_state_dict(copy.deepcopy(snapshot["optimizer"]))
        self.prefix_baseline = float(snapshot["prefix_baseline"])
        self.suffix_baseline = float(snapshot["suffix_baseline"])
        self._reference_bindings = copy.deepcopy(snapshot["reference_bindings"])
        self._round_log = copy.deepcopy(snapshot["round_log"])
        self._pending_selector_skips = copy.deepcopy(snapshot.get("pending_selector_skips", {}))

    def checkpoint(self) -> dict[str, Any]:
        if any((r not in self._committed_rounds for r in self._plans)):
            raise RuntimeError("roundwise checkpoint requires a committed round boundary")
        return {
            "schema": CHECKPOINT_SCHEMA,
            "identity": self.logical_identity,
            "snapshot": self.snapshot_hierarchical_state(),
        }

    @classmethod
    def from_checkpoint(cls, payload: Mapping[str, Any], bank: Any, **kwargs: Any) -> RoundwisePrefixPolicy:
        if dict(payload).get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError("unknown roundwise checkpoint")
        policy = cls(bank, **kwargs)
        if policy.logical_identity != payload["identity"]:
            raise ValueError("roundwise checkpoint identity differs from the configured policy/bank")
        policy.restore_hierarchical_state(payload["snapshot"])
        return policy

    @property
    def logical_identity(self) -> dict[str, Any]:
        return {
            "schema": "RoundwisePrefixPolicyLogicalIdentityV1",
            "schema_version": POLICY_SCHEMA_VERSION,
            "selection_mode": SELECTION_MODE,
            "bank_id": self.bank_id,
            "bank_source": str(getattr(self.bank, "source", "")),
            "domain_size": len(self._meta),
            "policy_seed": self.policy_seed,
            "search_seed": self.search_seed,
            "active_prefix_count_mode": ACTIVE_PREFIX_COUNT_MODE,
            "active_prefix_count": self.active_prefix_count,
            "round_proposal_budget": self.round_proposal_budget,
            "schedule": self.schedule.to_dict(),
            "initial_plan_digest": _digest(self.initial_plan),
            "strategy_identity_digest": None if self.strategy_identity is None else _digest(self.strategy_identity),
            **(
                {"numerical_failure_protocol": self.numerical_failure_protocol}
                if self.numerical_failure_protocol
                else {}
            ),
        }

    def round_report(self) -> dict[str, Any]:
        return {
            "schema": "RoundwisePolicyReportV1",
            "schedule": self.schedule.table(),
            "expected_counts": self.schedule.expected_counts(),
            "initial_plan": self.initial_plan,
            "rounds": copy.deepcopy(self._round_log),
            "published_count": len(self.published()),
            "published_keys": [self.bank.entries[i].stable_key for i in self.published()],
            "selector_updates": sorted(self._updated_rounds),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.logical_identity,
            "entries": [e.to_dict() for e in self._state],
            "next_round": self._next_round,
            "committed_rounds": sorted(self._committed_rounds),
            "updated_rounds": sorted(self._updated_rounds),
            "policy_version": self._policy_version,
        }


def group_order_for_seed(seed: int) -> tuple[int, ...]:
    return initial_group_order(seed)


__all__ = [
    "KIND_INITIAL",
    "KIND_REUSE",
    "KIND_SUPPLEMENT",
    "RoundSchedule",
    "RoundwisePlan",
    "PreparedReferenceCommit",
    "RoundwisePrefixPolicy",
]
