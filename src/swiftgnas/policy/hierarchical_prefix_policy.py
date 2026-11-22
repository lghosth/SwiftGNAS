from __future__ import annotations
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any
import torch
from torch import Tensor, nn

POLICY_SCHEMA_VERSION = 1
POLICY_SCHEMA_VERSION_V2 = 2
POLICY_SCHEMA_VERSION_V3 = 3
FEATURE_SCHEMA_VERSION = 1
POLICY_HIDDEN_WIDTH = 32
POLICY_LEARNING_RATE = 0.0003
POLICY_MAX_GRAD_NORM = 5.0
CANDIDATES_PER_GPU = 5
MIN_PREFIX_COUNT = 3
MAX_PREFIX_COUNT = 7
EXPLORATION_QUOTA = 0.25
MAX_FORCED_ROUND_GAP = 2
CONTROL_S2 = "s2_v1"
CONTROL_R = "control_r"
CONTROL_S = "control_s"
POLICY_CONTROLS = frozenset({CONTROL_S2, CONTROL_R, CONTROL_S})
ACTIVE_PREFIX_COUNT_FIXED_GPU = "fixed_gpu"
ACTIVE_PREFIX_COUNT_FIXED_LOGICAL_V2 = "fixed_logical_v2"
ACTIVE_PREFIX_COUNT_MODES = frozenset({ACTIVE_PREFIX_COUNT_FIXED_GPU, ACTIVE_PREFIX_COUNT_FIXED_LOGICAL_V2})
ENTRY_NUMERIC_FEATURES = (
    "prefix_node_count",
    "compute_depth",
    "boundary_count",
    "selected_rounds",
    "completed_candidates",
    "rounds_since_selected",
    "reward_mean",
    "reward_std",
    "recent_improvement",
    "survivor_yield",
    "failure_rate",
    "duplicate_invalid_rate",
    "uncertainty",
    "unvisited",
    "entry_visits",
    "family_coverage_deficit",
)
GLOBAL_NUMERIC_FEATURES = (
    "round_fraction_remaining",
    "proposal_fraction_remaining",
    "archive_best",
    "no_improvement_rounds",
    "policy_entropy",
    "entry_coverage",
    "family_coverage",
    "round_capacity",
)
COUNT_FEATURES = frozenset(
    {
        "prefix_node_count",
        "compute_depth",
        "boundary_count",
        "selected_rounds",
        "completed_candidates",
        "rounds_since_selected",
        "no_improvement_rounds",
        "round_capacity",
        "entry_visits",
    }
)
DEFAULT_COUNT_BOUNDS: Mapping[str, float] = MappingProxyType(
    {
        "prefix_node_count": 64.0,
        "compute_depth": 16.0,
        "boundary_count": 64.0,
        "selected_rounds": 1024.0,
        "completed_candidates": 10000.0,
        "rounds_since_selected": 1024.0,
        "no_improvement_rounds": 1024.0,
        "round_capacity": 4096.0,
        "entry_visits": 4096.0,
    }
)
_PROHIBITED_KEY_PATTERNS = (
    re.compile("(^|[_\\-])q(?:[_\\-*]|$)"),
    re.compile("q[_\\-]?star"),
    re.compile("(^|[_\\-])test([_\\-]|$)"),
    re.compile("cost"),
    re.compile("gpu[_\\-]?seconds?"),
    re.compile("(?:^|[_\\-])(?:gpu|device)[_\\-]?(?:id|index|rank)(?:$|[_\\-])"),
    re.compile("(?:^|[_\\-])cuda[_\\-]?device(?:$|[_\\-])"),
    re.compile("cache"),
    re.compile("owner"),
    re.compile("worker"),
    re.compile("physical[_\\-]?gpu"),
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _freeze_mapping(value: Mapping[str, Any]) -> MappingProxyType:
    return MappingProxyType(dict(value))


def _is_prohibited_key(key: str) -> bool:
    normalized = key.lower().replace(" ", "_")
    return any((pattern.search(normalized) for pattern in _PROHIBITED_KEY_PATTERNS))


def _validate_no_prohibited_nested(value: Any, *, scope: str) -> None:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{scope} serialized mapping keys must be strings, got {key!r}")
            if _is_prohibited_key(key):
                raise ValueError(f"prohibited policy-visible feature name {key!r} in {scope}")
            _validate_no_prohibited_nested(nested, scope=scope)
        return
    if isinstance(value, Sequence) and (not isinstance(value, (str, bytes, bytearray))):
        for nested in value:
            _validate_no_prohibited_nested(nested, scope=scope)


def _validate_visible_keys(value: Mapping[str, Any], allowed: set[str], *, scope: str) -> None:
    for key in value:
        if not isinstance(key, str):
            raise ValueError(f"{scope} feature names must be strings, got {key!r}")
        if _is_prohibited_key(key):
            raise ValueError(f"prohibited policy-visible feature name {key!r} in {scope}")
        if key not in allowed:
            raise ValueError(f"unknown policy-visible feature name {key!r} in {scope}")
    _validate_no_prohibited_nested(value, scope=scope)


def _validate_serialized_keys(value: Mapping[str, Any], allowed: set[str], *, scope: str) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{scope} must be a mapping")
    _validate_visible_keys(value, allowed, scope=scope)


@dataclass(frozen=True, slots=True)
class FeatureSchema:
    version: int
    operators: tuple[str, ...]
    families: tuple[str, ...]
    count_bounds: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "operators", tuple(self.operators))
        object.__setattr__(self, "families", tuple(self.families))
        object.__setattr__(self, "count_bounds", _freeze_mapping(self.count_bounds))
        if (
            isinstance(self.version, bool)
            or not isinstance(self.version, int)
            or self.version != FEATURE_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported feature schema version {self.version!r}")
        if any((not isinstance(item, str) or not item for item in self.operators)):
            raise ValueError("feature schema operators must be non-empty strings")
        if len(set(self.operators)) != len(self.operators):
            raise ValueError("feature schema operators must be unique non-empty names")
        if any((not isinstance(item, str) or not item for item in self.families)):
            raise ValueError("feature schema families must be non-empty strings")
        if len(set(self.families)) != len(self.families):
            raise ValueError("feature schema families must be unique non-empty names")
        prohibited_feature_names = [name for name in self.feature_names if _is_prohibited_key(name)]
        if prohibited_feature_names:
            raise ValueError(f"feature schema contains prohibited feature names: {prohibited_feature_names}")
        _validate_no_prohibited_nested(self.to_dict(), scope="feature schema")
        _validate_visible_keys(self.count_bounds, set(COUNT_FEATURES), scope="feature count bounds")
        for name in COUNT_FEATURES:
            bound = self.count_bounds.get(name)
            if bound is None or float(bound) <= 0:
                raise ValueError(f"feature count {name!r} needs a positive registered normalization bound")

    @classmethod
    def for_bank(
        cls, operators: Sequence[str], families: Sequence[str], *, count_bounds: Mapping[str, float] | None = None
    ) -> FeatureSchema:
        bounds = dict(DEFAULT_COUNT_BOUNDS)
        if count_bounds:
            bounds.update({str(key): float(value) for key, value in count_bounds.items()})

        def unique(values: Sequence[str]) -> tuple[str, ...]:
            seen: set[str] = set()
            result: list[str] = []
            for value in values:
                if not isinstance(value, str) or not value:
                    raise ValueError("feature schema names must be non-empty strings")
                if value not in seen:
                    result.append(value)
                    seen.add(value)
            return tuple(result)

        return cls(
            version=FEATURE_SCHEMA_VERSION, operators=unique(operators), families=unique(families), count_bounds=bounds
        )

    @property
    def entry_feature_names(self) -> tuple[str, ...]:
        return (
            tuple((f"operator_id__{name}" for name in self.operators))
            + tuple((f"operator_family__{name}" for name in self.families))
            + ENTRY_NUMERIC_FEATURES
        )

    @property
    def global_feature_names(self) -> tuple[str, ...]:
        return GLOBAL_NUMERIC_FEATURES

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.entry_feature_names + self.global_feature_names

    @property
    def entry_input_size(self) -> int:
        return len(self.entry_feature_names)

    @property
    def global_input_size(self) -> int:
        return len(self.global_feature_names)

    @property
    def input_size(self) -> int:
        return self.entry_input_size + self.global_input_size

    def _entry_value(self, name: str, raw: Any) -> float:
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"feature {name!r} must be numeric, got {raw!r}") from exc
        if not math.isfinite(value):
            raise ValueError(f"feature {name!r} must be finite, got {raw!r}")
        if name in COUNT_FEATURES:
            bound = float(self.count_bounds[name])
            return min(max(value, 0.0), bound) / bound
        if name in {"survivor_yield", "failure_rate", "duplicate_invalid_rate", "entry_coverage", "family_coverage"}:
            return min(max(value, 0.0), 1.0)
        return value

    def build_entry_tensor(self, entry: Mapping[str, Any] | PrefixEntryState) -> Tensor:
        mapping = entry.to_feature_mapping() if isinstance(entry, PrefixEntryState) else dict(entry)
        allowed = {"operator", "family", "unvisited", "entry_visits", *ENTRY_NUMERIC_FEATURES}
        _validate_visible_keys(mapping, allowed, scope="entry")
        values: list[float] = []
        operator = mapping.get("operator")
        family = mapping.get("family")
        if operator is not None and operator not in self.operators:
            raise ValueError(f"unknown operator {operator!r} for feature schema")
        if family is not None and family not in self.families:
            raise ValueError(f"unknown family {family!r} for feature schema")
        if "unvisited" in mapping and bool(mapping["unvisited"]) != (int(mapping.get("selected_rounds", 0)) == 0):
            raise ValueError("serialized entry field 'unvisited' is inconsistent with selected_rounds")
        if "entry_visits" in mapping and int(mapping["entry_visits"]) != int(mapping.get("selected_rounds", 0)):
            raise ValueError("serialized entry field 'entry_visits' is inconsistent with selected_rounds")
        for name in self.operators:
            values.append(1.0 if operator == name else 0.0)
        for name in self.families:
            values.append(1.0 if family == name else 0.0)
        for name in ENTRY_NUMERIC_FEATURES:
            values.append(self._entry_value(name, mapping.get(name, 0.0)))
        return torch.tensor(values, dtype=torch.float32)

    def build_global_tensor(self, state: Mapping[str, Any] | GlobalPolicyState) -> Tensor:
        mapping = state.to_feature_mapping() if isinstance(state, GlobalPolicyState) else dict(state)
        _validate_visible_keys(mapping, set(GLOBAL_NUMERIC_FEATURES), scope="global")
        return torch.tensor(
            [self._entry_value(name, mapping.get(name, 0.0)) for name in GLOBAL_NUMERIC_FEATURES], dtype=torch.float32
        )

    def build_feature_tensor(
        self, entry: Mapping[str, Any] | PrefixEntryState, state: Mapping[str, Any] | GlobalPolicyState | None = None
    ) -> Tensor:
        entry_tensor = self.build_entry_tensor(entry)
        global_tensor = self.build_global_tensor(state or {})
        return torch.cat((entry_tensor, global_tensor))

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "operators": list(self.operators),
            "families": list(self.families),
            "count_bounds": dict(self.count_bounds),
            "entry_feature_names": list(self.entry_feature_names),
            "global_feature_names": list(self.global_feature_names),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> FeatureSchema:
        allowed = {"version", "operators", "families", "count_bounds", "entry_feature_names", "global_feature_names"}
        _validate_serialized_keys(payload, allowed, scope="feature schema")
        schema = cls(
            version=payload["version"],
            operators=tuple(payload.get("operators", ())),
            families=tuple(payload.get("families", ())),
            count_bounds=dict(payload.get("count_bounds", {})),
        )
        if "entry_feature_names" in payload and tuple(payload["entry_feature_names"]) != schema.entry_feature_names:
            raise ValueError("serialized feature schema entry_feature_names do not match the schema")
        if "global_feature_names" in payload and tuple(payload["global_feature_names"]) != schema.global_feature_names:
            raise ValueError("serialized feature schema global_feature_names do not match the schema")
        return schema


def build_feature_tensor(
    entry: Mapping[str, Any] | PrefixEntryState,
    state: Mapping[str, Any] | GlobalPolicyState | None = None,
    *,
    schema: FeatureSchema,
) -> Tensor:
    return schema.build_feature_tensor(entry, state)


@dataclass(frozen=True, slots=True)
class PrefixEntryState:
    bank_idx: int
    operator: str
    family: str
    prefix_node_count: int = 1
    compute_depth: int = 1
    boundary_count: int = 1
    selected_rounds: int = 0
    completed_candidates: int = 0
    rounds_since_selected: int = 0
    last_selected_round: int = -1
    reward_mean: float = 0.0
    reward_std: float = 0.0
    recent_improvement: float = 0.0
    survivor_yield: float = 0.0
    failure_rate: float = 0.0
    duplicate_invalid_rate: float = 0.0
    uncertainty: float = 1.0
    family_coverage_deficit: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.bank_idx, bool) or not isinstance(self.bank_idx, int) or self.bank_idx < 0:
            raise ValueError("bank_idx must be non-negative")
        if not isinstance(self.operator, str) or not self.operator:
            raise ValueError("entry operator must be a non-empty string")
        if not isinstance(self.family, str) or not self.family:
            raise ValueError("entry family must be a non-empty string")
        for name in (
            "prefix_node_count",
            "compute_depth",
            "boundary_count",
            "selected_rounds",
            "completed_candidates",
            "rounds_since_selected",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"entry {name} must be a non-negative integer")
        if self.prefix_node_count < 1 or self.compute_depth < 1 or self.boundary_count < 1:
            raise ValueError("entry structural counts must be positive")
        if isinstance(self.last_selected_round, bool) or not isinstance(self.last_selected_round, int):
            raise ValueError("last_selected_round must be an integer")
        if self.last_selected_round < -1:
            raise ValueError("last_selected_round must be >= -1")
        if self.selected_rounds == 0 and self.last_selected_round != -1:
            raise ValueError("unvisited entries must have last_selected_round=-1")
        if self.selected_rounds > 0 and self.last_selected_round < 0:
            raise ValueError("visited entries must have a non-negative last_selected_round")
        if self.selected_rounds == 0 and self.completed_candidates != 0:
            raise ValueError("unvisited entries cannot have completed candidates")
        for name in (
            "reward_mean",
            "reward_std",
            "recent_improvement",
            "survivor_yield",
            "failure_rate",
            "duplicate_invalid_rate",
            "uncertainty",
            "family_coverage_deficit",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"entry {name} must be finite")
        if self.reward_std < 0 or self.uncertainty < 0:
            raise ValueError("entry reward_std and uncertainty must be non-negative")
        for name in ("survivor_yield", "failure_rate", "duplicate_invalid_rate", "family_coverage_deficit"):
            value = float(getattr(self, name))
            if value < 0.0 or value > 1.0:
                raise ValueError(f"entry {name} must be in [0, 1]")

    @property
    def unvisited(self) -> bool:
        return self.selected_rounds == 0

    @property
    def entry_visits(self) -> int:
        return self.selected_rounds

    def to_feature_mapping(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "family": self.family,
            "prefix_node_count": self.prefix_node_count,
            "compute_depth": self.compute_depth,
            "boundary_count": self.boundary_count,
            "selected_rounds": self.selected_rounds,
            "completed_candidates": self.completed_candidates,
            "rounds_since_selected": self.rounds_since_selected,
            "reward_mean": self.reward_mean,
            "reward_std": self.reward_std,
            "recent_improvement": self.recent_improvement,
            "survivor_yield": self.survivor_yield,
            "failure_rate": self.failure_rate,
            "duplicate_invalid_rate": self.duplicate_invalid_rate,
            "uncertainty": self.uncertainty,
            "unvisited": self.unvisited,
            "entry_visits": self.entry_visits,
            "family_coverage_deficit": self.family_coverage_deficit,
        }

    def to_dict(self) -> dict[str, Any]:
        return self.to_feature_mapping() | {"bank_idx": self.bank_idx, "last_selected_round": self.last_selected_round}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PrefixEntryState:
        allowed = {
            "bank_idx",
            "operator",
            "family",
            "last_selected_round",
            "unvisited",
            "entry_visits",
            *ENTRY_NUMERIC_FEATURES,
        }
        _validate_visible_keys(payload, allowed, scope="entry state")
        values = dict(payload)
        selected_rounds = int(values.get("selected_rounds", 0))
        if "unvisited" in values and bool(values["unvisited"]) != (selected_rounds == 0):
            raise ValueError("serialized entry field 'unvisited' is inconsistent with selected_rounds")
        if "entry_visits" in values and int(values["entry_visits"]) != selected_rounds:
            raise ValueError("serialized entry field 'entry_visits' is inconsistent with selected_rounds")
        values.pop("unvisited", None)
        values.pop("entry_visits", None)
        return cls(**values)


@dataclass(frozen=True, slots=True)
class GlobalPolicyState:
    round_id: int = 0
    policy_version: int = 0
    round_fraction_remaining: float = 1.0
    proposal_fraction_remaining: float = 1.0
    archive_best: float = 0.0
    no_improvement_rounds: int = 0
    policy_entropy: float = 0.0
    entry_coverage: float = 0.0
    family_coverage: float = 0.0
    round_capacity: int = 0

    def __post_init__(self) -> None:
        for name in ("round_id", "policy_version", "no_improvement_rounds", "round_capacity"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"global policy counter {name} must be a non-negative integer")
        for name in (
            "round_fraction_remaining",
            "proposal_fraction_remaining",
            "archive_best",
            "policy_entropy",
            "entry_coverage",
            "family_coverage",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"global feature {name} must be finite")
        for name in (
            "round_fraction_remaining",
            "proposal_fraction_remaining",
            "archive_best",
            "entry_coverage",
            "family_coverage",
        ):
            value = float(getattr(self, name))
            if value < 0.0 or value > 1.0:
                raise ValueError(f"global feature {name} must be in [0, 1]")
        if self.policy_entropy < 0:
            raise ValueError("global feature policy_entropy must be non-negative")

    def to_feature_mapping(self) -> dict[str, Any]:
        return {
            "round_fraction_remaining": self.round_fraction_remaining,
            "proposal_fraction_remaining": self.proposal_fraction_remaining,
            "archive_best": self.archive_best,
            "no_improvement_rounds": self.no_improvement_rounds,
            "policy_entropy": self.policy_entropy,
            "entry_coverage": self.entry_coverage,
            "family_coverage": self.family_coverage,
            "round_capacity": self.round_capacity,
        }

    def to_dict(self) -> dict[str, Any]:
        return {"round_id": self.round_id, "policy_version": self.policy_version, **self.to_feature_mapping()}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> GlobalPolicyState:
        allowed = {"round_id", "policy_version", *GLOBAL_NUMERIC_FEATURES}
        _validate_serialized_keys(payload, allowed, scope="global state")
        return cls(**dict(payload))


@dataclass(frozen=True, slots=True)
class QuotaState:
    learned_slots: int = 0
    forced_slots: int = 0
    last_forced_round: int | None = None
    recent_forced_rounds: tuple[bool, ...] = ()
    quota_surplus: int = 0
    quota_debt: int = 0

    def __post_init__(self) -> None:
        for name in ("learned_slots", "forced_slots", "quota_surplus", "quota_debt"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"quota counter {name} must be a non-negative integer")
        if self.forced_slots > self.learned_slots:
            raise ValueError("quota forced_slots cannot exceed learned_slots")
        if self.last_forced_round is not None and (
            isinstance(self.last_forced_round, bool)
            or not isinstance(self.last_forced_round, int)
            or self.last_forced_round < 0
        ):
            raise ValueError("last_forced_round must be None or a non-negative integer")
        if any((not isinstance(item, bool) for item in self.recent_forced_rounds)):
            raise ValueError("recent_forced_rounds must contain booleans")
        object.__setattr__(self, "recent_forced_rounds", tuple(self.recent_forced_rounds))
        if len(self.recent_forced_rounds) > MAX_FORCED_ROUND_GAP:
            raise ValueError("recent_forced_rounds exceeds the frozen two-round window")
        if self.forced_slots == 0 and self.last_forced_round is not None:
            raise ValueError("last_forced_round must be None when no forced slot has committed")
        if self.forced_slots > 0 and self.last_forced_round is None:
            raise ValueError("last_forced_round is required after a forced slot commits")
        if any(self.recent_forced_rounds) and self.last_forced_round is None:
            raise ValueError("recent forced history requires last_forced_round")
        required = math.ceil(EXPLORATION_QUOTA * self.learned_slots)
        expected_surplus = max(0, self.forced_slots - required)
        expected_debt = max(0, required - self.forced_slots)
        if self.quota_surplus != expected_surplus or self.quota_debt != expected_debt:
            raise ValueError("quota surplus/debt do not match learned/forced slot counters")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> QuotaState:
        allowed = {
            "learned_slots",
            "forced_slots",
            "last_forced_round",
            "recent_forced_rounds",
            "quota_surplus",
            "quota_debt",
        }
        _validate_serialized_keys(payload, allowed, scope="quota state")
        return cls(
            learned_slots=payload.get("learned_slots", 0),
            forced_slots=payload.get("forced_slots", 0),
            last_forced_round=payload.get("last_forced_round"),
            recent_forced_rounds=tuple(payload.get("recent_forced_rounds", ())),
            quota_surplus=payload.get("quota_surplus", 0),
            quota_debt=payload.get("quota_debt", 0),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "learned_slots": self.learned_slots,
            "forced_slots": self.forced_slots,
            "last_forced_round": self.last_forced_round,
            "recent_forced_rounds": list(self.recent_forced_rounds),
            "quota_surplus": self.quota_surplus,
            "quota_debt": self.quota_debt,
        }


@dataclass(frozen=True, slots=True)
class PrefixPolicyState:
    version: int
    entries: tuple[PrefixEntryState, ...]
    global_state: GlobalPolicyState
    quota: QuotaState = QuotaState()
    warmup_complete: bool = False

    def __post_init__(self) -> None:
        if (
            isinstance(self.version, bool)
            or not isinstance(self.version, int)
            or self.version not in {POLICY_SCHEMA_VERSION, POLICY_SCHEMA_VERSION_V2, POLICY_SCHEMA_VERSION_V3}
        ):
            raise ValueError(f"unsupported policy state version {self.version!r}")
        object.__setattr__(self, "entries", tuple(self.entries))
        if not self.entries:
            raise ValueError("policy state requires at least one bank entry")
        if any((not isinstance(entry, PrefixEntryState) for entry in self.entries)):
            raise ValueError("policy state entries must be PrefixEntryState values")
        if not isinstance(self.global_state, GlobalPolicyState) or not isinstance(self.quota, QuotaState):
            raise ValueError("policy state requires typed global and quota state")
        if not isinstance(self.warmup_complete, bool):
            raise ValueError("warmup_complete must be a boolean")
        if tuple((entry.bank_idx for entry in self.entries)) != tuple(range(len(self.entries))):
            raise ValueError("policy state entries must have contiguous bank_idx order")
        expected_warmup = all((entry.selected_rounds > 0 for entry in self.entries))
        if self.warmup_complete != expected_warmup:
            raise ValueError("warmup_complete is inconsistent with committed entry visits")
        covered_entries = sum((entry.selected_rounds > 0 for entry in self.entries))
        families = {entry.family for entry in self.entries}
        covered_families = {entry.family for entry in self.entries if entry.selected_rounds > 0}
        expected_entry_coverage = covered_entries / len(self.entries)
        expected_family_coverage = len(covered_families) / len(families)
        if not math.isclose(self.global_state.entry_coverage, expected_entry_coverage, abs_tol=1e-12):
            raise ValueError("global entry_coverage is inconsistent with committed entry visits")
        if not math.isclose(self.global_state.family_coverage, expected_family_coverage, abs_tol=1e-12):
            raise ValueError("global family_coverage is inconsistent with committed family visits")
        if any((entry.last_selected_round > self.global_state.round_id for entry in self.entries)):
            raise ValueError("entry last_selected_round cannot exceed global round_id")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "entries": [entry.to_dict() for entry in self.entries],
            "global_state": self.global_state.to_dict(),
            "quota": self.quota.to_dict(),
            "warmup_complete": self.warmup_complete,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PrefixPolicyState:
        allowed = {"version", "entries", "global_state", "quota", "warmup_complete"}
        _validate_serialized_keys(payload, allowed, scope="policy state")
        return cls(
            version=payload["version"],
            entries=tuple((PrefixEntryState.from_dict(item) for item in payload.get("entries", ()))),
            global_state=GlobalPolicyState.from_dict(payload.get("global_state", {})),
            quota=QuotaState.from_dict(payload.get("quota", {})),
            warmup_complete=payload.get("warmup_complete", False),
        )


@dataclass(frozen=True, slots=True)
class RotationState:
    offset: int
    order: tuple[int, ...]
    tie_break_digest: str

    def __post_init__(self) -> None:
        if isinstance(self.offset, bool) or not isinstance(self.offset, int) or self.offset < 0:
            raise ValueError("rotation offset must be a non-negative integer")
        if not isinstance(self.tie_break_digest, str) or not self.tie_break_digest:
            raise ValueError("rotation state needs a non-negative offset and digest")
        if any((isinstance(index, bool) or not isinstance(index, int) for index in self.order)):
            raise ValueError("rotation order indices must be integers")
        object.__setattr__(self, "order", tuple(self.order))
        if len(set(self.order)) != len(self.order) or any((index < 0 for index in self.order)):
            raise ValueError("rotation order must contain unique non-negative indices")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RotationState:
        _validate_serialized_keys(payload, {"offset", "order", "tie_break_digest"}, scope="rotation state")
        return cls(
            offset=payload["offset"], order=tuple(payload["order"]), tie_break_digest=payload["tie_break_digest"]
        )

    def to_dict(self) -> dict[str, Any]:
        return {"offset": self.offset, "order": list(self.order), "tie_break_digest": self.tie_break_digest}


_STRATEGY_IDENTITY_KEYS = {
    "schema",
    "preset_id",
    "preset_digest",
    "effective_strategy_digest",
    "selector_mode",
    "prior_id",
    "selection_id",
    "residual_max_abs",
    "residual_global_l2",
    "budget_mode",
    "base_id",
    "projection_id",
    "overlay_max_abs_delta",
    "overlay_redistribution_l1",
    "overlay_round_change_l1",
    "suffix_mode",
    "per_prefix_floor",
}
_STRATEGY_IDENTITY_V2_KEYS = _STRATEGY_IDENTITY_KEYS - {"preset_id", "preset_digest"} | {
    "logical_preset_id",
    "logical_preset_digest",
}


def _validated_strategy_identity(value: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    payload = dict(value)
    schema = payload.get("schema")
    if schema == "PrefixControlStrategyIdentityV1":
        expected_keys = _STRATEGY_IDENTITY_KEYS
        identity_names = ("preset_id", "preset_digest", "effective_strategy_digest", "prior_id", "selection_id")
    elif schema == "PrefixControlStrategyIdentityV2":
        expected_keys = _STRATEGY_IDENTITY_V2_KEYS
        identity_names = (
            "logical_preset_id",
            "logical_preset_digest",
            "effective_strategy_digest",
            "prior_id",
            "selection_id",
        )
    else:
        raise ValueError("unsupported v3 strategy identity schema")
    if set(payload) != expected_keys:
        raise ValueError("v3 strategy identity is incomplete or contains unknown fields")
    for name in identity_names:
        if not isinstance(payload[name], str) or not payload[name]:
            raise ValueError(f"v3 strategy identity {name} must be a non-empty string")
    if payload["selector_mode"] not in {"fixed_only_v1", "adaptive_full_v1"}:
        raise ValueError("unsupported v3 selector mode")
    if payload["budget_mode"] not in {"fixed_only_v1", "bounded_overlay_v1"}:
        raise ValueError("unsupported v3 budget mode")
    if payload["base_id"] != "balanced_rotation_base_v1":
        raise ValueError("unsupported v3 budget base")
    if payload["projection_id"] != "bounded_overlay_projection_v1":
        raise ValueError("unsupported v3 budget projection")
    if payload["suffix_mode"] != "online_v1":
        raise ValueError("v3 prefix control requires online suffix RL")
    for name in ("residual_max_abs", "residual_global_l2"):
        raw = payload[name]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or (not math.isfinite(float(raw))) or (raw < 0):
            raise ValueError(f"v3 strategy identity {name} must be finite and non-negative")
        payload[name] = float(raw)
    for name in ("overlay_max_abs_delta", "overlay_redistribution_l1", "overlay_round_change_l1", "per_prefix_floor"):
        raw = payload[name]
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise ValueError(f"v3 strategy identity {name} must be a non-negative integer")
    if payload["per_prefix_floor"] < 1:
        raise ValueError("v3 per-prefix floor must be positive")
    if payload["overlay_redistribution_l1"] % 2 or payload["overlay_round_change_l1"] % 2:
        raise ValueError("v3 overlay L1 bounds must be even")
    if payload["overlay_round_change_l1"] < payload["overlay_redistribution_l1"]:
        raise ValueError("v3 overlay round-change bound must cover redistribution bound")
    if payload["selector_mode"] == "fixed_only_v1" and (
        payload["residual_max_abs"] != 0.0 or payload["residual_global_l2"] != 0.0
    ):
        raise ValueError("fixed-only selector requires zero residual bounds")
    if payload["budget_mode"] == "fixed_only_v1" and any(
        (payload[name] for name in ("overlay_max_abs_delta", "overlay_redistribution_l1", "overlay_round_change_l1"))
    ):
        raise ValueError("fixed-only budget requires zero overlay bounds")
    return payload


def _round_action_payload(
    *,
    version: int,
    round_id: int,
    policy_version: int,
    bank_id: str,
    policy_seed: int,
    control: str,
    selected_bank_indices: Sequence[int],
    selection_reasons: Sequence[str],
    counts: Sequence[int],
    conditional_log_probs: Sequence[float | None],
    conditional_entropies: Sequence[float | None],
    budget_log_weights: Sequence[float | None],
    rotation_state: RotationState,
    quota_state: QuotaState,
    forced_slots: int,
    learned_slots: int,
    degenerate_full_bank: bool,
    active_prefix_count_mode: str | None = None,
    configured_active_prefix_count: int | None = None,
    round_proposal_budget: int | None = None,
    strategy_identity: Mapping[str, Any] | None = None,
    selector_decomposition: Mapping[str, Any] | None = None,
    budget_decomposition: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "version": version,
        "round_id": round_id,
        "policy_version": policy_version,
        "bank_id": bank_id,
        "policy_seed": policy_seed,
        "control": control,
        "selected_bank_indices": list(selected_bank_indices),
        "selection_reasons": list(selection_reasons),
        "counts": list(counts),
        "conditional_log_probs": list(conditional_log_probs),
        "conditional_entropies": list(conditional_entropies),
        "budget_log_weights": list(budget_log_weights),
        "rotation_state": rotation_state.to_dict(),
        "quota_state": quota_state.to_dict(),
        "forced_slots": forced_slots,
        "learned_slots": learned_slots,
        "degenerate_full_bank": degenerate_full_bank,
    }
    if version in {POLICY_SCHEMA_VERSION_V2, POLICY_SCHEMA_VERSION_V3}:
        payload.update(
            {
                "active_prefix_count_mode": active_prefix_count_mode,
                "active_prefix_count": configured_active_prefix_count,
                "round_proposal_budget": round_proposal_budget,
            }
        )
    if version == POLICY_SCHEMA_VERSION_V3:
        payload.update(
            {
                "strategy_identity": None if strategy_identity is None else dict(strategy_identity),
                "selector_decomposition": None
                if selector_decomposition is None
                else deepcopy(dict(selector_decomposition)),
                "budget_decomposition": None if budget_decomposition is None else deepcopy(dict(budget_decomposition)),
            }
        )
    return payload


@dataclass(frozen=True, slots=True)
class PrefixRoundPlan:
    version: int
    round_id: int
    policy_version: int
    bank_id: str
    policy_seed: int
    control: str
    selected_bank_indices: tuple[int, ...]
    selection_reasons: tuple[str, ...]
    conditional_log_probs: tuple[float | None, ...]
    conditional_entropies: tuple[float | None, ...]
    budget_log_weights: tuple[float | None, ...]
    counts: tuple[int, ...]
    rotation_state: RotationState
    quota_state: QuotaState
    forced_slots: int
    learned_slots: int
    degenerate_full_bank: bool
    logical_action_digest: str
    active_prefix_count_mode: str | None = None
    configured_active_prefix_count: int | None = None
    round_proposal_budget: int | None = None
    strategy_identity: Mapping[str, Any] | None = None
    selector_decomposition: Mapping[str, Any] | None = None
    budget_decomposition: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _validate_no_prohibited_nested(
            {
                "bank_id": self.bank_id,
                "selection_reasons": self.selection_reasons,
                "conditional_log_probs": self.conditional_log_probs,
                "conditional_entropies": self.conditional_entropies,
                "budget_log_weights": self.budget_log_weights,
            },
            scope="round plan",
        )
        if (
            isinstance(self.version, bool)
            or not isinstance(self.version, int)
            or self.version not in {POLICY_SCHEMA_VERSION, POLICY_SCHEMA_VERSION_V2, POLICY_SCHEMA_VERSION_V3}
        ):
            raise ValueError(f"unsupported round plan version {self.version!r}")
        for name in ("round_id", "policy_version", "policy_seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"round plan {name} must be a non-negative integer")
        if not isinstance(self.bank_id, str) or not self.bank_id:
            raise ValueError("round plan bank_id must be a non-empty string")
        if not isinstance(self.control, str) or self.control not in POLICY_CONTROLS:
            raise ValueError(f"unknown policy control {self.control!r}")
        if not isinstance(self.degenerate_full_bank, bool):
            raise ValueError("degenerate_full_bank must be a boolean")
        if not isinstance(self.rotation_state, RotationState) or not isinstance(self.quota_state, QuotaState):
            raise ValueError("round plan requires typed rotation and quota state")
        if any((isinstance(index, bool) or not isinstance(index, int) for index in self.selected_bank_indices)):
            raise ValueError("round plan bank indices must be integers")
        if any((not isinstance(reason, str) for reason in self.selection_reasons)):
            raise ValueError("round plan selection reasons must be strings")
        if any((isinstance(count, bool) or not isinstance(count, int) for count in self.counts)):
            raise ValueError("round plan counts must be integers")
        for value in (*self.conditional_log_probs, *self.conditional_entropies, *self.budget_log_weights):
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise ValueError("round plan conditional metadata must be numeric or None")
        object.__setattr__(self, "selected_bank_indices", tuple(self.selected_bank_indices))
        object.__setattr__(self, "selection_reasons", tuple(self.selection_reasons))
        object.__setattr__(
            self,
            "conditional_log_probs",
            tuple((None if value is None else float(value) for value in self.conditional_log_probs)),
        )
        object.__setattr__(
            self,
            "conditional_entropies",
            tuple((None if value is None else float(value) for value in self.conditional_entropies)),
        )
        object.__setattr__(
            self,
            "budget_log_weights",
            tuple((None if value is None else float(value) for value in self.budget_log_weights)),
        )
        object.__setattr__(self, "counts", tuple(self.counts))
        n = len(self.selected_bank_indices)
        if n <= 0:
            raise ValueError("round plan must select at least one prefix")
        if n != len(self.selection_reasons) or n != len(self.conditional_log_probs):
            raise ValueError("round plan selection metadata lengths must match selected_bank_indices")
        if n != len(self.conditional_entropies) or n != len(self.budget_log_weights) or n != len(self.counts):
            raise ValueError("round plan count metadata lengths must match selected_bank_indices")
        if any((not reason for reason in self.selection_reasons)):
            raise ValueError("round plan selection reasons must be non-empty")
        if len(set(self.selected_bank_indices)) != n:
            raise ValueError("round plan cannot select a bank index more than once")
        if any((index < 0 for index in self.selected_bank_indices)):
            raise ValueError("round plan bank indices must be non-negative")
        if not set(self.selected_bank_indices).issubset(self.rotation_state.order):
            raise ValueError("round plan selected indices must belong to the recorded bank rotation")
        if self.version == POLICY_SCHEMA_VERSION:
            if self.active_prefix_count_mode is not None or self.configured_active_prefix_count is not None:
                raise ValueError("legacy round plans cannot carry v2 logical workload fields")
            if self.round_proposal_budget is not None:
                raise ValueError("legacy round plans cannot carry a round proposal budget")
            if any((count < MIN_PREFIX_COUNT or count > MAX_PREFIX_COUNT for count in self.counts)):
                raise ValueError("round plan counts must be within the frozen [3, 7] bounds")
            if sum(self.counts) != CANDIDATES_PER_GPU * n:
                raise ValueError(f"round plan total count must be exactly {CANDIDATES_PER_GPU}G")
        else:
            if self.active_prefix_count_mode != ACTIVE_PREFIX_COUNT_FIXED_LOGICAL_V2:
                raise ValueError("v2 round plans require fixed_logical_v2 mode")
            if self.configured_active_prefix_count != n:
                raise ValueError("v2 round plan selected count must equal configured active prefix count")
            if self.round_proposal_budget != sum(self.counts):
                raise ValueError("v2 round plan counts must sum to the configured round proposal budget")
            if any((count < MIN_PREFIX_COUNT for count in self.counts)):
                raise ValueError("v2 round plan counts must respect the per-prefix floor of 3")
        if isinstance(self.forced_slots, bool) or not isinstance(self.forced_slots, int):
            raise ValueError("round plan forced_slots must be an integer")
        if self.forced_slots < 0 or self.forced_slots > n:
            raise ValueError("round plan forced_slots must be within the selected prefix count")
        if isinstance(self.learned_slots, bool) or not isinstance(self.learned_slots, int) or self.learned_slots < 0:
            raise ValueError("round plan learned_slots must be a non-negative integer")
        if self.learned_slots != self.quota_state.learned_slots:
            raise ValueError("round plan learned_slots must match quota_state.learned_slots")
        if self.quota_state.forced_slots < self.forced_slots:
            raise ValueError("round plan forced_slots cannot exceed cumulative quota forced_slots")
        learned_positions = [
            position for position, reason in enumerate(self.selection_reasons) if reason == "learned_exploitation"
        ]
        forced_positions = [
            position
            for position, reason in enumerate(self.selection_reasons)
            if reason.startswith("forced_exploration") or "gap_override" in reason
        ]
        if len(forced_positions) != self.forced_slots:
            raise ValueError("round plan forced_slots do not match selection reasons")
        if self.learned_slots > 0 and len(learned_positions) + self.forced_slots != n:
            raise ValueError("learned-phase plan reasons must partition forced and learned slots")
        for position, (log_prob, entropy) in enumerate(
            zip(self.conditional_log_probs, self.conditional_entropies, strict=True)
        ):
            is_learned = position in learned_positions
            if is_learned and (log_prob is None or entropy is None):
                raise ValueError("learned selections require conditional log-probability and entropy")
            if not is_learned and (log_prob is not None or entropy is not None):
                raise ValueError("constraint/control selections cannot carry learned conditional metadata")
            if log_prob is not None and (not math.isfinite(log_prob) or log_prob > 0.0):
                raise ValueError("conditional log-probabilities must be finite and <= 0")
            if entropy is not None and (not math.isfinite(entropy) or entropy < 0.0):
                raise ValueError("conditional entropies must be finite and non-negative")
        if any((value is not None and (not math.isfinite(value) or value > 0.0) for value in self.budget_log_weights)):
            raise ValueError("budget log-weights must be finite and <= 0")
        uniform_counts = self.counts == (CANDIDATES_PER_GPU,) * n
        balanced_counts = max(self.counts) - min(self.counts) <= 1
        if self.control == CONTROL_R:
            valid_control_counts = uniform_counts if self.version == POLICY_SCHEMA_VERSION else balanced_counts
            if not valid_control_counts or self.forced_slots or learned_positions:
                raise ValueError("Control-R plans must be uniform rotation actions without learned slots")
            if any((reason != "control_r_uniform_rotation" for reason in self.selection_reasons)):
                raise ValueError("Control-R selection reasons are invalid")
        if self.control == CONTROL_S and (not uniform_counts):
            raise ValueError("Control-S plans must use uniform five-per-prefix counts")
        if self.version == POLICY_SCHEMA_VERSION_V3:
            identity = _validated_strategy_identity(self.strategy_identity)
            if identity is None or self.selector_decomposition is None or self.budget_decomposition is None:
                raise ValueError("v3 round plan requires strategy and selector/budget decomposition")
            adaptive_budget = identity["budget_mode"] == "bounded_overlay_v1"
            if adaptive_budget != all((value is not None for value in self.budget_log_weights)):
                raise ValueError("v3 budget log-weight metadata differs from the configured budget mode")
            self._validate_v3_decomposition(identity)
        else:
            if (
                self.strategy_identity is not None
                or self.selector_decomposition is not None
                or self.budget_decomposition is not None
            ):
                raise ValueError("legacy round plans cannot carry v3 decomposition")
            expects_budget = self.learned_slots > 0 and self.control == CONTROL_S2
            if expects_budget != all((value is not None for value in self.budget_log_weights)):
                raise ValueError("budget log-weight metadata does not match the learned budget action")
            if not expects_budget and any((value is not None for value in self.budget_log_weights)):
                raise ValueError("control/warmup plans cannot carry budget log-weights")
            if self.learned_slots == 0 and self.control != CONTROL_R:
                valid_warmup_counts = uniform_counts if self.version == POLICY_SCHEMA_VERSION else balanced_counts
                if not valid_warmup_counts or any((reason != "warmup_coverage" for reason in self.selection_reasons)):
                    raise ValueError("pre-learned plans must be uniform warmup coverage actions")
        if self.degenerate_full_bank != (len(self.rotation_state.order) == n):
            raise ValueError("degenerate_full_bank does not match bank and active-set sizes")
        if not re.fullmatch("[0-9a-f]{64}", self.logical_action_digest):
            raise ValueError("round plan logical_action_digest must be a lowercase SHA-256 hex digest")
        expected = _digest(self.action_payload())
        if self.logical_action_digest != expected:
            raise ValueError("round plan logical_action_digest does not match the action payload")

    def _validate_v3_decomposition(self, identity: Mapping[str, Any]) -> None:
        selector = deepcopy(dict(self.selector_decomposition or {}))
        if set(selector) != {"schema", "input_digest", "residual_enabled", "vector", "vector_digest"}:
            raise ValueError("v3 selector decomposition is incomplete or contains unknown fields")
        if selector["schema"] != "SelectorDecompositionV1":
            raise ValueError("unsupported v3 selector decomposition schema")
        vector = list(selector["vector"])
        if len(vector) != len(self.rotation_state.order):
            raise ValueError("v3 selector decomposition must cover the full canonical bank")
        if selector["vector_digest"] != _digest(vector):
            raise ValueError("v3 selector decomposition digest mismatch")
        expected_indices = list(range(len(vector)))
        if [item.get("bank_idx") for item in vector] != expected_indices:
            raise ValueError("v3 selector decomposition bank order is not canonical")
        if not isinstance(selector["residual_enabled"], bool):
            raise ValueError("v3 selector residual_enabled must be a boolean")
        residuals: list[float] = []
        raw_residuals: list[float] = []
        for item in vector:
            required = {
                "bank_idx",
                "normalized_features",
                "prior_score",
                "raw_residual",
                "clipped_residual",
                "combined_score",
                "selection_class",
                "surrogate_log_weight",
            }
            if set(item) != required:
                raise ValueError("v3 selector decomposition row is incomplete")
            features = dict(item["normalized_features"])
            weights = {
                "unvisited": 2.0,
                "family_coverage_deficit": 1.0,
                "uncertainty": 1.0,
                "recency": 0.5,
                "recent_improvement": 0.25,
                "reward_mean": 0.25,
                "failure_rate": -0.5,
                "duplicate_invalid_rate": -0.25,
            }
            if set(features) != set(weights) or any(
                (
                    isinstance(value, bool) or not isinstance(value, (int, float)) or (not math.isfinite(float(value)))
                    for value in features.values()
                )
            ):
                raise ValueError("v3 selector normalized features are malformed")
            prior = sum((weights[name] * float(features[name]) for name in weights))
            if not math.isclose(float(item["prior_score"]), prior, abs_tol=1e-12):
                raise ValueError("v3 selector prior score is not reconstructable")
            raw = float(item["raw_residual"])
            clipped = float(item["clipped_residual"])
            combined = float(item["combined_score"])
            if not all((math.isfinite(value) for value in (raw, clipped, combined))):
                raise ValueError("v3 selector residual decomposition must be finite")
            if abs(clipped) > float(identity["residual_max_abs"]) + 1e-12:
                raise ValueError("v3 selector residual exceeds per-prefix bound")
            if not math.isclose(combined, prior + clipped, abs_tol=1e-12):
                raise ValueError("v3 selector combined score mismatch")
            surrogate_log_weight = float(item["surrogate_log_weight"])
            if not math.isfinite(surrogate_log_weight):
                raise ValueError("v3 selector surrogate log-weight must be finite")
            residuals.append(clipped)
            raw_residuals.append(raw)
        surrogate_probabilities = _stable_probabilities([float(item["combined_score"]) for item in vector])
        if any(
            (
                not math.isclose(float(item["surrogate_log_weight"]), math.log(max(probability, 1e-300)), abs_tol=1e-12)
                for item, probability in zip(vector, surrogate_probabilities, strict=True)
            )
        ):
            raise ValueError("v3 selector surrogate log-weights are not reconstructable")
        expected_residuals = (
            [0.0] * len(raw_residuals)
            if not selector["residual_enabled"] or identity["selector_mode"] == "fixed_only_v1"
            else [
                min(float(identity["residual_max_abs"]), max(-float(identity["residual_max_abs"]), value))
                for value in raw_residuals
            ]
        )
        expected_norm = math.sqrt(sum((value * value for value in expected_residuals)))
        if expected_norm > float(identity["residual_global_l2"]) and expected_norm > 0.0:
            scale = float(identity["residual_global_l2"]) / expected_norm
            expected_residuals = [value * scale for value in expected_residuals]
        if any(
            (
                not math.isclose(actual, expected, abs_tol=1e-12)
                for actual, expected in zip(residuals, expected_residuals, strict=True)
            )
        ):
            raise ValueError("v3 selector clipped residual is not reconstructable")
        learned = [
            index
            for index, reason in zip(self.selected_bank_indices, self.selection_reasons, strict=True)
            if reason == "learned_exploitation"
        ]
        if learned:
            forced = {
                index
                for index, reason in zip(self.selected_bank_indices, self.selection_reasons, strict=True)
                if reason != "learned_exploitation"
            }
            rotation_rank = {index: rank for rank, index in enumerate(self.rotation_state.order)}
            expected = sorted(
                (index for index in expected_indices if index not in forced),
                key=lambda index: (-float(vector[index]["combined_score"]), rotation_rank[index], index),
            )[: len(learned)]
            if learned != expected:
                raise ValueError("v3 exploitation selection differs from combined-score ranking")
        selected_classes = {
            index: reason for index, reason in zip(self.selected_bank_indices, self.selection_reasons, strict=True)
        }
        for item in vector:
            expected_class = selected_classes.get(item["bank_idx"], "not_selected")
            if item["selection_class"] != expected_class:
                raise ValueError("v3 selector selection class mismatch")
        budget = deepcopy(dict(self.budget_decomposition or {}))
        required_budget = {
            "schema",
            "input_digest",
            "previous_overlay",
            "projected_overlay",
            "active_vector",
            "objective",
            "projection_id",
            "tie_break",
            "vector_digest",
        }
        if set(budget) != required_budget or budget["schema"] != "BudgetDecompositionV1":
            raise ValueError("v3 budget decomposition is incomplete or unsupported")
        if (
            budget["projection_id"] != "deterministic_least_squares_rotation_v1"
            or budget["tie_break"] != "objective_then_rotation_delta_then_selected_v1"
        ):
            raise ValueError("v3 budget projection/tie identity mismatch")
        previous = tuple(budget["previous_overlay"])
        projected = tuple(budget["projected_overlay"])
        if len(previous) != len(vector) or len(projected) != len(vector):
            raise ValueError("v3 budget overlay must cover the full canonical bank")
        if any((isinstance(value, bool) or not isinstance(value, int) for value in (*previous, *projected))):
            raise ValueError("v3 budget overlays must be integer vectors")
        if sum(projected) != 0:
            raise ValueError("v3 budget projected overlay must be zero-sum")
        if sum((abs(value) for value in projected)) > int(identity["overlay_redistribution_l1"]):
            raise ValueError("v3 budget projected overlay exceeds redistribution L1")
        if sum((abs(current - prior) for current, prior in zip(projected, previous, strict=True))) > int(
            identity["overlay_round_change_l1"]
        ):
            raise ValueError("v3 budget projected overlay exceeds round-change L1")
        if any((abs(value) > int(identity["overlay_max_abs_delta"]) for value in projected)):
            raise ValueError("v3 budget projected overlay exceeds per-prefix bound")
        selected = set(self.selected_bank_indices)
        if any((projected[index] != 0 for index in range(len(projected)) if index not in selected)):
            raise ValueError("v3 inactive prefix has non-zero budget overlay")
        active = list(budget["active_vector"])
        if [item.get("bank_idx") for item in active] != list(self.selected_bank_indices):
            raise ValueError("v3 budget active vector differs from selected prefix order")
        if budget["vector_digest"] != _digest(
            {"previous_overlay": list(previous), "projected_overlay": list(projected), "active_vector": active}
        ):
            raise ValueError("v3 budget decomposition digest mismatch")
        base_values: list[int] = []
        raw_outputs: list[float] = []
        centered_outputs: list[float] = []
        for position, item in enumerate(active):
            required = {
                "bank_idx",
                "base_count",
                "raw_output",
                "centered_clipped_raw",
                "previous_delta",
                "projected_delta",
                "final_count",
            }
            if set(item) != required:
                raise ValueError("v3 budget active row is incomplete")
            bank_idx = self.selected_bank_indices[position]
            if item["previous_delta"] != previous[bank_idx] or item["projected_delta"] != projected[bank_idx]:
                raise ValueError("v3 budget active row differs from full overlay vectors")
            if item["final_count"] != item["base_count"] + item["projected_delta"]:
                raise ValueError("v3 budget final count is not base plus overlay")
            if item["final_count"] != self.counts[position]:
                raise ValueError("v3 budget final count differs from round counts")
            if item["final_count"] < int(identity["per_prefix_floor"]):
                raise ValueError("v3 budget final count violates the per-prefix floor")
            if any(
                (
                    isinstance(item[name], bool) or not isinstance(item[name], (int, float))
                    for name in ("raw_output", "centered_clipped_raw")
                )
            ) or not all((math.isfinite(float(item[name])) for name in ("raw_output", "centered_clipped_raw"))):
                raise ValueError("v3 budget raw decomposition must be finite numeric")
            base_values.append(int(item["base_count"]))
            raw_outputs.append(float(item["raw_output"]))
            centered_outputs.append(float(item["centered_clipped_raw"]))
        if sum(self.counts) != self.round_proposal_budget:
            raise ValueError("v3 budget final counts do not preserve B")
        q, remainder = divmod(int(self.round_proposal_budget), len(active))
        rotation_rank = {index: rank for rank, index in enumerate(self.rotation_state.order)}
        extras = set(sorted(self.selected_bank_indices, key=lambda index: (rotation_rank[index], index))[:remainder])
        expected_base = [q + int(index in extras) for index in self.selected_bank_indices]
        if base_values != expected_base:
            raise ValueError("v3 budget base counts differ from balanced rotation base")
        if identity["budget_mode"] == "fixed_only_v1":
            raw_outputs = [0.0] * len(raw_outputs)
        mean = sum(raw_outputs) / len(raw_outputs)
        max_abs = int(identity["overlay_max_abs_delta"])
        expected_centered = [min(float(max_abs), max(float(-max_abs), value - mean)) for value in raw_outputs]
        if any(
            (
                not math.isclose(actual, expected, abs_tol=1e-12)
                for actual, expected in zip(centered_outputs, expected_centered, strict=True)
            )
        ):
            raise ValueError("v3 budget centered/clipped output is not reconstructable")
        objective = sum(
            (
                (projected[index] - target) ** 2
                for index, target in zip(self.selected_bank_indices, expected_centered, strict=True)
            )
        )
        if not math.isclose(float(budget["objective"]), objective, abs_tol=1e-12):
            raise ValueError("v3 budget projection objective mismatch")
        best_key: tuple[Any, ...] | None = None
        projected_key: tuple[Any, ...] | None = None
        selected_tuple = tuple(self.selected_bank_indices)
        ordered_positions = sorted(
            range(len(selected_tuple)),
            key=lambda position: (rotation_rank[selected_tuple[position]], selected_tuple[position]),
        )

        def visit(position: int, values: list[int], total: int, l1: int) -> None:
            nonlocal best_key, projected_key
            if l1 > int(identity["overlay_redistribution_l1"]):
                return
            if position == len(selected_tuple):
                if total != 0:
                    return
                full = [0] * len(projected)
                for bank_idx, value in zip(selected_tuple, values, strict=True):
                    full[bank_idx] = value
                if sum((abs(value - prior) for value, prior in zip(full, previous, strict=True))) > int(
                    identity["overlay_round_change_l1"]
                ):
                    return
                if any(
                    (
                        base + value < int(identity["per_prefix_floor"])
                        for base, value in zip(base_values, values, strict=True)
                    )
                ):
                    return
                candidate_objective = sum(
                    ((value - target) ** 2 for value, target in zip(values, expected_centered, strict=True))
                )
                key = (candidate_objective, tuple((-values[pos] for pos in ordered_positions)), selected_tuple)
                if best_key is None or key < best_key:
                    best_key = key
                if tuple(full) == projected:
                    projected_key = key
                return
            remaining = len(selected_tuple) - position - 1
            for value in range(-max_abs, max_abs + 1):
                next_total = total + value
                if abs(next_total) <= remaining * max_abs:
                    visit(position + 1, [*values, value], next_total, l1 + abs(value))

        visit(0, [], 0, 0)
        if projected_key is None or projected_key != best_key:
            raise ValueError("v3 budget projected overlay is not the canonical optimum")

    @property
    def selected_indices(self) -> tuple[int, ...]:
        return self.selected_bank_indices

    @property
    def planned_counts(self) -> tuple[int, ...]:
        return self.counts

    @property
    def total_count(self) -> int:
        return sum(self.counts)

    @property
    def active_prefix_count(self) -> int:
        return len(self.selected_bank_indices)

    def action_payload(self) -> dict[str, Any]:
        return _round_action_payload(
            version=self.version,
            round_id=self.round_id,
            policy_version=self.policy_version,
            bank_id=self.bank_id,
            policy_seed=self.policy_seed,
            control=self.control,
            selected_bank_indices=self.selected_bank_indices,
            selection_reasons=self.selection_reasons,
            counts=self.counts,
            conditional_log_probs=self.conditional_log_probs,
            conditional_entropies=self.conditional_entropies,
            budget_log_weights=self.budget_log_weights,
            rotation_state=self.rotation_state,
            quota_state=self.quota_state,
            forced_slots=self.forced_slots,
            learned_slots=self.learned_slots,
            degenerate_full_bank=self.degenerate_full_bank,
            active_prefix_count_mode=self.active_prefix_count_mode,
            configured_active_prefix_count=self.configured_active_prefix_count,
            round_proposal_budget=self.round_proposal_budget,
            strategy_identity=self.strategy_identity,
            selector_decomposition=self.selector_decomposition,
            budget_decomposition=self.budget_decomposition,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.action_payload(),
            "conditional_log_probs": list(self.conditional_log_probs),
            "conditional_entropies": list(self.conditional_entropies),
            "budget_log_weights": list(self.budget_log_weights),
            "logical_action_digest": self.logical_action_digest,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PrefixRoundPlan:
        common = {
            "version",
            "round_id",
            "policy_version",
            "bank_id",
            "policy_seed",
            "control",
            "selected_bank_indices",
            "selection_reasons",
            "conditional_log_probs",
            "conditional_entropies",
            "budget_log_weights",
            "counts",
            "rotation_state",
            "quota_state",
            "forced_slots",
            "learned_slots",
            "degenerate_full_bank",
            "logical_action_digest",
        }
        version = payload.get("version")
        allowed = (
            common
            if version == POLICY_SCHEMA_VERSION
            else common
            | {
                "active_prefix_count_mode",
                "active_prefix_count",
                "round_proposal_budget",
                *(
                    {"strategy_identity", "selector_decomposition", "budget_decomposition"}
                    if version == POLICY_SCHEMA_VERSION_V3
                    else set()
                ),
            }
        )
        _validate_serialized_keys(payload, allowed, scope="round plan")
        plan = cls(
            version=payload["version"],
            round_id=payload["round_id"],
            policy_version=payload["policy_version"],
            bank_id=payload["bank_id"],
            policy_seed=payload["policy_seed"],
            control=payload["control"],
            selected_bank_indices=tuple(payload["selected_bank_indices"]),
            selection_reasons=tuple(payload["selection_reasons"]),
            conditional_log_probs=tuple(payload.get("conditional_log_probs", ())),
            conditional_entropies=tuple(payload.get("conditional_entropies", ())),
            budget_log_weights=tuple(payload.get("budget_log_weights", ())),
            counts=tuple(payload["counts"]),
            rotation_state=RotationState.from_dict(payload["rotation_state"]),
            quota_state=QuotaState.from_dict(payload["quota_state"]),
            forced_slots=payload.get("forced_slots", 0),
            learned_slots=payload.get("learned_slots", 0),
            degenerate_full_bank=payload.get("degenerate_full_bank", False),
            logical_action_digest=payload["logical_action_digest"],
            active_prefix_count_mode=payload.get("active_prefix_count_mode"),
            configured_active_prefix_count=payload.get("active_prefix_count"),
            round_proposal_budget=payload.get("round_proposal_budget"),
            strategy_identity=payload.get("strategy_identity"),
            selector_decomposition=payload.get("selector_decomposition"),
            budget_decomposition=payload.get("budget_decomposition"),
        )
        expected = _digest(plan.action_payload())
        if plan.logical_action_digest != expected:
            raise ValueError("round plan logical_action_digest does not match the serialized action")
        return plan


class _ZeroInitLinear(nn.Linear):
    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.weight.zero_()
            if self.bias is not None:
                self.bias.zero_()


def _make_mlp(input_size: int, generator: torch.Generator) -> nn.Sequential:
    first = _ZeroInitLinear(input_size, POLICY_HIDDEN_WIDTH)
    output = _ZeroInitLinear(POLICY_HIDDEN_WIDTH, 1)
    with torch.no_grad():
        first.weight.copy_(torch.randn(first.weight.shape, generator=generator) * (1.0 / math.sqrt(max(input_size, 1))))
        output.weight.copy_(
            torch.randn(output.weight.shape, generator=generator) * (1.0 / math.sqrt(POLICY_HIDDEN_WIDTH))
        )
    return nn.Sequential(first, nn.ReLU(), output)


def _as_float_list(value: Sequence[float] | Mapping[int, float], indices: Sequence[int]) -> list[float]:
    if isinstance(value, Mapping):
        return [float(value[index]) for index in indices]
    if len(value) == len(indices):
        return [float(item) for item in value]
    if len(value) > max(indices, default=-1):
        return [float(value[index]) for index in indices]
    raise ValueError("logit sequence length must equal selected indices or cover bank indices")


def _stable_probabilities(logits: Sequence[float]) -> list[float]:
    if not logits:
        return []
    values = [float(value) for value in logits]
    positive_infinite = [index for index, value in enumerate(values) if math.isinf(value) and value > 0]
    if positive_infinite:
        probability = 1.0 / len(positive_infinite)
        return [probability if index in positive_infinite else 0.0 for index in range(len(values))]
    if any((math.isnan(value) for value in values)):
        raise ValueError("policy logits must not contain NaN")
    finite = torch.tensor(values, dtype=torch.float64)
    if not bool(torch.isfinite(finite).any()):
        return [1.0 / len(logits)] * len(logits)
    tensor = torch.where(torch.isfinite(finite), finite, torch.tensor(float("-inf"), dtype=torch.float64))
    probs = torch.softmax(tensor, dim=0)
    if not bool(torch.isfinite(probs).all()) or float(probs.sum()) <= 0.0:
        return [1.0 / len(logits)] * len(logits)
    return [float(item) for item in probs]


def validate_v3_checkpoint_overlay_state(state_payload: Mapping[str, Any]) -> None:
    identity = _validated_strategy_identity(state_payload.get("strategy_identity"))
    if identity is None or int(state_payload.get("schema_version", -1)) != POLICY_SCHEMA_VERSION_V3:
        raise ValueError("v3 checkpoint overlay validation requires a v3 strategy identity")
    bank_size = int(state_payload.get("bank_size", -1))
    active_count = int(state_payload.get("active_prefix_count", -1))
    round_budget = int(state_payload.get("round_proposal_budget", -1))
    if state_payload.get("pending_plans"):
        raise ValueError("v3 checkpoints must be published at a committed round boundary")
    committed_state = PrefixPolicyState.from_dict(state_payload["state"])
    planning_state = PrefixPolicyState.from_dict(state_payload.get("planning_state", state_payload["state"]))
    if planning_state != committed_state:
        raise ValueError("v3 checkpoint planning state must equal committed state")
    committed = tuple(state_payload.get("committed_overlay", ()))
    planning = tuple(state_payload.get("planning_overlay", ()))
    if len(committed) != bank_size or len(planning) != bank_size:
        raise ValueError("v3 checkpoint overlay state has wrong bank dimension")
    if committed != planning:
        raise ValueError("v3 checkpoint planning overlay must equal the committed overlay")
    if any((type(value) is not int for value in committed)):
        raise ValueError("v3 checkpoint overlay values must be integers")
    if sum(committed) != 0:
        raise ValueError("v3 checkpoint committed overlay must be zero-sum")
    if any((abs(value) > int(identity["overlay_max_abs_delta"]) for value in committed)):
        raise ValueError("v3 checkpoint committed overlay exceeds the per-prefix bound")
    if sum((abs(value) for value in committed)) > int(identity["overlay_redistribution_l1"]):
        raise ValueError("v3 checkpoint committed overlay exceeds redistribution L1")
    round_id = int(committed_state.global_state.round_id)
    active = [index for index, entry in enumerate(committed_state.entries) if entry.last_selected_round == round_id]
    if not active:
        if any(committed):
            raise ValueError("v3 initial checkpoint cannot carry a non-zero overlay")
        return
    if len(active) != active_count:
        raise ValueError("v3 checkpoint active overlay set differs from the committed state")
    if any((committed[index] != 0 for index in range(bank_size) if index not in active)):
        raise ValueError("v3 checkpoint inactive prefix has a non-zero overlay")
    rotation = _rotation_order(
        bank_size,
        bank_id=str(state_payload["bank_id"]),
        round_id=round_id,
        policy_seed=int(state_payload["policy_seed"]),
    )
    q, remainder = divmod(round_budget, active_count)
    rotation_rank = {index: rank for rank, index in enumerate(rotation.order)}
    extras = set(sorted(active, key=lambda index: (rotation_rank[index], index))[:remainder])
    floor = int(identity["per_prefix_floor"])
    if any((q + int(index in extras) + committed[index] < floor for index in active)):
        raise ValueError("v3 checkpoint committed overlay violates the per-prefix floor")


def _rotation_order(bank_size: int, *, bank_id: str, round_id: int, policy_seed: int) -> RotationState:
    if bank_size < 1:
        raise ValueError("bank_size must be positive")
    seed_offset = int(_digest({"bank_id": bank_id, "policy_seed": policy_seed})[:16], 16) % bank_size
    offset = (seed_offset + round_id) % bank_size
    order = tuple(((offset + position) % bank_size for position in range(bank_size)))
    return RotationState(
        offset=offset,
        order=order,
        tie_break_digest=_digest({"bank_id": bank_id, "round_id": round_id, "policy_seed": policy_seed}),
    )


def allocate_bounded_budget(
    bank_indices: Sequence[int],
    logits: Sequence[float] | Mapping[int, float],
    *,
    total_count: int,
    min_count: int = MIN_PREFIX_COUNT,
    max_count: int = MAX_PREFIX_COUNT,
    bank_id: str,
    round_id: int,
    policy_seed: int,
) -> tuple[int, ...]:
    if any((isinstance(index, bool) or not isinstance(index, int) for index in bank_indices)):
        raise ValueError("bank_indices must contain integers")
    indices = tuple(bank_indices)
    if not indices:
        raise ValueError("bank_indices must be non-empty")
    if len(set(indices)) != len(indices):
        raise ValueError("bank_indices must not contain duplicates")
    if not isinstance(bank_id, str) or not bank_id:
        raise ValueError("bank_id must be a non-empty string")
    if isinstance(round_id, bool) or not isinstance(round_id, int) or round_id < 0:
        raise ValueError("round_id must be a non-negative integer")
    if isinstance(policy_seed, bool) or not isinstance(policy_seed, int) or policy_seed < 0:
        raise ValueError("policy_seed must be a non-negative integer")
    for name, value in (("total_count", total_count), ("min_count", min_count), ("max_count", max_count)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
    if min_count < 0 or max_count < min_count:
        raise ValueError("invalid min_count/max_count bounds")
    if total_count < min_count * len(indices) or total_count > max_count * len(indices):
        raise ValueError(f"total_count={total_count} cannot fit {len(indices)} prefixes in [{min_count}, {max_count}]")
    probabilities = _stable_probabilities(_as_float_list(logits, indices))
    counts = [min_count] * len(indices)
    remaining = total_count - min_count * len(indices)
    capacities = [max_count - min_count] * len(indices)
    active_bank_digest = _digest({"bank_id": bank_id, "active_bank_indices": list(indices)})
    rotation = _rotation_order(len(indices), bank_id=active_bank_digest, round_id=round_id, policy_seed=policy_seed)
    rank = {indices[position]: rank_position for rank_position, position in enumerate(rotation.order)}
    while remaining:
        active = [position for position, capacity in enumerate(capacities) if capacity > 0]
        if not active:
            raise AssertionError("bounded allocator exhausted capacity before allocating the requested total")
        weight_sum = sum((probabilities[position] for position in active))
        if weight_sum <= 0.0 or not math.isfinite(weight_sum):
            winner = min(active, key=lambda position: rank[indices[position]])
            active_probabilities = {position: float(position == winner) for position in active}
        else:
            active_probabilities = {position: probabilities[position] / weight_sum for position in active}
        ideals = {position: remaining * active_probabilities[position] for position in active}
        floors = {position: min(capacities[position], int(math.floor(ideals[position]))) for position in active}
        floor_total = sum(floors.values())
        for position, amount in floors.items():
            counts[position] += amount
            capacities[position] -= amount
        remaining -= floor_total
        if not remaining:
            break
        remainder_candidates = [position for position in active if capacities[position] > 0]
        if not remainder_candidates:
            continue
        if sum((probabilities[position] for position in remainder_candidates)) <= 0.0:
            continue
        remainder_order = sorted(
            remainder_candidates,
            key=lambda position: (-(ideals[position] - math.floor(ideals[position])), rank[indices[position]]),
        )
        for position in remainder_order[:remaining]:
            counts[position] += 1
            capacities[position] -= 1
            remaining -= 1
    if sum(counts) != total_count or any((count < min_count or count > max_count for count in counts)):
        raise AssertionError("bounded allocator invariant failed")
    return tuple(counts)


allocate_prefix_budget = allocate_bounded_budget
allocate_prefix_counts = allocate_bounded_budget


def allocate_logical_budget(
    bank_indices: Sequence[int],
    logits: Sequence[float] | Mapping[int, float],
    *,
    total_count: int,
    min_count: int = MIN_PREFIX_COUNT,
    bank_id: str,
    round_id: int,
    policy_seed: int,
) -> tuple[int, ...]:
    indices = tuple(bank_indices)
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("bank_indices must be non-empty and unique")
    if any((isinstance(index, bool) or not isinstance(index, int) for index in indices)):
        raise ValueError("bank_indices must contain integers")
    if isinstance(total_count, bool) or not isinstance(total_count, int):
        raise ValueError("total_count must be an integer")
    if isinstance(min_count, bool) or not isinstance(min_count, int) or min_count < 0:
        raise ValueError("min_count must be a non-negative integer")
    if total_count < min_count * len(indices):
        raise ValueError("total_count cannot satisfy the per-prefix floor")
    probabilities = _stable_probabilities(_as_float_list(logits, indices))
    remaining = total_count - min_count * len(indices)
    ideals = [remaining * probability for probability in probabilities]
    counts = [min_count + int(math.floor(value)) for value in ideals]
    leftover = total_count - sum(counts)
    active_bank_digest = _digest({"bank_id": bank_id, "active_bank_indices": list(indices)})
    rotation = _rotation_order(len(indices), bank_id=active_bank_digest, round_id=round_id, policy_seed=policy_seed)
    rank = {indices[position]: rank_position for rank_position, position in enumerate(rotation.order)}
    order = sorted(
        range(len(indices)),
        key=lambda position: (-(ideals[position] - math.floor(ideals[position])), rank[indices[position]]),
    )
    for position in order[:leftover]:
        counts[position] += 1
    if sum(counts) != total_count or any((count < min_count for count in counts)):
        raise AssertionError("logical allocator invariant failed")
    return tuple(counts)


class HierarchicalPrefixPolicy:
    def __init__(
        self,
        bank_id: str = "synthetic-bank",
        bank_size: int | None = None,
        gpu_count: int = 1,
        *,
        policy_seed: int = 0,
        control: str = CONTROL_S2,
        candidates_per_gpu: int = CANDIDATES_PER_GPU,
        entries: Sequence[Any] | None = None,
        operators: Sequence[str] | None = None,
        families: Sequence[str] | None = None,
        feature_schema: FeatureSchema | None = None,
        active_prefix_count_mode: str = ACTIVE_PREFIX_COUNT_FIXED_GPU,
        active_prefix_count: int | None = None,
        round_proposal_budget: int | None = None,
        strategy_identity_v1: Mapping[str, Any] | None = None,
    ) -> None:
        if control not in POLICY_CONTROLS:
            raise ValueError(f"control must be one of {sorted(POLICY_CONTROLS)}, got {control!r}")
        if isinstance(gpu_count, bool) or not isinstance(gpu_count, int) or gpu_count <= 0:
            raise ValueError(f"gpu_count must be > 0, got {gpu_count}")
        if active_prefix_count_mode not in ACTIVE_PREFIX_COUNT_MODES:
            raise ValueError(f"unknown active_prefix_count_mode {active_prefix_count_mode!r}")
        if active_prefix_count_mode == ACTIVE_PREFIX_COUNT_FIXED_LOGICAL_V2 and control == CONTROL_S:
            raise ValueError("control_s is supported only with fixed_gpu mode")
        strategy_identity = _validated_strategy_identity(strategy_identity_v1)
        if strategy_identity is not None and active_prefix_count_mode != ACTIVE_PREFIX_COUNT_FIXED_LOGICAL_V2:
            raise ValueError("v3 strategy identity requires fixed_logical_v2 workload mode")
        if strategy_identity is not None and control != CONTROL_S2:
            raise ValueError("v3 strategy identity requires s2_v1 control")
        if candidates_per_gpu != CANDIDATES_PER_GPU:
            raise ValueError("S2-v1 fixes candidates_per_gpu=5")
        if isinstance(policy_seed, bool) or not isinstance(policy_seed, int) or policy_seed < 0:
            raise ValueError("policy_seed must be >= 0")
        normalized_entries = self._normalize_entries(entries, bank_size, operators, families)
        if bank_size is None:
            bank_size = len(normalized_entries)
        if bank_size != len(normalized_entries):
            raise ValueError("bank_size must equal the derived number of policy entries")
        if active_prefix_count_mode == ACTIVE_PREFIX_COUNT_FIXED_GPU:
            if active_prefix_count is not None or round_proposal_budget is not None:
                raise ValueError("fixed_gpu does not accept explicit active_prefix_count or round_proposal_budget")
            configured_prefix_count = gpu_count
            configured_round_budget = gpu_count * candidates_per_gpu
        else:
            if (
                isinstance(active_prefix_count, bool)
                or not isinstance(active_prefix_count, int)
                or active_prefix_count <= 0
            ):
                raise ValueError("fixed_logical_v2 requires active_prefix_count > 0")
            if (
                isinstance(round_proposal_budget, bool)
                or not isinstance(round_proposal_budget, int)
                or round_proposal_budget < MIN_PREFIX_COUNT * active_prefix_count
            ):
                raise ValueError("fixed_logical_v2 requires round_proposal_budget >= 3 * active_prefix_count")
            configured_prefix_count = active_prefix_count
            configured_round_budget = round_proposal_budget
        if bank_size < configured_prefix_count:
            raise ValueError(f"bank_size ({bank_size}) must be >= active prefix count ({configured_prefix_count})")
        if strategy_identity is not None:
            if strategy_identity["per_prefix_floor"] != MIN_PREFIX_COUNT:
                raise ValueError("v3 strategy floor differs from the frozen policy floor")
            if (
                strategy_identity["overlay_redistribution_l1"]
                > 2 * configured_prefix_count * strategy_identity["overlay_max_abs_delta"]
            ):
                raise ValueError("v3 redistribution L1 exceeds active-prefix overlay capacity")
        self.bank_id = str(bank_id)
        self.bank_size = int(bank_size)
        self.gpu_count = int(gpu_count)
        self.policy_seed = int(policy_seed)
        self.control = control
        self.candidates_per_gpu = candidates_per_gpu
        self.active_prefix_count_mode = active_prefix_count_mode
        self.active_prefix_count = int(configured_prefix_count)
        self.round_proposal_budget = int(configured_round_budget)
        self.schema_version = (
            POLICY_SCHEMA_VERSION_V3
            if strategy_identity is not None
            else POLICY_SCHEMA_VERSION
            if active_prefix_count_mode == ACTIVE_PREFIX_COUNT_FIXED_GPU
            else POLICY_SCHEMA_VERSION_V2
        )
        self.strategy_identity = strategy_identity
        self.degenerate_full_bank = self.bank_size == self.active_prefix_count
        self._entries_meta = tuple(normalized_entries)
        self.feature_schema = feature_schema or FeatureSchema.for_bank(
            [entry.operator for entry in normalized_entries], [entry.family for entry in normalized_entries]
        )
        if any((entry.operator not in self.feature_schema.operators for entry in normalized_entries)):
            raise ValueError("feature schema does not cover every bank operator")
        if any((entry.family not in self.feature_schema.families for entry in normalized_entries)):
            raise ValueError("feature schema does not cover every bank family")
        if self.feature_schema.entry_input_size == 0:
            raise ValueError("feature schema must expose at least one entry feature")
        self._rng = torch.Generator(device="cpu")
        self._rng.manual_seed(self.policy_seed)
        self.selector_mlp = _make_mlp(self.feature_schema.input_size, self._rng)
        self.budget_mlp = _make_mlp(self.feature_schema.input_size, self._rng)
        self.selector_head = self.selector_mlp
        self.budget_head = self.budget_mlp
        self.selector_optimizer = torch.optim.Adam(self.selector_mlp.parameters(), lr=POLICY_LEARNING_RATE)
        self.budget_optimizer = torch.optim.Adam(self.budget_mlp.parameters(), lr=POLICY_LEARNING_RATE)
        self._selector_steps = 0
        self._budget_steps = 0
        self._updated_rounds: set[int] = set()
        self._planned_rounds: set[int] = set()
        self._planned_order: list[int] = []
        self._planned_plans: dict[int, PrefixRoundPlan] = {}
        self._planned_pre_states: dict[int, PrefixPolicyState] = {}
        self._planned_pre_rng_states: dict[int, Tensor] = {}
        self._planned_pre_overlays: dict[int, tuple[int, ...]] = {}
        self._planned_overlay_by_round: dict[int, tuple[int, ...]] = {}
        self._committed_overlay: tuple[int, ...] = (0,) * self.bank_size
        self._planning_overlay: tuple[int, ...] = self._committed_overlay
        self._committed_rounds: set[int] = set()
        self._planned_round_meta: dict[int, bool] = {}
        self._typed_updated_rounds: set[int] = set()
        self.prefix_baseline = 0.0
        self.suffix_baseline = 0.0
        self._state = PrefixPolicyState(
            version=self.schema_version,
            entries=tuple(
                (
                    PrefixEntryState(
                        bank_idx=entry.bank_idx,
                        operator=entry.operator,
                        family=entry.family,
                        prefix_node_count=entry.prefix_node_count,
                        compute_depth=entry.compute_depth,
                        boundary_count=entry.boundary_count,
                    )
                    for entry in normalized_entries
                )
            ),
            global_state=GlobalPolicyState(round_capacity=self.round_proposal_budget),
        )
        self._planning_state = self._state

    @staticmethod
    def _normalize_entries(
        entries: Sequence[Any] | None,
        bank_size: int | None,
        operators: Sequence[str] | None,
        families: Sequence[str] | None,
    ) -> tuple[_PolicyEntry, ...]:
        if entries is not None and hasattr(entries, "entries"):
            entries = tuple(getattr(entries, "entries"))
        if entries is not None:
            normalized: list[_PolicyEntry] = []
            for position, raw in enumerate(entries):
                raw_mapping = raw if isinstance(raw, Mapping) else {}
                _validate_no_prohibited_nested(raw_mapping, scope="policy entry")
                idx = getattr(raw, "bank_idx", raw_mapping.get("bank_idx", position))
                operator = getattr(raw, "operator", raw_mapping.get("operator", f"op_{idx}"))
                family = getattr(raw, "family", raw_mapping.get("family", "message_passing"))
                if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
                    raise ValueError("policy entry bank_idx must be a non-negative integer")
                if not isinstance(operator, str) or not operator:
                    raise ValueError("policy entry operator must be a non-empty string")
                if not isinstance(family, str) or not family:
                    raise ValueError("policy entry family must be a non-empty string")
                node_ids = getattr(raw, "prefix_node_ids", ())
                if isinstance(raw, Mapping):
                    node_ids = raw.get("prefix_node_ids", ())
                if not isinstance(node_ids, Sequence) or isinstance(node_ids, (str, bytes)):
                    raise ValueError("policy entry prefix_node_ids must be a sequence")
                if any((not isinstance(node_id, str) or not node_id for node_id in node_ids)):
                    raise ValueError("policy entry prefix_node_ids must contain non-empty strings")
                compute_depth = getattr(raw, "compute_depth", raw_mapping.get("compute_depth", 1))
                boundary_count = getattr(raw, "boundary_count", raw_mapping.get("boundary_count", 1))
                if isinstance(compute_depth, bool) or not isinstance(compute_depth, int) or compute_depth < 1:
                    raise ValueError("policy entry compute_depth must be a positive integer")
                if isinstance(boundary_count, bool) or not isinstance(boundary_count, int) or boundary_count < 1:
                    raise ValueError("policy entry boundary_count must be a positive integer")
                normalized.append(
                    _PolicyEntry(
                        bank_idx=idx,
                        operator=operator,
                        family=family,
                        prefix_node_count=max(1, len(tuple(node_ids))),
                        compute_depth=compute_depth,
                        boundary_count=boundary_count,
                    )
                )
            normalized.sort(key=lambda item: item.bank_idx)
            if tuple((item.bank_idx for item in normalized)) != tuple(range(len(normalized))):
                raise ValueError("policy entries must have contiguous bank_idx order")
            return tuple(normalized)
        size = int(bank_size or 0)
        if size <= 0:
            raise ValueError("bank_size or entries must provide a positive derived bank size")
        ops = tuple(operators or (f"op_{idx}" for idx in range(size)))
        fams = tuple(families or ("message_passing" for _ in range(size)))
        if len(ops) != size or len(fams) != size:
            raise ValueError("operators/families lengths must equal bank_size")
        return tuple((_PolicyEntry(idx, str(ops[idx]), str(fams[idx]), 1, 1, 1) for idx in range(size)))

    @property
    def state(self) -> PrefixPolicyState:
        return self._state

    @property
    def planning_state(self) -> PrefixPolicyState:
        return self._planning_state

    @property
    def selector_optimizer_steps(self) -> int:
        return self._selector_steps

    @property
    def budget_optimizer_steps(self) -> int:
        return self._budget_steps

    @property
    def budget_optimizer_enabled(self) -> bool:
        return self.control == CONTROL_S2

    @property
    def rng_state(self) -> tuple[int, ...]:
        return tuple((int(item) for item in self._rng.get_state().tolist()))

    def _rotation(self, round_id: int) -> RotationState:
        base = _rotation_order(self.bank_size, bank_id=self.bank_id, round_id=0, policy_seed=self.policy_seed)
        start = (base.offset + round_id * self.active_prefix_count) % self.bank_size
        order = tuple(((start + position) % self.bank_size for position in range(self.bank_size)))
        return RotationState(
            offset=start,
            order=order,
            tie_break_digest=_digest({"bank_id": self.bank_id, "round_id": round_id, "policy_seed": self.policy_seed}),
        )

    def _feature_batch(self, indices: Sequence[int], state: PrefixPolicyState | None = None) -> Tensor:
        active_state = state or self._planning_state
        return torch.stack(
            [
                self.feature_schema.build_feature_tensor(active_state.entries[index], active_state.global_state)
                for index in indices
            ]
        )

    def _head_logits(
        self, head: nn.Module, indices: Sequence[int], state: PrefixPolicyState | None = None
    ) -> list[float]:
        with torch.no_grad():
            return [float(value) for value in head(self._feature_batch(indices, state)).reshape(-1)]

    def _forced_slots(self, quota: QuotaState | None = None) -> tuple[int, bool, bool]:
        active_quota = quota or self._planning_state.quota
        learned_slots = active_quota.learned_slots
        forced_slots = active_quota.forced_slots
        quota_due = max(0, math.ceil(EXPLORATION_QUOTA * (learned_slots + self.active_prefix_count)) - forced_slots)
        gap_due = len(active_quota.recent_forced_rounds) >= MAX_FORCED_ROUND_GAP and (
            not any(active_quota.recent_forced_rounds[-MAX_FORCED_ROUND_GAP:])
        )
        forced = min(self.active_prefix_count, max(quota_due, int(gap_due)))
        return (forced, quota_due > 0, gap_due)

    def _forced_indices(
        self,
        candidates: Sequence[int],
        rotation: RotationState,
        count: int,
        entries: Sequence[PrefixEntryState] | None = None,
    ) -> tuple[int, ...]:
        rank = {index: position for position, index in enumerate(rotation.order)}
        active_entries = entries or self._planning_state.entries
        ordered = sorted(
            candidates,
            key=lambda index: (
                active_entries[index].selected_rounds,
                active_entries[index].last_selected_round if active_entries[index].last_selected_round >= 0 else -1,
                -active_entries[index].family_coverage_deficit,
                -active_entries[index].uncertainty,
                rank[index],
            ),
        )
        return tuple(ordered[:count])

    def _learned_indices(
        self, candidates: Sequence[int], *, logits: Mapping[int, float], count: int
    ) -> tuple[tuple[int, ...], tuple[float | None, ...], tuple[float | None, ...]]:
        if count <= 0:
            return ((), (), ())
        available = list(candidates)
        selected: list[int] = []
        log_probs: list[float | None] = []
        entropies: list[float | None] = []
        for _ in range(count):
            current_logits = [float(logits[index]) for index in available]
            probabilities = _stable_probabilities(current_logits)
            probs = torch.tensor(probabilities, dtype=torch.float32)
            position = int(torch.multinomial(probs, 1, generator=self._rng).item())
            selected_index = available.pop(position)
            selected.append(selected_index)
            probability = max(probabilities[position], float(torch.finfo(torch.float32).tiny))
            log_probs.append(float(math.log(probability)))
            entropy = -sum(
                (prob * math.log(max(prob, float(torch.finfo(torch.float32).tiny))) for prob in probabilities)
            )
            entropies.append(float(entropy))
        return (tuple(selected), tuple(log_probs), tuple(entropies))

    def _advance_state(
        self,
        state: PrefixPolicyState,
        round_id: int,
        selected: Sequence[int],
        counts: Sequence[int],
        *,
        learned_round: bool,
        forced_count: int,
        policy_entropy: float,
    ) -> PrefixPolicyState:
        entries = list(state.entries)
        selected_set = set(selected)
        count_by_index = dict(zip(selected, counts, strict=True))
        for index, entry in enumerate(entries):
            if index in selected_set:
                entries[index] = replace(
                    entry,
                    selected_rounds=entry.selected_rounds + 1,
                    completed_candidates=entry.completed_candidates + int(count_by_index[index]),
                    rounds_since_selected=0,
                    last_selected_round=round_id,
                )
            else:
                entries[index] = replace(entry, rounds_since_selected=entry.rounds_since_selected + 1)
        old_quota = state.quota
        if learned_round:
            learned_slots = old_quota.learned_slots + len(selected)
            total_forced = old_quota.forced_slots + forced_count
            recent = (old_quota.recent_forced_rounds + (forced_count > 0,))[-MAX_FORCED_ROUND_GAP:]
            required = math.ceil(EXPLORATION_QUOTA * learned_slots)
            quota = QuotaState(
                learned_slots=learned_slots,
                forced_slots=total_forced,
                last_forced_round=round_id if forced_count else old_quota.last_forced_round,
                recent_forced_rounds=recent,
                quota_surplus=max(0, total_forced - required),
                quota_debt=max(0, required - total_forced),
            )
        else:
            quota = old_quota
        covered_entries = sum((entry.selected_rounds > 0 for entry in entries))
        families = {entry.family for entry in entries}
        covered_families = {entry.family for entry in entries if entry.selected_rounds > 0}
        global_state = replace(
            state.global_state,
            round_id=round_id,
            round_capacity=self.round_proposal_budget,
            policy_entropy=policy_entropy,
            entry_coverage=covered_entries / max(1, len(entries)),
            family_coverage=len(covered_families) / max(1, len(families)),
        )
        next_state = PrefixPolicyState(
            version=state.version,
            entries=tuple(entries),
            global_state=global_state,
            quota=quota,
            warmup_complete=all((entry.selected_rounds > 0 for entry in entries)),
        )
        return next_state

    @staticmethod
    def _v3_normalized_features(entry: PrefixEntryState) -> dict[str, float]:
        values = {
            "unvisited": min(1.0, max(0.0, float(entry.unvisited))),
            "family_coverage_deficit": min(1.0, max(0.0, float(entry.family_coverage_deficit))),
            "uncertainty": min(1.0, max(0.0, float(entry.uncertainty))),
            "recency": min(2.0, max(0.0, float(entry.rounds_since_selected))) / 2.0,
            "recent_improvement": min(1.0, max(-1.0, float(entry.recent_improvement))),
            "reward_mean": min(1.0, max(-1.0, float(entry.reward_mean))),
            "failure_rate": min(1.0, max(0.0, float(entry.failure_rate))),
            "duplicate_invalid_rate": min(1.0, max(0.0, float(entry.duplicate_invalid_rate))),
        }
        if any((not math.isfinite(value) for value in values.values())):
            raise ValueError("v3 fixed-prior inputs must be finite")
        return values

    def _v3_selector_vector(
        self, state: PrefixPolicyState, raw_values: Sequence[float], *, residual_enabled: bool
    ) -> list[dict[str, Any]]:
        identity = self.strategy_identity
        if identity is None:
            raise AssertionError("v3 selector vector requires strategy identity")
        if len(raw_values) != self.bank_size:
            raise ValueError("v3 selector residual must cover the full canonical bank")
        raw = [float(value) for value in raw_values]
        if any((not math.isfinite(value) for value in raw)):
            raise ValueError("v3 selector residual must be finite")
        if identity["selector_mode"] == "fixed_only_v1" or not residual_enabled:
            raw = [0.0] * self.bank_size
        bound = float(identity["residual_max_abs"])
        clipped = [min(bound, max(-bound, value)) for value in raw]
        norm = math.sqrt(sum((value * value for value in clipped)))
        global_bound = float(identity["residual_global_l2"])
        if norm > global_bound and norm > 0.0:
            scale = global_bound / norm
            clipped = [value * scale for value in clipped]
        weights = {
            "unvisited": 2.0,
            "family_coverage_deficit": 1.0,
            "uncertainty": 1.0,
            "recency": 0.5,
            "recent_improvement": 0.25,
            "reward_mean": 0.25,
            "failure_rate": -0.5,
            "duplicate_invalid_rate": -0.25,
        }
        vector: list[dict[str, Any]] = []
        for index, entry in enumerate(state.entries):
            features = self._v3_normalized_features(entry)
            prior = sum((weights[name] * features[name] for name in weights))
            vector.append(
                {
                    "bank_idx": index,
                    "normalized_features": features,
                    "prior_score": prior,
                    "raw_residual": raw[index],
                    "clipped_residual": clipped[index],
                    "combined_score": prior + clipped[index],
                    "selection_class": "not_selected",
                    "surrogate_log_weight": 0.0,
                }
            )
        probabilities = _stable_probabilities([float(item["combined_score"]) for item in vector])
        for item, probability in zip(vector, probabilities, strict=True):
            item["surrogate_log_weight"] = math.log(max(probability, 1e-300))
        return vector

    def _v3_balanced_base(self, selected: Sequence[int], rotation: RotationState) -> tuple[int, ...]:
        q, remainder = divmod(self.round_proposal_budget, len(selected))
        identity = self.strategy_identity
        if identity is None or q < int(identity["per_prefix_floor"]):
            raise ValueError("v3 balanced base cannot satisfy the per-prefix floor")
        rotation_rank = {index: rank for rank, index in enumerate(rotation.order)}
        extra = set(sorted(selected, key=lambda index: (rotation_rank[index], index))[:remainder])
        return tuple((q + int(index in extra) for index in selected))

    def _v3_project_overlay(
        self, selected: Sequence[int], base_counts: Sequence[int], raw_values: Sequence[float], rotation: RotationState
    ) -> tuple[tuple[int, ...], list[dict[str, Any]], float]:
        identity = self.strategy_identity
        if identity is None:
            raise AssertionError("v3 overlay projection requires strategy identity")
        if len(raw_values) != len(selected):
            raise ValueError("v3 budget output must cover the active prefixes")
        raw = [float(value) for value in raw_values]
        if any((not math.isfinite(value) for value in raw)):
            raise ValueError("v3 budget output must be finite")
        if identity["budget_mode"] == "fixed_only_v1":
            raw = [0.0] * len(selected)
        mean = sum(raw) / len(raw)
        max_abs = int(identity["overlay_max_abs_delta"])
        centered = [min(float(max_abs), max(float(-max_abs), value - mean)) for value in raw]
        redistribution = int(identity["overlay_redistribution_l1"])
        round_change = int(identity["overlay_round_change_l1"])
        floor = int(identity["per_prefix_floor"])
        previous = self._committed_overlay
        rotation_rank = {index: rank for rank, index in enumerate(rotation.order)}
        ordered_positions = sorted(range(len(selected)), key=lambda pos: (rotation_rank[selected[pos]], selected[pos]))
        best: tuple[tuple[Any, ...], tuple[int, ...], float] | None = None

        def visit(position: int, values: list[int], total: int, l1: int) -> None:
            nonlocal best
            if l1 > redistribution:
                return
            if position == len(selected):
                if total != 0:
                    return
                full = [0] * self.bank_size
                for bank_idx, value in zip(selected, values, strict=True):
                    full[bank_idx] = value
                if sum((abs(value - prior) for value, prior in zip(full, previous, strict=True))) > round_change:
                    return
                if any((base + value < floor for base, value in zip(base_counts, values, strict=True))):
                    return
                objective = sum(((value - target) ** 2 for value, target in zip(values, centered, strict=True)))
                tie = tuple((-values[pos] for pos in ordered_positions))
                key = (objective, tie, tuple(selected))
                candidate = (key, tuple(full), objective)
                if best is None or candidate[0] < best[0]:
                    best = candidate
                return
            remaining = len(selected) - position - 1
            for value in range(-max_abs, max_abs + 1):
                next_total = total + value
                if abs(next_total) > remaining * max_abs:
                    continue
                visit(position + 1, [*values, value], next_total, l1 + abs(value))

        visit(0, [], 0, 0)
        if best is None:
            raise ValueError("v3 budget overlay constraints are infeasible")
        projected = best[1]
        active_vector = [
            {
                "bank_idx": bank_idx,
                "base_count": int(base),
                "raw_output": raw[position],
                "centered_clipped_raw": centered[position],
                "previous_delta": previous[bank_idx],
                "projected_delta": projected[bank_idx],
                "final_count": int(base) + projected[bank_idx],
            }
            for position, (bank_idx, base) in enumerate(zip(selected, base_counts, strict=True))
        ]
        return (projected, active_vector, best[2])

    def plan_round(
        self,
        round_id: int,
        *,
        selector_logits: Sequence[float] | Mapping[int, float] | None = None,
        budget_logits: Sequence[float] | Mapping[int, float] | None = None,
    ) -> PrefixRoundPlan:
        if round_id < 0:
            raise ValueError("round_id must be >= 0")
        if self._planned_order and round_id <= self._planned_order[-1]:
            raise ValueError("round_id must increase monotonically across planned rounds")
        if round_id in self._planned_rounds:
            raise ValueError(f"round {round_id} has already been planned")
        if self.schema_version == POLICY_SCHEMA_VERSION_V3 and any(
            (planned not in self._committed_rounds for planned in self._planned_rounds)
        ):
            raise RuntimeError("v3 policy forbids planning ahead of the committed round boundary")
        self._planned_pre_states[round_id] = self._planning_state
        self._planned_pre_rng_states[round_id] = self._rng.get_state().clone()
        if self.schema_version == POLICY_SCHEMA_VERSION_V3:
            self._planned_pre_overlays[round_id] = self._planning_overlay
        rotation = self._rotation(round_id)
        total_count = self.round_proposal_budget
        selected: list[int]
        reasons: list[str]
        log_probs: list[float | None]
        entropies: list[float | None]
        budget_log_weights: list[float | None] = [None] * self.active_prefix_count
        forced_count = 0
        learned_round = False
        selector_decomposition: dict[str, Any] | None = None
        budget_decomposition: dict[str, Any] | None = None
        selector_vector: list[dict[str, Any]] | None = None
        if self.schema_version == POLICY_SCHEMA_VERSION_V3:
            if selector_logits is None:
                raw_selector = self._head_logits(self.selector_mlp, tuple(range(self.bank_size)), self._planning_state)
            elif isinstance(selector_logits, Mapping):
                raw_selector = [float(selector_logits[index]) for index in range(self.bank_size)]
            elif len(selector_logits) == self.bank_size:
                raw_selector = [float(value) for value in selector_logits]
            else:
                raise ValueError("v3 selector residual must cover the full canonical bank")
            selector_vector = self._v3_selector_vector(
                self._state, raw_selector, residual_enabled=self._state.warmup_complete
            )
        if self.control == CONTROL_R:
            selected = list(rotation.order[: self.active_prefix_count])
            reasons = ["control_r_uniform_rotation"] * self.active_prefix_count
            log_probs = [None] * self.active_prefix_count
            entropies = [None] * self.active_prefix_count
        elif not self._state.warmup_complete:
            unvisited = [index for index in rotation.order if self._state.entries[index].selected_rounds == 0]
            selected = unvisited[: self.active_prefix_count]
            if len(selected) < self.active_prefix_count:
                selected.extend((index for index in rotation.order if index not in selected))
                selected = selected[: self.active_prefix_count]
            reasons = ["warmup_coverage"] * self.active_prefix_count
            log_probs = [None] * self.active_prefix_count
            entropies = [None] * self.active_prefix_count
        else:
            learned_round = True
            forced_count, quota_due, gap_due = self._forced_slots(self._planning_state.quota)
            forced = list(self._forced_indices(rotation.order, rotation, forced_count, self._planning_state.entries))
            reason = "forced_exploration_quota" if quota_due else "gap_override"
            if quota_due and gap_due:
                reason = "forced_exploration_quota+gap_override"
            reasons = [reason] * len(forced)
            log_probs = [None] * len(forced)
            entropies = [None] * len(forced)
            remaining = self.active_prefix_count - len(forced)
            available = [index for index in range(self.bank_size) if index not in forced]
            if self.schema_version == POLICY_SCHEMA_VERSION_V3:
                if selector_vector is None:
                    raise AssertionError("v3 selector vector was not prepared")
                rotation_rank = {index: rank for rank, index in enumerate(rotation.order)}
                learned = tuple(
                    sorted(
                        available,
                        key=lambda index: (
                            -float(selector_vector[index]["combined_score"]),
                            rotation_rank[index],
                            index,
                        ),
                    )[:remaining]
                )
                learned_log_probs = []
                learned_entropies = []
                remaining_available = list(available)
                for index in learned:
                    probabilities = _stable_probabilities(
                        [float(selector_vector[item]["combined_score"]) for item in remaining_available]
                    )
                    selected_position = remaining_available.index(index)
                    learned_log_probs.append(math.log(max(probabilities[selected_position], 1e-300)))
                    learned_entropies.append(-sum((value * math.log(max(value, 1e-300)) for value in probabilities)))
                    remaining_available.pop(selected_position)
            else:
                if selector_logits is None:
                    logits = self._head_logits(self.selector_mlp, tuple(range(self.bank_size)), self._planning_state)
                    logits_by_index = {index: logits[index] for index in range(self.bank_size)}
                elif isinstance(selector_logits, Mapping):
                    logits_by_index = {index: float(selector_logits[index]) for index in range(self.bank_size)}
                elif len(selector_logits) == self.bank_size:
                    logits_by_index = {index: float(selector_logits[index]) for index in range(self.bank_size)}
                elif len(selector_logits) == len(available):
                    logits_by_index = {
                        index: float(value) for index, value in zip(available, selector_logits, strict=True)
                    }
                else:
                    raise ValueError("selector logits must cover the bank or the non-forced active candidates")
                learned, learned_log_probs, learned_entropies = self._learned_indices(
                    available, logits=logits_by_index, count=remaining
                )
            selected = forced + list(learned)
            reasons.extend(["learned_exploitation"] * len(learned))
            log_probs.extend(learned_log_probs)
            entropies.extend(learned_entropies)
        if self.schema_version == POLICY_SCHEMA_VERSION_V3:
            identity = self.strategy_identity
            if identity is None or selector_vector is None:
                raise AssertionError("v3 planning requires strategy identity and selector vector")
            base_counts = self._v3_balanced_base(selected, rotation)
            if budget_logits is None:
                budget_values = self._head_logits(self.budget_mlp, tuple(selected), self._planning_state)
            else:
                budget_values = _as_float_list(budget_logits, tuple(selected))
            projected_overlay, active_budget, objective = self._v3_project_overlay(
                selected, base_counts, budget_values, rotation
            )
            counts = tuple((item["final_count"] for item in active_budget))
            if identity["budget_mode"] == "bounded_overlay_v1":
                probabilities = _stable_probabilities(budget_values)
                budget_log_weights = [math.log(max(value, 1e-300)) for value in probabilities]
            for index, reason in zip(selected, reasons, strict=True):
                selector_vector[index]["selection_class"] = reason
            selector_decomposition = {
                "schema": "SelectorDecompositionV1",
                "input_digest": _digest(self._state.to_dict()),
                "residual_enabled": bool(
                    self._planning_state.warmup_complete and identity["selector_mode"] == "adaptive_full_v1"
                ),
                "vector": selector_vector,
                "vector_digest": _digest(selector_vector),
            }
            budget_vector_digest = _digest(
                {
                    "previous_overlay": list(self._planning_overlay),
                    "projected_overlay": list(projected_overlay),
                    "active_vector": active_budget,
                }
            )
            budget_decomposition = {
                "schema": "BudgetDecompositionV1",
                "input_digest": _digest(
                    {
                        "state": self._planning_state.to_dict(),
                        "selected_bank_indices": selected,
                        "previous_overlay": self._planning_overlay,
                    }
                ),
                "previous_overlay": list(self._planning_overlay),
                "projected_overlay": list(projected_overlay),
                "active_vector": active_budget,
                "objective": objective,
                "projection_id": "deterministic_least_squares_rotation_v1",
                "tie_break": "objective_then_rotation_delta_then_selected_v1",
                "vector_digest": budget_vector_digest,
            }
            self._planning_overlay = projected_overlay
            self._planned_overlay_by_round[round_id] = projected_overlay
        elif self.control in {CONTROL_R, CONTROL_S} or not learned_round:
            if self.schema_version == POLICY_SCHEMA_VERSION:
                counts = (self.candidates_per_gpu,) * self.active_prefix_count
            else:
                counts = allocate_logical_budget(
                    selected,
                    [0.0] * len(selected),
                    total_count=total_count,
                    bank_id=self.bank_id,
                    round_id=round_id,
                    policy_seed=self.policy_seed,
                )
        else:
            if budget_logits is None:
                budget_values = self._head_logits(self.budget_mlp, tuple(selected), self._planning_state)
            else:
                budget_values = _as_float_list(budget_logits, tuple(selected))
            budget_probabilities = _stable_probabilities(budget_values)
            budget_log_weights = [math.log(max(value, 1e-300)) for value in budget_probabilities]
            allocator = (
                allocate_bounded_budget if self.schema_version == POLICY_SCHEMA_VERSION else allocate_logical_budget
            )
            counts = allocator(
                selected,
                budget_values,
                total_count=total_count,
                bank_id=self.bank_id,
                round_id=round_id,
                policy_seed=self.policy_seed,
            )
        planning_state = self._advance_state(
            self._planning_state,
            round_id,
            selected,
            counts,
            learned_round=learned_round,
            forced_count=forced_count,
            policy_entropy=sum((value for value in entropies if value is not None))
            / max(1, sum((value is not None for value in entropies))),
        )
        self._planning_state = planning_state
        self._planned_rounds.add(round_id)
        self._planned_order.append(round_id)
        action = {
            "version": self.schema_version,
            "round_id": round_id,
            "policy_version": planning_state.global_state.policy_version,
            "bank_id": self.bank_id,
            "policy_seed": self.policy_seed,
            "control": self.control,
            "selected_bank_indices": tuple(selected),
            "selection_reasons": tuple(reasons),
            "conditional_log_probs": tuple(log_probs),
            "conditional_entropies": tuple(entropies),
            "budget_log_weights": tuple(budget_log_weights),
            "counts": tuple(counts),
            "rotation_state": rotation,
            "quota_state": planning_state.quota,
            "forced_slots": forced_count,
            "learned_slots": planning_state.quota.learned_slots,
            "degenerate_full_bank": self.degenerate_full_bank,
        }
        if self.schema_version in {POLICY_SCHEMA_VERSION_V2, POLICY_SCHEMA_VERSION_V3}:
            action.update(
                {
                    "active_prefix_count_mode": self.active_prefix_count_mode,
                    "configured_active_prefix_count": self.active_prefix_count,
                    "round_proposal_budget": self.round_proposal_budget,
                }
            )
        if self.schema_version == POLICY_SCHEMA_VERSION_V3:
            action.update(
                {
                    "strategy_identity": self.strategy_identity,
                    "selector_decomposition": selector_decomposition,
                    "budget_decomposition": budget_decomposition,
                }
            )
        digest = _digest(_round_action_payload(**action))
        plan = PrefixRoundPlan(**action, logical_action_digest=digest)
        self._planned_plans[round_id] = plan
        self._planned_round_meta[round_id] = learned_round
        return plan

    select_round = plan_round

    def abort_plan(self, plan: PrefixRoundPlan) -> None:
        stored = self._require_recorded_plan(plan, operation="abort_plan")
        if stored.round_id in self._committed_rounds:
            raise ValueError(f"round {stored.round_id} is already committed")
        if not self._planned_order or self._planned_order[-1] != stored.round_id:
            raise ValueError("only the latest uncommitted hierarchical plan can be aborted")
        self._planning_state = self._planned_pre_states.pop(stored.round_id)
        rng_state = self._planned_pre_rng_states.pop(stored.round_id)
        self._rng.set_state(rng_state.clone())
        if self.schema_version == POLICY_SCHEMA_VERSION_V3:
            self._planning_overlay = self._planned_pre_overlays.pop(stored.round_id)
            self._planned_overlay_by_round.pop(stored.round_id, None)
        self._planned_order.pop()
        self._planned_rounds.remove(stored.round_id)
        self._planned_plans.pop(stored.round_id, None)
        self._planned_round_meta.pop(stored.round_id, None)
        self._typed_updated_rounds.discard(stored.round_id)

    def commit_success(self, plan: PrefixRoundPlan) -> PrefixPolicyState:
        self._require_recorded_plan(plan, operation="commit_success")
        if plan.round_id in self._committed_rounds:
            raise ValueError(f"round {plan.round_id} has already been committed")
        next_pending = next(
            (round_id for round_id in self._planned_order if round_id not in self._committed_rounds), None
        )
        if next_pending != plan.round_id:
            raise ValueError(f"round {plan.round_id} cannot commit before pending round {next_pending}")
        self._state = self._advance_state(
            self._state,
            plan.round_id,
            plan.selected_bank_indices,
            plan.counts,
            learned_round=self._planned_round_meta[plan.round_id],
            forced_count=plan.forced_slots,
            policy_entropy=sum((value for value in plan.conditional_entropies if value is not None))
            / max(1, sum((value is not None for value in plan.conditional_entropies))),
        )
        self._committed_rounds.add(plan.round_id)
        if self.schema_version == POLICY_SCHEMA_VERSION_V3:
            self._committed_overlay = self._planned_overlay_by_round[plan.round_id]
        if all((round_id in self._committed_rounds for round_id in self._planned_order)):
            self._planning_state = self._state
            if self.schema_version == POLICY_SCHEMA_VERSION_V3:
                self._planning_overlay = self._committed_overlay
        return self._state

    commit_successful_visit = commit_success
    commit_successful_plan = commit_success

    @staticmethod
    def _prepare_head_gradients(
        head: nn.Module, loss: Tensor, *, retain_graph: bool
    ) -> tuple[tuple[Tensor, ...], float]:
        if not isinstance(loss, Tensor):
            raise TypeError("head loss must be a torch.Tensor")
        if loss.numel() != 1:
            raise ValueError("head loss must be a scalar tensor")
        if not loss.requires_grad:
            raise ValueError("head loss must require gradients")
        if not bool(torch.isfinite(loss.detach()).all()):
            raise ValueError("head loss must be finite")
        parameters = tuple(head.parameters())
        gradients = torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=False)
        if any((not bool(torch.isfinite(gradient).all()) for gradient in gradients)):
            raise ValueError("head gradients must be finite")
        squared_norm = sum((float(torch.sum(gradient.detach().double() ** 2)) for gradient in gradients))
        norm = math.sqrt(squared_norm)
        scale = min(1.0, POLICY_MAX_GRAD_NORM / (norm + 1e-12))
        return (tuple((gradient.detach().clone().mul_(scale) for gradient in gradients)), norm)

    @staticmethod
    def _apply_prepared_gradients(
        head: nn.Module, optimizer: torch.optim.Optimizer, gradients: Sequence[Tensor]
    ) -> None:
        optimizer.zero_grad(set_to_none=True)
        parameters = tuple(head.parameters())
        if len(parameters) != len(gradients):
            raise AssertionError("prepared gradient count does not match head parameters")
        for parameter, gradient in zip(parameters, gradients, strict=True):
            parameter.grad = gradient.to(device=parameter.device, dtype=parameter.dtype)
        optimizer.step()

    def _require_recorded_plan(self, plan: PrefixRoundPlan, *, operation: str) -> PrefixRoundPlan:
        if plan.round_id not in self._planned_plans:
            raise ValueError(f"round {plan.round_id} was not produced by this policy")
        stored = self._planned_plans[plan.round_id]
        if (
            plan.logical_action_digest != stored.logical_action_digest
            or plan.action_payload() != stored.action_payload()
        ):
            raise ValueError(f"{operation} received a plan different from the recorded plan")
        return stored

    def verify_recorded_plan(self, plan: PrefixRoundPlan) -> None:
        stored = self._require_recorded_plan(plan, operation="verify_recorded_plan")
        if self.schema_version != POLICY_SCHEMA_VERSION_V3:
            return
        pre_state = self._planned_pre_states[stored.round_id]
        pre_overlay = self._planned_pre_overlays[stored.round_id]
        selector = dict(stored.selector_decomposition or {})
        budget = dict(stored.budget_decomposition or {})
        if selector.get("input_digest") != _digest(pre_state.to_dict()):
            raise ValueError("v3 selector input digest differs from the frozen policy pre-state")
        vector = list(selector.get("vector", ()))
        if len(vector) != len(pre_state.entries):
            raise ValueError("v3 selector input vector differs from the frozen policy pre-state")
        for index, entry in enumerate(pre_state.entries):
            if vector[index].get("normalized_features") != self._v3_normalized_features(entry):
                raise ValueError("v3 selector features differ from the frozen policy pre-state")
        expected_budget_input = _digest(
            {
                "state": pre_state.to_dict(),
                "selected_bank_indices": list(stored.selected_bank_indices),
                "previous_overlay": pre_overlay,
            }
        )
        if budget.get("input_digest") != expected_budget_input:
            raise ValueError("v3 budget input digest differs from the frozen policy pre-state")
        if tuple(budget.get("previous_overlay", ())) != tuple(pre_overlay):
            raise ValueError("v3 budget overlay differs from the frozen policy pre-state")

    def update_round(
        self, plan: PrefixRoundPlan, *, selector_loss: Tensor | None = None, budget_loss: Tensor | None = None
    ) -> dict[str, Any]:
        stored = self._require_recorded_plan(plan, operation="update_round")
        if plan.round_id not in self._committed_rounds:
            raise ValueError(f"round {plan.round_id} must be committed successfully before policy update")
        if plan.round_id in self._updated_rounds:
            raise ValueError(f"round {plan.round_id} has already been updated")
        if self.control == CONTROL_R and (selector_loss is not None or budget_loss is not None):
            raise ValueError("Control-R disables learned head updates")
        if self.control == CONTROL_S and budget_loss is not None:
            raise ValueError("Control-S disables the budget optimizer")
        learned_selection_count = sum((reason == "learned_exploitation" for reason in stored.selection_reasons))
        learned_phase = stored.learned_slots > 0
        selector_expected = learned_selection_count > 0 and self.control in {CONTROL_S2, CONTROL_S}
        budget_expected = learned_phase and self.control == CONTROL_S2
        if not selector_expected and (not budget_expected):
            raise ValueError("the committed constraint/control plan has no eligible optimizer update")

        def requires_update(round_id: int) -> bool:
            candidate = self._planned_plans[round_id]
            candidate_learned = any((reason == "learned_exploitation" for reason in candidate.selection_reasons))
            return (
                candidate_learned
                and self.control in {CONTROL_S2, CONTROL_S}
                or (candidate.learned_slots > 0 and self.control == CONTROL_S2)
            )

        next_update = next(
            (
                round_id
                for round_id in self._planned_order
                if round_id in self._committed_rounds
                and round_id not in self._updated_rounds
                and requires_update(round_id)
            ),
            None,
        )
        if next_update != plan.round_id:
            raise ValueError(f"round {plan.round_id} cannot update before committed round {next_update}")
        if (selector_loss is not None) != selector_expected:
            raise ValueError(
                "selector_loss must be provided exactly when the committed plan has learned exploitation slots"
            )
        if (budget_loss is not None) != budget_expected:
            raise ValueError("budget_loss must be provided exactly for committed learned-phase S2 plans")
        selector_gradients: tuple[Tensor, ...] | None = None
        budget_gradients: tuple[Tensor, ...] | None = None
        selector_norm = None
        budget_norm = None
        if selector_loss is not None:
            selector_gradients, selector_norm = self._prepare_head_gradients(
                self.selector_mlp, selector_loss, retain_graph=budget_loss is not None
            )
        if budget_loss is not None:
            budget_gradients, budget_norm = self._prepare_head_gradients(
                self.budget_mlp, budget_loss, retain_graph=False
            )
        selector_parameters = tuple(self.selector_mlp.parameters())
        budget_parameters = tuple(self.budget_mlp.parameters())
        parameter_snapshots = [parameter.detach().clone() for parameter in (*selector_parameters, *budget_parameters)]
        selector_optimizer_state = deepcopy(self.selector_optimizer.state_dict())
        budget_optimizer_state = deepcopy(self.budget_optimizer.state_dict())
        try:
            if selector_gradients is not None:
                self._apply_prepared_gradients(self.selector_mlp, self.selector_optimizer, selector_gradients)
            if budget_gradients is not None:
                self._apply_prepared_gradients(self.budget_mlp, self.budget_optimizer, budget_gradients)
        except Exception:
            with torch.no_grad():
                for parameter, snapshot in zip(
                    (*selector_parameters, *budget_parameters), parameter_snapshots, strict=True
                ):
                    parameter.copy_(snapshot)
            self.selector_optimizer.load_state_dict(selector_optimizer_state)
            self.budget_optimizer.load_state_dict(budget_optimizer_state)
            self.selector_optimizer.zero_grad(set_to_none=True)
            self.budget_optimizer.zero_grad(set_to_none=True)
            raise
        selector_step = selector_gradients is not None
        budget_step = budget_gradients is not None
        self._selector_steps += int(selector_step)
        self._budget_steps += int(budget_step)
        self._updated_rounds.add(plan.round_id)
        if selector_step or budget_step:
            self._state = replace(
                self._state,
                global_state=replace(
                    self._state.global_state, policy_version=self._state.global_state.policy_version + 1
                ),
            )
            self._planning_state = replace(
                self._planning_state,
                global_state=replace(
                    self._planning_state.global_state,
                    policy_version=self._planning_state.global_state.policy_version + 1,
                ),
            )
        return {
            "round_id": plan.round_id,
            "selector_step": selector_step,
            "budget_step": budget_step,
            "selector_grad_norm": selector_norm,
            "budget_grad_norm": budget_norm,
        }

    complete_round = update_round

    def snapshot_hierarchical_state(self) -> dict[str, Any]:
        return {
            "state": self._state,
            "planning_state": self._planning_state,
            "rng_state": self._rng.get_state().clone(),
            "selector_mlp": deepcopy(self.selector_mlp.state_dict()),
            "budget_mlp": deepcopy(self.budget_mlp.state_dict()),
            "selector_optimizer": deepcopy(self.selector_optimizer.state_dict()),
            "budget_optimizer": deepcopy(self.budget_optimizer.state_dict()),
            "selector_steps": self._selector_steps,
            "budget_steps": self._budget_steps,
            "planned_rounds": set(self._planned_rounds),
            "planned_order": list(self._planned_order),
            "planned_plans": dict(self._planned_plans),
            "planned_pre_states": dict(self._planned_pre_states),
            "planned_pre_rng_states": {
                round_id: state.clone() for round_id, state in self._planned_pre_rng_states.items()
            },
            "planned_pre_overlays": dict(self._planned_pre_overlays),
            "planned_overlay_by_round": dict(self._planned_overlay_by_round),
            "committed_overlay": self._committed_overlay,
            "planning_overlay": self._planning_overlay,
            "planned_round_meta": dict(self._planned_round_meta),
            "committed_rounds": set(self._committed_rounds),
            "updated_rounds": set(self._updated_rounds),
            "typed_updated_rounds": set(self._typed_updated_rounds),
            "prefix_baseline": self.prefix_baseline,
            "suffix_baseline": self.suffix_baseline,
        }

    def restore_hierarchical_state(self, snapshot: Mapping[str, Any]) -> None:
        state = snapshot["state"]
        planning_state = snapshot["planning_state"]
        self._state = PrefixPolicyState.from_dict(state) if isinstance(state, Mapping) else state
        self._planning_state = (
            PrefixPolicyState.from_dict(planning_state) if isinstance(planning_state, Mapping) else planning_state
        )
        self._rng.set_state(snapshot["rng_state"].clone())
        self.selector_mlp.load_state_dict(deepcopy(snapshot["selector_mlp"]))
        self.budget_mlp.load_state_dict(deepcopy(snapshot["budget_mlp"]))
        self.selector_optimizer.load_state_dict(deepcopy(snapshot["selector_optimizer"]))
        self.budget_optimizer.load_state_dict(deepcopy(snapshot["budget_optimizer"]))
        self._selector_steps = int(snapshot["selector_steps"])
        self._budget_steps = int(snapshot["budget_steps"])
        self._planned_rounds = {int(item) for item in snapshot["planned_rounds"]}
        self._planned_order = [int(item) for item in snapshot["planned_order"]]
        self._planned_plans = {
            int(round_id): PrefixRoundPlan.from_dict(plan) if isinstance(plan, Mapping) else plan
            for round_id, plan in snapshot["planned_plans"].items()
        }
        self._planned_pre_states = {
            int(round_id): PrefixPolicyState.from_dict(state) if isinstance(state, Mapping) else state
            for round_id, state in snapshot.get("planned_pre_states", {}).items()
        }
        self._planned_pre_rng_states = {
            int(round_id): state.clone() for round_id, state in snapshot.get("planned_pre_rng_states", {}).items()
        }
        self._planned_pre_overlays = {
            int(round_id): tuple(values) for round_id, values in snapshot.get("planned_pre_overlays", {}).items()
        }
        self._planned_overlay_by_round = {
            int(round_id): tuple(values) for round_id, values in snapshot.get("planned_overlay_by_round", {}).items()
        }
        self._committed_overlay = tuple(snapshot.get("committed_overlay", (0,) * self.bank_size))
        self._planning_overlay = tuple(snapshot.get("planning_overlay", self._committed_overlay))
        self._planned_round_meta = {
            int(round_id): bool(value) for round_id, value in snapshot["planned_round_meta"].items()
        }
        self._committed_rounds = {int(item) for item in snapshot["committed_rounds"]}
        self._updated_rounds = {int(item) for item in snapshot["updated_rounds"]}
        self._typed_updated_rounds = {int(item) for item in snapshot.get("typed_updated_rounds", set())}
        self.prefix_baseline = float(snapshot.get("prefix_baseline", 0.0))
        self.suffix_baseline = float(snapshot.get("suffix_baseline", 0.0))

    @staticmethod
    def _prepared_module_gradients(
        module: nn.Module, loss: Tensor | None
    ) -> tuple[tuple[Tensor, ...] | None, float | None]:
        if loss is None:
            return (None, None)
        if not isinstance(loss, Tensor) or loss.numel() != 1 or (not loss.requires_grad):
            raise ValueError("typed policy loss must be a scalar tensor requiring gradients")
        if not bool(torch.isfinite(loss.detach()).all()):
            raise ValueError("typed policy loss must be finite")
        parameters = tuple(module.parameters())
        raw = torch.autograd.grad(loss, parameters, allow_unused=True, retain_graph=False)
        gradients: list[Tensor] = []
        for parameter, gradient in zip(parameters, raw, strict=True):
            value = torch.zeros_like(parameter) if gradient is None else gradient
            if not bool(torch.isfinite(value.detach()).all()):
                raise ValueError("typed policy gradients must be finite")
            gradients.append(value.detach().clone())
        squared_norm = sum((float(torch.sum(value.detach().double() ** 2)) for value in gradients))
        norm = math.sqrt(squared_norm)
        scale = min(1.0, POLICY_MAX_GRAD_NORM / (norm + 1e-12))
        return (tuple((value.mul(scale) for value in gradients)), norm)

    @staticmethod
    def _log_prob_for_plan(plan: PrefixRoundPlan, logits: Tensor) -> tuple[Tensor | None, tuple[float, ...]]:
        forced = {
            index
            for index, reason in zip(plan.selected_bank_indices, plan.selection_reasons, strict=True)
            if reason != "learned_exploitation"
        }
        available = [index for index in range(logits.numel()) if index not in forced]
        terms: list[Tensor] = []
        detached: list[float] = []
        for selected, reason, recorded in zip(
            plan.selected_bank_indices, plan.selection_reasons, plan.conditional_log_probs, strict=True
        ):
            if reason != "learned_exploitation":
                continue
            if selected not in available:
                raise ValueError("plan learned selection mask is inconsistent with active candidates")
            current = torch.tensor(available, dtype=torch.long, device=logits.device)
            current_log_probs = torch.log_softmax(logits.index_select(0, current), dim=0)
            position = available.index(selected)
            term = current_log_probs[position]
            if recorded is None or not math.isclose(
                float(term.detach()), float(recorded), rel_tol=1e-05, abs_tol=1e-05
            ):
                raise ValueError("recomputed selector conditional log-probability differs from frozen plan metadata")
            terms.append(term)
            detached.append(float(term.detach()))
            available.pop(position)
        if not terms:
            return (None, tuple(detached))
        return (torch.stack(terms).mean(), tuple(detached))

    def prepare_typed_feedback(self, plan: PrefixRoundPlan, rewards: Any) -> dict[str, Any] | None:
        stored = self._require_recorded_plan(plan, operation="prepare_typed_feedback")
        if plan.round_id in self._typed_updated_rounds:
            raise ValueError(f"round {plan.round_id} has already received typed feedback")
        pre_state = self._planned_pre_states.get(plan.round_id, self._planning_state)
        all_indices = tuple(range(self.bank_size))
        features = self._feature_batch(all_indices, pre_state)
        raw_selector_logits = self.selector_mlp(features).reshape(-1)
        if self.schema_version == POLICY_SCHEMA_VERSION_V3:
            identity = self.strategy_identity
            if identity is None or stored.selector_decomposition is None:
                raise ValueError("v3 typed feedback requires strategy and selector decomposition")
            prior = torch.tensor(
                [float(item["prior_score"]) for item in stored.selector_decomposition["vector"]],
                dtype=raw_selector_logits.dtype,
                device=raw_selector_logits.device,
            )
            residual_enabled = pre_state.warmup_complete and identity["selector_mode"] == "adaptive_full_v1"
            if residual_enabled:
                residual = torch.clamp(
                    raw_selector_logits,
                    min=-float(identity["residual_max_abs"]),
                    max=float(identity["residual_max_abs"]),
                )
                norm = torch.linalg.vector_norm(residual)
                global_bound = float(identity["residual_global_l2"])
                if float(norm.detach()) > global_bound and float(norm.detach()) > 0.0:
                    residual = residual * (global_bound / norm)
            else:
                residual = torch.zeros_like(raw_selector_logits)
            selector_logits = prior + residual
            recorded_combined = torch.tensor(
                [float(item["combined_score"]) for item in stored.selector_decomposition["vector"]],
                dtype=selector_logits.dtype,
                device=selector_logits.device,
            )
            if not torch.allclose(selector_logits.detach(), recorded_combined, rtol=1e-05, atol=1e-06):
                raise ValueError("recomputed v3 combined selector score differs from frozen plan")
            selector_log_prob = None
        else:
            selector_logits = raw_selector_logits
            selector_log_prob, _ = self._log_prob_for_plan(stored, selector_logits)
        learned = [
            index
            for index, reason in zip(stored.selected_bank_indices, stored.selection_reasons, strict=True)
            if reason == "learned_exploitation"
        ]
        selector_loss = None
        selector_updates_enabled = not (
            self.schema_version == POLICY_SCHEMA_VERSION_V3
            and self.strategy_identity is not None
            and (self.strategy_identity["selector_mode"] == "fixed_only_v1")
        )
        no_success = bool(getattr(rewards, "prefix_without_success", {}))
        if learned and self.control in {CONTROL_S2, CONTROL_S} and selector_updates_enabled and (not no_success):
            advantages = [float(rewards.prefix_advantages[index]) for index in learned]
            terms: list[Tensor] = []
            forced = {
                index
                for index, reason in zip(stored.selected_bank_indices, stored.selection_reasons, strict=True)
                if reason != "learned_exploitation"
            }
            available = [index for index in all_indices if index not in forced]
            for index, advantage in zip(learned, advantages, strict=True):
                current = torch.tensor(available, dtype=torch.long, device=selector_logits.device)
                log_probs = torch.log_softmax(selector_logits.index_select(0, current), dim=0)
                position = available.index(index)
                terms.append(-float(advantage) * log_probs[position])
                available.pop(position)
            selector_loss = torch.stack(terms).mean()
        elif selector_log_prob is not None:
            selector_loss = None
        budget_loss = None
        budget_log_weights: dict[int, float] = {}
        adaptive_v3_budget = (
            self.schema_version == POLICY_SCHEMA_VERSION_V3
            and self.strategy_identity is not None
            and (self.strategy_identity["budget_mode"] == "bounded_overlay_v1")
        )
        expects_budget = adaptive_v3_budget or (
            self.schema_version != POLICY_SCHEMA_VERSION_V3 and stored.learned_slots > 0
        )
        if expects_budget and self.control == CONTROL_S2 and (not no_success):
            active = torch.tensor(stored.selected_bank_indices, dtype=torch.long, device=features.device)
            budget_logits = self.budget_mlp(features.index_select(0, active)).reshape(-1)
            budget_log_probs = torch.log_softmax(budget_logits, dim=0)
            for actual, recorded in zip(budget_log_probs, stored.budget_log_weights, strict=True):
                if recorded is None or not math.isclose(
                    float(actual.detach()), float(recorded), rel_tol=1e-05, abs_tol=1e-05
                ):
                    raise ValueError("recomputed budget log-weight differs from frozen plan metadata")
            credits = [float(rewards.prefix_rewards[index]) for index in stored.selected_bank_indices]
            centered = torch.tensor(credits, dtype=budget_log_probs.dtype, device=budget_log_probs.device)
            centered = centered - centered.mean()
            budget_loss = -(centered.detach() * budget_log_probs).mean()
            budget_log_weights = {
                index: float(value.detach())
                for index, value in zip(stored.selected_bank_indices, budget_log_probs, strict=True)
            }
        selector_gradients, selector_norm = self._prepared_module_gradients(self.selector_mlp, selector_loss)
        budget_gradients, budget_norm = self._prepared_module_gradients(self.budget_mlp, budget_loss)
        return {
            "plan": stored,
            "rewards": rewards,
            "selector_gradients": selector_gradients,
            "budget_gradients": budget_gradients,
            "selector_loss": None if selector_loss is None else float(selector_loss.detach()),
            "budget_loss": None if budget_loss is None else float(budget_loss.detach()),
            "selector_grad_norm": selector_norm,
            "budget_grad_norm": budget_norm,
            "budget_log_weights": budget_log_weights,
            "selector_step": selector_gradients is not None,
            "budget_step": budget_gradients is not None,
            **({"selector_skip_reason": "selected_prefix_without_success_feedback"} if no_success else {}),
        }

    def _update_typed_state(self, plan: PrefixRoundPlan, rewards: Any) -> None:
        self._require_recorded_plan(plan, operation="commit_typed_feedback")
        if plan.round_id in self._committed_rounds:
            raise ValueError(f"round {plan.round_id} has already been committed")
        next_pending = next(
            (round_id for round_id in self._planned_order if round_id not in self._committed_rounds), None
        )
        if next_pending != plan.round_id:
            raise ValueError(f"round {plan.round_id} cannot commit before pending round {next_pending}")
        next_state = self._advance_state(
            self._state,
            plan.round_id,
            plan.selected_bank_indices,
            plan.counts,
            learned_round=self._planned_round_meta[plan.round_id],
            forced_count=plan.forced_slots,
            policy_entropy=sum((value for value in plan.conditional_entropies if value is not None))
            / max(1, sum((value is not None for value in plan.conditional_entropies))),
        )
        entries = list(next_state.entries)
        controller_feedback_summary = bool(getattr(rewards, "controller_feedback_summary_v1", False))
        for position, bank_idx in enumerate(plan.selected_bank_indices):
            entry = entries[bank_idx]
            raw = list(rewards.prefix_candidate_rewards.get(bank_idx, ()))
            eligible_count = len(raw)
            planned_count = int(plan.counts[position])
            if controller_feedback_summary:
                failure_count = int(rewards.prefix_phase_a_failure_counts.get(bank_idx, 0))
                survivor_yield = entry.survivor_yield
            else:
                failure_count = int(rewards.prefix_failure_counts.get(bank_idx, 0))
                survivor_yield = rewards.prefix_survivor_counts.get(bank_idx, 0) / max(1, planned_count)
            if raw:
                mean_reward = sum(raw) / len(raw)
                variance = sum(((value - mean_reward) ** 2 for value in raw)) / len(raw)
                recent = mean_reward - entry.reward_mean
            else:
                mean_reward = entry.reward_mean
                variance = entry.reward_std**2
                recent = 0.0
            entries[bank_idx] = replace(
                entry,
                completed_candidates=max(0, entry.completed_candidates + eligible_count - planned_count),
                reward_mean=mean_reward,
                reward_std=math.sqrt(max(0.0, variance)),
                recent_improvement=recent,
                survivor_yield=survivor_yield,
                failure_rate=failure_count / max(1, planned_count),
            )
        self._state = PrefixPolicyState(
            version=next_state.version,
            entries=tuple(entries),
            global_state=next_state.global_state,
            quota=next_state.quota,
            warmup_complete=next_state.warmup_complete,
        )
        self._committed_rounds.add(plan.round_id)
        if self.schema_version == POLICY_SCHEMA_VERSION_V3:
            self._committed_overlay = self._planned_overlay_by_round[plan.round_id]
        if all((round_id in self._committed_rounds for round_id in self._planned_order)):
            self._planning_state = self._state
            if self.schema_version == POLICY_SCHEMA_VERSION_V3:
                self._planning_overlay = self._committed_overlay

    def apply_prepared_typed_feedback(
        self, token: Mapping[str, Any], *, optimizer_already_stepped: bool = False
    ) -> dict[str, Any]:
        plan: PrefixRoundPlan = token["plan"]
        rewards = token["rewards"]
        parameters = tuple(self.selector_mlp.parameters()) + tuple(self.budget_mlp.parameters())
        parameter_snapshots = [parameter.detach().clone() for parameter in parameters]
        selector_optimizer_state = deepcopy(self.selector_optimizer.state_dict())
        budget_optimizer_state = deepcopy(self.budget_optimizer.state_dict())
        selector_step = bool(token.get("selector_step"))
        budget_step = bool(token.get("budget_step"))
        try:
            if selector_step:
                self._apply_prepared_gradients(self.selector_mlp, self.selector_optimizer, token["selector_gradients"])
            if budget_step:
                self._apply_prepared_gradients(self.budget_mlp, self.budget_optimizer, token["budget_gradients"])
            self._update_typed_state(plan, rewards)
            self._typed_updated_rounds.add(plan.round_id)
            self._selector_steps += int(selector_step)
            self._budget_steps += int(budget_step)
            any_step = selector_step or budget_step or optimizer_already_stepped
            if any_step:
                next_version = self._state.global_state.policy_version + 1
                self._state = replace(
                    self._state, global_state=replace(self._state.global_state, policy_version=next_version)
                )
                self._planning_state = replace(
                    self._planning_state,
                    global_state=replace(self._planning_state.global_state, policy_version=next_version),
                )
            self.prefix_baseline = float(rewards.prefix_baseline_after)
            self.suffix_baseline = float(rewards.suffix_baseline_after)
        except Exception:
            with torch.no_grad():
                for parameter, snapshot in zip(parameters, parameter_snapshots, strict=True):
                    parameter.copy_(snapshot)
            self.selector_optimizer.load_state_dict(selector_optimizer_state)
            self.budget_optimizer.load_state_dict(budget_optimizer_state)
            self.selector_optimizer.zero_grad(set_to_none=True)
            self.budget_optimizer.zero_grad(set_to_none=True)
            raise
        return {
            "selector_step": selector_step,
            "budget_step": budget_step,
            "global_step": bool(selector_step or budget_step or optimizer_already_stepped),
            "selector_optimizer_steps": self._selector_steps,
            "budget_optimizer_steps": self._budget_steps,
            "selector_loss": token.get("selector_loss"),
            "budget_loss": token.get("budget_loss"),
            "selector_grad_norm": token.get("selector_grad_norm"),
            "budget_grad_norm": token.get("budget_grad_norm"),
            **({"selector_skip_reason": token["selector_skip_reason"]} if "selector_skip_reason" in token else {}),
        }

    def commit_typed_feedback(
        self, plan: PrefixRoundPlan, rewards: Any, *, suffix_step: bool = False
    ) -> dict[str, Any]:
        self._update_typed_state(plan, rewards)
        self._typed_updated_rounds.add(plan.round_id)
        if suffix_step:
            next_version = self._state.global_state.policy_version + 1
            self._state = replace(
                self._state, global_state=replace(self._state.global_state, policy_version=next_version)
            )
            self._planning_state = replace(
                self._planning_state,
                global_state=replace(self._planning_state.global_state, policy_version=next_version),
            )
        self.prefix_baseline = float(rewards.prefix_baseline_after)
        self.suffix_baseline = float(rewards.suffix_baseline_after)
        return {"selector_step": False, "budget_step": False, "global_step": bool(suffix_step)}

    def tensor_checkpoint_payload(self) -> dict[str, Any]:
        return {
            "selector_mlp": deepcopy(self.selector_mlp.state_dict()),
            "budget_mlp": deepcopy(self.budget_mlp.state_dict()),
            "selector_optimizer": deepcopy(self.selector_optimizer.state_dict()),
            "budget_optimizer": deepcopy(self.budget_optimizer.state_dict()),
            "rng_state": self._rng.get_state().clone(),
        }

    def restore_checkpoint(
        self, state_payload: Mapping[str, Any], tensor_payload: Mapping[str, Any] | None = None
    ) -> None:
        if int(state_payload.get("schema_version", -1)) != self.schema_version:
            raise ValueError("checkpoint policy schema does not match configured policy mode")
        expected_state_keys = {
            "schema_version",
            "bank_id",
            "bank_size",
            "gpu_count",
            "policy_seed",
            "control",
            "candidates_per_gpu",
            "degenerate_full_bank",
            "feature_schema",
            "state",
            "planning_state",
            "pending_plans",
            "rng_state",
            "selector_mlp",
            "budget_mlp",
            "selector_optimizer_steps",
            "budget_optimizer_steps",
        }
        if self.schema_version in {POLICY_SCHEMA_VERSION_V2, POLICY_SCHEMA_VERSION_V3}:
            expected_state_keys = expected_state_keys - {"gpu_count", "candidates_per_gpu"} | {
                "active_prefix_count_mode",
                "active_prefix_count",
                "round_proposal_budget",
                "prefix_baseline",
                "suffix_baseline",
            }
            if self.schema_version == POLICY_SCHEMA_VERSION_V3:
                expected_state_keys |= {"strategy_identity", "committed_overlay", "planning_overlay"}
            if state_payload.get("active_prefix_count_mode") != ACTIVE_PREFIX_COUNT_FIXED_LOGICAL_V2:
                raise ValueError("v2/v3 checkpoint policy mode mismatch")
            if state_payload.get("active_prefix_count") != self.active_prefix_count:
                raise ValueError("v2/v3 checkpoint active prefix count mismatch")
            if state_payload.get("round_proposal_budget") != self.round_proposal_budget:
                raise ValueError("v2/v3 checkpoint round proposal budget mismatch")
            if self.schema_version == POLICY_SCHEMA_VERSION_V3:
                if _validated_strategy_identity(state_payload.get("strategy_identity")) != self.strategy_identity:
                    raise ValueError("v3 checkpoint strategy identity mismatch")
                committed_overlay = tuple(state_payload.get("committed_overlay", ()))
                planning_overlay = tuple(state_payload.get("planning_overlay", ()))
                if len(committed_overlay) != self.bank_size or len(planning_overlay) != self.bank_size:
                    raise ValueError("v3 checkpoint overlay state has wrong bank dimension")
        elif any(
            (
                key in state_payload
                for key in ("active_prefix_count_mode", "active_prefix_count", "round_proposal_budget")
            )
        ):
            raise ValueError("v1 checkpoint policy cannot carry v2 workload fields")
        _validate_serialized_keys(state_payload, expected_state_keys, scope="checkpoint policy")
        if state_payload.get("bank_id") != self.bank_id or state_payload.get("bank_size") != self.bank_size:
            raise ValueError("checkpoint policy bank identity mismatch")
        if state_payload.get("policy_seed") != self.policy_seed or state_payload.get("control") != self.control:
            raise ValueError("checkpoint policy static identity mismatch")
        if state_payload.get("feature_schema") != self.feature_schema.to_dict():
            raise ValueError("checkpoint policy feature schema mismatch")
        if self.schema_version == POLICY_SCHEMA_VERSION and (
            state_payload.get("gpu_count") != self.gpu_count
            or state_payload.get("candidates_per_gpu") != self.candidates_per_gpu
        ):
            raise ValueError("v1 checkpoint policy workload identity mismatch")
        state = PrefixPolicyState.from_dict(state_payload["state"])
        planning_payload = state_payload.get("planning_state", state_payload["state"])
        planning_state = PrefixPolicyState.from_dict(planning_payload)
        if state.version != self.schema_version or planning_state.version != self.schema_version:
            raise ValueError("checkpoint policy state version mismatch")
        if self.schema_version == POLICY_SCHEMA_VERSION_V3:
            validate_v3_checkpoint_overlay_state(state_payload)
        tensor = dict(tensor_payload or {})
        if tensor.get("selector_mlp") is not None:
            self.selector_mlp.load_state_dict(tensor["selector_mlp"])
        if tensor.get("budget_mlp") is not None:
            self.budget_mlp.load_state_dict(tensor["budget_mlp"])
        if tensor.get("selector_optimizer") is not None:
            self.selector_optimizer.load_state_dict(tensor["selector_optimizer"])
        if tensor.get("budget_optimizer") is not None:
            self.budget_optimizer.load_state_dict(tensor["budget_optimizer"])
        if tensor.get("rng_state") is not None:
            self._rng.set_state(tensor["rng_state"].clone())
        self._state = state
        self._planning_state = planning_state
        self._planned_rounds.clear()
        self._planned_order.clear()
        self._planned_plans.clear()
        self._planned_pre_states.clear()
        self._planned_pre_rng_states.clear()
        self._planned_pre_overlays.clear()
        self._planned_overlay_by_round.clear()
        self._planned_round_meta.clear()
        self._committed_rounds.clear()
        self._updated_rounds.clear()
        self._typed_updated_rounds.clear()
        committed_round = int(state.global_state.round_id)
        if committed_round >= 0 and (state.global_state.round_id > 0 or state.warmup_complete):
            for round_id in range(committed_round + 1):
                self._planned_rounds.add(round_id)
                self._committed_rounds.add(round_id)
                self._updated_rounds.add(round_id)
                self._planned_order.append(round_id)
        self._selector_steps = int(state_payload.get("selector_optimizer_steps", self._selector_steps))
        self._budget_steps = int(state_payload.get("budget_optimizer_steps", self._budget_steps))
        self.prefix_baseline = float(state_payload.get("prefix_baseline", 0.0))
        self.suffix_baseline = float(state_payload.get("suffix_baseline", 0.0))
        if self.schema_version == POLICY_SCHEMA_VERSION_V3:
            self._committed_overlay = tuple(state_payload["committed_overlay"])
            self._planning_overlay = tuple(state_payload["planning_overlay"])
        else:
            self._committed_overlay = (0,) * self.bank_size
            self._planning_overlay = self._committed_overlay

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "bank_id": self.bank_id,
            "bank_size": self.bank_size,
            "gpu_count": self.gpu_count,
            "policy_seed": self.policy_seed,
            "control": self.control,
            "candidates_per_gpu": self.candidates_per_gpu,
            "degenerate_full_bank": self.degenerate_full_bank,
            "feature_schema": self.feature_schema.to_dict(),
            "state": self._state.to_dict(),
            "planning_state": self._planning_state.to_dict(),
            "pending_plans": [
                self._planned_plans[round_id].to_dict()
                for round_id in self._planned_order
                if round_id not in self._committed_rounds
            ],
            "rng_state": list(self.rng_state),
            "selector_mlp": [parameter.detach().cpu().tolist() for parameter in self.selector_mlp.parameters()],
            "budget_mlp": [parameter.detach().cpu().tolist() for parameter in self.budget_mlp.parameters()],
            "selector_optimizer_steps": self._selector_steps,
            "budget_optimizer_steps": self._budget_steps,
        }
        if self.schema_version in {POLICY_SCHEMA_VERSION_V2, POLICY_SCHEMA_VERSION_V3}:
            payload.update(
                {
                    "active_prefix_count_mode": self.active_prefix_count_mode,
                    "active_prefix_count": self.active_prefix_count,
                    "round_proposal_budget": self.round_proposal_budget,
                    "prefix_baseline": self.prefix_baseline,
                    "suffix_baseline": self.suffix_baseline,
                }
            )
            if self.schema_version == POLICY_SCHEMA_VERSION_V3:
                payload.update(
                    {
                        "strategy_identity": dict(self.strategy_identity or {}),
                        "committed_overlay": list(self._committed_overlay),
                        "planning_overlay": list(self._planning_overlay),
                    }
                )
            payload.pop("gpu_count")
            payload.pop("candidates_per_gpu")
        return payload

    @property
    def logical_identity(self) -> dict[str, Any]:
        if self.schema_version == POLICY_SCHEMA_VERSION:
            return {
                "schema_version": POLICY_SCHEMA_VERSION,
                "feature_schema_version": self.feature_schema.version,
                "control": self.control,
                "bank_id": self.bank_id,
                "bank_size": self.bank_size,
                "gpu_count": self.gpu_count,
                "candidates_per_gpu": self.candidates_per_gpu,
                "policy_seed": self.policy_seed,
                "active_prefix_count_mode": ACTIVE_PREFIX_COUNT_FIXED_GPU,
            }
        payload = {
            "schema_version": self.schema_version,
            "policy_state_version": self.schema_version,
            "checkpoint_schema_version": self.schema_version,
            "feature_schema_version": self.feature_schema.version,
            "feature_schema": self.feature_schema.to_dict(),
            "control": self.control,
            "bank_id": self.bank_id,
            "bank_size": self.bank_size,
            "policy_seed": self.policy_seed,
            "active_prefix_count_mode": ACTIVE_PREFIX_COUNT_FIXED_LOGICAL_V2,
            "active_prefix_count": self.active_prefix_count,
            "round_proposal_budget": self.round_proposal_budget,
        }
        if self.schema_version == POLICY_SCHEMA_VERSION_V3:
            payload["strategy_identity"] = dict(self.strategy_identity or {})
        return payload


@dataclass(frozen=True, slots=True)
class _PolicyEntry:
    bank_idx: int
    operator: str
    family: str
    prefix_node_count: int
    compute_depth: int
    boundary_count: int


def hierarchical_policy_metadata(
    *,
    control: str,
    policy_seed: int,
    bank_source: str = "canonical_operator_cover_v1",
    artifacts_required: bool = True,
    active_prefix_count_mode: str = ACTIVE_PREFIX_COUNT_FIXED_GPU,
    active_prefix_count: int | None = None,
    round_proposal_budget: int | None = None,
    strategy_identity_v1: Mapping[str, Any] | None = None,
    selection_mode: str | None = None,
    expansion_enabled: bool = False,
    expansion_max_new_entries: int = 8,
    round_schedule: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from swiftgnas.policy.bank16_contract import BALANCED_BANK_SOURCE, balanced_recipe_payload
    from swiftgnas.policy.prefix_policy_bank import (
        COMMON16_BANK_SOURCE,
        COMMON36_BANK_SOURCE,
        COMMON144_BANK_SOURCE,
        COMMON400_BANK_SOURCE,
    )
    from swiftgnas.policy.seeded_catalog import SEEDED_CATALOG_SOURCE, seeded_catalog_recipe_payload

    if control not in POLICY_CONTROLS:
        raise ValueError(f"control must be one of {sorted(POLICY_CONTROLS)}, got {control!r}")
    _legal_bank_sources = {
        "canonical_operator_cover_v1",
        BALANCED_BANK_SOURCE,
        SEEDED_CATALOG_SOURCE,
        COMMON16_BANK_SOURCE,
        COMMON36_BANK_SOURCE,
        COMMON144_BANK_SOURCE,
        COMMON400_BANK_SOURCE,
        "common_gat_per_head_core_bank_v1",
        "balanced_prefix24_v1",
        "common_full_axes_independent_v1",
    }
    if bank_source not in _legal_bank_sources:
        raise ValueError(
            f"hierarchical_v1 requires bank_source='canonical_operator_cover_v1' or '{BALANCED_BANK_SOURCE}', got {bank_source!r}"
        )
    if policy_seed < 0:
        raise ValueError("policy_seed must be >= 0")
    if not artifacts_required:
        raise ValueError("hierarchical_v1 requires policy artifacts/observability")
    if active_prefix_count_mode not in ACTIVE_PREFIX_COUNT_MODES:
        raise ValueError("unknown active prefix count mode")
    if active_prefix_count_mode == ACTIVE_PREFIX_COUNT_FIXED_GPU:
        if active_prefix_count is not None or round_proposal_budget is not None:
            raise ValueError("fixed_gpu metadata cannot carry explicit P/B")
        schema_version = POLICY_SCHEMA_VERSION
    else:
        if (
            isinstance(active_prefix_count, bool)
            or not isinstance(active_prefix_count, int)
            or active_prefix_count <= 0
        ):
            raise ValueError("fixed_logical_v2 metadata requires active_prefix_count > 0")
        if (
            isinstance(round_proposal_budget, bool)
            or not isinstance(round_proposal_budget, int)
            or round_proposal_budget < MIN_PREFIX_COUNT * active_prefix_count
        ):
            raise ValueError("fixed_logical_v2 metadata requires round_proposal_budget >= 3P")
        schema_version = (
            POLICY_SCHEMA_VERSION_V3
            if _validated_strategy_identity(strategy_identity_v1) is not None
            else POLICY_SCHEMA_VERSION_V2
        )
    payload = {
        "schema_version": schema_version,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "mode": "hierarchical_v1",
        "control": control,
        "bank_source": bank_source,
        "active_prefix_count_mode": active_prefix_count_mode,
        "policy_seed": int(policy_seed),
        "artifacts_required": bool(artifacts_required),
        "bank": {
            "source": bank_source,
            "schema_version": 1,
            "family_map_version": "v1",
            "prefix_depth": 1,
            "size": "derived",
            "identity_status": "runtime_builder_not_executed",
            **({"recipe": balanced_recipe_payload()} if bank_source == BALANCED_BANK_SOURCE else {}),
        },
        "persistence_mode": "final_only",
        "checkpoint": {"status": "disabled_by_persistence_mode", "persistence_mode": "final_only"},
        "online_archive": {
            "status": "in_memory_not_persisted",
            "scope": "committed_proposals",
            "reconstructable": False,
        },
    }
    if schema_version in {POLICY_SCHEMA_VERSION_V2, POLICY_SCHEMA_VERSION_V3}:
        payload["active_prefix_count"] = active_prefix_count
        payload["round_proposal_budget"] = round_proposal_budget
    if schema_version == POLICY_SCHEMA_VERSION_V3:
        payload["strategy_identity"] = dict(strategy_identity_v1 or {})
    if bank_source == SEEDED_CATALOG_SOURCE:
        from swiftgnas.policy.seeded_catalog_policy import (
            SELECTION_MODE_FIXED_RULE,
            SELECTION_MODES,
            SeededExpansionConfig,
        )

        if selection_mode not in SELECTION_MODES:
            raise ValueError("seeded catalog metadata requires an explicit seeded selection mode")
        if selection_mode == SELECTION_MODE_FIXED_RULE and expansion_enabled:
            raise ValueError("fixed-rule seeded catalog metadata cannot enable expansion")
        expansion = SeededExpansionConfig(enabled=expansion_enabled, max_new_entries=expansion_max_new_entries)
        payload.update(
            schema="SeededCatalogPolicyMetadataV1",
            feature_schema_version="seeded_catalog_features_v1",
            selection_mode=selection_mode,
            selector_rule="fixed_rotation"
            if selection_mode == SELECTION_MODE_FIXED_RULE
            else "masked_sampling_without_replacement",
            expansion=expansion.to_dict(),
        )
        payload["bank"].update(size=40, initial_entry_count=16, recipe=seeded_catalog_recipe_payload())
    if bank_source in {"balanced_prefix24_v1", "common_full_axes_independent_v1"}:
        from swiftgnas.policy.bank24 import initial_recipe

        payload["bank"].update(size=336, domain="common_gat_per_head_full_axes_v1")
        if bank_source == "balanced_prefix24_v1":
            if selection_mode != "roundwise_prefix_explore_reuse_v1":
                raise ValueError("bank24 metadata requires the roundwise selection mode")
            payload.update(schema="RoundwisePolicyMetadataV1", selection_mode=selection_mode)
            payload["bank"].update(initial_entry_count=24, recipe=[list(x) for x in initial_recipe()])
            if round_schedule is not None and round_schedule.get("initial_recipe_id") is not None:
                from swiftgnas.policy.bank24 import INITIAL16_RECIPE_ID, INITIAL16_RECIPE_INDICES

                if round_schedule["initial_recipe_id"] != INITIAL16_RECIPE_ID:
                    raise ValueError("unknown roundwise initial recipe identity")
                recipe = initial_recipe()
                payload["bank"].update(
                    initial_entry_count=16,
                    initial_recipe_id=INITIAL16_RECIPE_ID,
                    recipe=[list(recipe[i]) for i in INITIAL16_RECIPE_INDICES],
                )
            if round_schedule is not None and round_schedule.get("proposal_budgets") is not None:
                payload["round_proposal_budgets"] = list(round_schedule["proposal_budgets"])
    return payload


PrefixPolicy = HierarchicalPrefixPolicy
EntryPolicyState = PrefixEntryState
GlobalState = GlobalPolicyState
__all__ = [
    "CANDIDATES_PER_GPU",
    "ACTIVE_PREFIX_COUNT_FIXED_GPU",
    "ACTIVE_PREFIX_COUNT_FIXED_LOGICAL_V2",
    "ACTIVE_PREFIX_COUNT_MODES",
    "CONTROL_R",
    "CONTROL_S",
    "CONTROL_S2",
    "COUNT_FEATURES",
    "EXPLORATION_QUOTA",
    "FEATURE_SCHEMA_VERSION",
    "FeatureSchema",
    "GlobalPolicyState",
    "HierarchicalPrefixPolicy",
    "MAX_FORCED_ROUND_GAP",
    "MAX_PREFIX_COUNT",
    "MIN_PREFIX_COUNT",
    "POLICY_HIDDEN_WIDTH",
    "POLICY_LEARNING_RATE",
    "POLICY_SCHEMA_VERSION_V2",
    "POLICY_SCHEMA_VERSION_V3",
    "POLICY_MAX_GRAD_NORM",
    "POLICY_SCHEMA_VERSION",
    "PrefixEntryState",
    "PrefixPolicy",
    "PrefixPolicyState",
    "PrefixRoundPlan",
    "QuotaState",
    "RotationState",
    "allocate_bounded_budget",
    "allocate_logical_budget",
    "allocate_prefix_budget",
    "allocate_prefix_counts",
    "build_feature_tensor",
    "hierarchical_policy_metadata",
]
