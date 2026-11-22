from __future__ import annotations
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

FIDELITY_BUDGET_SCHEMA = "FidelityBudgetV1"
RUNTIME_CALIBRATED_FROZEN_V1 = "runtime_calibrated_frozen_v1"
STAGED_EXIT_FROZEN_V1 = "staged_exit_frozen_v1"
FULL_TRAIN_ONLINE_V1 = "full_train_online_v1"
FEEDBACK_UNIFORM_AT1 = "uniform_at1"
FEEDBACK_SURVIVORS_CENSORED = "survivors_censored"
FEEDBACK_MIXED = "mixed"
STAGED_FEEDBACK_MODES = (FEEDBACK_UNIFORM_AT1, FEEDBACK_SURVIVORS_CENSORED, FEEDBACK_MIXED)
DEFAULT_STAGED_FEEDBACK_MODE = FEEDBACK_SURVIVORS_CENSORED
SURVIVOR_COUNT_ALL = "all"


def is_budget_fidelity(mode: Any) -> bool:
    return mode in (RUNTIME_CALIBRATED_FROZEN_V1, STAGED_EXIT_FROZEN_V1)


BUDGET_FIDELITIES = frozenset({RUNTIME_CALIBRATED_FROZEN_V1, STAGED_EXIT_FROZEN_V1})
BUDGET_STAGE_FIXED_CONTROL = "fixed_control"
BUDGET_STAGE_CALIBRATING = "calibrating"
BUDGET_STAGE_STEADY_E_STAR = "steady_e_star"
BUDGET_STAGE_STEADY_EMAX = "steady_emax"
BUDGET_STAGE_REVIEW = "review"
BUDGET_STAGE_FALLBACK_EMAX = "fallback_emax"
BUDGET_STAGE_STAGED_EXIT = "staged_exit"
BUDGET_STAGE_STAGED_SURVIVOR = "staged_exit_survivor"
BUDGET_STAGE_STAGED_PRUNED = "staged_exit_pruned"
BUDGET_STAGE_FULL_TRAIN_ONLINE = "online_full_train"
_PHASE_FIXED_CONTROL = "fixed_control"
_PHASE_CALIBRATING = "calibrating"
_PHASE_STEADY_E_STAR = "steady_e_star"
_PHASE_STEADY_EMAX = "steady_emax"
_PHASE_FALLBACK = "fallback"
_PHASE_STAGED_EXIT = "staged_exit"


def _is_positive_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and (value >= 1)


def _is_survivor_count(value: Any) -> bool:
    return value == SURVIVOR_COUNT_ALL or _is_positive_int(value)


def _finite_unit_score(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"budget score {name} must be numeric")
    score = float(value)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"budget score {name} must be finite and in [0, 1]")
    return score


@dataclass(frozen=True, slots=True)
class FidelityBudgetConfigV1:
    depths: tuple[int, ...]
    fixed_depth: int | None = None
    calibration_rounds: int | None = None
    shortlist_ratio: float | None = None
    overlap_threshold: float | None = None
    review_start_rounds: tuple[int, ...] = ()
    survivor_count: int | str | None = None
    feedback_mode: str | None = None
    full_train_baseline: bool = False

    def __post_init__(self) -> None:
        for name in ("depths", "review_start_rounds"):
            if not isinstance(getattr(self, name), (list, tuple)):
                raise ValueError(f"fidelity_budget.{name} must be a list or tuple of integers")
        object.__setattr__(self, "depths", tuple(self.depths))
        object.__setattr__(self, "review_start_rounds", tuple(self.review_start_rounds))
        if not self.depths or any(
            (isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in self.depths)
        ):
            raise ValueError("fidelity_budget.depths must be a non-empty list of positive integers")
        if any((self.depths[i] >= self.depths[i + 1] for i in range(len(self.depths) - 1))):
            raise ValueError("fidelity_budget.depths must be strictly increasing")
        if not isinstance(self.full_train_baseline, bool):
            raise ValueError("fidelity_budget.full_train_baseline must be a boolean")
        if self.full_train_baseline:
            if len(self.depths) != 1:
                raise ValueError("full-train baseline fidelity_budget requires exactly depths=[full_train_epochs]")
            if any(
                (
                    getattr(self, name) is not None
                    for name in (
                        "fixed_depth",
                        "calibration_rounds",
                        "shortlist_ratio",
                        "overlap_threshold",
                        "survivor_count",
                        "feedback_mode",
                    )
                )
            ):
                raise ValueError("full-train baseline fidelity_budget forbids every exit/calibration/fixed field")
            if self.review_start_rounds:
                raise ValueError("full-train baseline fidelity_budget forbids review_start_rounds")
            return
        staged = self.survivor_count is not None or self.feedback_mode is not None
        if staged:
            if len(self.depths) != 2:
                raise ValueError("staged-exit fidelity_budget requires exactly depths=[screen_depth, survivor_depth]")
            if self.fixed_depth is not None:
                raise ValueError("staged-exit fidelity_budget forbids fixed_depth")
            if any(
                (
                    getattr(self, name) is not None
                    for name in ("calibration_rounds", "shortlist_ratio", "overlap_threshold")
                )
            ):
                raise ValueError("staged-exit fidelity_budget forbids the calibration fields")
            if self.review_start_rounds:
                raise ValueError("staged-exit fidelity_budget forbids review_start_rounds")
            if not _is_survivor_count(self.survivor_count):
                raise ValueError("staged-exit fidelity_budget.survivor_count must be a positive integer or 'all'")
            mode = DEFAULT_STAGED_FEEDBACK_MODE if self.feedback_mode is None else self.feedback_mode
            if mode not in STAGED_FEEDBACK_MODES:
                raise ValueError(
                    f"staged-exit fidelity_budget.feedback_mode must be one of {list(STAGED_FEEDBACK_MODES)}"
                )
            object.__setattr__(self, "feedback_mode", mode)
            return
        if self.depths[0] != 1:
            raise ValueError("fidelity_budget.depths must include 1")
        if self.fixed_depth is not None:
            calibration_fields_present = any(
                (
                    getattr(self, name) is not None
                    for name in ("calibration_rounds", "shortlist_ratio", "overlap_threshold")
                )
            )
            if calibration_fields_present:
                raise ValueError(
                    "fidelity_budget fixed-depth control accepts only depths/fixed_depth; calibration fields are forbidden"
                )
            if self.review_start_rounds:
                raise ValueError("fidelity_budget fixed-depth control forbids review_start_rounds")
            if not _is_positive_int(self.fixed_depth):
                raise ValueError("fidelity_budget.fixed_depth must be a positive integer")
            if self.fixed_depth not in self.depths:
                raise ValueError("fidelity_budget.fixed_depth must be one of depths")
            return
        for name in ("calibration_rounds", "shortlist_ratio", "overlap_threshold"):
            if getattr(self, name) is None:
                raise ValueError(f"calibrated fidelity_budget requires {name}")
        if not _is_positive_int(self.calibration_rounds):
            raise ValueError("fidelity_budget.calibration_rounds must be a positive integer")
        ratio = self.shortlist_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ValueError("fidelity_budget.shortlist_ratio must be a number")
        if not 0.0 < float(ratio) < 1.0:
            raise ValueError("fidelity_budget.shortlist_ratio must satisfy 0 < r < 1")
        object.__setattr__(self, "shortlist_ratio", float(ratio))
        threshold = self.overlap_threshold
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("fidelity_budget.overlap_threshold must be a number")
        if not 0.0 < float(threshold) <= 1.0:
            raise ValueError("fidelity_budget.overlap_threshold must satisfy 0 < tau <= 1")
        object.__setattr__(self, "overlap_threshold", float(threshold))
        starts = self.review_start_rounds
        if any((isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in starts)):
            raise ValueError("fidelity_budget.review_start_rounds must be zero-based non-negative integers")
        if list(starts) != sorted(starts) or len(set(starts)) != len(starts):
            raise ValueError("fidelity_budget.review_start_rounds must be strictly increasing")

    @property
    def emax(self) -> int:
        return max(self.depths)

    @property
    def is_fixed_control(self) -> bool:
        return self.fixed_depth is not None

    @property
    def is_staged_exit(self) -> bool:
        return self.survivor_count is not None

    @property
    def is_full_train_baseline(self) -> bool:
        return bool(self.full_train_baseline)

    @property
    def full_train_epochs(self) -> int:
        if not self.is_full_train_baseline:
            raise ValueError("full_train_epochs is defined only for the full-train baseline usage")
        return self.depths[0]

    @property
    def screen_depth(self) -> int:
        if not self.is_staged_exit:
            raise ValueError("screen_depth is defined only for the staged-exit usage")
        return self.depths[0]

    @property
    def survivor_depth(self) -> int:
        if not self.is_staged_exit:
            raise ValueError("survivor_depth is defined only for the staged-exit usage")
        return self.depths[-1]

    def validate_run_bounds(self, *, num_rounds: int) -> None:
        if not _is_positive_int(num_rounds):
            raise ValueError("budget run validation requires a positive num_rounds")
        if self.is_fixed_control or self.is_staged_exit or self.is_full_train_baseline:
            return
        span = int(self.calibration_rounds or 0)
        if span > num_rounds:
            raise ValueError(
                f"fidelity_budget initial calibration window exceeds the planned round budget ({span} > {num_rounds})"
            )
        previous_end = span
        for start in self.review_start_rounds:
            if start < previous_end:
                raise ValueError(
                    f"fidelity_budget review window at round {start} overlaps or precedes the required committed window end ({previous_end})"
                )
            if start + span > num_rounds:
                raise ValueError(
                    f"fidelity_budget review window at round {start} exceeds the planned round budget ({start + span} > {num_rounds})"
                )
            previous_end = start + span

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"schema": FIDELITY_BUDGET_SCHEMA, "depths": list(self.depths)}
        if self.is_full_train_baseline:
            payload["full_train_baseline"] = True
            return payload
        if self.is_fixed_control:
            payload["fixed_depth"] = int(self.fixed_depth or 0)
            return payload
        if self.is_staged_exit:
            payload["survivor_count"] = self.survivor_count
            payload["feedback_mode"] = str(self.feedback_mode or DEFAULT_STAGED_FEEDBACK_MODE)
            return payload
        payload.update(
            {
                "calibration_rounds": int(self.calibration_rounds or 0),
                "shortlist_ratio": float(self.shortlist_ratio or 0.0),
                "overlap_threshold": float(self.overlap_threshold or 0.0),
                "review_start_rounds": [int(value) for value in self.review_start_rounds],
            }
        )
        return payload

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None) -> FidelityBudgetConfigV1:
        if payload is None:
            raise ValueError("fidelity_budget is required for the runtime-budget prototype preset")
        if not isinstance(payload, Mapping):
            raise ValueError("fidelity_budget must be a mapping")
        allowed = {
            "schema",
            "depths",
            "fixed_depth",
            "calibration_rounds",
            "shortlist_ratio",
            "overlap_threshold",
            "review_start_rounds",
            "survivor_count",
            "feedback_mode",
            "full_train_baseline",
        }
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ValueError(f"fidelity_budget rejects unknown fields: {unknown!r}")
        if payload.get("schema", FIDELITY_BUDGET_SCHEMA) != FIDELITY_BUDGET_SCHEMA:
            raise ValueError("fidelity_budget schema must be FidelityBudgetV1")
        if "depths" not in payload:
            raise ValueError("fidelity_budget requires depths")
        if "full_train_baseline" in payload:
            if type(payload["full_train_baseline"]) is not bool:
                raise ValueError("fidelity_budget.full_train_baseline must be a boolean")
            if payload["full_train_baseline"] and set(payload) - {"schema", "depths", "full_train_baseline"}:
                raise ValueError("full-train baseline fidelity_budget accepts only depths/full_train_baseline")
        if "fixed_depth" in payload:
            if not _is_positive_int(payload["fixed_depth"]):
                raise ValueError("fidelity_budget.fixed_depth must be a positive integer")
            if set(payload) - {"schema", "depths", "fixed_depth"}:
                raise ValueError("fidelity_budget fixed-depth control accepts only depths/fixed_depth")
        if "survivor_count" in payload or "feedback_mode" in payload:
            staged_keys = {"schema", "depths", "survivor_count", "feedback_mode"}
            if set(payload) - staged_keys:
                raise ValueError("staged-exit fidelity_budget accepts only depths/survivor_count/feedback_mode")
            survivor_count = payload.get("survivor_count")
            if not _is_survivor_count(survivor_count):
                raise ValueError("staged-exit fidelity_budget.survivor_count must be a positive integer or 'all'")
            feedback_mode = payload.get("feedback_mode", DEFAULT_STAGED_FEEDBACK_MODE)
            if feedback_mode not in STAGED_FEEDBACK_MODES:
                raise ValueError(
                    f"staged-exit fidelity_budget.feedback_mode must be one of {list(STAGED_FEEDBACK_MODES)}"
                )
        return cls(
            depths=payload["depths"],
            fixed_depth=payload.get("fixed_depth"),
            calibration_rounds=payload.get("calibration_rounds"),
            shortlist_ratio=payload.get("shortlist_ratio"),
            overlap_threshold=payload.get("overlap_threshold"),
            review_start_rounds=payload.get("review_start_rounds", ()),
            survivor_count=payload.get("survivor_count"),
            feedback_mode=payload.get("feedback_mode"),
            full_train_baseline=bool(payload.get("full_train_baseline", False)),
        )


def shortlist_k(candidate_count: int, *, ratio: float) -> int | None:
    if candidate_count < 1:
        return None
    k = math.ceil(float(ratio) * candidate_count)
    if k < 2:
        k = 2
    if not 2 <= k < candidate_count:
        return None
    return k


def shortlist_top_k(scores: Mapping[str, float], *, k: int) -> tuple[str, ...]:
    ordered = sorted(scores, key=lambda proposal_id: (-float(scores[proposal_id]), proposal_id))
    return tuple(ordered[:k])


def topk_overlap(first: Sequence[str], second: Sequence[str]) -> float:
    if not first or len(first) != len(second):
        raise ValueError("top-k overlap requires equally sized non-empty shortlists")
    overlap = len(set(first) & set(second))
    return overlap / len(first)


@dataclass(frozen=True, slots=True)
class ShortlistSelectionV1:
    selected_depth: int
    emax: int
    shortlist_k: int | None
    overlap_by_depth: tuple[tuple[int, float], ...]
    reason: str

    @property
    def is_emax(self) -> bool:
        return self.selected_depth == self.emax


def select_shortlist_depth(
    scores_by_depth: Mapping[int, Mapping[str, float]],
    *,
    depths: Sequence[int],
    shortlist_ratio: float,
    overlap_threshold: float,
) -> ShortlistSelectionV1:
    emax = max((int(value) for value in depths))
    ordered_depths = sorted((int(value) for value in depths))
    reference_scores = scores_by_depth.get(emax)
    if reference_scores is None or not reference_scores:
        return ShortlistSelectionV1(emax, emax, None, (), "missing_emax_scores")
    k = shortlist_k(len(reference_scores), ratio=float(shortlist_ratio))
    if k is None:
        return ShortlistSelectionV1(emax, emax, None, (), "insufficient_sample")
    id_set = set(reference_scores)
    reference_top = shortlist_top_k(reference_scores, k=k)
    overlap_rows: list[tuple[int, float]] = []
    for depth in ordered_depths:
        if depth == emax:
            overlap_rows.append((depth, 1.0))
            continue
        depth_scores = scores_by_depth.get(depth)
        if depth_scores is None or set(depth_scores) != id_set:
            overlap_rows.append((depth, 0.0))
            continue
        depth_top = shortlist_top_k(depth_scores, k=k)
        overlap_rows.append((depth, topk_overlap(reference_top, depth_top)))
    for depth, overlap in overlap_rows:
        if depth != emax and overlap >= float(overlap_threshold):
            return ShortlistSelectionV1(depth, emax, k, tuple(overlap_rows), "shallow_depth_qualified")
    return ShortlistSelectionV1(emax, emax, k, tuple(overlap_rows), "no_qualifying_shallow_depth")


@dataclass(frozen=True, slots=True)
class RoundBudgetRequestV1:
    round_id: int
    target_epoch: int
    score_epoch: int
    eval_depths: tuple[int, ...]
    budget_stage: str
    survivor_count: int | str | None = None
    feedback_mode: str | None = None

    @property
    def is_staged_exit(self) -> bool:
        return self.survivor_count is not None

    @property
    def screen_epoch(self) -> int:
        if not self.is_staged_exit:
            raise ValueError("screen_epoch is defined only for staged-exit requests")
        return min(self.eval_depths)

    def __post_init__(self) -> None:
        object.__setattr__(self, "eval_depths", tuple(sorted(set((int(value) for value in self.eval_depths)))))
        if isinstance(self.round_id, bool) or not isinstance(self.round_id, int) or self.round_id < 0:
            raise ValueError("budget request round_id must be a non-negative integer")
        for name in ("target_epoch", "score_epoch"):
            if not _is_positive_int(getattr(self, name)):
                raise ValueError(f"budget request {name} must be a positive integer")
        if self.score_epoch > self.target_epoch:
            raise ValueError("budget request score_epoch cannot exceed target_epoch")
        if not self.eval_depths or any(
            (
                isinstance(value, bool) or not isinstance(value, int) or value < 1 or (value > self.target_epoch)
                for value in self.eval_depths
            )
        ):
            raise ValueError("budget request eval_depths must be non-empty epochs within [1, target_epoch]")
        if self.score_epoch not in self.eval_depths:
            raise ValueError("budget request eval_depths must include score_epoch")
        if self.survivor_count is not None:
            if not _is_survivor_count(self.survivor_count):
                raise ValueError("staged-exit budget request survivor_count must be a positive integer or 'all'")
            if self.feedback_mode not in STAGED_FEEDBACK_MODES:
                raise ValueError("staged-exit budget request requires a known feedback_mode")
            if len(self.eval_depths) != 2 or self.eval_depths[-1] != self.target_epoch:
                raise ValueError("staged-exit budget request eval_depths must be exactly (screen, survivor)")
            if self.score_epoch != self.target_epoch:
                raise ValueError("staged-exit budget request score_epoch must be the survivor depth")
        elif self.feedback_mode is not None:
            raise ValueError("budget request feedback_mode requires survivor_count (staged-exit)")
        if self.budget_stage not in {
            BUDGET_STAGE_FIXED_CONTROL,
            BUDGET_STAGE_CALIBRATING,
            BUDGET_STAGE_STEADY_E_STAR,
            BUDGET_STAGE_STEADY_EMAX,
            BUDGET_STAGE_REVIEW,
            BUDGET_STAGE_FALLBACK_EMAX,
            BUDGET_STAGE_STAGED_EXIT,
        }:
            raise ValueError(f"unknown budget stage {self.budget_stage!r}")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "round_id": self.round_id,
            "target_epoch": self.target_epoch,
            "score_epoch": self.score_epoch,
            "eval_depths": list(self.eval_depths),
            "budget_stage": self.budget_stage,
        }
        if self.survivor_count is not None:
            payload["survivor_count"] = self.survivor_count
            payload["feedback_mode"] = self.feedback_mode
        return payload


@dataclass(frozen=True, slots=True)
class BudgetSelectionEntryV1:
    selection_score: float
    selection_epochs: int
    feedback_score: float
    score_epochs: int
    trained_epochs: int
    budget_stage: str
    survivor: bool = True


@dataclass(frozen=True, slots=True)
class BudgetPendingCommitV1:
    round_id: int
    stage: str
    selection_entries: tuple[tuple[str, BudgetSelectionEntryV1], ...]
    window_summary: Mapping[str, Any] | None
    transition: Mapping[str, Any] | None
    merged_window_scores: Mapping[str, Mapping[int, float]] | None = None
    window_rounds_seen: int = 0


def _normalize_round_results(
    results: Mapping[str, Mapping[int, float]], *, proposal_ids: Sequence[str], request: RoundBudgetRequestV1
) -> dict[str, dict[int, float]]:
    expected = set(proposal_ids)
    observed = set(results)
    if observed != expected:
        missing = sorted(expected - observed)
        unknown = sorted(observed - expected)
        raise ValueError(
            f"budget round {request.round_id} result ID coverage mismatch: missing={missing!r}, unknown={unknown!r}"
        )
    normalized: dict[str, dict[int, float]] = {}
    required_epochs = set(request.eval_depths)
    for proposal_id in sorted(expected):
        row = results[proposal_id]
        if not isinstance(row, Mapping):
            raise ValueError(f"budget round {request.round_id} result for {proposal_id!r} is not a score mapping")
        scores: dict[int, float] = {}
        for raw_epoch, raw_score in row.items():
            if isinstance(raw_epoch, bool) or not isinstance(raw_epoch, int):
                raise ValueError(f"budget round {request.round_id} score epoch for {proposal_id!r} must be an integer")
            scores[int(raw_epoch)] = _finite_unit_score(raw_score, name=f"{proposal_id}@{raw_epoch}")
        missing_epochs = sorted(required_epochs - set(scores))
        if missing_epochs:
            raise ValueError(
                f"budget round {request.round_id} result for {proposal_id!r} misses required epochs {missing_epochs!r}"
            )
        normalized[proposal_id] = scores
    return normalized


class BudgetControllerV1:
    def __init__(self, config: FidelityBudgetConfigV1, *, num_rounds: int) -> None:
        config.validate_run_bounds(num_rounds=self._validated_num_rounds(num_rounds))
        self.config = config
        self.num_rounds = int(num_rounds)
        self._phase = (
            _PHASE_FIXED_CONTROL
            if config.is_fixed_control
            else _PHASE_STAGED_EXIT
            if config.is_staged_exit
            else _PHASE_CALIBRATING
        )
        self._e_star: int | None = None
        self._rounds_committed = 0
        self._selection: dict[str, BudgetSelectionEntryV1] = {}
        self._window_scores: dict[str, dict[int, float]] = {}
        self._window_rounds_seen = 0
        self._window_span = int(config.calibration_rounds or 0)
        self._window_kind = "calibration" if not config.is_fixed_control else ""
        self._active_review_start: int | None = None
        self._pending_review_starts = list(config.review_start_rounds) if not config.is_fixed_control else []
        self._window_history: list[dict[str, Any]] = []
        self._fallback_active = False

    @staticmethod
    def _validated_num_rounds(num_rounds: Any) -> int:
        if not _is_positive_int(num_rounds):
            raise ValueError("budget controller requires a positive num_rounds")
        return int(num_rounds)

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def e_star(self) -> int | None:
        return self._e_star

    @property
    def rounds_committed(self) -> int:
        return self._rounds_committed

    def window_plan(self) -> list[dict[str, Any]]:
        if self.config.is_fixed_control:
            return [
                {
                    "kind": "fixed_control",
                    "first_round": 0,
                    "end_round_exclusive": self.num_rounds,
                    "depth": int(self.config.fixed_depth or 0),
                }
            ]
        if self.config.is_staged_exit:
            return [
                {
                    "kind": "staged_exit",
                    "first_round": 0,
                    "end_round_exclusive": self.num_rounds,
                    "screen_depth": self.config.screen_depth,
                    "survivor_depth": self.config.survivor_depth,
                    "survivor_count": self.config.survivor_count,
                    "feedback_mode": self.config.feedback_mode,
                }
            ]
        span = int(self.config.calibration_rounds or 0)
        plan = [{"kind": "calibration", "first_round": 0, "end_round_exclusive": span, "depth": self.config.emax}]
        for start in self.config.review_start_rounds:
            plan.append(
                {"kind": "review", "first_round": start, "end_round_exclusive": start + span, "depth": self.config.emax}
            )
        return plan

    def request_for_round(self, round_id: int) -> RoundBudgetRequestV1:
        if isinstance(round_id, bool) or not isinstance(round_id, int) or round_id != self._rounds_committed:
            raise ValueError(
                f"budget round request must follow committed order: expected {self._rounds_committed}, got {round_id!r}"
            )
        if self._phase == _PHASE_FIXED_CONTROL:
            depth = int(self.config.fixed_depth or 0)
            return RoundBudgetRequestV1(
                round_id=round_id,
                target_epoch=depth,
                score_epoch=depth,
                eval_depths=(depth,),
                budget_stage=BUDGET_STAGE_FIXED_CONTROL,
            )
        if self._phase == _PHASE_STAGED_EXIT:
            return RoundBudgetRequestV1(
                round_id=round_id,
                target_epoch=self.config.survivor_depth,
                score_epoch=self.config.survivor_depth,
                eval_depths=(self.config.screen_depth, self.config.survivor_depth),
                budget_stage=BUDGET_STAGE_STAGED_EXIT,
                survivor_count=self.config.survivor_count,
                feedback_mode=self.config.feedback_mode,
            )
        emax = self.config.emax
        if self._phase == _PHASE_CALIBRATING:
            return RoundBudgetRequestV1(
                round_id=round_id,
                target_epoch=emax,
                score_epoch=emax,
                eval_depths=tuple(sorted(self.config.depths)),
                budget_stage=BUDGET_STAGE_CALIBRATING,
            )
        if self._phase == _PHASE_FALLBACK or self._phase == _PHASE_STEADY_EMAX:
            return RoundBudgetRequestV1(
                round_id=round_id,
                target_epoch=emax,
                score_epoch=emax,
                eval_depths=(emax,),
                budget_stage=BUDGET_STAGE_FALLBACK_EMAX if self._phase == _PHASE_FALLBACK else BUDGET_STAGE_STEADY_EMAX,
            )
        e_star = int(self._e_star or emax)
        if self._in_active_review_window(round_id):
            return RoundBudgetRequestV1(
                round_id=round_id,
                target_epoch=emax,
                score_epoch=e_star,
                eval_depths=(e_star, emax),
                budget_stage=BUDGET_STAGE_REVIEW,
            )
        return RoundBudgetRequestV1(
            round_id=round_id,
            target_epoch=e_star,
            score_epoch=e_star,
            eval_depths=(e_star,),
            budget_stage=BUDGET_STAGE_STEADY_E_STAR,
        )

    def _in_active_review_window(self, round_id: int) -> bool:
        if self._active_review_start is None:
            return False
        start = int(self._active_review_start)
        return start <= round_id < start + self._window_span

    def prepare_commit(
        self,
        round_id: int,
        *,
        proposal_ids: Sequence[str],
        results: Mapping[str, Mapping[int, float]],
        trained_epochs: Mapping[str, int] | None = None,
    ) -> BudgetPendingCommitV1:
        request = self.request_for_round(round_id)
        if request.is_staged_exit:
            return self._prepare_staged_commit(
                round_id, request, proposal_ids=proposal_ids, results=results, trained_epochs=trained_epochs
            )
        normalized = _normalize_round_results(results, proposal_ids=proposal_ids, request=request)
        entries: dict[str, BudgetSelectionEntryV1] = {}
        window_summary: dict[str, Any] | None = None
        transition: dict[str, Any] | None = None
        merged_scores: dict[str, dict[int, float]] | None = None
        rounds_seen = self._window_rounds_seen
        if request.budget_stage not in {BUDGET_STAGE_CALIBRATING, BUDGET_STAGE_REVIEW}:
            for proposal_id, scores in normalized.items():
                feedback = scores[request.score_epoch]
                entries[proposal_id] = BudgetSelectionEntryV1(
                    selection_score=feedback,
                    selection_epochs=request.score_epoch,
                    feedback_score=feedback,
                    score_epochs=request.score_epoch,
                    trained_epochs=request.target_epoch,
                    budget_stage=request.budget_stage,
                )
        else:
            merged_scores = {pid: dict(buffer) for pid, buffer in self._window_scores.items()}
            for proposal_id, scores in normalized.items():
                buffer = merged_scores.setdefault(proposal_id, {})
                for epoch, score in scores.items():
                    buffer[epoch] = score
                feedback = scores[request.score_epoch]
                entries[proposal_id] = BudgetSelectionEntryV1(
                    selection_score=feedback,
                    selection_epochs=request.score_epoch,
                    feedback_score=feedback,
                    score_epochs=request.score_epoch,
                    trained_epochs=request.target_epoch,
                    budget_stage=request.budget_stage,
                )
            rounds_seen += 1
            if rounds_seen >= self._window_span:
                window_summary, transition = self._close_window(request, merged_scores)
        return BudgetPendingCommitV1(
            round_id=round_id,
            stage=request.budget_stage,
            selection_entries=tuple(sorted(entries.items())),
            window_summary=window_summary,
            transition=transition,
            merged_window_scores=merged_scores,
            window_rounds_seen=rounds_seen,
        )

    def _prepare_staged_commit(
        self,
        round_id: int,
        request: RoundBudgetRequestV1,
        *,
        proposal_ids: Sequence[str],
        results: Mapping[str, Mapping[int, float]],
        trained_epochs: Mapping[str, int] | None,
    ) -> BudgetPendingCommitV1:
        screen = request.screen_epoch
        survivor_depth = request.target_epoch
        mode = str(request.feedback_mode)
        if trained_epochs is None:
            raise ValueError(f"staged-exit round {round_id} requires the per-candidate trained_epochs mapping")
        expected = set(proposal_ids)
        observed = set(results) | set(trained_epochs)
        if observed != expected or set(results) != expected:
            missing = sorted(expected - set(results))
            unknown = sorted(set(results) - expected)
            raise ValueError(
                f"staged-exit round {round_id} result ID coverage mismatch: missing={missing!r}, unknown={unknown!r}"
            )
        entries: dict[str, BudgetSelectionEntryV1] = {}
        for proposal_id in sorted(expected):
            row = results[proposal_id]
            if not isinstance(row, Mapping):
                raise ValueError(f"staged-exit round {round_id} result for {proposal_id!r} is not a score mapping")
            scores = {
                int(epoch): _finite_unit_score(score, name=f"{proposal_id}@{epoch}")
                for epoch, score in row.items()
                if not isinstance(epoch, bool) and isinstance(epoch, int)
            }
            if set(scores) != set(row):
                raise ValueError(f"staged-exit round {round_id} score epochs for {proposal_id!r} must be integers")
            trained = trained_epochs[proposal_id]
            if isinstance(trained, bool) or not isinstance(trained, int):
                raise ValueError(f"staged-exit round {round_id} trained_epochs for {proposal_id!r} must be an integer")
            if trained == survivor_depth:
                survivor = True
                required = (screen, survivor_depth)
            elif trained == screen:
                survivor = False
                required = (screen,)
            else:
                raise ValueError(
                    f"staged-exit round {round_id} candidate {proposal_id!r} has illegal trained_epochs {trained} (expected {screen} or {survivor_depth})"
                )
            if sorted(scores) != sorted(required):
                raise ValueError(
                    f"staged-exit round {round_id} candidate {proposal_id!r} must carry exactly the scores {required!r}, got {sorted(scores)!r}"
                )
            if survivor:
                feedback_epoch = screen if mode == FEEDBACK_UNIFORM_AT1 else survivor_depth
                entries[proposal_id] = BudgetSelectionEntryV1(
                    selection_score=scores[survivor_depth],
                    selection_epochs=survivor_depth,
                    feedback_score=scores[feedback_epoch],
                    score_epochs=feedback_epoch,
                    trained_epochs=survivor_depth,
                    budget_stage=BUDGET_STAGE_STAGED_SURVIVOR,
                    survivor=True,
                )
            else:
                entries[proposal_id] = BudgetSelectionEntryV1(
                    selection_score=scores[screen],
                    selection_epochs=screen,
                    feedback_score=scores[screen],
                    score_epochs=screen,
                    trained_epochs=screen,
                    budget_stage=BUDGET_STAGE_STAGED_PRUNED,
                    survivor=False,
                )
        return BudgetPendingCommitV1(
            round_id=round_id,
            stage=request.budget_stage,
            selection_entries=tuple(sorted(entries.items())),
            window_summary=None,
            transition=None,
            merged_window_scores=None,
            window_rounds_seen=0,
        )

    def _close_window(
        self, request: RoundBudgetRequestV1, window_scores: Mapping[str, Mapping[int, float]]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if self._window_kind == "calibration":
            scores_by_depth: dict[int, dict[str, float]] = {}
            for proposal_id, buffer in window_scores.items():
                for epoch, score in buffer.items():
                    scores_by_depth.setdefault(int(epoch), {})[str(proposal_id)] = float(score)
            selection = select_shortlist_depth(
                scores_by_depth,
                depths=self.config.depths,
                shortlist_ratio=float(self.config.shortlist_ratio or 0.0),
                overlap_threshold=float(self.config.overlap_threshold or 0.0),
            )
            e_star = selection.selected_depth
            summary = {
                "schema": "BudgetCalibrationWindowV1",
                "kind": "calibration",
                "candidate_count": len(window_scores),
                "shortlist_k": selection.shortlist_k,
                "overlap_by_depth": [[depth, overlap] for depth, overlap in selection.overlap_by_depth],
                "selected_depth": e_star,
                "emax": selection.emax,
                "reason": selection.reason,
            }
            projection: dict[str, float] = {}
            for proposal_id, buffer in window_scores.items():
                projection[proposal_id] = buffer[e_star]
            if e_star == self.config.emax:
                transition = {
                    "phase": _PHASE_STEADY_EMAX,
                    "e_star": e_star,
                    "skip_reviews": True,
                    "reason": selection.reason,
                }
            else:
                transition = {
                    "phase": _PHASE_STEADY_E_STAR,
                    "e_star": e_star,
                    "skip_reviews": False,
                    "reason": selection.reason,
                }
            summary["selection_projection_epochs"] = e_star
            summary["projection_scores"] = {pid: score for pid, score in sorted(projection.items())}
            return (summary, {"transition": transition, "projection": projection})
        e_star = int(self._e_star or self.config.emax)
        emax = self.config.emax
        ratio = float(self.config.shortlist_ratio or 0.0)
        threshold = float(self.config.overlap_threshold or 0.0)
        depth_scores = {pid: buffer[e_star] for pid, buffer in window_scores.items()}
        emax_scores = {pid: buffer[emax] for pid, buffer in window_scores.items()}
        k = shortlist_k(len(depth_scores), ratio=ratio)
        if k is None:
            summary = {
                "schema": "BudgetReviewWindowV1",
                "kind": "review",
                "candidate_count": len(window_scores),
                "shortlist_k": None,
                "overlap": None,
                "outcome": "fallback_insufficient_sample",
                "e_star": e_star,
                "emax": emax,
            }
            return (
                summary,
                {"transition": {"phase": _PHASE_FALLBACK, "e_star": e_star, "skip_reviews": True}, "projection": None},
            )
        e_top = shortlist_top_k(depth_scores, k=k)
        emax_top = shortlist_top_k(emax_scores, k=k)
        overlap = topk_overlap(e_top, emax_top)
        if overlap >= threshold:
            summary = {
                "schema": "BudgetReviewWindowV1",
                "kind": "review",
                "candidate_count": len(window_scores),
                "shortlist_k": k,
                "overlap": overlap,
                "outcome": "pass",
                "e_star": e_star,
                "emax": emax,
            }
            return (
                summary,
                {
                    "transition": {"phase": _PHASE_STEADY_E_STAR, "e_star": e_star, "skip_reviews": False},
                    "projection": None,
                },
            )
        summary = {
            "schema": "BudgetReviewWindowV1",
            "kind": "review",
            "candidate_count": len(window_scores),
            "shortlist_k": k,
            "overlap": overlap,
            "outcome": "fallback_overlap_below_threshold",
            "e_star": e_star,
            "emax": emax,
        }
        return (
            summary,
            {"transition": {"phase": _PHASE_FALLBACK, "e_star": e_star, "skip_reviews": True}, "projection": None},
        )

    def apply_commit(self, pending: BudgetPendingCommitV1) -> None:
        if pending.round_id != self._rounds_committed:
            raise ValueError("budget pending commit does not match the committed round cursor")
        if pending.merged_window_scores is not None:
            self._window_scores = {pid: dict(buffer) for pid, buffer in pending.merged_window_scores.items()}
            self._window_rounds_seen = int(pending.window_rounds_seen)
        for proposal_id, entry in pending.selection_entries:
            self._selection[proposal_id] = entry
        transition_payload: dict[str, Any] | None = pending.transition
        if transition_payload is not None:
            transition = transition_payload["transition"]
            projection = transition_payload["projection"]
            if projection is not None:
                for proposal_id, score in projection.items():
                    prior = self._selection[proposal_id]
                    self._selection[proposal_id] = BudgetSelectionEntryV1(
                        selection_score=float(score),
                        selection_epochs=int(transition["e_star"]),
                        feedback_score=prior.feedback_score,
                        score_epochs=prior.score_epochs,
                        trained_epochs=prior.trained_epochs,
                        budget_stage=prior.budget_stage,
                    )
            phase = transition["phase"]
            if phase == _PHASE_FALLBACK:
                self._fallback_active = True
                self._pending_review_starts = []
                self._active_review_start = None
            elif phase == _PHASE_STEADY_EMAX:
                self._pending_review_starts = []
                self._active_review_start = None
            self._phase = phase
            self._e_star = int(transition["e_star"]) if transition.get("e_star") is not None else self._e_star
            self._window_scores = {}
            self._window_rounds_seen = 0
            self._window_kind = ""
        if pending.window_summary is not None:
            self._window_history.append(dict(pending.window_summary))
            self._window_scores = {}
            self._window_rounds_seen = 0
        self._rounds_committed += 1
        self._maybe_open_review_window()

    def _maybe_open_review_window(self) -> None:
        if self._phase != _PHASE_STEADY_E_STAR or not self._pending_review_starts:
            return
        start = self._pending_review_starts[0]
        if start == self._rounds_committed:
            self._pending_review_starts.pop(0)
            self._active_review_start = start
            self._window_kind = "review"
            self._window_scores = {}
            self._window_rounds_seen = 0
        elif start < self._rounds_committed:
            raise RuntimeError("budget review window start was skipped by the committed round cursor")

    def selection_view(self) -> Mapping[str, BudgetSelectionEntryV1]:
        return dict(self._selection)

    def archive_view(self) -> Mapping[str, BudgetSelectionEntryV1]:
        if not self.config.is_staged_exit:
            return dict(self._selection)
        return {proposal_id: entry for proposal_id, entry in self._selection.items() if entry.survivor}

    def summary(self) -> dict[str, Any]:
        stage_counts: dict[str, int] = {}
        epochs_counts: dict[int, int] = {}
        for entry in self._selection.values():
            stage_counts[entry.budget_stage] = stage_counts.get(entry.budget_stage, 0) + 1
            epochs_counts[entry.selection_epochs] = epochs_counts.get(entry.selection_epochs, 0) + 1
        payload: dict[str, Any] = {
            "schema": "BudgetSearchSummaryV1",
            "config": self.config.to_dict(),
            "num_rounds": self.num_rounds,
            "rounds_committed": self._rounds_committed,
            "final_phase": self._phase,
            "e_star": self._e_star,
            "fallback_active": self._fallback_active,
            "candidate_count": len(self._selection),
            "selection_stage_counts": dict(sorted(stage_counts.items())),
            "selection_epochs_counts": {str(epoch): count for epoch, count in sorted(epochs_counts.items())},
            "windows": [dict(item) for item in self._window_history],
            "window_plan": self.window_plan(),
        }
        if self.config.is_staged_exit:
            survivors = sum((1 for entry in self._selection.values() if entry.survivor))
            payload["staged_exit"] = {
                "screen_depth": self.config.screen_depth,
                "survivor_depth": self.config.survivor_depth,
                "survivor_count_per_group": self.config.survivor_count,
                "feedback_mode": self.config.feedback_mode,
                "survivor_total": survivors,
                "pruned_total": len(self._selection) - survivors,
            }
        return payload


__all__ = [
    "BUDGET_FIDELITIES",
    "BUDGET_STAGE_CALIBRATING",
    "BUDGET_STAGE_FALLBACK_EMAX",
    "BUDGET_STAGE_FIXED_CONTROL",
    "BUDGET_STAGE_FULL_TRAIN_ONLINE",
    "BUDGET_STAGE_REVIEW",
    "BUDGET_STAGE_STAGED_EXIT",
    "BUDGET_STAGE_STAGED_PRUNED",
    "BUDGET_STAGE_STAGED_SURVIVOR",
    "BUDGET_STAGE_STEADY_E_STAR",
    "BUDGET_STAGE_STEADY_EMAX",
    "BudgetControllerV1",
    "BudgetPendingCommitV1",
    "BudgetSelectionEntryV1",
    "DEFAULT_STAGED_FEEDBACK_MODE",
    "FEEDBACK_MIXED",
    "FEEDBACK_SURVIVORS_CENSORED",
    "FEEDBACK_UNIFORM_AT1",
    "FIDELITY_BUDGET_SCHEMA",
    "FULL_TRAIN_ONLINE_V1",
    "FidelityBudgetConfigV1",
    "RUNTIME_CALIBRATED_FROZEN_V1",
    "RoundBudgetRequestV1",
    "ShortlistSelectionV1",
    "STAGED_EXIT_FROZEN_V1",
    "STAGED_FEEDBACK_MODES",
    "SURVIVOR_COUNT_ALL",
    "is_budget_fidelity",
    "select_shortlist_depth",
    "shortlist_k",
    "shortlist_top_k",
    "topk_overlap",
]
