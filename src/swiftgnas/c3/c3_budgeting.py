from __future__ import annotations
import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

Context = tuple[Any, ...]
ContextFn = Callable[[Mapping[str, Any]], Context]
ScoreFn = Callable[[Mapping[str, Any]], float]
CostFn = Callable[[Mapping[str, Any]], float]
ACTION_KEEP_FULL = "keep_full"
ACTION_DOWNSAMPLE = "downsample"
ACTION_PRUNE = "prune"
ACTION_INACTIVE = "inactive"
STRATEGY_QUALITY_COST = "quality_cost"
STRATEGY_QUALITY_ONLY = "quality_only"
STRATEGY_COST_ONLY = "cost_only"
STRATEGY_SOFT_BUDGET = "soft_budget"
STRATEGY_INACTIVE = "inactive"


def format_context(context: Sequence[Any]) -> str:
    return "||".join((str(part) for part in context))


@dataclass(frozen=True, slots=True)
class C3Policy:
    granularity: str
    strategy: str
    objective: str
    epsilon_regret: float
    min_samples: int
    actions: dict[str, str]
    inactive_reason: str | None
    diagnostics: dict[str, Any]
    thresholds: dict[str, float]

    def action_for(self, context: Sequence[Any]) -> str:
        if self.inactive_reason is not None:
            return ACTION_INACTIVE
        return self.actions.get(format_context(context), ACTION_KEEP_FULL)

    def action_counts(self) -> dict[str, int]:
        counts = Counter(self.actions.values())
        for action in (ACTION_KEEP_FULL, ACTION_DOWNSAMPLE, ACTION_PRUNE, ACTION_INACTIVE):
            counts.setdefault(action, 0)
        return dict(counts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "granularity": self.granularity,
            "strategy": self.strategy,
            "objective": self.objective,
            "epsilon_regret": self.epsilon_regret,
            "min_samples": self.min_samples,
            "actions": dict(self.actions),
            "action_counts": self.action_counts(),
            "inactive_reason": self.inactive_reason,
            "diagnostics": self.diagnostics,
            "thresholds": self.thresholds,
        }


def compute_context_stats(
    records: Sequence[Mapping[str, Any]], *, context_fn: ContextFn, score_fn: ScoreFn, cost_fn: CostFn
) -> dict[Context, dict[str, float]]:
    groups: dict[Context, list[float]] = {}
    costs: dict[Context, list[float]] = {}
    for record in records:
        context = tuple(context_fn(record))
        groups.setdefault(context, []).append(float(score_fn(record)))
        costs.setdefault(context, []).append(float(cost_fn(record)))
    stats: dict[Context, dict[str, float]] = {}
    for context, scores in groups.items():
        context_costs = costs[context]
        stats[context] = {
            "mean_score": statistics.mean(scores),
            "std_score": statistics.stdev(scores) if len(scores) > 1 else 0.0,
            "max_score": max(scores),
            "mean_cost": statistics.mean(context_costs),
            "sample_count": len(scores),
        }
    return stats


def diagnose_contexts(
    records: Sequence[Mapping[str, Any]],
    *,
    granularity: str,
    context_fn: ContextFn,
    score_fn: ScoreFn,
    cost_fn: CostFn,
    min_samples: int,
) -> tuple[dict[str, Any], dict[Context, dict[str, float]]]:
    stats = compute_context_stats(records, context_fn=context_fn, score_fn=score_fn, cost_fn=cost_fn)
    sample_counts = [int(s["sample_count"]) for s in stats.values()]
    mean_scores = [s["mean_score"] for s in stats.values()]
    mean_costs = [s["mean_cost"] for s in stats.values()]
    if stats:
        median_samples = statistics.median(sample_counts)
        low_sample_contexts = sum((1 for count in sample_counts if count < min_samples))
        eligible_contexts = len(stats) - low_sample_contexts
        median_score = statistics.median(mean_scores)
        median_cost = statistics.median(mean_costs)
        score_std = statistics.stdev(mean_scores) if len(mean_scores) > 1 else 0.0
        cost_std = statistics.stdev(mean_costs) if len(mean_costs) > 1 else 0.0
        quality_cost_correlation = _pearson(mean_scores, mean_costs)
    else:
        median_samples = 0.0
        low_sample_contexts = 0
        eligible_contexts = 0
        median_score = 0.0
        median_cost = 0.0
        score_std = 0.0
        cost_std = 0.0
        quality_cost_correlation = 0.0
    low_quality_contexts = 0
    low_quality_high_cost_contexts = 0
    low_quality_low_cost_contexts = 0
    high_cost_contexts = 0
    for ctx_stats in stats.values():
        low_quality = ctx_stats["mean_score"] < median_score
        high_cost = ctx_stats["mean_cost"] > median_cost
        if high_cost:
            high_cost_contexts += 1
        if low_quality:
            low_quality_contexts += 1
            if high_cost:
                low_quality_high_cost_contexts += 1
            else:
                low_quality_low_cost_contexts += 1
    total_contexts = len(stats)
    diagnostics = {
        "granularity": granularity,
        "record_count": len(records),
        "context_count": total_contexts,
        "median_samples_per_context": float(median_samples),
        "min_samples_per_context": min(sample_counts) if sample_counts else 0,
        "low_sample_contexts": low_sample_contexts,
        "low_sample_context_ratio": low_sample_contexts / total_contexts if total_contexts else 1.0,
        "eligible_contexts": eligible_contexts,
        "median_context_score": median_score,
        "median_context_cost": median_cost,
        "context_score_std": score_std,
        "context_cost_std": cost_std,
        "quality_cost_correlation": quality_cost_correlation,
        "low_quality_contexts": low_quality_contexts,
        "low_quality_high_cost_contexts": low_quality_high_cost_contexts,
        "low_quality_low_cost_contexts": low_quality_low_cost_contexts,
        "high_cost_contexts": high_cost_contexts,
    }
    return (diagnostics, stats)


def select_c3_policy(
    warmup_records: Sequence[Mapping[str, Any]],
    *,
    candidate_granularities: Mapping[str, ContextFn],
    score_fn: ScoreFn,
    cost_fn: CostFn,
    epsilon_regret: float = 0.001,
    min_samples: int = 3,
    fine_median_samples: int = 10,
    sparse_median_samples: int = 5,
    max_low_sample_ratio: float = 0.5,
    min_quality_spread: float = 0.02,
    guard_pct: float = 0.05,
) -> C3Policy:
    if not candidate_granularities:
        return _inactive_policy(
            granularity="inactive",
            epsilon_regret=epsilon_regret,
            min_samples=min_samples,
            reason="no_candidate_granularities",
            diagnostics={"granularities": {}},
        )
    diagnostics_by_name: dict[str, dict[str, Any]] = {}
    stats_by_name: dict[str, dict[Context, dict[str, float]]] = {}
    for name, context_fn in candidate_granularities.items():
        diagnostics, stats = diagnose_contexts(
            warmup_records,
            granularity=name,
            context_fn=context_fn,
            score_fn=score_fn,
            cost_fn=cost_fn,
            min_samples=min_samples,
        )
        diagnostics_by_name[name] = diagnostics
        stats_by_name[name] = stats
    selected_name = _select_granularity(
        list(candidate_granularities.keys()),
        diagnostics_by_name,
        fine_median_samples=fine_median_samples,
        sparse_median_samples=sparse_median_samples,
        max_low_sample_ratio=max_low_sample_ratio,
        min_samples=min_samples,
    )
    if selected_name is None:
        best_name = max(
            diagnostics_by_name,
            key=lambda name: (
                diagnostics_by_name[name]["median_samples_per_context"],
                -diagnostics_by_name[name]["low_sample_context_ratio"],
            ),
        )
        return _inactive_policy(
            granularity=best_name,
            epsilon_regret=epsilon_regret,
            min_samples=min_samples,
            reason="insufficient_context_samples",
            diagnostics={"granularities": diagnostics_by_name},
        )
    diagnostics = diagnostics_by_name[selected_name]
    stats = stats_by_name[selected_name]
    if diagnostics["context_score_std"] < min_quality_spread:
        return _inactive_policy(
            granularity=selected_name,
            epsilon_regret=epsilon_regret,
            min_samples=min_samples,
            reason="flat_quality_signal",
            diagnostics={"selected": diagnostics, "granularities": diagnostics_by_name},
        )
    strategy = _select_strategy(diagnostics)
    thresholds = _thresholds(warmup_records, stats, score_fn, cost_fn, guard_pct)
    if (
        strategy == STRATEGY_QUALITY_ONLY
        and diagnostics["context_score_std"] > 0.15
        and (diagnostics.get("context_count", 0) >= 8)
    ):
        thresholds = dict(thresholds)
        thresholds["median_context_score"] = thresholds["p25_context_score"]
    actions = _build_actions(stats, strategy, thresholds, min_samples=min_samples)
    if all((action == ACTION_KEEP_FULL for action in actions.values())):
        return _inactive_policy(
            granularity=selected_name,
            epsilon_regret=epsilon_regret,
            min_samples=min_samples,
            reason="no_actionable_contexts",
            diagnostics={"selected": diagnostics, "granularities": diagnostics_by_name},
            thresholds=thresholds,
        )
    return C3Policy(
        granularity=selected_name,
        strategy=strategy,
        objective="regret_constrained_budget",
        epsilon_regret=epsilon_regret,
        min_samples=min_samples,
        actions={format_context(context): action for context, action in actions.items()},
        inactive_reason=None,
        diagnostics={"selected": diagnostics, "granularities": diagnostics_by_name},
        thresholds=thresholds,
    )


def _select_granularity(
    names: list[str],
    diagnostics_by_name: Mapping[str, Mapping[str, Any]],
    *,
    fine_median_samples: int,
    sparse_median_samples: int,
    max_low_sample_ratio: float,
    min_samples: int,
) -> str | None:
    first = names[0]
    fine = diagnostics_by_name[first]
    if (
        fine["median_samples_per_context"] >= fine_median_samples
        and fine["low_sample_context_ratio"] <= max_low_sample_ratio
    ):
        return first
    for name in names[1:]:
        diagnostics = diagnostics_by_name[name]
        if (
            diagnostics["median_samples_per_context"] >= min_samples
            and diagnostics["low_sample_context_ratio"] <= max_low_sample_ratio
        ):
            return name
    for name in names:
        diagnostics = diagnostics_by_name[name]
        if diagnostics["median_samples_per_context"] >= sparse_median_samples:
            return name
    return None


def _select_strategy(diagnostics: Mapping[str, Any]) -> str:
    low_high = diagnostics["low_quality_high_cost_contexts"]
    low_quality = diagnostics["low_quality_contexts"]
    high_cost = diagnostics["high_cost_contexts"]
    if low_quality == 0:
        if high_cost > 0:
            return STRATEGY_COST_ONLY
        return STRATEGY_INACTIVE
    if low_high > low_quality * 0.5:
        return STRATEGY_QUALITY_COST
    return STRATEGY_QUALITY_ONLY


def _thresholds(
    warmup_records: Sequence[Mapping[str, Any]],
    stats: Mapping[Context, Mapping[str, float]],
    score_fn: ScoreFn,
    cost_fn: CostFn,
    guard_pct: float,
) -> dict[str, float]:
    context_scores = [s["mean_score"] for s in stats.values()]
    context_costs = [s["mean_cost"] for s in stats.values()]
    record_scores = sorted((float(score_fn(record)) for record in warmup_records), reverse=True)
    if record_scores:
        guard_idx = min(len(record_scores) - 1, max(0, int(guard_pct * len(record_scores))))
        top_threshold = record_scores[guard_idx]
    else:
        top_threshold = 1.0
    record_costs = [float(cost_fn(record)) for record in warmup_records]
    ctx_scores_sorted = sorted(context_scores)
    p25 = ctx_scores_sorted[max(0, len(ctx_scores_sorted) // 4)] if ctx_scores_sorted else 0.0
    return {
        "median_context_score": statistics.median(context_scores) if context_scores else 0.0,
        "median_context_cost": statistics.median(context_costs) if context_costs else 0.0,
        "p25_context_score": p25,
        "median_record_score": statistics.median(record_scores) if record_scores else 0.0,
        "median_record_cost": statistics.median(record_costs) if record_costs else 0.0,
        "top_guard_threshold": top_threshold,
    }


def _build_actions(
    stats: Mapping[Context, Mapping[str, float]], strategy: str, thresholds: Mapping[str, float], *, min_samples: int
) -> dict[Context, str]:
    actions: dict[Context, str] = {}
    median_score = thresholds["median_context_score"]
    median_cost = thresholds["median_context_cost"]
    top_threshold = thresholds["top_guard_threshold"]
    for context, ctx_stats in stats.items():
        if ctx_stats["sample_count"] < min_samples:
            actions[context] = ACTION_KEEP_FULL
            continue
        if ctx_stats["max_score"] >= top_threshold:
            actions[context] = ACTION_KEEP_FULL
            continue
        low_quality = ctx_stats["mean_score"] < median_score
        high_cost = ctx_stats["mean_cost"] > median_cost
        if strategy == STRATEGY_QUALITY_COST:
            if low_quality and high_cost:
                actions[context] = ACTION_PRUNE
            elif low_quality:
                actions[context] = ACTION_DOWNSAMPLE
            else:
                actions[context] = ACTION_KEEP_FULL
        elif strategy == STRATEGY_QUALITY_ONLY:
            actions[context] = ACTION_PRUNE if low_quality else ACTION_KEEP_FULL
        elif strategy == STRATEGY_COST_ONLY:
            actions[context] = ACTION_DOWNSAMPLE if high_cost else ACTION_KEEP_FULL
        elif strategy == STRATEGY_SOFT_BUDGET:
            actions[context] = ACTION_DOWNSAMPLE if low_quality or high_cost else ACTION_KEEP_FULL
        else:
            actions[context] = ACTION_INACTIVE
    return actions


def _inactive_policy(
    *,
    granularity: str,
    epsilon_regret: float,
    min_samples: int,
    reason: str,
    diagnostics: dict[str, Any],
    thresholds: dict[str, float] | None = None,
) -> C3Policy:
    return C3Policy(
        granularity=granularity,
        strategy=STRATEGY_INACTIVE,
        objective="regret_constrained_budget",
        epsilon_regret=epsilon_regret,
        min_samples=min_samples,
        actions={},
        inactive_reason=reason,
        diagnostics=diagnostics,
        thresholds=thresholds or {},
    )


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mean_x = statistics.mean(xs)
    mean_y = statistics.mean(ys)
    num = sum(((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)))
    den_x = sum(((x - mean_x) ** 2 for x in xs))
    den_y = sum(((y - mean_y) ** 2 for y in ys))
    if den_x <= 0 or den_y <= 0:
        return 0.0
    return num / (den_x * den_y) ** 0.5
