from __future__ import annotations
import sys
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class StageContext:
    dataset: Any
    registry: Any
    device: str
    config: Any
    timer: Any
    logger: Any
    recorder: Any = None
    candidate_store: Any = None
    paper_runtime_session: Any = None
    fi_assembly_context: Any = None
    fi_gpu_layer1_receipt: Any = None
    fi_gpu_launch_instance: Any = None
    fi_gpu_launch_receipts_digest: str | None = None


@dataclass(frozen=True, slots=True)
class StageResult:
    stage_name: str
    elapsed_seconds: float
    pruned_indices: frozenset[int] | None = None
    survivor_indices: list[int] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Stage(Protocol):
    name: str

    def run(
        self, records: list, scores: dict, ctx: StageContext, prev_result: StageResult | None = None
    ) -> StageResult: ...


@dataclass(frozen=True, slots=True)
class ArmResult:
    arm_name: str
    arm_config: Any
    top1_val: float | None
    top1_test: float | None
    time_seconds: float
    total_time_seconds: float
    speedup: float | None
    test_regret_pp: float | None
    breakdown: dict[str, float] = field(default_factory=dict)
    c3_policy: dict[str, Any] = field(default_factory=dict)
    candidate_counts: dict[str, int] = field(default_factory=dict)
    effective_k: int | None = None
    speedup_non_eval_wall_v1: float | None = None
    live_indices: list[int] = field(default_factory=list)
    top1_idx: int | None = None
    live_records_by_idx: dict[int, Any] = field(default_factory=dict, metadata={"json_skip": True})
    topk_payload: dict[str, Any] | None = field(default=None, metadata={"json_skip": True})
    search_loop_metrics: dict[str, Any] = field(default_factory=dict)


class Pipeline:
    def __init__(self, arm: Any, *, search_only: bool = False) -> None:
        self.arm = arm
        self.stages: list[str] = self._build_stage_names(arm)
        if search_only:
            self.stages = ["rl_search"]

    @staticmethod
    def _build_stage_names(arm: Any) -> list[str]:
        if arm.c3_signal != "rl":
            raise ValueError(
                f"unsupported c3_signal {arm.c3_signal!r}: the mainline only runs RL-search arms (legacy arms were retired in 0726C phase 1)"
            )
        return ["rl_search", "final_retrain"]

    def run(
        self, records: list, scores: dict, ctx: StageContext, stages_map: dict[str, Stage]
    ) -> tuple[list, dict, list[StageResult]]:
        live = list(records)
        stage_results: list[StageResult] = []
        prev_result: StageResult | None = None
        try:
            for stage_name in self.stages:
                stage = stages_map[stage_name]
                result = stage.run(live, scores, ctx, prev_result=prev_result)
                stage_results.append(result)
                prev_result = result
                if result.pruned_indices:
                    live = [r for r in live if r.idx not in result.pruned_indices]
                if result.survivor_indices is not None:
                    keep = set(result.survivor_indices)
                    live = [r for r in live if r.idx in keep]
        except BaseException:
            primary = sys.exc_info()[1]
            for partial_result in stage_results:
                retained_provider = (getattr(partial_result, "extra", {}) or {}).get("online_full_train_provider")
                clear = getattr(retained_provider, "clear_retained_champions", None)
                if callable(clear):
                    try:
                        clear()
                    except Exception as cleanup_exc:
                        if primary is not None:
                            primary.add_note(f"retained-champion cleanup also failed: {cleanup_exc}")
            raise
        return (live, scores, stage_results)
