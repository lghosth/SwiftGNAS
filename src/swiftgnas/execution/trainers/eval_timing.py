from __future__ import annotations
import time
from collections.abc import Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

_CURRENT: ContextVar[_EvalTimer | None] = ContextVar("swiftgnas_eval_timer", default=None)
SEARCH_NON_EVAL_SOURCE_V1 = "stage_wall_minus_eval_v1"
_PAPER_ROUND_SUM_KEYS = (
    "attempt_setup_seconds",
    "c3_decision_seconds",
    "phase_a_inclusive_seconds",
    "phase_b_inclusive_seconds",
    "budget_inclusive_seconds",
    "attempt_cleanup_seconds",
    "search_non_eval_wall_seconds",
    "search_total_busy_max_seconds",
)
_COMMIT_SUBSPAN_KEYS = (
    "commit_validate_seconds",
    "commit_reward_seconds",
    "commit_feedback_seconds",
    "commit_ledger_seconds",
    "commit_archive_rebuild_1_seconds",
    "commit_record_build_seconds",
    "commit_write_round_seconds",
    "commit_checkpoint_state_seconds",
    "commit_checkpoint_publish_seconds",
    "commit_tail_seconds",
)
_PREPARE_SUBSPAN_KEYS = ("validate_seconds", "proposal_loop_seconds", "action_digest_seconds")


@dataclass(slots=True)
class _EvalTimer:
    seconds: float = 0.0
    observation: dict[str, Any] | None = None
    merged: bool = False


class eval_timer:
    def __init__(self) -> None:
        self._timer = _EvalTimer()
        self._token = None

    def __enter__(self) -> _EvalTimer:
        self._token = _CURRENT.set(self._timer)
        return self._timer

    def __exit__(self, *exc) -> None:
        if self._token is not None:
            _CURRENT.reset(self._token)

    @property
    def seconds(self) -> float:
        return self._timer.seconds

    @property
    def observation(self) -> Mapping[str, Any] | None:
        return None if self._timer.observation is None else dict(self._timer.observation)


def record_eval_delta(delta: float) -> None:
    timer = _CURRENT.get()
    if timer is not None and delta > 0.0:
        timer.seconds += delta


EVAL_TIMING_REVISION_V2 = "sync_owner_device_v2"


def _normalize_device_entry(value: Any) -> str:
    if value is None:
        return "model"
    if isinstance(value, str):
        text = value.strip()
        if text == "":
            raise ValueError("eval timing device entry must not be empty")
        return text
    return str(value)


def _merge_observation(timer: _EvalTimer, requested: Any, actual: Any, calls: int) -> None:
    if calls < 0:
        raise ValueError("eval timing observation call_count must be non-negative")
    observation = timer.observation
    if observation is None:
        observation = {
            "revision": EVAL_TIMING_REVISION_V2,
            "requested_devices": [],
            "actual_devices": [],
            "call_count": 0,
        }
        timer.observation = observation
    if observation.get("revision") != EVAL_TIMING_REVISION_V2:
        raise ValueError(f"eval timing observation carries an unknown revision {observation.get('revision')!r}")
    requested_list = list(observation["requested_devices"])
    actual_list = list(observation["actual_devices"])
    for device in requested:
        entry = _normalize_device_entry(device)
        if entry not in requested_list:
            requested_list.append(entry)
    for device in actual:
        entry = _normalize_device_entry(device)
        if entry not in actual_list:
            actual_list.append(entry)
    observation["requested_devices"] = sorted(requested_list)
    observation["actual_devices"] = sorted(actual_list)
    observation["call_count"] = int(observation["call_count"]) + int(calls)


def record_eval_observation(requested: Any, actual: Any, *, calls: int = 1) -> None:
    timer = _CURRENT.get()
    if timer is None:
        return
    _merge_observation(timer, (requested,), (actual,), calls)


def merge_eval_timer(source: _EvalTimer | eval_timer) -> None:
    timer = source._timer if isinstance(source, eval_timer) else source
    if not isinstance(timer, _EvalTimer):
        raise TypeError("merge_eval_timer requires an _EvalTimer or eval_timer instance")
    if timer.merged:
        raise RuntimeError("eval timer was already merged once; a repeated merge would double-count")
    timer.merged = True
    target = _CURRENT.get()
    if target is None or target is timer:
        return
    target.seconds += timer.seconds
    if timer.observation is not None:
        _merge_observation(
            target,
            timer.observation.get("requested_devices", ()),
            timer.observation.get("actual_devices", ()),
            int(timer.observation.get("call_count", 0)),
        )


def combine_eval_timing_observations(observations: Iterable[Mapping[str, Any] | None]) -> dict[str, Any] | None:
    scratch = _EvalTimer()
    for observation in observations:
        if observation is None:
            continue
        validate_eval_timing_observation(observation)
        _merge_observation(
            scratch,
            observation.get("requested_devices", ()),
            observation.get("actual_devices", ()),
            int(observation.get("call_count", 0)),
        )
    return scratch.observation


def validate_eval_timing_observation(observation: Any) -> None:
    if not isinstance(observation, Mapping):
        raise TypeError("eval timing observation must be a mapping")
    revision = observation.get("revision")
    if revision != EVAL_TIMING_REVISION_V2:
        raise ValueError(f"eval timing observation carries an unknown/mixed revision {revision!r}")
    call_count = observation.get("call_count")
    if isinstance(call_count, bool) or not isinstance(call_count, int) or call_count < 0:
        raise ValueError("eval timing observation call_count must be a non-negative integer")
    if call_count > 0 and (not observation.get("actual_devices")):
        raise ValueError("eval timing observation with eval calls must carry at least one actual device")
    for field in ("requested_devices", "actual_devices"):
        values = observation.get(field)
        if not isinstance(values, (list, tuple)) or any((not isinstance(item, str) or not item for item in values)):
            raise ValueError(f"eval timing observation {field} must be a list of non-empty device strings")
    actual = list(observation.get("actual_devices", ()))
    if len(set(actual)) > 1:
        raise ValueError(f"eval timing observation mixes devices within one worker phase: {sorted(set(actual))!r}")


def build_eval_timing_by_worker(
    per_worker: Mapping[int, Mapping[str, Any] | None], *, eval_seconds: Mapping[int, float | None] | None = None
) -> dict[str, Any] | None:
    seconds_by_worker = eval_seconds or {}
    observations: dict[str, Mapping[str, Any]] = {}
    incomplete: list[str] = []
    measured_eval = False
    for worker_id, observation in sorted(per_worker.items()):
        seconds = seconds_by_worker.get(int(worker_id), 0.0)
        if seconds is not None and float(seconds) > 0.0:
            measured_eval = True
        if observation is None:
            incomplete.append(str(worker_id))
            continue
        validate_eval_timing_observation(observation)
        observations[str(worker_id)] = dict(observation)
    if not observations and (not measured_eval):
        return None
    if observations:
        revisions = {str(item.get("revision")) for item in observations.values()}
        if len(revisions) > 1:
            raise ValueError(f"eval timing observations mix revisions within one batch: {sorted(revisions)!r}")
    return {
        "revision": EVAL_TIMING_REVISION_V2,
        "eval_timing_by_worker": observations,
        "eval_timing_complete": not incomplete,
        **({"eval_timing_missing_worker_ids": incomplete} if incomplete else {}),
    }


def _sync_owner_cuda_device(device: Any) -> None:
    try:
        import torch
    except ModuleNotFoundError:
        return
    torch.cuda.synchronize(device)


def _owner_cuda_device(args: tuple, kwargs: dict) -> Any | None:
    try:
        import torch
    except ModuleNotFoundError:
        return None
    candidates = [value for value in args[:2] if isinstance(value, torch.nn.Module)]
    candidates += [value for value in kwargs.values() if isinstance(value, torch.nn.Module)]
    for module in candidates:
        try:
            for param in module.parameters():
                return param.device if param.device.type == "cuda" else None
            for buffer in module.buffers():
                return buffer.device if buffer.device.type == "cuda" else None
        except Exception:
            continue
    return None


def timed_eval(func):

    def wrapper(*args, **kwargs):
        owner = _owner_cuda_device(args, kwargs)
        if owner is not None:
            _sync_owner_cuda_device(owner)
        t = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            if owner is not None:
                _sync_owner_cuda_device(owner)
            record_eval_delta(time.perf_counter() - t)

    wrapper.__wrapped__ = func
    wrapper.__name__ = getattr(func, "__name__", "timed_eval")
    return wrapper


def _as_float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def sum_numeric_fields(rows: Iterable[Mapping[str, Any]], key: str) -> float:
    total = 0.0
    for row in rows:
        total += _as_float(row.get(key))
    return total


def paper_runtime_rounds_from_extra(extra: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(extra, Mapping):
        return []
    runtime = extra.get("prefix_policy_runtime")
    if not isinstance(runtime, Mapping):
        return []
    paper = runtime.get("paper_runtime")
    if not isinstance(paper, Mapping):
        return []
    rounds = paper.get("rounds")
    if not isinstance(rounds, Sequence) or isinstance(rounds, (str, bytes)):
        return []
    return [dict(row) for row in rounds if isinstance(row, Mapping)]


def sum_nested_key(obj: Any, key: str) -> float:
    total = 0.0
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if k == key and isinstance(v, (int, float)):
                total += float(v)
            else:
                total += sum_nested_key(v, key)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            total += sum_nested_key(item, key)
    return total


_EXTRA_TREE_SUM_KEYS = frozenset(
    {
        "search_non_eval_wall_seconds",
        "search_total_busy_max_seconds",
        "hier_plan_round_seconds",
        "hier_prepare_seconds",
        "hier_execute_outer_seconds",
        "hier_commit_outer_seconds",
        "hier_result_seconds",
        "hier_round_wall_seconds",
    }
    | set(_COMMIT_SUBSPAN_KEYS)
    | set(_PREPARE_SUBSPAN_KEYS)
)


def sum_nested_keys_single_pass(obj: Any, keys: frozenset[str] | set[str]) -> dict[str, float]:
    totals = {key: 0.0 for key in keys}
    seen: set[int] = set()
    stack = [obj]
    while stack:
        node = stack.pop()
        if isinstance(node, Mapping):
            marker = id(node)
            if marker in seen:
                continue
            seen.add(marker)
            for k, v in node.items():
                if k in keys and isinstance(v, (int, float)):
                    totals[k] += float(v)
                else:
                    stack.append(v)
        elif isinstance(node, (list, tuple)):
            marker = id(node)
            if marker in seen:
                continue
            seen.add(marker)
            stack.extend(node)
    return totals


def compute_search_non_eval_attribution(
    *,
    rl_search_wall: float,
    driver_eval_seconds: float = 0.0,
    paper_rounds: Sequence[Mapping[str, Any]] | None = None,
    rl_search_extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    rounds: list[Mapping[str, Any]]
    if paper_rounds is not None:
        rounds = list(paper_rounds)
    else:
        rounds = paper_runtime_rounds_from_extra(rl_search_extra)
    paper_sums = {key: sum_numeric_fields(rounds, key) for key in _PAPER_ROUND_SUM_KEYS}
    paper_inclusive = (
        paper_sums["attempt_setup_seconds"]
        + paper_sums["c3_decision_seconds"]
        + paper_sums["phase_a_inclusive_seconds"]
        + paper_sums["phase_b_inclusive_seconds"]
        + paper_sums["budget_inclusive_seconds"]
        + paper_sums["attempt_cleanup_seconds"]
    )
    paper_phase_ab = paper_sums["phase_a_inclusive_seconds"] + paper_sums["phase_b_inclusive_seconds"]
    worker_non_eval = paper_sums["search_non_eval_wall_seconds"]
    worker_total_busy = paper_sums["search_total_busy_max_seconds"]
    if worker_non_eval <= 0.0 and rl_search_extra is not None:
        worker_non_eval = sum_nested_keys_single_pass(rl_search_extra, {"search_non_eval_wall_seconds"})[
            "search_non_eval_wall_seconds"
        ]
    if worker_total_busy <= 0.0 and rl_search_extra is not None:
        worker_total_busy = sum_nested_keys_single_pass(rl_search_extra, {"search_total_busy_max_seconds"})[
            "search_total_busy_max_seconds"
        ]
    worker_eval_crit = max(0.0, worker_total_busy - worker_non_eval) if worker_total_busy > 0.0 else 0.0
    driver_eval = max(0.0, _as_float(driver_eval_seconds))
    if driver_eval > 0.0:
        search_eval = driver_eval
        eval_source = "driver_eval_timer"
    elif worker_eval_crit > 0.0:
        search_eval = worker_eval_crit
        eval_source = "worker_critical_path_eval"
    else:
        search_eval = 0.0
        eval_source = "none"
    rl_wall = max(0.0, _as_float(rl_search_wall))
    search_non_eval = max(0.0, rl_wall - search_eval)
    outside_paper = max(0.0, rl_wall - paper_inclusive) if paper_inclusive > 0.0 else 0.0
    driver_gap = max(0.0, search_non_eval - worker_non_eval) if worker_non_eval > 0.0 else 0.0
    extra = rl_search_extra if isinstance(rl_search_extra, Mapping) else {}
    tree_sums = sum_nested_keys_single_pass(extra, _EXTRA_TREE_SUM_KEYS)
    hier_plan = tree_sums["hier_plan_round_seconds"]
    hier_prepare = tree_sums["hier_prepare_seconds"]
    hier_exec_outer = tree_sums["hier_execute_outer_seconds"]
    hier_commit = tree_sums["hier_commit_outer_seconds"]
    hier_result = tree_sums["hier_result_seconds"]
    hier_round_wall = tree_sums["hier_round_wall_seconds"]
    envelope = extra.get("hier_stage_envelope", {}) if isinstance(extra.get("hier_stage_envelope"), Mapping) else {}
    stage_pre = _as_float(envelope.get("stage_pre_loop_seconds"))
    loop_run_wall = _as_float(envelope.get("loop_run_wall_seconds"))
    stage_post = _as_float(envelope.get("stage_post_loop_seconds"))
    hier_exec_outside_paper = hier_exec_outer - paper_inclusive
    per_round_span_residual = hier_plan + hier_prepare + hier_exec_outer + hier_commit + hier_result - hier_round_wall
    stage_recon_err = rl_wall - stage_pre - hier_round_wall - stage_post
    outside_paper_decomp = (
        stage_pre
        + stage_post
        + stage_recon_err
        + hier_plan
        + hier_prepare
        + hier_exec_outside_paper
        + hier_commit
        + hier_result
    )
    decomp_complete = (
        hier_round_wall > 0.0
        and bool(envelope)
        and (hier_exec_outside_paper >= -1e-06)
        and (rl_wall > 0.0)
        and (abs(per_round_span_residual) / rl_wall < 0.03)
        and (abs(stage_recon_err) / rl_wall < 0.03)
    )
    commit_span_sums = {key: tree_sums[key] for key in _COMMIT_SUBSPAN_KEYS}
    commit_span_total = sum(commit_span_sums.values())
    commit_span_residual = hier_commit - commit_span_total
    commit_subspan_complete = (
        hier_commit > 0.0
        and commit_span_total >= -1e-06
        and (abs(commit_span_residual) / max(hier_commit, 1e-09) < 0.05)
    )
    prepare_span_sums = {key: tree_sums[key] for key in _PREPARE_SUBSPAN_KEYS}
    prepare_span_total = sum(prepare_span_sums.values())
    prepare_span_residual = hier_prepare - prepare_span_total
    prepare_subspan_complete = (
        hier_prepare > 0.0
        and prepare_span_total >= -1e-06
        and (abs(prepare_span_residual) / max(hier_prepare, 1e-09) < 0.05)
    )
    return {
        "search_non_eval_source": SEARCH_NON_EVAL_SOURCE_V1,
        "search_eval_source": eval_source,
        "rl_search_wall_seconds": rl_wall,
        "search_eval_seconds": search_eval,
        "search_non_eval_wall_seconds": search_non_eval,
        "search_worker_non_eval_wall_seconds": worker_non_eval,
        "search_worker_total_busy_max_seconds": worker_total_busy,
        "search_worker_eval_critical_path_seconds": worker_eval_crit,
        "search_driver_gap_seconds": driver_gap,
        "paper_attempt_setup_seconds": paper_sums["attempt_setup_seconds"],
        "paper_c3_decision_seconds": paper_sums["c3_decision_seconds"],
        "paper_phase_ab_inclusive_seconds": paper_phase_ab,
        "paper_runtime_inclusive_seconds": paper_inclusive,
        "search_outside_paper_runtime_seconds": outside_paper,
        "paper_round_count": len(rounds),
        "hier_plan_round_seconds": hier_plan,
        "hier_prepare_seconds": hier_prepare,
        "hier_execute_outer_seconds": hier_exec_outer,
        "hier_commit_outer_seconds": hier_commit,
        "hier_result_seconds": hier_result,
        "hier_round_wall_seconds": hier_round_wall,
        "hier_execute_outside_paper_seconds": hier_exec_outside_paper,
        "stage_pre_loop_seconds": stage_pre,
        "loop_run_wall_seconds": loop_run_wall,
        "stage_post_loop_seconds": stage_post,
        "stage_reconciliation_error_seconds": stage_recon_err,
        "per_round_span_residual_seconds": per_round_span_residual,
        "outside_paper_decomposition_seconds": outside_paper_decomp,
        "outside_paper_decomposition_source": "hier_round_decomposition_v1" if decomp_complete else "incomplete",
        "decomposition_complete": decomp_complete,
        "commit_subspan_decomposition": {
            "per_span_seconds": commit_span_sums,
            "total_span_seconds": commit_span_total,
            "commit_outer_seconds": hier_commit,
            "commit_span_residual_seconds": commit_span_residual,
            "commit_subspan_complete": commit_subspan_complete,
            "source": "commit_subspan_decomposition_v1" if commit_subspan_complete else "incomplete",
        },
        "prepare_subspan_decomposition": {
            "per_span_seconds": prepare_span_sums,
            "total_span_seconds": prepare_span_total,
            "prepare_outer_seconds": hier_prepare,
            "prepare_span_residual_seconds": prepare_span_residual,
            "prepare_subspan_complete": prepare_subspan_complete,
            "source": "prepare_subspan_decomposition_v1" if prepare_subspan_complete else "incomplete",
        },
    }
