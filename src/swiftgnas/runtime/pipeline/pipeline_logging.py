from __future__ import annotations
import csv
import dataclasses
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any
from swiftgnas.app.experiments.artifacts import atomic_write_json
from swiftgnas.runtime.pipeline.run_support import ExperimentRun, RecordStore

_BATCH_TRACE_ELIDED_MARKER = "replayable_from_seed_v1"


def _to_json_safe(obj: Any, *, _memo: dict[int, Any] | None = None) -> Any:
    if _memo is None:
        _memo = {}
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, Path):
        return obj.as_posix()
    container_id = id(obj)
    if isinstance(obj, (Mapping, list, tuple, frozenset, set)) or (
        dataclasses.is_dataclass(obj) and (not isinstance(obj, type))
    ):
        if container_id in _memo:
            raise ValueError("_to_json_safe detected a cyclic container reference during serialization")
        _memo[container_id] = True
        try:
            if dataclasses.is_dataclass(obj) and (not isinstance(obj, type)):
                return {
                    f.name: _to_json_safe(getattr(obj, f.name), _memo=_memo)
                    for f in dataclasses.fields(obj)
                    if not f.metadata.get("json_skip")
                }
            if isinstance(obj, (frozenset, set)):
                try:
                    return sorted((_to_json_safe(x, _memo=_memo) for x in obj))
                except TypeError:
                    return [_to_json_safe(x, _memo=_memo) for x in obj]
            if isinstance(obj, Mapping):
                elided = _elided_batch_trace(obj)
                out: dict[str, Any] = {}
                for k, v in obj.items():
                    key = str(k)
                    if elided is not None and key == "batch_trace":
                        out[key] = elided
                        continue
                    out[key] = _to_json_safe(v, _memo=_memo)
                return out
            return [_to_json_safe(x, _memo=_memo) for x in obj]
        finally:
            _memo.pop(container_id, None)
    return str(obj)


def _elided_batch_trace(node: Mapping[str, Any]) -> dict[str, Any] | None:
    trace = node.get("batch_trace")
    if isinstance(trace, (list, tuple)) and trace and ("batch_trace_digest" in node):
        digest = node.get("batch_trace_digest")
        return {
            "batch_count": len(trace),
            "batch_trace_digest": digest,
            "elided": _BATCH_TRACE_ELIDED_MARKER,
        }
    return None


def slim_persisted_batch_trace(value: Any) -> Any:
    return _slim_json_tree(value)


def _slim_json_tree(value: Any) -> Any:
    stack: list[Any] = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            elided = _elided_batch_trace(node)
            if elided is not None:
                node["batch_trace"] = elided
            for child in node.values():
                if isinstance(child, (dict, list)):
                    stack.append(child)
        elif isinstance(node, list):
            for child in node:
                if isinstance(child, (dict, list)):
                    stack.append(child)
    return value


def copy_persisted_runtime(value: Any) -> Any:
    if isinstance(value, dict):
        elided = _elided_batch_trace(value)
        out: dict[str, Any] = {}
        for k, v in value.items():
            if elided is not None and k == "batch_trace":
                out[k] = elided
                continue
            out[k] = copy_persisted_runtime(v)
        return out
    if isinstance(value, list):
        return [copy_persisted_runtime(v) for v in value]
    if isinstance(value, tuple):
        return [copy_persisted_runtime(v) for v in value]
    return value


def persisted_config_payload(config: Any) -> Any:
    payload = _to_json_safe(config)
    if isinstance(payload, dict):
        if payload.get("timing_profile") is None:
            payload.pop("timing_profile", None)
        if not payload.get("run_telemetry_v1", False):
            payload.pop("run_telemetry_v1", None)
        if payload.get("placement_noise_cv") is None and payload.get("placement_noise_seed") is None:
            payload.pop("placement_noise_cv", None)
            payload.pop("placement_noise_seed", None)
    if (
        isinstance(payload, dict)
        and payload.get("final_assignment_policy", "a_lpt_public_c1_cost_v1") == "a_lpt_public_c1_cost_v1"
    ):
        payload.pop("final_assignment_policy", None)
    if isinstance(payload, dict) and payload.get("final_intra_gpu_mode", "serial") == "serial":
        for key in (
            "final_intra_gpu_mode",
            "final_mps_max_active",
            "final_mps_timeout_seconds",
        ):
            payload.pop(key, None)
    if isinstance(payload, dict) and (not payload.get("champion_restore_validation", False)):
        payload.pop("champion_restore_validation", None)
    if isinstance(payload, dict) and (not payload.get("retain_champion_for_comparison", False)):
        payload.pop("retain_champion_for_comparison", None)
    if isinstance(payload, dict) and payload.get("final_test_top_k", 1) == 1:
        payload.pop("final_test_top_k", None)
    if isinstance(payload, dict) and (not payload.get("group_shared_validation", False)):
        payload.pop("group_shared_validation", None)
    if isinstance(payload, dict) and payload.get("fi_sc_acp_smoke_arm") == "off":
        payload.pop("fi_sc_acp_smoke_arm", None)
    if isinstance(payload, dict):
        if payload.get("per_layer_trim") == "off":
            payload.pop("per_layer_trim")
        if payload.get("dataset_recipe") is None:
            payload.pop("dataset_recipe", None)
        if payload.get("baseline_placement_policy") == "weighted_cost_v2":
            payload.pop("baseline_placement_policy")
        for key in (
            "fi_gpu_launch_contract_path",
            "fi_gpu_launch_authorization_digest",
            "fi_gpu_exact_run_dir",
            "fi_gpu_contract_id",
        ):
            if payload.get(key) is None:
                payload.pop(key, None)
    return payload


class PipelineLogger:
    def __init__(self, run_dir: str | Path, config: Any = None, *, resume: bool = False) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._resume = resume
        self._run = ExperimentRun(
            self.run_dir,
            name="swiftgnas_pipeline",
            metadata={"config": persisted_config_payload(config) if config is not None else {}},
            resume=resume,
        )
        self.records = RecordStore(self.run_dir / "records.jsonl", key="arm_name")

    def __enter__(self) -> PipelineLogger:
        self._run.__enter__()
        self.records.initialize(resume=self._resume)
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any) -> bool:
        return self._run.__exit__(exc_type, exc, tb)

    @property
    def run(self) -> ExperimentRun:
        return self._run

    def log_stage(self, result: Any, *, arm_name: str | None = None) -> None:
        pruned = getattr(result, "pruned_indices", None)
        survivors = getattr(result, "survivor_indices", None)
        self._run.event(
            "stage_done",
            arm_name=arm_name,
            stage_name=getattr(result, "stage_name", None),
            elapsed_seconds=getattr(result, "elapsed_seconds", None),
            pruned_count=len(pruned) if pruned else 0,
            survivor_count=len(survivors) if survivors else 0,
        )

    def log_arm(self, arm_result: Any) -> None:
        self.records.append(_to_json_safe(arm_result))

    def write_result(self, result: Any) -> None:
        atomic_write_json(self.run_dir / "result.json", _to_json_safe(result))

    def write_paper_summary(self, summary: Any) -> None:
        atomic_write_json(self.run_dir / "paper_summary.json", _to_json_safe(summary))

    def write_time_decomposition(self, events: Iterable[Any]) -> Path:
        path = self.run_dir / "time_decomposition.csv"
        fieldnames = [
            "scope",
            "name",
            "arm_name",
            "candidate_idx",
            "elapsed_seconds",
            "train_wall_seconds",
            "train_accumulated_seconds",
            "eval_seconds",
            "sync_seconds",
            "logging_seconds",
        ]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for ev in events:
                safe = _to_json_safe(ev)
                if isinstance(safe, dict):
                    writer.writerow(safe)
                else:
                    writer.writerow({"scope": str(ev)})
        return path

    def load_arm_records(self) -> list[dict[str, Any]]:
        return self.records.load_records()
