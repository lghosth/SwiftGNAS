from __future__ import annotations
import hashlib
import io
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

RETAINED_FINAL_CANDIDATE_LIMIT = 16


def state_digest(state: Mapping[str, Any]) -> str:
    import json
    import torch

    digest = hashlib.sha256()
    if not state:
        raise ValueError("empty MPS checkpoint")
    for name, tensor in sorted(state.items()):
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
            raise ValueError("MPS checkpoints must contain CPU tensors")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("nonfinite MPS checkpoint")
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def normalize_retained_final_candidates(config: Mapping[str, Any]) -> tuple[Path, int] | None:
    enabled = config.get("retain_final_candidates", False)
    if not isinstance(enabled, bool):
        raise ValueError("retain_final_candidates must be a boolean")
    if not enabled:
        return None
    directory = config.get("retained_final_artifact_dir")
    if isinstance(directory, bool) or not isinstance(directory, (str, os.PathLike)) or (not str(directory)):
        raise ValueError("retain_final_candidates requires a retained_final_artifact_dir path")
    path = Path(directory)
    if not path.is_absolute():
        raise ValueError("retained_final_artifact_dir must be an absolute run-scoped path")
    limit = config.get("retained_final_max_candidates", RETAINED_FINAL_CANDIDATE_LIMIT)
    if isinstance(limit, bool) or not isinstance(limit, int) or (not 1 <= limit <= RETAINED_FINAL_CANDIDATE_LIMIT):
        raise ValueError(f"retained_final_max_candidates must be an integer within 1..{RETAINED_FINAL_CANDIDATE_LIMIT}")
    return (path, limit)


def retained_final_checkpoint_path(
    artifact_dir: Path, *, worker_id: int, proposal_id: str, checkpoint_identity: str, state_sha256: str
) -> Path:
    token = hashlib.sha256(f"{worker_id}\x00{proposal_id}\x00{checkpoint_identity}".encode()).hexdigest()[:20]
    return Path(artifact_dir) / "checkpoints" / f"worker-{int(worker_id)}-{token}-{state_sha256[:20]}.pt"


def store_retained_final_checkpoint(artifact_dir: Path, worker_id: int, report: Mapping[str, Any]) -> dict[str, str]:
    import torch

    state = report.get("state")
    if not isinstance(state, Mapping) or not state:
        raise ValueError("retained final checkpoint requires the original F state")
    path = retained_final_checkpoint_path(
        artifact_dir,
        worker_id=worker_id,
        proposal_id=str(report["proposal_id"]),
        checkpoint_identity=str(report["checkpoint_identity"]),
        state_sha256=str(report["state_sha256"]),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError("retained final checkpoint already exists; refusing to overwrite original F state")
    buffer = io.BytesIO()
    torch.save(dict(state), buffer)
    blob = buffer.getvalue()
    temporary = path.with_name(path.name + ".partial")
    temporary.write_bytes(blob)
    os.replace(temporary, path)
    return {"checkpoint_path": str(path), "checkpoint_file_sha256": hashlib.sha256(blob).hexdigest()}


def load_retained_final_checkpoint(
    path: Any, expected_state_sha256: str, *, expected_file_sha256: str | None = None
) -> dict[str, Any]:
    import torch

    resolved = Path(path)
    if not resolved.is_file():
        raise ValueError("retained final checkpoint artifact is missing")
    blob = resolved.read_bytes()
    if expected_file_sha256 is not None and hashlib.sha256(blob).hexdigest() != expected_file_sha256:
        raise ValueError("retained final checkpoint file digest mismatch")
    state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping) or not state:
        raise ValueError("retained final checkpoint artifact is empty")
    state = dict(state)
    if state_digest(state) != expected_state_sha256:
        raise ValueError("retained final checkpoint state digest mismatch")
    return state


def training_spec_digest(task: Any, final_seed: int, config: Mapping[str, Any], execution_mode: str) -> str:
    import json
    from swiftgnas.execution.eval_streaming import validate_training_streaming
    from swiftgnas.execution.numerical_failure import normalize_numerical_failure_protocol
    from swiftgnas.ir.identity import structure_fingerprint

    streaming = validate_training_streaming(config.get("eval_streaming"), config.get("eval_device"))
    failure_protocol = normalize_numerical_failure_protocol(config.get("numerical_failure_protocol"))
    fields = (
        "num_epochs",
        "lr",
        "weight_decay",
        "batch_size",
        "fan_out",
        "eval_device",
        "evaluation_roles",
        "validation_only_seal",
    )
    value = {
        "structure": structure_fingerprint(task.candidate.proposal.dag),
        "final_seed": final_seed,
        "config": {
            **{k: config.get(k) for k in fields},
            **({"eval_streaming": streaming} if streaming is not None else {}),
            **({"numerical_failure_protocol": failure_protocol} if failure_protocol is not None else {}),
        },
        "execution_mode": execution_mode,
    }
    if config.get("final_intra_gpu_mode") == "mps_small_group_v1":
        value["final_execution"] = {
            "mode": "mps_small_group_v1",
            "input_storage": "cuda_ipc_xy_v1",
            "models_per_client": 2,
        }
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def verify_candidate(
    report: Mapping[str, Any], task: Any, final_seed: int, config: Mapping[str, Any], execution_mode: str
) -> None:
    from swiftgnas.runtime.method.paper_runtime import effective_final_seed_v1, final_checkpoint_identity_v1

    seed = effective_final_seed_v1(final_seed, task.proposal_id)
    protocol = "validation_only_fresh_v1" if config.get("validation_only_seal", False) else "independent_fresh_v1"
    expected = final_checkpoint_identity_v1(protocol=protocol, proposal_id=task.proposal_id, effective_seed=seed)
    if (report.get("proposal_id"), report.get("effective_seed"), report.get("checkpoint_identity")) != (
        task.proposal_id,
        seed,
        expected,
    ):
        raise ValueError("MPS candidate/seed/checkpoint identity mismatch")
    if report.get("training_spec_sha256") != training_spec_digest(task, final_seed, config, execution_mode):
        raise ValueError("MPS training structure/recipe/mode identity mismatch")
    if report.get("terminal_status") == "numerical_failure":
        from swiftgnas.execution.numerical_failure import normalize_failure_detail, normalize_numerical_failure_protocol

        if normalize_numerical_failure_protocol(config.get("numerical_failure_protocol")) is None:
            raise ValueError("MPS numerical failure requires explicit protocol")
        if any((k in report for k in ("state", "state_sha256", "validation_accuracy", "test_accuracy"))):
            raise ValueError("MPS failed candidate cannot carry a checkpoint or score")
        detail = normalize_failure_detail(report.get("numerical_failure"))
        if (
            detail["instance"] != task.proposal_id
            or detail["phase"] != "final"
            or detail["worker_id"] != config.get("worker_id", 0)
        ):
            raise ValueError("MPS failure identity mismatch")
        return
    if report.get("terminal_status", "trained") != "trained":
        raise ValueError("unknown MPS candidate terminal status")
    if report.get("state_sha256") != state_digest(report["state"]):
        raise ValueError("MPS checkpoint digest mismatch")
    val = report.get("validation_accuracy")
    if isinstance(val, bool) or not isinstance(val, (float, int)) or (not math.isfinite(val)) or (not 0 <= val <= 1):
        raise ValueError("invalid MPS validation accuracy")
    if config.get("validation_only_seal", False) and "test_accuracy" in report:
        raise ValueError("sealed MPS result contains test accuracy")


def group_eval_seconds(completion_seconds: Sequence[float], eval_seconds: Sequence[float | None]) -> float | None:
    if not completion_seconds or len(completion_seconds) != len(eval_seconds):
        raise ValueError("incomplete MPS group timing")
    for busy, evaluation in zip(completion_seconds, eval_seconds, strict=True):
        if not math.isfinite(busy) or busy < 0:
            raise ValueError("invalid MPS client wall")
        if evaluation is not None and (not math.isfinite(evaluation) or not 0 <= evaluation <= busy):
            raise ValueError("invalid MPS client eval time")
    if any((value is None for value in eval_seconds)):
        return None
    measured = tuple((float(ev) for ev in eval_seconds if ev is not None))
    return max(completion_seconds) - max((busy - ev for busy, ev in zip(completion_seconds, measured, strict=True)))


def choose_champion(reports: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    eligible = [r for r in reports if r.get("terminal_status", "trained") == "trained"]
    if not eligible:
        raise ValueError("no successful MPS candidates")
    return min(eligible, key=lambda r: (-float(r["validation_accuracy"]), str(r["proposal_id"])))


def load_request(path: Any, expected_sha: str) -> dict[str, Any]:
    from ray import cloudpickle

    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected_sha:
        raise ValueError("MPS task/config/data payload digest mismatch")
    payload = cloudpickle.loads(blob)
    payload["input_sha256"] = expected_sha
    return payload
