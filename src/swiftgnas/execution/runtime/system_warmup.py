from __future__ import annotations
import gc
import hashlib
import os
import pickle
import random
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
import numpy as np
import torch
import torch.nn.functional as F
from swiftgnas.evidence.prefix_policy_artifacts import digest_json
from swiftgnas.execution.numerical_failure import require_finite_loss, require_finite_module_state

SYSTEM_WARMUP_SCHEMA_VERSION = 1
FULLBATCH_STEP_V1 = "fullbatch_step_v1"
MINIBATCH_STEP_V1 = "minibatch_step_v1"


def _torch_runtime_contract() -> dict[str, Any]:
    return {
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "torch_num_threads": int(torch.get_num_threads()),
    }


def _pickle_digest(value: Any) -> str:
    return hashlib.sha256(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)).hexdigest()


@dataclass(frozen=True, slots=True)
class PaperSystemWarmupReceiptV1:
    worker_id: int
    record_idx: int
    candidate_digest: str
    model_seed: int
    optimizer_contract_digest: str
    data_contract_digest: str
    execution_determinism_mode: str
    runtime_contract: Mapping[str, Any]
    wall_seconds: float
    rng_restored: bool
    complete: bool = True
    schema_version: int = SYSTEM_WARMUP_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.worker_id, bool) or not isinstance(self.worker_id, int) or self.worker_id < 0:
            raise ValueError("warmup worker_id must be a non-negative integer")
        if isinstance(self.record_idx, bool) or not isinstance(self.record_idx, int) or self.record_idx < 0:
            raise ValueError("warmup record_idx must be a non-negative integer")
        for name in ("candidate_digest", "optimizer_contract_digest", "data_contract_digest"):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"warmup {name} must be a SHA-256 digest")
        if self.execution_determinism_mode not in {"paper_v1", "throughput_v1"}:
            raise ValueError("warmup execution_determinism_mode is invalid")
        if not isinstance(self.wall_seconds, (int, float)) or float(self.wall_seconds) < 0.0:
            raise ValueError("warmup wall_seconds must be non-negative")
        if self.rng_restored is not True or self.complete is not True:
            raise ValueError("warmup receipt must be complete with exact RNG restoration")
        object.__setattr__(self, "runtime_contract", dict(self.runtime_contract))
        object.__setattr__(self, "wall_seconds", float(self.wall_seconds))

    @property
    def contract_digest(self) -> str:
        return digest_json(
            {
                "schema_version": self.schema_version,
                "record_idx": self.record_idx,
                "candidate_digest": self.candidate_digest,
                "model_seed": self.model_seed,
                "optimizer_contract_digest": self.optimizer_contract_digest,
                "data_contract_digest": self.data_contract_digest,
                "execution_determinism_mode": self.execution_determinism_mode,
                "runtime_contract": dict(self.runtime_contract),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "worker_id": self.worker_id,
            "record_idx": self.record_idx,
            "candidate_digest": self.candidate_digest,
            "model_seed": self.model_seed,
            "optimizer_contract_digest": self.optimizer_contract_digest,
            "data_contract_digest": self.data_contract_digest,
            "execution_determinism_mode": self.execution_determinism_mode,
            "runtime_contract": dict(self.runtime_contract),
            "contract_digest": self.contract_digest,
            "wall_seconds": self.wall_seconds,
            "rng_restored": self.rng_restored,
            "complete": self.complete,
        }


def run_fullbatch_system_warmup_v1(
    *,
    worker_id: int,
    record_idx: int,
    candidate_digest: str,
    model_seed: int,
    model_factory: Callable[[], Any],
    dataset: Any,
    device: str,
    lr: float,
    weight_decay: float,
    execution_determinism_mode: str,
) -> PaperSystemWarmupReceiptV1:
    if not str(device).startswith("cuda"):
        raise ValueError("fullbatch_step_v1 requires a CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("fullbatch_step_v1 requires CUDA availability")
    started = time.perf_counter()
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state().clone()
    cuda_device = torch.device(device)
    cuda_states = [state.clone() for state in torch.cuda.get_rng_state_all()]
    python_digest = _pickle_digest(python_state)
    numpy_digest = _pickle_digest(numpy_state)
    optimizer_contract = {"optimizer": "Adam", "lr": float(lr), "weight_decay": float(weight_decay)}
    data_contract = {
        "input_shape": list(getattr(dataset, "input_shape", ())),
        "num_classes": int(getattr(dataset, "num_classes")),
        "num_nodes": int(getattr(dataset, "num_nodes")),
        "num_edges": int(getattr(dataset, "edge_index").size(1)),
        "mode": "full_batch",
    }
    model: Any = None
    optimizer: Any = None
    try:
        torch.manual_seed(int(model_seed))
        model = model_factory()
        optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        model.train()
        optimizer.zero_grad()
        logits = model(dataset.x, **dataset.runtime_context())
        loss = F.cross_entropy(logits[dataset.train_mask], dataset.labels[dataset.train_mask])
        detail = {
            "phase": "warmup",
            "location": "system_warmup",
            "worker_id": worker_id,
            "instance": candidate_digest,
            "completed_batches": 0,
            "seed_exposures": 0,
            "completed_epochs": 0,
            "elapsed_seconds": time.perf_counter() - started,
        }
        require_finite_loss(loss, detail=detail, reference=True)
        loss.backward()
        optimizer.step()
        detail.update(
            completed_batches=1,
            seed_exposures=int(dataset.train_mask.sum()),
            completed_epochs=1,
            elapsed_seconds=time.perf_counter() - started,
        )
        require_finite_module_state(model, detail=detail, reference=True)
        torch.cuda.synchronize(cuda_device)
    finally:
        optimizer = None
        model = None
        gc.collect()
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        torch.cuda.set_rng_state_all(cuda_states)
    current_cuda_states = torch.cuda.get_rng_state_all()
    rng_restored = (
        _pickle_digest(random.getstate()) == python_digest
        and _pickle_digest(np.random.get_state()) == numpy_digest
        and torch.equal(torch.get_rng_state(), torch_state)
        and (len(current_cuda_states) == len(cuda_states))
        and all(
            (torch.equal(current, expected) for current, expected in zip(current_cuda_states, cuda_states, strict=True))
        )
    )
    if not rng_restored:
        raise RuntimeError("paper system warmup failed to restore RNG state exactly")
    return PaperSystemWarmupReceiptV1(
        worker_id=worker_id,
        record_idx=record_idx,
        candidate_digest=candidate_digest,
        model_seed=model_seed,
        optimizer_contract_digest=digest_json(optimizer_contract),
        data_contract_digest=digest_json(data_contract),
        execution_determinism_mode=execution_determinism_mode,
        runtime_contract=_torch_runtime_contract(),
        wall_seconds=time.perf_counter() - started,
        rng_restored=True,
    )


def run_minibatch_system_warmup_v1(
    *,
    worker_id: int,
    record_idx: int,
    candidate_digest: str,
    model_seed: int,
    model_factory: Callable[[], Any],
    dataset: Any,
    device: str,
    lr: float,
    weight_decay: float,
    execution_determinism_mode: str,
    batch_size: int,
    fan_out: Any,
) -> PaperSystemWarmupReceiptV1:
    if not str(device).startswith("cuda"):
        raise ValueError("minibatch_step_v1 requires a CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("minibatch_step_v1 requires CUDA availability")
    started = time.perf_counter()
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state().clone()
    cuda_device = torch.device(device)
    cuda_states = [state.clone() for state in torch.cuda.get_rng_state_all()]
    python_digest = _pickle_digest(python_state)
    numpy_digest = _pickle_digest(numpy_state)
    optimizer_contract = {"optimizer": "Adam", "lr": float(lr), "weight_decay": float(weight_decay)}
    data_contract = {
        "mode": "minibatch",
        "batch_size": int(batch_size),
        "fan_out": list(fan_out),
        "input_shape": list(getattr(dataset, "input_shape", ())),
        "num_classes": int(getattr(dataset, "num_classes")),
        "num_nodes": int(getattr(dataset, "num_nodes")),
        "num_edges": int(getattr(dataset, "edge_index").size(1)),
    }
    from swiftgnas.execution.trainers.kernels import _create_neighbor_loader

    model: Any = None
    optimizer: Any = None
    try:
        torch.manual_seed(int(model_seed))
        model = model_factory()
        optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        model.train()
        optimizer.zero_grad()
        loader = _create_neighbor_loader(dataset, batch_size=batch_size, fan_out=fan_out, seed=int(model_seed))
        batch = next(iter(loader))
        n_id = batch.n_id.to(cuda_device)
        edge_index = batch.edge_index.to(cuda_device)
        seed_count = int(batch.batch_size)
        x = dataset.x[n_id]
        labels = dataset.labels[n_id[:seed_count]]
        logits = model(x, edge_index=edge_index)
        loss = F.cross_entropy(logits[:seed_count], labels)
        detail = {
            "phase": "warmup",
            "location": "system_warmup",
            "worker_id": worker_id,
            "instance": candidate_digest,
            "completed_batches": 0,
            "seed_exposures": 0,
            "completed_epochs": 0,
            "elapsed_seconds": time.perf_counter() - started,
        }
        require_finite_loss(loss, detail=detail, reference=True)
        loss.backward()
        optimizer.step()
        detail.update(completed_batches=1, seed_exposures=seed_count, elapsed_seconds=time.perf_counter() - started)
        require_finite_module_state(model, detail=detail, reference=True)
        torch.cuda.synchronize(cuda_device)
    finally:
        optimizer = None
        model = None
        gc.collect()
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        torch.cuda.set_rng_state_all(cuda_states)
    current_cuda_states = torch.cuda.get_rng_state_all()
    rng_restored = (
        _pickle_digest(random.getstate()) == python_digest
        and _pickle_digest(np.random.get_state()) == numpy_digest
        and torch.equal(torch.get_rng_state(), torch_state)
        and (len(current_cuda_states) == len(cuda_states))
        and all(
            (torch.equal(current, expected) for current, expected in zip(current_cuda_states, cuda_states, strict=True))
        )
    )
    if not rng_restored:
        raise RuntimeError("paper system warmup failed to restore RNG state exactly")
    return PaperSystemWarmupReceiptV1(
        worker_id=worker_id,
        record_idx=record_idx,
        candidate_digest=candidate_digest,
        model_seed=model_seed,
        optimizer_contract_digest=digest_json(optimizer_contract),
        data_contract_digest=digest_json(data_contract),
        execution_determinism_mode=execution_determinism_mode,
        runtime_contract=_torch_runtime_contract(),
        wall_seconds=time.perf_counter() - started,
        rng_restored=True,
    )


__all__ = [
    "FULLBATCH_STEP_V1",
    "MINIBATCH_STEP_V1",
    "PaperSystemWarmupReceiptV1",
    "run_fullbatch_system_warmup_v1",
    "run_minibatch_system_warmup_v1",
]
