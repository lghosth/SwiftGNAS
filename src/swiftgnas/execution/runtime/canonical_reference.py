from __future__ import annotations
import hashlib
import os
import random
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal
import torch
import torch.nn.functional as F
from swiftgnas.evidence.prefix_policy_artifacts import canonical_json, digest_json
from swiftgnas.execution.numerical_failure import require_finite_loss, require_finite_module_state
from swiftgnas.execution.runtime.warm_state import WarmState

PAPER_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
EXECUTION_DETERMINISM_ENV = "SWIFTGNAS_EXECUTION_DETERMINISM_MODE"
PAPER_DETERMINISM_MODE = "paper_v1"
THROUGHPUT_DETERMINISM_MODE = "throughput_v1"
EXECUTION_DETERMINISM_MODES = (PAPER_DETERMINISM_MODE, THROUGHPUT_DETERMINISM_MODE)


def normalize_execution_determinism_mode(mode: Any) -> str:
    if mode is None:
        return THROUGHPUT_DETERMINISM_MODE
    text = str(mode)
    if text not in EXECUTION_DETERMINISM_MODES:
        raise ValueError(f"execution_determinism_mode must be one of {EXECUTION_DETERMINISM_MODES}, observed {mode!r}")
    return text


def enable_paper_determinism_v1() -> None:
    configured = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if configured is None and torch.cuda.is_initialized():
        raise RuntimeError("paper determinism requires CUBLAS_WORKSPACE_CONFIG before CUDA initialization")
    if configured not in {None, PAPER_CUBLAS_WORKSPACE_CONFIG}:
        raise RuntimeError(
            f"paper determinism requires CUBLAS_WORKSPACE_CONFIG={PAPER_CUBLAS_WORKSPACE_CONFIG}, observed {configured!r}"
        )
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = PAPER_CUBLAS_WORKSPACE_CONFIG
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def enable_throughput_nondeterminism_v1() -> None:
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("throughput_v1 requested but deterministic algorithms remain enabled")


def enable_execution_determinism_v1(mode: Any) -> str:
    resolved = normalize_execution_determinism_mode(mode)
    if resolved == PAPER_DETERMINISM_MODE:
        enable_paper_determinism_v1()
    else:
        enable_throughput_nondeterminism_v1()
    return resolved


def _field(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value[name]
    return getattr(value, name)


def _nonempty(value: Any, name: str) -> str:
    result = str(value)
    if not result:
        raise ValueError(f"{name} must be non-empty")
    return result


def _seed(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


@dataclass(frozen=True, slots=True, order=True)
class CanonicalAnchorPayloadV1:
    prefix_identity: str
    structure_digest: str
    action_digest: str
    model_seed: int
    data_seed: int
    schema: str = "CanonicalAnchorPayloadV1"

    def __post_init__(self) -> None:
        for name in ("prefix_identity", "structure_digest", "action_digest"):
            object.__setattr__(self, name, _nonempty(getattr(self, name), name))
        _seed(self.model_seed, "model_seed")
        _seed(self.data_seed, "data_seed")
        if self.schema != "CanonicalAnchorPayloadV1":
            raise ValueError("canonical anchor schema mismatch")

    @classmethod
    def from_proposal(cls, proposal: Any) -> CanonicalAnchorPayloadV1:
        return cls(
            prefix_identity=_field(proposal, "runtime_prefix_fingerprint"),
            structure_digest=_field(proposal, "structure_digest"),
            action_digest=_field(proposal, "action_digest"),
            model_seed=_field(proposal, "model_seed"),
            data_seed=_field(proposal, "data_seed"),
        )

    @property
    def sort_key(self) -> tuple[str, str, int, int]:
        return (self.structure_digest, self.action_digest, self.model_seed, self.data_seed)

    @property
    def identity(self) -> str:
        return digest_json(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "prefix_identity": self.prefix_identity,
            "structure_digest": self.structure_digest,
            "action_digest": self.action_digest,
            "model_seed": self.model_seed,
            "data_seed": self.data_seed,
        }


def select_canonical_anchor_v1(proposals: Sequence[Any]) -> tuple[CanonicalAnchorPayloadV1, Any]:
    if not proposals:
        raise ValueError("canonical anchor selection requires a complete non-empty proposal set")
    pairs = [(CanonicalAnchorPayloadV1.from_proposal(proposal), proposal) for proposal in proposals]
    prefixes = {payload.prefix_identity for payload, _ in pairs}
    if len(prefixes) != 1:
        raise ValueError("canonical anchor proposals must share one prefix identity")
    pairs.sort(key=lambda pair: pair[0].sort_key)
    return pairs[0]


def derive_reference_train_seed_v1(anchor: CanonicalAnchorPayloadV1, reference_contract_digest: str) -> int:
    payload = {
        "schema": "ReferenceTrainSeedV1",
        "anchor": anchor.to_dict(),
        "reference_contract_digest": _nonempty(reference_contract_digest, "reference_contract_digest"),
    }
    return int.from_bytes(hashlib.sha256(canonical_json(payload).encode("utf-8")).digest()[:8], "big", signed=False)


@dataclass(frozen=True, slots=True)
class ReferenceIdentityV1:
    arm_identity: str
    profile: str
    dataset_identity: str
    model_config_identity: str
    prefix_identity: str
    canonical_anchor_identity: str
    reference_train_seed: int
    data_seed: int
    initialization_seed: int
    reference_epochs: int
    optimizer_contract: Mapping[str, Any]
    loader_contract: Mapping[str, Any]
    schema: str = "ReferenceIdentityV1"

    def __post_init__(self) -> None:
        for name in (
            "arm_identity",
            "profile",
            "dataset_identity",
            "model_config_identity",
            "prefix_identity",
            "canonical_anchor_identity",
        ):
            object.__setattr__(self, name, _nonempty(getattr(self, name), name))
        for name in ("reference_train_seed", "data_seed", "initialization_seed", "reference_epochs"):
            _seed(getattr(self, name), name)
        if self.reference_epochs < 1:
            raise ValueError("reference_epochs must be positive")
        if self.schema != "ReferenceIdentityV1":
            raise ValueError("reference identity schema mismatch")
        object.__setattr__(self, "optimizer_contract", dict(self.optimizer_contract))
        object.__setattr__(self, "loader_contract", dict(self.loader_contract))

    @property
    def digest(self) -> str:
        return digest_json(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "arm_identity": self.arm_identity,
            "profile": self.profile,
            "dataset_identity": self.dataset_identity,
            "model_config_identity": self.model_config_identity,
            "prefix_identity": self.prefix_identity,
            "canonical_anchor_identity": self.canonical_anchor_identity,
            "reference_train_seed": self.reference_train_seed,
            "data_seed": self.data_seed,
            "initialization_seed": self.initialization_seed,
            "reference_epochs": self.reference_epochs,
            "optimizer_contract": dict(self.optimizer_contract),
            "loader_contract": dict(self.loader_contract),
        }


@dataclass(frozen=True, slots=True)
class ReferenceRequestV1:
    reference_identity: ReferenceIdentityV1
    anchor: CanonicalAnchorPayloadV1
    reference_contract_digest: str

    def __post_init__(self) -> None:
        if self.reference_identity.prefix_identity != self.anchor.prefix_identity:
            raise ValueError("reference request prefix/anchor mismatch")
        if self.reference_identity.canonical_anchor_identity != self.anchor.identity:
            raise ValueError("reference request anchor identity mismatch")
        if self.reference_identity.initialization_seed != self.anchor.model_seed:
            raise ValueError("reference initialization seed must equal anchor model seed")
        if self.reference_identity.data_seed != self.anchor.data_seed:
            raise ValueError("reference data seed must equal anchor data seed")
        expected_contract = digest_json(
            {
                "schema": "ReferenceContractV1",
                "reference_epochs": self.reference_identity.reference_epochs,
                "optimizer_contract": dict(self.reference_identity.optimizer_contract),
                "loader_contract": dict(self.reference_identity.loader_contract),
            }
        )
        if self.reference_contract_digest != expected_contract:
            raise ValueError("reference request contract digest mismatch")
        expected = derive_reference_train_seed_v1(self.anchor, self.reference_contract_digest)
        if self.reference_identity.reference_train_seed != expected:
            raise ValueError("reference train seed derivation mismatch")

    @property
    def key(self) -> tuple[str, str]:
        return (self.reference_identity.arm_identity, self.reference_identity.prefix_identity)

    @property
    def digest(self) -> str:
        return digest_json(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "ReferenceRequestV1",
            "reference_identity": self.reference_identity.to_dict(),
            "anchor": self.anchor.to_dict(),
            "reference_contract_digest": self.reference_contract_digest,
        }


def build_reference_request_v1(
    *,
    proposals: Sequence[Any],
    arm_identity: str,
    profile: str,
    dataset_identity: str,
    model_config_identity: str,
    reference_epochs: int,
    optimizer_contract: Mapping[str, Any],
    loader_contract: Mapping[str, Any],
    expected_model_seed: int,
    expected_data_seed: int,
) -> tuple[ReferenceRequestV1, Any]:
    _seed(expected_model_seed, "expected_model_seed")
    _seed(expected_data_seed, "expected_data_seed")
    anchor, proposal = select_canonical_anchor_v1(proposals)
    for candidate in proposals:
        payload = CanonicalAnchorPayloadV1.from_proposal(candidate)
        if payload.model_seed != expected_model_seed or payload.data_seed != expected_data_seed:
            raise ValueError("canonical reference proposals must match arm-static model_seed and data_seed")
    reference_contract = {
        "schema": "ReferenceContractV1",
        "reference_epochs": reference_epochs,
        "optimizer_contract": dict(optimizer_contract),
        "loader_contract": dict(loader_contract),
    }
    contract_digest = digest_json(reference_contract)
    identity = ReferenceIdentityV1(
        arm_identity=arm_identity,
        profile=profile,
        dataset_identity=dataset_identity,
        model_config_identity=model_config_identity,
        prefix_identity=anchor.prefix_identity,
        canonical_anchor_identity=anchor.identity,
        reference_train_seed=derive_reference_train_seed_v1(anchor, contract_digest),
        data_seed=anchor.data_seed,
        initialization_seed=anchor.model_seed,
        reference_epochs=reference_epochs,
        optimizer_contract=optimizer_contract,
        loader_contract=loader_contract,
    )
    return (ReferenceRequestV1(identity, anchor, contract_digest), proposal)


def _tensor_manifest(warm_state: WarmState) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    for module_name in sorted(warm_state.state_dicts):
        state_dict = warm_state.state_dicts[module_name]
        for tensor_name in sorted(state_dict):
            tensor = state_dict[tensor_name].detach().cpu().contiguous()
            manifest.append(
                {
                    "module": module_name,
                    "name": tensor_name,
                    "dtype": str(tensor.dtype),
                    "shape": list(tensor.shape),
                    "sha256": _tensor_digest(tensor),
                }
            )
    if not manifest:
        raise ValueError("canonical WarmState snapshot must contain at least one tensor")
    return manifest


def _tensor_schema_manifest(warm_state: WarmState) -> tuple[dict[str, Any], ...]:
    manifest: list[dict[str, Any]] = []
    for module_name in sorted(warm_state.state_dicts):
        state_dict = warm_state.state_dicts[module_name]
        for tensor_name in sorted(state_dict):
            tensor = state_dict[tensor_name]
            manifest.append(
                {"module": module_name, "name": tensor_name, "dtype": str(tensor.dtype), "shape": list(tensor.shape)}
            )
    if not manifest:
        raise ValueError("canonical WarmState snapshot must contain at least one tensor")
    return tuple(manifest)


def _strict_model_schema_manifest(model: Any, prefix_node_ids: Sequence[str]) -> tuple[dict[str, Any], ...]:
    state_dicts: dict[str, Mapping[str, torch.Tensor]] = {}
    executor = model.executor
    for node_id in prefix_node_ids:
        if node_id not in executor.node_ops:
            raise ValueError(f"canonical reference model is missing prefix node {node_id!r}")
        state_dicts[node_id] = executor.node_ops[node_id].state_dict()
        if hasattr(executor, "merge_ops") and node_id in executor.merge_ops:
            state_dicts[f"merge.{node_id}"] = executor.merge_ops[node_id].state_dict()
    schema: list[dict[str, Any]] = []
    for module_name in sorted(state_dicts):
        for tensor_name, tensor in sorted(state_dicts[module_name].items()):
            schema.append(
                {"module": module_name, "name": tensor_name, "dtype": str(tensor.dtype), "shape": list(tensor.shape)}
            )
    if not schema:
        raise ValueError("canonical reference strict snapshot schema must contain at least one tensor")
    return tuple(schema)


@dataclass(frozen=True, slots=True)
class CanonicalWarmStateV1:
    prefix_identity: str
    warm_state: WarmState
    snapshot_digest: str
    schema: str = "CanonicalWarmStateV1"

    @classmethod
    def from_warm_state(cls, prefix_identity: str, warm_state: WarmState) -> CanonicalWarmStateV1:
        payload = {
            "schema": "CanonicalWarmStateV1",
            "prefix_identity": _nonempty(prefix_identity, "prefix_identity"),
            "tensors": _tensor_manifest(warm_state),
        }
        return cls(prefix_identity=prefix_identity, warm_state=warm_state, snapshot_digest=digest_json(payload))

    def verify(self) -> None:
        actual = CanonicalWarmStateV1.from_warm_state(self.prefix_identity, self.warm_state)
        if actual.snapshot_digest != self.snapshot_digest:
            raise ValueError("canonical WarmState snapshot digest mismatch")

    def replica(self) -> CanonicalWarmStateV1:
        copied: dict[str, OrderedDict[str, Any]] = {}
        for module_name, state_dict in self.warm_state.state_dicts.items():
            copied[module_name] = OrderedDict(
                ((name, tensor.detach().cpu().clone()) for name, tensor in state_dict.items())
            )
        return CanonicalWarmStateV1(
            prefix_identity=self.prefix_identity, warm_state=WarmState(copied), snapshot_digest=self.snapshot_digest
        )


def _tensor_digest(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().contiguous().view(torch.uint8)
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def _state_mapping_digest(state: Mapping[str, torch.Tensor]) -> str:
    return digest_json(
        [
            {"name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape), "sha256": _tensor_digest(tensor)}
            for name, tensor in sorted(state.items())
        ]
    )


def warm_state_schema_v1(warm_state: WarmState) -> tuple[dict[str, Any], ...]:
    return _tensor_schema_manifest(warm_state)


def warm_state_manifest_digest_v1(warm_state: WarmState) -> str:
    return digest_json(_tensor_manifest(warm_state))


def _rng_boundary_digest(*, include_cuda: bool) -> str:
    payload: dict[str, Any] = {
        "python": digest_json(random.getstate()),
        "torch_cpu": _tensor_digest(torch.get_rng_state()),
        "torch_cuda": [],
    }
    if include_cuda:
        payload["torch_cuda"] = [_tensor_digest(state) for state in torch.cuda.get_rng_state_all()]
    return digest_json(payload)


def _batch_trace_entry(epoch: int, batch_index: int, batch: Any) -> dict[str, Any]:
    return {"epoch": epoch, "batch_index": batch_index, "batch_size": int(batch.batch_size)}


@dataclass(frozen=True, slots=True)
class ReferenceTrainingEvidenceV1:
    completed_epochs: int
    optimizer_contract: Mapping[str, Any]
    loader_boundary_digest: str
    rng_boundary_digest: str
    batch_trace_digest: str
    final_state_digest: str
    snapshot_schema: tuple[Mapping[str, Any], ...]
    snapshot_manifest_digest: str
    schema: str = "ReferenceTrainingEvidenceV1"

    def __post_init__(self) -> None:
        if self.schema != "ReferenceTrainingEvidenceV1":
            raise ValueError("reference training evidence schema mismatch")
        if isinstance(self.completed_epochs, bool) or not isinstance(self.completed_epochs, int):
            raise ValueError("reference training completed_epochs must be an integer")
        if self.completed_epochs < 1:
            raise ValueError("reference training completed_epochs must be positive")
        object.__setattr__(self, "optimizer_contract", dict(self.optimizer_contract))
        schema = tuple((dict(item) for item in self.snapshot_schema))
        if not schema or any((set(item) != {"module", "name", "dtype", "shape"} for item in schema)):
            raise ValueError("reference training snapshot schema is malformed")
        object.__setattr__(self, "snapshot_schema", schema)
        for name in (
            "loader_boundary_digest",
            "rng_boundary_digest",
            "batch_trace_digest",
            "final_state_digest",
            "snapshot_manifest_digest",
        ):
            _nonempty(getattr(self, name), name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "completed_epochs": self.completed_epochs,
            "optimizer_contract": dict(self.optimizer_contract),
            "loader_boundary_digest": self.loader_boundary_digest,
            "rng_boundary_digest": self.rng_boundary_digest,
            "batch_trace_digest": self.batch_trace_digest,
            "final_state_digest": self.final_state_digest,
            "snapshot_schema": [dict(item) for item in self.snapshot_schema],
            "snapshot_manifest_digest": self.snapshot_manifest_digest,
        }


@dataclass(frozen=True, slots=True)
class ReferenceTrainingResultV1:
    warm_state: WarmState
    evidence: ReferenceTrainingEvidenceV1


def train_canonical_reference_v1(
    *, request: ReferenceRequestV1, model: Any, dataset: Any, prefix_node_ids: Sequence[str], device: str
) -> ReferenceTrainingResultV1:
    identity = request.reference_identity
    optimizer_contract = dict(identity.optimizer_contract)
    loader_contract = dict(identity.loader_contract)
    if optimizer_contract.get("optimizer") != "Adam":
        raise ValueError("canonical reference v1 requires optimizer='Adam'")
    lr = float(optimizer_contract.get("lr", 0.01))
    weight_decay = float(optimizer_contract.get("weight_decay", 0.0))
    batch_size = loader_contract.get("batch_size")
    fan_out = loader_contract.get("fan_out")
    if (batch_size is None) != (fan_out is None):
        raise ValueError("reference loader batch_size and fan_out must be configured together")
    include_cuda = str(device).startswith("cuda")
    caller_python = random.getstate()
    caller_torch = torch.get_rng_state().clone()
    caller_cuda = torch.cuda.get_rng_state_all() if include_cuda else []
    try:
        random.seed(identity.reference_train_seed)
        torch.manual_seed(identity.reference_train_seed)
        if include_cuda:
            if not torch.cuda.is_available() or not torch.cuda.is_initialized():
                raise RuntimeError("canonical CUDA reference requires initialized CUDA")
            torch.cuda.manual_seed_all(identity.reference_train_seed)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        batch_trace: list[dict[str, Any]] = []
        generator: torch.Generator | None = None
        loader = None
        from swiftgnas.execution.trainers.timing_profile import (
            profile_epoch,
            profiled_batches,
            profiled_call,
            profiled_host_call,
        )

        if batch_size is not None:
            from torch_geometric.data import Data
            from torch_geometric.loader import NeighborLoader

            generator = torch.Generator().manual_seed(identity.data_seed)
            data = Data(edge_index=dataset.edge_index.detach().cpu().long(), num_nodes=dataset.num_nodes)
            input_nodes = torch.where(dataset.train_mask.detach().cpu())[0].long()
            loader = profiled_host_call(
                "DATA_LOADER_BUILD",
                NeighborLoader,
                data,
                input_nodes=input_nodes,
                num_neighbors=list(fan_out),
                batch_size=int(batch_size),
                shuffle=True,
                drop_last=False,
                generator=generator,
                num_workers=0,
            )
        initial_generator_digest = None if generator is None else _tensor_digest(generator.get_state())
        model_device = torch.device(device)
        completed_steps = 0
        seed_exposures = 0
        completed_epochs = 0
        import time

        reference_started = time.perf_counter()

        def workload() -> dict[str, Any]:
            return {
                "completed_steps": completed_steps,
                "completed_batches": completed_steps,
                "seed_exposures": seed_exposures,
                "completed_epochs": completed_epochs,
                "elapsed_seconds": time.perf_counter() - reference_started,
            }

        def prepare_batch(batch):
            return (batch.n_id.to(model_device), batch.edge_index.to(model_device), int(batch.batch_size))

        for epoch in range(identity.reference_epochs):
            model.train()
            if loader is None:
                optimizer.zero_grad()
                logits = profiled_call("REF_FWD", model, dataset.x, **dataset.runtime_context())
                loss = profiled_call(
                    "REF_LOSS", F.cross_entropy, logits[dataset.train_mask], dataset.labels[dataset.train_mask]
                )
                require_finite_loss(
                    loss,
                    detail={
                        "location": "canonical_reference_training",
                        "phase": "warmup",
                        "prefix_identity": identity.prefix_identity,
                        "epoch": epoch,
                        "batch": "full_batch",
                        **workload(),
                    },
                    reference=True,
                )
                profiled_call("REF_BACKWARD", loss.backward)
                profiled_call("REF_UPDATE", optimizer.step)
                completed_steps += 1
                seed_exposures += int(dataset.train_mask.sum())
                completed_epochs = epoch + 1
                batch_trace.append({"epoch": epoch, "batch_index": 0, "mode": "full_batch"})
                profile_epoch()
                continue
            for batch_index, batch in enumerate(profiled_batches(loader)):
                batch_trace.append(_batch_trace_entry(epoch, batch_index, batch))
                n_id, edge_index, seed_count = profiled_call("DATA_DEVICE_PREPARE", prepare_batch, batch)
                optimizer.zero_grad()
                logits = profiled_call(
                    "REF_FWD",
                    model,
                    profiled_call("DATA_FEATURE_GATHER", lambda: dataset.x[n_id]),
                    edge_index=edge_index,
                )
                loss = profiled_call(
                    "REF_LOSS",
                    F.cross_entropy,
                    logits[:seed_count],
                    profiled_call("DATA_FEATURE_GATHER", lambda: dataset.labels[n_id[:seed_count]]),
                )
                require_finite_loss(
                    loss,
                    detail={
                        "location": "canonical_reference_training",
                        "phase": "warmup",
                        "prefix_identity": identity.prefix_identity,
                        "epoch": epoch,
                        "batch": f"batch_{batch_index}",
                        **workload(),
                    },
                    reference=True,
                )
                profiled_call("REF_BACKWARD", loss.backward)
                profiled_call("REF_UPDATE", optimizer.step)
                completed_steps += 1
                seed_exposures += seed_count
            completed_epochs = epoch + 1
            profile_epoch()
        require_finite_module_state(
            model,
            detail={
                "location": "canonical_reference_pre_publish",
                "phase": "warmup",
                "prefix_identity": identity.prefix_identity,
                **workload(),
            },
            reference=True,
        )
        from swiftgnas.execution.trainers.run_telemetry import current_observation

        trace = current_observation("reference")
        if trace is not None:
            trace.trained(request.digest, completed_epochs, workload=workload())
        expected_snapshot_schema = _strict_model_schema_manifest(model, tuple(prefix_node_ids))
        warm_state = profiled_host_call("REF_STATE_EXPORT", WarmState.from_model_strict, model, tuple(prefix_node_ids))
        if _tensor_schema_manifest(warm_state) != expected_snapshot_schema:
            raise ValueError("canonical WarmState does not match the strict model snapshot schema")
        batch_trace_digest = digest_json(batch_trace)
        final_generator_digest = None if generator is None else _tensor_digest(generator.get_state())
        evidence = ReferenceTrainingEvidenceV1(
            completed_epochs=identity.reference_epochs,
            optimizer_contract=optimizer_contract,
            loader_boundary_digest=digest_json(
                {
                    "schema": "ReferenceLoaderBoundaryV1",
                    "data_seed": identity.data_seed,
                    "loader_contract": loader_contract,
                    "initial_generator_digest": initial_generator_digest,
                    "final_generator_digest": final_generator_digest,
                    "batch_trace_digest": batch_trace_digest,
                }
            ),
            rng_boundary_digest=_rng_boundary_digest(include_cuda=include_cuda),
            batch_trace_digest=batch_trace_digest,
            final_state_digest=_state_mapping_digest(model.state_dict()),
            snapshot_schema=expected_snapshot_schema,
            snapshot_manifest_digest=warm_state_manifest_digest_v1(warm_state),
        )
        return ReferenceTrainingResultV1(warm_state=warm_state, evidence=evidence)
    finally:
        random.setstate(caller_python)
        torch.set_rng_state(caller_torch)
        if include_cuda:
            torch.cuda.set_rng_state_all(caller_cuda)


@dataclass(frozen=True, slots=True)
class ReferenceMaterializationReceiptV1:
    reference_identity_digest: str
    anchor_payload: Mapping[str, Any]
    reference_contract_digest: str
    completed_epochs: int
    optimizer_contract: Mapping[str, Any]
    loader_boundary_digest: str
    rng_boundary_digest: str
    batch_trace_digest: str
    final_state_digest: str
    snapshot_schema_digest: str
    snapshot_manifest_digest: str
    snapshot_digest: str
    producer_outcome: Literal["published"] = "published"
    schema: str = "ReferenceMaterializationReceiptV1"

    def __post_init__(self) -> None:
        for name in (
            "reference_identity_digest",
            "reference_contract_digest",
            "loader_boundary_digest",
            "rng_boundary_digest",
            "batch_trace_digest",
            "final_state_digest",
            "snapshot_schema_digest",
            "snapshot_manifest_digest",
            "snapshot_digest",
        ):
            _nonempty(getattr(self, name), name)
        if self.completed_epochs < 1:
            raise ValueError("materialization receipt completed_epochs must be positive")
        if self.schema != "ReferenceMaterializationReceiptV1":
            raise ValueError("materialization receipt schema mismatch")
        if self.producer_outcome != "published":
            raise ValueError("only successful materialization receipts may be published")
        object.__setattr__(self, "optimizer_contract", dict(self.optimizer_contract))

    @property
    def digest(self) -> str:
        return digest_json(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "reference_identity_digest": self.reference_identity_digest,
            "anchor_payload": dict(self.anchor_payload),
            "reference_contract_digest": self.reference_contract_digest,
            "completed_epochs": self.completed_epochs,
            "optimizer_contract": dict(self.optimizer_contract),
            "loader_boundary_digest": self.loader_boundary_digest,
            "rng_boundary_digest": self.rng_boundary_digest,
            "batch_trace_digest": self.batch_trace_digest,
            "final_state_digest": self.final_state_digest,
            "snapshot_schema_digest": self.snapshot_schema_digest,
            "snapshot_manifest_digest": self.snapshot_manifest_digest,
            "snapshot_digest": self.snapshot_digest,
            "producer_outcome": self.producer_outcome,
        }


@dataclass(frozen=True, slots=True)
class MaterializedReferenceV1:
    request: ReferenceRequestV1
    warm_state: CanonicalWarmStateV1
    training_evidence: ReferenceTrainingEvidenceV1
    receipt: ReferenceMaterializationReceiptV1

    def verify(self) -> None:
        manifest = _tensor_manifest(self.warm_state.warm_state)
        snapshot_payload = {
            "schema": "CanonicalWarmStateV1",
            "prefix_identity": self.warm_state.prefix_identity,
            "tensors": manifest,
        }
        if digest_json(snapshot_payload) != self.warm_state.snapshot_digest:
            raise ValueError("canonical WarmState snapshot digest mismatch")
        if self.warm_state.prefix_identity != self.request.reference_identity.prefix_identity:
            raise ValueError("materialized reference prefix mismatch")
        if self.receipt.reference_identity_digest != self.request.reference_identity.digest:
            raise ValueError("materialization receipt reference identity mismatch")
        if dict(self.receipt.anchor_payload) != self.request.anchor.to_dict():
            raise ValueError("materialization receipt anchor mismatch")
        if self.receipt.reference_contract_digest != self.request.reference_contract_digest:
            raise ValueError("materialization receipt contract mismatch")
        evidence = self.training_evidence
        if evidence.completed_epochs != self.request.reference_identity.reference_epochs:
            raise ValueError("reference training evidence epoch mismatch")
        if dict(evidence.optimizer_contract) != dict(self.request.reference_identity.optimizer_contract):
            raise ValueError("reference training optimizer contract mismatch")
        actual_schema = tuple(
            ({"module": m["module"], "name": m["name"], "dtype": m["dtype"], "shape": m["shape"]} for m in manifest)
        )
        if tuple((dict(item) for item in evidence.snapshot_schema)) != actual_schema:
            raise ValueError("reference training strict snapshot schema mismatch")
        if evidence.snapshot_manifest_digest != digest_json(manifest):
            raise ValueError("reference training snapshot manifest mismatch")
        if self.receipt.completed_epochs != evidence.completed_epochs:
            raise ValueError("materialization receipt epoch mismatch")
        if dict(self.receipt.optimizer_contract) != dict(evidence.optimizer_contract):
            raise ValueError("materialization receipt optimizer contract mismatch")
        if self.receipt.snapshot_schema_digest != digest_json([dict(item) for item in evidence.snapshot_schema]):
            raise ValueError("materialization receipt snapshot schema mismatch")
        for name in (
            "loader_boundary_digest",
            "rng_boundary_digest",
            "batch_trace_digest",
            "final_state_digest",
            "snapshot_manifest_digest",
        ):
            if getattr(self.receipt, name) != getattr(evidence, name):
                raise ValueError(f"materialization receipt {name} mismatch")
        if self.receipt.snapshot_digest != self.warm_state.snapshot_digest:
            raise ValueError("materialization receipt snapshot mismatch")


def materialize_reference_v1(
    request: ReferenceRequestV1, training_result: ReferenceTrainingResultV1
) -> MaterializedReferenceV1:
    canonical = CanonicalWarmStateV1.from_warm_state(
        request.reference_identity.prefix_identity, training_result.warm_state
    )
    evidence = training_result.evidence
    receipt = ReferenceMaterializationReceiptV1(
        reference_identity_digest=request.reference_identity.digest,
        anchor_payload=request.anchor.to_dict(),
        reference_contract_digest=request.reference_contract_digest,
        completed_epochs=evidence.completed_epochs,
        optimizer_contract=evidence.optimizer_contract,
        loader_boundary_digest=evidence.loader_boundary_digest,
        rng_boundary_digest=evidence.rng_boundary_digest,
        batch_trace_digest=evidence.batch_trace_digest,
        final_state_digest=evidence.final_state_digest,
        snapshot_schema_digest=digest_json([dict(item) for item in evidence.snapshot_schema]),
        snapshot_manifest_digest=evidence.snapshot_manifest_digest,
        snapshot_digest=canonical.snapshot_digest,
    )
    result = MaterializedReferenceV1(request=request, warm_state=canonical, training_evidence=evidence, receipt=receipt)
    result.verify()
    return result


@dataclass(frozen=True, slots=True)
class PrefixReferenceBindingV1:
    request_digest: str
    reference_identity_digest: str
    canonical_anchor_identity: str
    producer_token: str
    canonical_warm_state_digest: str | None = None
    materialization_receipt_digest: str | None = None


@dataclass(slots=True)
class _Entry:
    request: ReferenceRequestV1
    producer_token: str
    lifecycle: Literal["unbound", "producing", "published", "failed"] = "unbound"
    materialized: MaterializedReferenceV1 | None = None
    error: BaseException | None = None


class CanonicalReferenceRegistryV1:
    def __init__(self, arm_identity: str) -> None:
        self.arm_identity = _nonempty(arm_identity, "arm_identity")
        self._entries: dict[tuple[str, str], _Entry] = {}
        self._condition = threading.Condition(threading.RLock())
        self.materialization_count = 0

    def declare(self, request: ReferenceRequestV1, *, producer_token: str) -> None:
        token = _nonempty(producer_token, "producer_token")
        if request.reference_identity.arm_identity != self.arm_identity:
            raise ValueError("reference request belongs to another arm")
        with self._condition:
            entry = self._entries.get(request.key)
            if entry is None:
                self._entries[request.key] = _Entry(request=request, producer_token=token)
            elif entry.request.to_dict() != request.to_dict():
                raise ValueError("canonical reference binding conflict")
            elif entry.producer_token != token:
                raise ValueError("canonical reference producer token conflict")

    def declare_round_requirements(self, requirements: Sequence[tuple[ReferenceRequestV1, str]]) -> None:
        ordered = sorted(requirements, key=lambda item: item[0].key)
        by_key: dict[tuple[str, str], tuple[ReferenceRequestV1, str]] = {}
        for request, raw_token in ordered:
            token = _nonempty(raw_token, "producer_token")
            if request.reference_identity.arm_identity != self.arm_identity:
                raise ValueError("reference request belongs to another arm")
            prior = by_key.get(request.key)
            if prior is not None and (prior[0].to_dict() != request.to_dict() or prior[1] != token):
                raise ValueError("canonical reference round requirements conflict")
            by_key[request.key] = (request, token)
        with self._condition:
            for key, (request, token) in by_key.items():
                entry = self._entries.get(key)
                if entry is not None and entry.request.to_dict() != request.to_dict():
                    raise ValueError("canonical reference binding conflict")
                if entry is not None and entry.producer_token != token:
                    raise ValueError("canonical reference producer token conflict")
            for key, (request, token) in by_key.items():
                self._entries.setdefault(key, _Entry(request=request, producer_token=token))

    def acquire(
        self, request: ReferenceRequestV1, *, producer_token: str, producer: Callable[[], MaterializedReferenceV1]
    ) -> MaterializedReferenceV1:
        token = _nonempty(producer_token, "producer_token")
        self.declare(request, producer_token=token)
        with self._condition:
            entry = self._entries[request.key]
            if entry.producer_token != token:
                raise ValueError("canonical reference producer token mismatch")
            while entry.lifecycle == "producing":
                self._condition.wait()
            if entry.lifecycle == "published":
                assert entry.materialized is not None
                entry.materialized.verify()
                return entry.materialized
            if entry.lifecycle == "failed":
                raise RuntimeError("canonical reference producer previously failed") from entry.error
            entry.lifecycle = "producing"
        try:
            materialized = producer()
            if not isinstance(materialized, MaterializedReferenceV1):
                raise TypeError("canonical reference producer returned an untyped result")
            if materialized.request.to_dict() != request.to_dict():
                raise ValueError("canonical reference producer returned a different binding")
            materialized.verify()
        except BaseException as exc:
            with self._condition:
                entry.lifecycle = "failed"
                entry.error = exc
                self._condition.notify_all()
            raise
        with self._condition:
            if entry.lifecycle != "producing" or entry.materialized is not None:
                raise RuntimeError("duplicate canonical reference publication")
            entry.materialized = materialized
            entry.lifecycle = "published"
            self.materialization_count += 1
            self._condition.notify_all()
            return materialized

    def get(self, arm_identity: str, prefix_identity: str) -> MaterializedReferenceV1:
        key = (arm_identity, prefix_identity)
        with self._condition:
            entry = self._entries.get(key)
            if entry is None or entry.lifecycle != "published" or entry.materialized is None:
                raise KeyError(key)
            entry.materialized.verify()
            return entry.materialized

    def lifecycle(self, prefix_identity: str) -> str:
        with self._condition:
            entry = self._entries.get((self.arm_identity, prefix_identity))
            return "unbound" if entry is None else entry.lifecycle

    def binding(self, prefix_identity: str) -> PrefixReferenceBindingV1:
        with self._condition:
            entry = self._entries[self.arm_identity, prefix_identity]
            materialized = entry.materialized
            return PrefixReferenceBindingV1(
                request_digest=entry.request.digest,
                reference_identity_digest=entry.request.reference_identity.digest,
                canonical_anchor_identity=entry.request.anchor.identity,
                producer_token=entry.producer_token,
                canonical_warm_state_digest=None if materialized is None else materialized.warm_state.snapshot_digest,
                materialization_receipt_digest=None if materialized is None else materialized.receipt.digest,
            )

    def close(self) -> None:
        with self._condition:
            self._entries.clear()


__all__ = [
    "CanonicalAnchorPayloadV1",
    "CanonicalReferenceRegistryV1",
    "CanonicalWarmStateV1",
    "EXECUTION_DETERMINISM_ENV",
    "EXECUTION_DETERMINISM_MODES",
    "PAPER_CUBLAS_WORKSPACE_CONFIG",
    "PAPER_DETERMINISM_MODE",
    "THROUGHPUT_DETERMINISM_MODE",
    "MaterializedReferenceV1",
    "PrefixReferenceBindingV1",
    "ReferenceIdentityV1",
    "ReferenceMaterializationReceiptV1",
    "ReferenceRequestV1",
    "ReferenceTrainingEvidenceV1",
    "ReferenceTrainingResultV1",
    "build_reference_request_v1",
    "derive_reference_train_seed_v1",
    "enable_execution_determinism_v1",
    "enable_paper_determinism_v1",
    "enable_throughput_nondeterminism_v1",
    "materialize_reference_v1",
    "normalize_execution_determinism_mode",
    "select_canonical_anchor_v1",
    "train_canonical_reference_v1",
    "warm_state_manifest_digest_v1",
    "warm_state_schema_v1",
]
