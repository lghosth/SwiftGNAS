from __future__ import annotations
import copy
import hashlib
import json
import math
import random
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
import torch
from swiftgnas.plan.prefix_chunk_planner import CandidateOwnerTokenV1

CANDIDATE_STATE_SCHEMA_VERSION = 3


def _clone(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, Mapping):
        return type(value)(((key, _clone(item)) for key, item in value.items()))
    if isinstance(value, tuple):
        return tuple((_clone(item) for item in value))
    if isinstance(value, list):
        return [_clone(item) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and (not math.isfinite(value)):
            raise ValueError("candidate state cannot contain NaN or infinity")
        return value
    raise TypeError(f"unsupported candidate state value {type(value).__name__}")


def _update_signature(h, value: Any) -> None:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        h.update(b"T")
        dtype_bytes = str(tensor.dtype).encode("utf-8")
        h.update(len(dtype_bytes).to_bytes(8, "big"))
        h.update(dtype_bytes)
        h.update(len(tensor.shape).to_bytes(8, "big"))
        for dim in tensor.shape:
            h.update(int(dim).to_bytes(8, "big"))
        h.update(len(raw).to_bytes(8, "big"))
        h.update(raw)
    elif isinstance(value, Mapping):
        h.update(b"M")
        h.update(len(value).to_bytes(8, "big"))
        items = [(f"{type(key).__name__}:{key!r}".encode(), value[key]) for key in value]
        for key_bytes, val in sorted(items, key=lambda item: item[0]):
            h.update(len(key_bytes).to_bytes(8, "big"))
            h.update(key_bytes)
            _update_signature(h, val)
    elif isinstance(value, (tuple, list)):
        h.update(b"L")
        h.update(len(value).to_bytes(8, "big"))
        for item in value:
            _update_signature(h, item)
    elif value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and (not math.isfinite(value)):
            raise ValueError("candidate state cannot contain NaN or infinity")
        h.update(b"V")
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        h.update(len(encoded).to_bytes(8, "big"))
        h.update(encoded)
    else:
        raise TypeError(f"unsupported candidate state signature value {type(value).__name__}")


def semantic_digest(value: Any) -> str:
    h = hashlib.sha256()
    _update_signature(h, value)
    return h.hexdigest()


@dataclass(frozen=True, slots=True)
class CandidateStateIdentityV1:
    proposal_id: str
    round_id: int
    attempt_id: str
    prefix_fingerprint: str
    structure_digest: str
    action_digest: str
    model_seed: int
    data_seed: int
    completed_epochs: int
    next_epoch: int
    owner_token: CandidateOwnerTokenV1
    schema_version: int = CANDIDATE_STATE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != CANDIDATE_STATE_SCHEMA_VERSION:
            raise ValueError("unsupported candidate state identity schema")
        if not all(
            (
                isinstance(value, str) and value
                for value in (
                    self.proposal_id,
                    self.attempt_id,
                    self.prefix_fingerprint,
                    self.structure_digest,
                    self.action_digest,
                )
            )
        ):
            raise ValueError("candidate state identity requires non-empty string identities")
        for name in ("round_id", "model_seed", "data_seed", "completed_epochs", "next_epoch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"candidate state identity {name} must be a non-negative integer")
        if self.next_epoch != self.completed_epochs:
            raise ValueError("candidate state is captured only at an epoch boundary")
        if (
            self.owner_token.proposal_id != self.proposal_id
            or self.owner_token.round_id != self.round_id
            or self.owner_token.attempt_id != self.attempt_id
        ):
            raise ValueError("candidate state identity does not match immutable owner token")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "proposal_id": self.proposal_id,
            "round_id": self.round_id,
            "attempt_id": self.attempt_id,
            "prefix_fingerprint": self.prefix_fingerprint,
            "structure_digest": self.structure_digest,
            "action_digest": self.action_digest,
            "model_seed": self.model_seed,
            "data_seed": self.data_seed,
            "completed_epochs": self.completed_epochs,
            "next_epoch": self.next_epoch,
            "owner_token": self.owner_token.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class NamedParameterStateV1:
    name: str
    shape: tuple[int, ...]
    dtype: str
    requires_grad: bool
    state: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class NamedAdamGroupV1:
    parameter_names: tuple[str, ...]
    options: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class NamedAdamStateV1:
    groups: tuple[NamedAdamGroupV1, ...]
    parameters: tuple[NamedParameterStateV1, ...]
    optimizer_type: str = "Adam"


@dataclass(frozen=True, slots=True)
class RNGStateV1:
    python_state: tuple[Any, ...]
    torch_cpu_state: torch.Tensor
    cuda_states: tuple[torch.Tensor, ...]


@dataclass(frozen=True, slots=True)
class CandidateTrainingStateV1:
    identity: CandidateStateIdentityV1
    model_state: Mapping[str, torch.Tensor]
    optimizer_state: NamedAdamStateV1
    loader_generator_state: torch.Tensor | None
    rng_state: RNGStateV1
    scheduler: None
    amp_enabled: bool
    loader_num_workers: int
    loader_persistent_workers: bool
    phase_a_proxy_score: float
    batch_trace: tuple[Mapping[str, Any], ...]
    semantic_state_digest: str
    schema_version: int = CANDIDATE_STATE_SCHEMA_VERSION

    @property
    def state_handle_digest(self) -> str:
        return self.semantic_state_digest


def _optimizer_layout(model: Any, optimizer: torch.optim.Optimizer) -> tuple[dict[int, str], dict[str, Any]]:
    named_items = list(model.named_parameters())
    named = dict(named_items)
    if len(named) != len(named_items):
        raise ValueError("model parameter names must be unique")
    by_identity = {id(parameter): name for name, parameter in named.items()}
    optimizer_parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    if len({id(parameter) for parameter in optimizer_parameters}) != len(optimizer_parameters):
        raise ValueError("Adam parameter groups contain a duplicate parameter")
    if any((id(parameter) not in by_identity for parameter in optimizer_parameters)):
        raise ValueError("Adam contains parameters that are not stably named by the model")
    return (by_identity, named)


def capture_named_adam_state(model: Any, optimizer: torch.optim.Optimizer) -> NamedAdamStateV1:
    if type(optimizer) is not torch.optim.Adam:
        raise TypeError("paper S3 v1 supports exactly torch.optim.Adam")
    by_identity, named = _optimizer_layout(model, optimizer)
    groups: list[NamedAdamGroupV1] = []
    parameters: list[NamedParameterStateV1] = []
    seen: set[str] = set()
    for group in optimizer.param_groups:
        names = tuple((by_identity[id(parameter)] for parameter in group["params"]))
        options = OrderedDict(((key, _clone(value)) for key, value in sorted(group.items()) if key != "params"))
        groups.append(NamedAdamGroupV1(parameter_names=names, options=options))
        for name in names:
            if name in seen:
                raise ValueError(f"Adam parameter {name!r} appears in more than one group")
            seen.add(name)
            parameter = named[name]
            parameters.append(
                NamedParameterStateV1(
                    name=name,
                    shape=tuple(parameter.shape),
                    dtype=str(parameter.dtype),
                    requires_grad=bool(parameter.requires_grad),
                    state=_clone(optimizer.state.get(parameter, {})),
                )
            )
    return NamedAdamStateV1(groups=tuple(groups), parameters=tuple(parameters))


def _preflight_named_adam(model: Any, optimizer: torch.optim.Optimizer, saved: NamedAdamStateV1) -> None:
    if type(optimizer) is not torch.optim.Adam or saved.optimizer_type != "Adam":
        raise TypeError("candidate restore requires exactly torch.optim.Adam")
    by_identity, named = _optimizer_layout(model, optimizer)
    current_groups = tuple(
        (tuple((by_identity[id(parameter)] for parameter in group["params"])) for group in optimizer.param_groups)
    )
    saved_groups = tuple((group.parameter_names for group in saved.groups))
    if current_groups != saved_groups:
        raise ValueError("named Adam parameter groups or order do not match candidate state")
    saved_names = [item.name for item in saved.parameters]
    expected_names = {name for group in saved_groups for name in group}
    if len(saved_names) != len(set(saved_names)) or set(saved_names) != expected_names:
        raise ValueError("named Adam candidate state has missing or duplicate parameters")
    for item in saved.parameters:
        if item.name not in named:
            raise ValueError(f"named Adam parameter {item.name!r} is missing")
        parameter = named[item.name]
        if tuple(parameter.shape) != item.shape or str(parameter.dtype) != item.dtype:
            raise ValueError(f"named Adam parameter {item.name!r} shape or dtype mismatch")
        if bool(parameter.requires_grad) is not item.requires_grad:
            raise ValueError(f"named Adam parameter {item.name!r} requires_grad mismatch")


def restore_named_adam_state(model: Any, optimizer: torch.optim.Optimizer, saved: NamedAdamStateV1) -> None:
    _preflight_named_adam(model, optimizer, saved)
    _, named = _optimizer_layout(model, optimizer)
    current = optimizer.state_dict()
    saved_by_name = {item.name: item for item in saved.parameters}
    state: dict[int, Any] = {}
    groups: list[dict[str, Any]] = []
    for current_group, saved_group in zip(current["param_groups"], saved.groups, strict=True):
        parameter_indices = list(current_group["params"])
        group_payload = dict(_clone(saved_group.options))
        group_payload["params"] = parameter_indices
        groups.append(group_payload)
        for index, name in zip(parameter_indices, saved_group.parameter_names, strict=True):
            state[int(index)] = _clone(saved_by_name[name].state)
            assert name in named
    optimizer.load_state_dict({"state": state, "param_groups": groups})


def capture_rng_state(*, include_cuda: bool) -> RNGStateV1:
    cuda_states: tuple[torch.Tensor, ...] = ()
    if include_cuda:
        if not torch.cuda.is_available() or not torch.cuda.is_initialized():
            raise RuntimeError("CUDA RNG was requested but CUDA is not initialized")
        cuda_states = tuple((state.detach().cpu().clone() for state in torch.cuda.get_rng_state_all()))
    return RNGStateV1(
        python_state=random.getstate(),
        torch_cpu_state=torch.get_rng_state().detach().cpu().clone(),
        cuda_states=cuda_states,
    )


def restore_rng_state(state: RNGStateV1) -> None:
    random.setstate(state.python_state)
    torch.set_rng_state(state.torch_cpu_state.detach().cpu().clone())
    if state.cuda_states:
        if not torch.cuda.is_available() or not torch.cuda.is_initialized():
            raise RuntimeError("candidate state contains CUDA RNG but CUDA is not initialized")
        torch.cuda.set_rng_state_all([value.detach().cpu().clone() for value in state.cuda_states])


def _preflight_model_state(model: Any, saved: Mapping[str, torch.Tensor]) -> None:
    current = model.state_dict()
    if tuple(current) != tuple(saved):
        missing = sorted(set(current) - set(saved))
        extra = sorted(set(saved) - set(current))
        raise ValueError(f"model state keys mismatch: missing={missing!r}, extra={extra!r}")
    for key, target in current.items():
        source = saved[key]
        if not isinstance(source, torch.Tensor):
            raise TypeError(f"model state {key!r} is not a tensor")
        if tuple(target.shape) != tuple(source.shape) or target.dtype != source.dtype:
            raise ValueError(f"model state {key!r} shape or dtype mismatch")


def capture_candidate_training_state(
    *,
    identity: CandidateStateIdentityV1,
    model: Any,
    optimizer: torch.optim.Optimizer,
    loader_generator: torch.Generator | None,
    phase_a_proxy_score: float,
    batch_trace: Sequence[Mapping[str, Any]] = (),
    scheduler: Any = None,
    amp_enabled: bool = False,
    loader_num_workers: int = 0,
    loader_persistent_workers: bool = False,
    include_cuda_rng: bool = False,
) -> CandidateTrainingStateV1:
    if scheduler is not None:
        raise ValueError("paper S3 v1 requires scheduler=None")
    if amp_enabled:
        raise ValueError("paper S3 v1 does not support AMP")
    if loader_num_workers != 0:
        raise ValueError("paper S3 v1 requires loader num_workers=0")
    if loader_persistent_workers:
        raise ValueError("paper S3 v1 does not support persistent workers")
    score = float(phase_a_proxy_score)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("phase_a_proxy_score must be finite and in [0, 1]")
    model_state = OrderedDict(((key, value.detach().cpu().clone()) for key, value in model.state_dict().items()))
    optimizer_state = capture_named_adam_state(model, optimizer)
    generator_state = None if loader_generator is None else loader_generator.get_state().detach().cpu().clone()
    rng_state = capture_rng_state(include_cuda=include_cuda_rng)
    provisional = CandidateTrainingStateV1(
        identity=identity,
        model_state=model_state,
        optimizer_state=optimizer_state,
        loader_generator_state=generator_state,
        rng_state=rng_state,
        scheduler=None,
        amp_enabled=False,
        loader_num_workers=0,
        loader_persistent_workers=False,
        phase_a_proxy_score=score,
        batch_trace=tuple((dict(item) for item in batch_trace)),
        semantic_state_digest="pending",
    )
    return CandidateTrainingStateV1(
        identity=provisional.identity,
        model_state=provisional.model_state,
        optimizer_state=provisional.optimizer_state,
        loader_generator_state=provisional.loader_generator_state,
        rng_state=provisional.rng_state,
        scheduler=None,
        amp_enabled=False,
        loader_num_workers=0,
        loader_persistent_workers=False,
        phase_a_proxy_score=provisional.phase_a_proxy_score,
        batch_trace=provisional.batch_trace,
        semantic_state_digest=semantic_digest(provisional.identity.to_dict()),
    )


def restore_candidate_training_state(
    state: CandidateTrainingStateV1,
    *,
    model: Any,
    optimizer: torch.optim.Optimizer,
    loader_generator: torch.Generator | None,
    expected_identity: CandidateStateIdentityV1,
    expected_owner_token: CandidateOwnerTokenV1,
) -> None:
    if state.identity != expected_identity or state.identity.owner_token != expected_owner_token:
        raise ValueError("candidate state identity or immutable owner token mismatch")
    if (
        state.scheduler is not None
        or state.amp_enabled
        or state.loader_num_workers != 0
        or state.loader_persistent_workers
    ):
        raise ValueError("candidate state uses an unsupported scheduler/AMP/loader mode")
    if (loader_generator is None) != (state.loader_generator_state is None):
        raise ValueError("candidate loader generator support mismatch")
    _preflight_model_state(model, state.model_state)
    _preflight_named_adam(model, optimizer, state.optimizer_state)
    if state.rng_state.cuda_states and (not torch.cuda.is_available() or not torch.cuda.is_initialized()):
        raise RuntimeError("candidate state contains CUDA RNG but CUDA is not initialized")
    model_backup = OrderedDict(((key, value.detach().clone()) for key, value in model.state_dict().items()))
    optimizer_backup = copy.deepcopy(optimizer.state_dict())
    generator_backup = None if loader_generator is None else loader_generator.get_state().detach().clone()
    rng_backup = capture_rng_state(include_cuda=bool(state.rng_state.cuda_states))
    try:
        device_state = OrderedDict(
            ((key, value.to(model_backup[key].device)) for key, value in state.model_state.items())
        )
        model.load_state_dict(device_state, strict=True)
        restore_named_adam_state(model, optimizer, state.optimizer_state)
        if loader_generator is not None and state.loader_generator_state is not None:
            loader_generator.set_state(state.loader_generator_state.detach().cpu().clone())
        restore_rng_state(state.rng_state)
    except Exception:
        model.load_state_dict(model_backup, strict=True)
        optimizer.load_state_dict(optimizer_backup)
        if loader_generator is not None and generator_backup is not None:
            loader_generator.set_state(generator_backup)
        restore_rng_state(rng_backup)
        raise


class InMemoryCandidateStateStoreV1:
    def __init__(self) -> None:
        self._attempt_id: str | None = None
        self._states: dict[str, CandidateTrainingStateV1] = {}

    def begin_attempt(self, attempt_id: str) -> None:
        if not attempt_id:
            raise ValueError("attempt_id must be non-empty")
        if self._attempt_id is not None:
            raise RuntimeError("an in-memory candidate-state attempt is already active")
        self._attempt_id = attempt_id
        self._states = {}

    def put(self, state: CandidateTrainingStateV1) -> str:
        if state.identity.attempt_id != self._attempt_id:
            raise ValueError("candidate state belongs to a different attempt")
        proposal_id = state.identity.proposal_id
        if proposal_id in self._states:
            raise ValueError(f"duplicate candidate state for proposal {proposal_id!r}")
        self._states[proposal_id] = state
        return state.state_handle_digest

    def get(self, proposal_id: str) -> CandidateTrainingStateV1:
        try:
            return self._states[proposal_id]
        except KeyError as exc:
            raise KeyError(f"unknown candidate state {proposal_id!r}") from exc

    def delete(self, proposal_id: str) -> bool:
        return self._states.pop(proposal_id, None) is not None

    def proposal_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._states))

    def close_attempt(self) -> None:
        self._states.clear()
        self._attempt_id = None

    abort_attempt = close_attempt


__all__ = [
    "CANDIDATE_STATE_SCHEMA_VERSION",
    "CandidateStateIdentityV1",
    "CandidateTrainingStateV1",
    "NamedAdamGroupV1",
    "NamedAdamStateV1",
    "NamedParameterStateV1",
    "RNGStateV1",
    "InMemoryCandidateStateStoreV1",
    "capture_candidate_training_state",
    "capture_named_adam_state",
    "capture_rng_state",
    "restore_candidate_training_state",
    "restore_named_adam_state",
    "restore_rng_state",
    "semantic_digest",
]
