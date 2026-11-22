from __future__ import annotations
import hashlib
import math
import random
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
import torch
import torch.nn.functional as F
from swiftgnas.execution.numerical_failure import (
    NUMERICAL_FAILURE_PROTOCOL_V1,
    CandidateNumericalFailure,
    ReferenceNumericalFailure,
    normalize_numerical_failure_protocol,
    require_finite_loss,
    require_finite_module_state,
)
from swiftgnas.execution.runtime.candidate_state import (
    CandidateStateIdentityV1,
    CandidateTrainingStateV1,
    NamedAdamStateV1,
    RNGStateV1,
    _preflight_named_adam,
    capture_candidate_training_state,
    capture_named_adam_state,
    capture_rng_state,
    restore_candidate_training_state,
    restore_rng_state,
)
from swiftgnas.execution.runtime.layer_trim import (
    LAYER_TRIM_KEY,
    PER_LAYER_TRIM_OFF,
    layer_trim_context,
    normalize_per_layer_trim,
)
from swiftgnas.execution.runtime.warm_state import WarmState
from swiftgnas.execution.trainers.eval_timing import timed_eval
from swiftgnas.execution.trainers.kernels import accuracy
from swiftgnas.plan.prefix_chunk_planner import CandidateOwnerTokenV1

GROUP_SHARED_VALIDATION_TRACE: list[dict[str, Any]] = []


def clear_group_shared_validation_trace() -> None:
    GROUP_SHARED_VALIDATION_TRACE.clear()


@dataclass(frozen=True, slots=True)
class StatefulFrozenConfigV1:
    lr: float = 0.01
    weight_decay: float = 0.0005
    batch_size: int | None = None
    fan_out: tuple[int, ...] | None = None
    device: str = "cpu"
    eval_device: str | None = None
    eval_streaming: Any = None
    scheduler: None = None
    amp_enabled: bool = False
    num_workers: int = 0
    persistent_workers: bool = False
    group_shared_validation: bool = False
    execution_determinism_mode: str = "throughput_v1"
    per_layer_trim: str = PER_LAYER_TRIM_OFF

    def __post_init__(self) -> None:
        from swiftgnas.execution.eval_streaming import validate_training_streaming

        object.__setattr__(self, "per_layer_trim", normalize_per_layer_trim(self.per_layer_trim))
        streaming = validate_training_streaming(self.eval_streaming, self.eval_device)
        if streaming is not None and self.group_shared_validation:
            raise ValueError("eval_streaming cannot use group_shared_validation")
        object.__setattr__(self, "eval_streaming", streaming)
        for name in ("lr", "weight_decay"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or (not math.isfinite(float(value))):
                raise ValueError(f"{name} must be finite")
            if float(value) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if (self.batch_size is None) != (self.fan_out is None):
            raise ValueError("batch_size and fan_out must be configured together")
        if self.batch_size is not None:
            if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size < 1:
                raise ValueError("batch_size must be a positive integer")
            if not self.fan_out or any(
                (isinstance(value, bool) or not isinstance(value, int) for value in self.fan_out)
            ):
                raise ValueError("fan_out must be a non-empty tuple of integers")
        if self.scheduler is not None:
            raise ValueError("paper S3 v1 requires scheduler=None")
        if self.amp_enabled:
            raise ValueError("paper S3 v1 does not support AMP")
        if self.num_workers != 0:
            raise ValueError("paper S3 v1 requires num_workers=0")
        if self.persistent_workers:
            raise ValueError("paper S3 v1 does not support persistent workers")
        if self.execution_determinism_mode not in ("paper_v1", "throughput_v1"):
            raise ValueError("execution_determinism_mode must be 'paper_v1' or 'throughput_v1'")
        if not isinstance(self.group_shared_validation, bool):
            raise ValueError("group_shared_validation must be a boolean")
        if self.eval_device is not None:
            if not isinstance(self.eval_device, str) or not self.eval_device.strip():
                raise ValueError("eval_device must be None or a non-empty device string")
            if self.eval_device.strip().lower() == "auto":
                raise ValueError("eval_device must be a concrete device, not 'auto'")


@dataclass(frozen=True, slots=True)
class StatefulFrozenResultV1:
    validation_accuracy: float
    losses: tuple[float, ...]
    batch_trace: tuple[Mapping[str, Any], ...]
    model_state: Mapping[str, torch.Tensor]
    optimizer_state: NamedAdamStateV1
    loader_generator_state: torch.Tensor | None
    rng_state: RNGStateV1
    completed_epochs: int


@dataclass(frozen=True, slots=True)
class PhaseACoexecCandidateV1:
    model: Any
    identity: CandidateStateIdentityV1


@dataclass(frozen=True, slots=True)
class PhaseBCoexecCandidateV1:
    model: Any
    state: CandidateTrainingStateV1
    expected_owner_token: CandidateOwnerTokenV1
    expected_state_handle_digest: str


@dataclass(frozen=True, slots=True)
class DirectFrozenCoexecCandidateV1:
    proposal_id: str
    model: Any
    model_seed: int
    data_seed: int


@dataclass(frozen=True, slots=True)
class BudgetFrozenCoexecCandidateV1:
    proposal_id: str
    model: Any
    model_seed: int
    data_seed: int


@dataclass(frozen=True, slots=True)
class BudgetFrozenResultV1:
    proposal_id: str
    trained_epochs: int
    scores_by_epoch: Mapping[int, float]
    pruned: bool = False
    numerical_failure: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.proposal_id:
            raise ValueError("budget result requires proposal_id")
        if isinstance(self.trained_epochs, bool) or not isinstance(self.trained_epochs, int) or self.trained_epochs < 0:
            raise ValueError("budget result trained_epochs must be a non-negative integer")
        scores = {int(epoch): float(score) for epoch, score in dict(self.scores_by_epoch).items()}
        if self.numerical_failure is not None and (not scores):
            object.__setattr__(self, "scores_by_epoch", scores)
            return
        if not scores or any((epoch < 1 or epoch > self.trained_epochs for epoch in scores)):
            raise ValueError("budget result scores must sit on epochs within [1, trained_epochs]")
        if any((not math.isfinite(score) for score in scores.values())):
            raise ValueError("budget result scores must be finite")
        object.__setattr__(self, "scores_by_epoch", scores)


def _include_cuda(config: StatefulFrozenConfigV1) -> bool:
    return str(config.device).startswith("cuda")


def _caller_rng(config: StatefulFrozenConfigV1) -> RNGStateV1:
    return capture_rng_state(include_cuda=_include_cuda(config))


def _seed_candidate(seed: int, config: StatefulFrozenConfigV1) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if _include_cuda(config):
        if not torch.cuda.is_available() or not torch.cuda.is_initialized():
            raise RuntimeError("CUDA paper S3 requires initialized CUDA")
        torch.cuda.manual_seed_all(seed)


def _make_loader(dataset: Any, config: StatefulFrozenConfigV1, generator: torch.Generator) -> Any:
    from torch_geometric.data import Data
    from torch_geometric.loader import NeighborLoader

    data = Data(edge_index=dataset.edge_index.detach().cpu().long(), num_nodes=dataset.num_nodes)
    input_nodes = torch.where(dataset.train_mask.detach().cpu())[0].long()
    return NeighborLoader(
        data,
        input_nodes=input_nodes,
        num_neighbors=list(config.fan_out or ()),
        batch_size=int(config.batch_size or 1),
        shuffle=True,
        drop_last=False,
        generator=generator,
        num_workers=0,
    )


def _sampled_coexec_context(batch: Any, device: torch.device, config: StatefulFrozenConfigV1) -> dict[str, Any]:
    edge_index = batch.edge_index.to(device)
    context = {"edge_index": edge_index}
    if config.per_layer_trim != PER_LAYER_TRIM_OFF:
        context[LAYER_TRIM_KEY] = layer_trim_context(batch, edge_index, config.per_layer_trim)
    return context


def _isolated_loader_batches(loader: Any, generator: torch.Generator, *, epoch: int) -> Sequence[Any]:
    boundary = generator.get_state().detach().cpu().contiguous()
    digest = hashlib.sha256(boundary.numpy().tobytes() + int(epoch).to_bytes(8, "big")).digest()
    seed = int.from_bytes(digest[:8], "big") % 2**63
    loader_rng = RNGStateV1(
        python_state=random.Random(seed).getstate(),
        torch_cpu_state=torch.Generator().manual_seed(seed).get_state(),
        cuda_states=(),
    )
    iterator, loader_rng = _with_candidate_rng(loader_rng, lambda: iter(loader))
    batches = []
    while True:
        try:
            batch, loader_rng = _with_candidate_rng(loader_rng, lambda: next(iterator))
        except StopIteration:
            break
        batches.append(batch)
    return tuple(batches)


@timed_eval
def _eval(model: Any, dataset: Any, *, eval_device: str | None = None, streaming: Any = None) -> float:
    from swiftgnas.execution.trainers.eval_timing import record_eval_observation

    if eval_device is not None or streaming is not None:
        from swiftgnas.execution.trainers.full_graph_eval import (
            build_val_only_eval_view,
            full_graph_eval,
            resolve_val_only_target,
        )

        target = resolve_val_only_target(eval_device, model=model, dataset=dataset)
        if streaming is not None:
            from .streaming_dag_eval import validate_streaming_request

            validate_streaming_request(model, target, streaming)
        record_eval_observation(requested=eval_device, actual=str(target))
        streaming_kwargs = {} if streaming is None else {"streaming": streaming}
        return full_graph_eval(
            model, build_val_only_eval_view(dataset, device=target), eval_device=target, **streaming_kwargs
        )
    record_eval_observation(requested=None, actual=_eval_forward_device(model, dataset))
    model.eval()
    with torch.no_grad():
        logits = model(dataset.x, **dataset.runtime_context())
        return accuracy(logits[dataset.val_mask], dataset.labels[dataset.val_mask])


def _eval_configured(model, dataset, config):
    from swiftgnas.execution.eval_streaming import evaluation_streaming_kwargs

    return _eval(model, dataset, eval_device=config.eval_device, **evaluation_streaming_kwargs(config.eval_streaming))


def _eval_forward_device(model: Any, dataset: Any) -> str:
    from swiftgnas.execution.trainers.full_graph_eval import model_owner_device

    try:
        return str(model_owner_device(model))
    except ValueError:
        input_device = getattr(dataset.x, "device", None)
        if input_device is not None:
            return str(input_device)
        raise


def _batch_record(epoch: int, batch_index: int, batch: Any) -> dict[str, Any]:
    return {"epoch": epoch, "batch_index": batch_index, "batch_size": int(batch.batch_size)}


def _train_epochs(
    *,
    model: Any,
    optimizer: torch.optim.Adam,
    dataset: Any,
    config: StatefulFrozenConfigV1,
    start_epoch: int,
    epoch_count: int,
    generator: torch.Generator | None,
) -> tuple[tuple[float, ...], tuple[Mapping[str, Any], ...]]:
    losses: list[float] = []
    trace: list[Mapping[str, Any]] = []
    device = torch.device(config.device)
    loader = None if generator is None else _make_loader(dataset, config, generator)
    for epoch in range(start_epoch, start_epoch + epoch_count):
        model.train()
        if loader is None:
            optimizer.zero_grad()
            logits = model(dataset.x, **dataset.runtime_context())
            loss = F.cross_entropy(logits[dataset.train_mask], dataset.labels[dataset.train_mask])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            continue
        for batch_index, batch in enumerate(_isolated_loader_batches(loader, generator, epoch=epoch)):
            trace.append(_batch_record(epoch, batch_index, batch))
            n_id = batch.n_id.to(device)
            edge_index = batch.edge_index.to(device)
            seed_count = int(batch.batch_size)
            optimizer.zero_grad()
            logits = model(dataset.x[n_id], edge_index=edge_index)
            loss = F.cross_entropy(logits[:seed_count], dataset.labels[n_id[:seed_count]])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
    return (tuple(losses), tuple(trace))


def _prepare(model: Any, warm_state: WarmState, config: StatefulFrozenConfigV1) -> torch.optim.Adam:
    from swiftgnas.execution.eval_streaming import prepare_training_streaming

    prepare_training_streaming(config.eval_streaming, config.eval_device, [model])
    warm_state.apply_to_strict(model)
    warm_state.freeze_prefix_strict(model)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("stateful frozen candidate has no trainable suffix parameters")
    return torch.optim.Adam(trainable, lr=config.lr, weight_decay=config.weight_decay)


def run_phase_a_frozen_v1(
    *,
    model: Any,
    dataset: Any,
    warm_state: WarmState,
    identity: CandidateStateIdentityV1,
    config: StatefulFrozenConfigV1,
) -> tuple[CandidateTrainingStateV1, tuple[float, ...]]:
    if identity.completed_epochs != 1 or identity.next_epoch != 1:
        raise ValueError("Phase A identity must describe the epoch-1 boundary")
    caller = _caller_rng(config)
    try:
        _seed_candidate(identity.model_seed, config)
        optimizer = _prepare(model, warm_state, config)
        generator = None
        if config.batch_size is not None:
            generator = torch.Generator().manual_seed(identity.data_seed)
        losses, trace = _train_epochs(
            model=model,
            optimizer=optimizer,
            dataset=dataset,
            config=config,
            start_epoch=0,
            epoch_count=1,
            generator=generator,
        )
        score = _eval_configured(model, dataset, config)
        state = capture_candidate_training_state(
            identity=identity,
            model=model,
            optimizer=optimizer,
            loader_generator=generator,
            phase_a_proxy_score=score,
            batch_trace=trace,
            include_cuda_rng=_include_cuda(config),
        )
        return (state, losses)
    finally:
        restore_rng_state(caller)


def _with_candidate_rng(state: RNGStateV1, function: Any) -> tuple[Any, RNGStateV1]:
    caller = capture_rng_state(include_cuda=bool(state.cuda_states))
    try:
        restore_rng_state(state)
        result = function()
        updated = capture_rng_state(include_cuda=bool(state.cuda_states))
        return (result, updated)
    finally:
        restore_rng_state(caller)


def run_phase_a_coexec_v1(
    *,
    candidates: Sequence[PhaseACoexecCandidateV1],
    dataset: Any,
    warm_state: WarmState,
    config: StatefulFrozenConfigV1,
) -> tuple[tuple[CandidateTrainingStateV1, ...], Mapping[str, tuple[float, ...]]]:
    if not candidates:
        raise ValueError("Phase-A coexec requires at least one candidate")
    proposal_ids = [item.identity.proposal_id for item in candidates]
    if len(set(proposal_ids)) != len(proposal_ids):
        raise ValueError("Phase-A coexec proposal ids must be unique")
    if len({item.identity.prefix_fingerprint for item in candidates}) != 1:
        raise ValueError("Phase-A coexec candidates must share one prefix fingerprint")
    if len({item.identity.data_seed for item in candidates}) != 1:
        raise ValueError("Phase-A coexec candidates must share one loader data_seed")
    if any((item.identity.completed_epochs != 1 or item.identity.next_epoch != 1 for item in candidates)):
        raise ValueError("Phase-A coexec identities must describe the epoch-1 boundary")
    if any(
        (
            not callable(getattr(item.model, "forward_prefix", None))
            or not callable(getattr(item.model, "forward_suffix", None))
            for item in candidates
        )
    ):
        raise ValueError("paper Phase-A coexec requires forward_prefix/forward_suffix; no fallback is permitted")
    caller = _caller_rng(config)
    try:
        optimizers: list[torch.optim.Adam] = []
        candidate_rng: list[RNGStateV1] = []
        for item in candidates:
            _seed_candidate(item.identity.model_seed, config)
            optimizers.append(_prepare(item.model, warm_state, config))
            candidate_rng.append(capture_rng_state(include_cuda=_include_cuda(config)))
        generator = None
        if config.batch_size is not None:
            generator = torch.Generator().manual_seed(candidates[0].identity.data_seed)
        loader = None if generator is None else _make_loader(dataset, config, generator)
        losses_by_id: dict[str, list[float]] = {proposal_id: [] for proposal_id in proposal_ids}
        trace: list[Mapping[str, Any]] = []
        device = torch.device(config.device)
        batches: Sequence[Any]
        if loader is None:
            batches = (None,)
        else:
            batches = _isolated_loader_batches(loader, generator, epoch=0)
        for batch_index, batch in enumerate(batches):
            for item in candidates:
                item.model.train()
            for optimizer in optimizers:
                optimizer.zero_grad()
            if batch is None:
                x = dataset.x
                labels = dataset.labels[dataset.train_mask]
                runtime_context = dataset.runtime_context()
                seed_count = None
            else:
                trace.append(_batch_record(0, batch_index, batch))
                n_id = batch.n_id.to(device)
                runtime_context = _sampled_coexec_context(batch, device, config)
                seed_count = int(batch.batch_size)
                x = dataset.x[n_id]
                labels = dataset.labels[n_id[:seed_count]]
            with torch.no_grad():
                prefix_activations = candidates[0].model.forward_prefix(x, **runtime_context)
            losses: list[torch.Tensor] = []
            for index, item in enumerate(candidates):

                def forward_suffix(item=item):
                    logits = item.model.forward_suffix(prefix_activations, **runtime_context)
                    selected = logits[dataset.train_mask] if seed_count is None else logits[:seed_count]
                    return F.cross_entropy(selected, labels)

                loss, candidate_rng[index] = _with_candidate_rng(candidate_rng[index], forward_suffix)
                losses.append(loss)
                losses_by_id[item.identity.proposal_id].append(float(loss.detach().cpu()))
            torch.stack(losses).sum().backward()
            for optimizer in optimizers:
                optimizer.step()
        states: list[CandidateTrainingStateV1] = []
        for index, (item, optimizer) in enumerate(zip(candidates, optimizers, strict=True)):

            def capture(item=item, optimizer=optimizer):
                return capture_candidate_training_state(
                    identity=item.identity,
                    model=item.model,
                    optimizer=optimizer,
                    loader_generator=generator,
                    phase_a_proxy_score=_eval_configured(item.model, dataset, config),
                    batch_trace=trace,
                    include_cuda_rng=_include_cuda(config),
                )

            state, candidate_rng[index] = _with_candidate_rng(candidate_rng[index], capture)
            states.append(state)
        return (tuple(states), {key: tuple(value) for key, value in losses_by_id.items()})
    finally:
        restore_rng_state(caller)


def _preflight_model_snapshot(model: Any, state: CandidateTrainingStateV1) -> None:
    current = model.state_dict()
    if tuple(current) != tuple(state.model_state):
        raise ValueError("candidate model state keys differ from captured state")
    for name, target in current.items():
        source = state.model_state[name]
        if not isinstance(source, torch.Tensor):
            raise TypeError(f"candidate model state {name!r} is not a tensor")
        if tuple(target.shape) != tuple(source.shape) or target.dtype != source.dtype:
            raise ValueError(f"candidate model state {name!r} shape or dtype mismatch")


def _preflight_restorable_candidate(
    model: Any, state: CandidateTrainingStateV1, warm_state: WarmState, config: StatefulFrozenConfigV1
) -> None:
    from swiftgnas.execution.eval_streaming import prepare_training_streaming

    prepare_training_streaming(config.eval_streaming, config.eval_device, [model])
    if (
        state.scheduler is not None
        or state.amp_enabled
        or state.loader_num_workers != 0
        or state.loader_persistent_workers
    ):
        raise ValueError("candidate state uses an unsupported scheduler/AMP/loader mode")
    expects_loader = config.batch_size is not None
    if expects_loader != (state.loader_generator_state is not None):
        raise ValueError("candidate loader generator support mismatch")
    if state.loader_generator_state is not None:
        torch.Generator().set_state(state.loader_generator_state.detach().cpu().clone())
    random.Random().setstate(state.rng_state.python_state)
    torch.Generator().set_state(state.rng_state.torch_cpu_state.detach().cpu().clone())
    if state.rng_state.cuda_states and (not torch.cuda.is_available() or not torch.cuda.is_initialized()):
        raise RuntimeError("candidate state contains CUDA RNG but CUDA is not initialized")
    targets = warm_state._strict_targets(model)
    frozen_parameters = {id(parameter) for module in targets.values() for parameter in module.parameters()}
    trainable = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in frozen_parameters and parameter.requires_grad
    ]
    if not trainable:
        raise ValueError("stateful frozen candidate has no trainable suffix parameters")
    optimizer = torch.optim.Adam(trainable, lr=config.lr, weight_decay=config.weight_decay)
    _preflight_named_adam(model, optimizer, state.optimizer_state)


def _preflight_prefix_once_models(models: Sequence[Any], warm_state: WarmState) -> None:
    for model in models:
        if not callable(getattr(model, "forward_prefix", None)) or not callable(getattr(model, "forward_suffix", None)):
            raise ValueError("paper coexec requires forward_prefix/forward_suffix; no fallback is permitted")
        targets = warm_state._strict_targets(model)
        for key, stored in warm_state.state_dicts.items():
            current = targets[key].state_dict()
            if tuple(current) != tuple(stored):
                raise ValueError(f"strict WarmState keys mismatch for {key!r}")
            for name, target in current.items():
                source = stored[name]
                if tuple(target.shape) != tuple(source.shape) or target.dtype != source.dtype:
                    raise ValueError(f"strict WarmState shape/dtype mismatch for {key!r}.{name}")


def _coexec_train_restored(
    *,
    models: Sequence[Any],
    optimizers: Sequence[torch.optim.Adam],
    candidate_rng: list[RNGStateV1],
    dataset: Any,
    config: StatefulFrozenConfigV1,
    start_epoch: int,
    epoch_count: int,
    generator: torch.Generator | None,
    collect_diagnostics: bool = True,
    milestone: Any = None,
    numerical_failure_protocol: str | None = None,
    instance_labels: Sequence[str] = (),
    failure_location: str = "budget_group_training",
    worker_id: int = 0,
    failures: list[dict[str, Any]] | None = None,
    work_progress: Sequence[dict[str, int]] | None = None,
    failure_callback: Any = None,
    failed_predicate: Any = None,
) -> tuple[list[list[float]], list[list[Mapping[str, Any]]]]:
    protocol = normalize_numerical_failure_protocol(numerical_failure_protocol)
    labels = [
        str(instance_labels[index]) if index < len(instance_labels) else f"member-{index}"
        for index in range(len(models))
    ]
    alive = [True] * len(models)
    progress = (
        list(work_progress)
        if work_progress is not None
        else [{"completed_batches": 0, "seed_exposures": 0, "completed_epochs": start_epoch} for _ in models]
    )
    started = time.perf_counter()

    def _fail(index: int, error: CandidateNumericalFailure) -> None:
        alive[index] = False
        detail = dict(getattr(error, "detail", {}) or {})
        detail.update(
            {
                "instance": labels[index],
                "phase": "search",
                "worker_id": int(worker_id),
                "location": failure_location,
                **progress[index],
                "elapsed_seconds": time.perf_counter() - started,
            }
        )
        detail.pop("epoch", None)
        detail.pop("batch", None)
        detail["numerical_failure_protocol"] = NUMERICAL_FAILURE_PROTOCOL_V1
        if failures is not None:
            failures.append({"proposal_id": labels[index], "index": index, "detail": detail})
        if failure_callback is not None:
            failure_callback(index, CandidateNumericalFailure(str(error), detail=detail))

    from swiftgnas.execution.trainers.timing_profile import (
        profile_epoch,
        profiled_batches,
        profiled_call,
        profiled_host_call,
    )

    losses_by_candidate: list[list[float]] = [[] for _ in models]
    traces: list[list[Mapping[str, Any]]] = [[] for _ in models]
    device = torch.device(config.device)
    loader = (
        None if generator is None else profiled_host_call("DATA_LOADER_BUILD", _make_loader, dataset, config, generator)
    )

    def prepare_batch(batch):
        n_id = batch.n_id.to(device)
        runtime_context = _sampled_coexec_context(batch, device, config)
        return (n_id, runtime_context, int(batch.batch_size))

    for epoch in range(start_epoch, start_epoch + epoch_count):
        batches = (
            (None,)
            if loader is None or generator is None
            else profiled_batches(_isolated_loader_batches(loader, generator, epoch=epoch))
        )
        for batch_index, batch in enumerate(batches):
            live = [
                index
                for index in range(len(models))
                if alive[index] and (failed_predicate is None or not failed_predicate(index))
            ]
            if not live:
                break
            for index in live:
                models[index].train()
            for index in live:
                optimizers[index].zero_grad()
            if batch is None:
                x = dataset.x
                labels_tensor = dataset.labels[dataset.train_mask]
                runtime_context = dataset.runtime_context()
                seed_count = None
                record = None
            else:
                record = _batch_record(epoch, batch_index, batch) if collect_diagnostics else None
                n_id, runtime_context, seed_count = profiled_call("DATA_DEVICE_PREPARE", prepare_batch, batch)
                x, labels_tensor = profiled_call(
                    "DATA_FEATURE_GATHER", lambda: (dataset.x[n_id], dataset.labels[n_id[:seed_count]])
                )
            with torch.no_grad():
                prefix_activations = profiled_call("PREFIX_FWD", models[0].forward_prefix, x, **runtime_context)
            prefix_tensors = (
                prefix_activations.values() if isinstance(prefix_activations, Mapping) else (prefix_activations,)
            )
            if any((not bool(torch.isfinite(t).all()) for t in prefix_tensors)):
                raise ReferenceNumericalFailure(
                    "non-finite shared prefix activation",
                    detail={
                        "kind": "non_finite_logits",
                        "location": "shared_prefix_training",
                        "phase": "reference",
                        "candidate_work": [dict(item) for item in progress],
                        "elapsed_seconds": time.perf_counter() - started,
                    },
                )
            losses: list[torch.Tensor] = []
            loss_owners: list[int] = []
            failed_in_batch = False
            for index in live:
                if record is not None:
                    traces[index].append(dict(record))

                def forward_suffix(model=models[index]):
                    logits = model.forward_suffix(prefix_activations, **runtime_context)
                    selected = logits[dataset.train_mask] if seed_count is None else logits[:seed_count]
                    return F.cross_entropy(selected, labels_tensor)

                loss, candidate_rng[index] = profiled_call(
                    "SUFFIX_FWD_LOSS", _with_candidate_rng, candidate_rng[index], forward_suffix
                )
                if any((not bool(torch.isfinite(t).all()) for t in prefix_tensors)):
                    raise ReferenceNumericalFailure(
                        "suffix corrupted shared prefix activation",
                        detail={
                            "kind": "non_finite_logits",
                            "phase": "reference",
                            "location": "shared_prefix_training",
                            "candidate_work": [dict(item) for item in progress],
                            "elapsed_seconds": time.perf_counter() - started,
                        },
                    )
                try:
                    require_finite_loss(
                        loss,
                        detail={
                            "location": failure_location,
                            "epoch": epoch,
                            "batch_index": batch_index,
                            **progress[index],
                        },
                    )
                except CandidateNumericalFailure as error:
                    if protocol is None:
                        raise
                    _fail(index, error)
                    failed_in_batch = True
                    continue
                losses.append(loss)
                loss_owners.append(index)
                if collect_diagnostics:
                    losses_by_candidate[index].append(float(loss.detach().cpu()))
            if losses:
                profiled_call("SUFFIX_BACKWARD", lambda: torch.stack(losses).sum().backward())
                for index in loss_owners:
                    profiled_call("SUFFIX_UPDATE", optimizers[index].step)
                    progress[index]["completed_batches"] += 1
                    progress[index]["seed_exposures"] += int(labels_tensor.numel())
            if failed_in_batch and (not any(alive)):
                break
        if not any(alive):
            break
        for index in range(len(models)):
            if alive[index] and (failed_predicate is None or not failed_predicate(index)):
                progress[index]["completed_epochs"] = epoch + 1
        if milestone is not None:
            milestone(epoch + 1)
        profile_epoch()
    return (losses_by_candidate, traces)


def continue_frozen_coexec_v1(
    *,
    candidates: Sequence[PhaseBCoexecCandidateV1],
    dataset: Any,
    warm_state: WarmState,
    config: StatefulFrozenConfigV1,
    additional_epochs: int = 2,
) -> tuple[StatefulFrozenResultV1, ...]:
    if not candidates:
        raise ValueError("Phase-B coexec requires at least one candidate")
    if additional_epochs != 2:
        raise ValueError("paper Phase-B coexec requires exactly two continuation epochs")
    states = [item.state for item in candidates]
    identities = [state.identity for state in states]
    proposal_ids = [identity.proposal_id for identity in identities]
    if len(proposal_ids) != len(set(proposal_ids)):
        raise ValueError("Phase-B coexec proposal ids must be unique")
    if len({identity.prefix_fingerprint for identity in identities}) != 1:
        raise ValueError("Phase-B coexec candidates must share one prefix fingerprint")
    if len({identity.data_seed for identity in identities}) != 1:
        raise ValueError("Phase-B coexec candidates must share one loader data_seed")
    if any((identity.completed_epochs != 1 or identity.next_epoch != 1 for identity in identities)):
        raise ValueError("Phase-B coexec states must describe the epoch-1 boundary")
    loader_states = [state.loader_generator_state for state in states]
    if any((item.expected_owner_token != item.state.identity.owner_token for item in candidates)):
        raise ValueError("Phase-B coexec owner token mismatch")
    if any((item.expected_state_handle_digest != item.state.state_handle_digest for item in candidates)):
        raise ValueError("Phase-B coexec state handle mismatch")
    if any(((value is None) != (loader_states[0] is None) for value in loader_states)):
        raise ValueError("Phase-B coexec loader-generator support mismatch")
    if loader_states[0] is not None and any((not torch.equal(loader_states[0], value) for value in loader_states[1:])):
        raise ValueError("Phase-B coexec loader-generator boundaries differ")
    _preflight_prefix_once_models([item.model for item in candidates], warm_state)
    for item in candidates:
        _preflight_model_snapshot(item.model, item.state)
        _preflight_restorable_candidate(item.model, item.state, warm_state, config)
    caller = _caller_rng(config)
    try:
        optimizers = [_prepare(item.model, warm_state, config) for item in candidates]
        generator = None if loader_states[0] is None else torch.Generator().manual_seed(0)
        candidate_rng: list[RNGStateV1] = []
        for item, optimizer in zip(candidates, optimizers, strict=True):
            restore_candidate_training_state(
                item.state,
                model=item.model,
                optimizer=optimizer,
                loader_generator=generator,
                expected_identity=item.state.identity,
                expected_owner_token=item.expected_owner_token,
            )
            candidate_rng.append(item.state.rng_state)
        if generator is not None:
            generator.set_state(loader_states[0].detach().cpu().clone())
        losses, traces = _coexec_train_restored(
            models=[item.model for item in candidates],
            optimizers=optimizers,
            candidate_rng=candidate_rng,
            dataset=dataset,
            config=config,
            start_epoch=1,
            epoch_count=2,
            generator=generator,
        )
        results: list[StatefulFrozenResultV1] = []
        for index, (item, optimizer) in enumerate(zip(candidates, optimizers, strict=True)):
            score, candidate_rng[index] = _with_candidate_rng(
                candidate_rng[index], lambda item=item: _eval_configured(item.model, dataset, config)
            )
            results.append(
                StatefulFrozenResultV1(
                    validation_accuracy=score,
                    losses=tuple(losses[index]),
                    batch_trace=tuple(traces[index]),
                    model_state=OrderedDict(
                        ((key, value.detach().cpu().clone()) for key, value in item.model.state_dict().items())
                    ),
                    optimizer_state=capture_named_adam_state(item.model, optimizer),
                    loader_generator_state=None if generator is None else generator.get_state().detach().cpu().clone(),
                    rng_state=candidate_rng[index],
                    completed_epochs=3,
                )
            )
        return tuple(results)
    finally:
        restore_rng_state(caller)


def run_direct_frozen_coexec_3_v1(
    *,
    candidates: Sequence[DirectFrozenCoexecCandidateV1],
    dataset: Any,
    warm_state: WarmState,
    config: StatefulFrozenConfigV1,
) -> tuple[StatefulFrozenResultV1, ...]:
    if not candidates:
        raise ValueError("direct frozen coexec requires at least one candidate")
    ids = [item.proposal_id for item in candidates]
    if any((not proposal_id for proposal_id in ids)) or len(ids) != len(set(ids)):
        raise ValueError("direct frozen coexec proposal ids must be non-empty and unique")
    if len({item.data_seed for item in candidates}) != 1:
        raise ValueError("direct frozen coexec candidates must share one loader data_seed")
    _preflight_prefix_once_models([item.model for item in candidates], warm_state)
    caller = _caller_rng(config)
    try:
        optimizers: list[torch.optim.Adam] = []
        candidate_rng: list[RNGStateV1] = []
        for item in candidates:
            _seed_candidate(item.model_seed, config)
            optimizers.append(_prepare(item.model, warm_state, config))
            candidate_rng.append(capture_rng_state(include_cuda=_include_cuda(config)))
        generator = None
        if config.batch_size is not None:
            generator = torch.Generator().manual_seed(candidates[0].data_seed)
        losses, traces = _coexec_train_restored(
            models=[item.model for item in candidates],
            optimizers=optimizers,
            candidate_rng=candidate_rng,
            dataset=dataset,
            config=config,
            start_epoch=0,
            epoch_count=3,
            generator=generator,
        )
        results: list[StatefulFrozenResultV1] = []
        for index, (item, optimizer) in enumerate(zip(candidates, optimizers, strict=True)):
            score, candidate_rng[index] = _with_candidate_rng(
                candidate_rng[index], lambda item=item: _eval_configured(item.model, dataset, config)
            )
            results.append(
                StatefulFrozenResultV1(
                    validation_accuracy=score,
                    losses=tuple(losses[index]),
                    batch_trace=tuple(traces[index]),
                    model_state=OrderedDict(
                        ((key, value.detach().cpu().clone()) for key, value in item.model.state_dict().items())
                    ),
                    optimizer_state=capture_named_adam_state(item.model, optimizer),
                    loader_generator_state=None if generator is None else generator.get_state().detach().cpu().clone(),
                    rng_state=candidate_rng[index],
                    completed_epochs=3,
                )
            )
        return tuple(results)
    finally:
        restore_rng_state(caller)


def _verify_group_prefix_state_equality(models: Sequence[Any], warm_state: WarmState) -> None:
    lead_targets = warm_state._strict_targets(models[0])
    lead_states: dict[str, dict[str, Any]] = {}
    for key, module in lead_targets.items():
        lead_states[key] = {name: tensor.detach().cpu().clone() for name, tensor in module.state_dict().items()}
    for model in models[1:]:
        targets = warm_state._strict_targets(model)
        if tuple(sorted(targets)) != tuple(sorted(lead_states)):
            raise ValueError(
                f"group-shared validation requires identical strict WarmState targets across the group; got keys {sorted(targets)!r} vs lead {sorted(lead_states)!r}"
            )
        for key, module in targets.items():
            current = module.state_dict()
            reference = lead_states[key]
            if tuple(current) != tuple(reference):
                raise ValueError(
                    f"group-shared validation prefix state keys differ for {key!r}: {tuple(current)!r} vs lead {tuple(reference)!r}"
                )
            for name, tensor in current.items():
                source = reference[name]
                if tuple(tensor.shape) != tuple(source.shape) or tensor.dtype != source.dtype:
                    raise ValueError(f"group-shared validation prefix state shape/dtype differs for {key!r}.{name}")
                if not torch.equal(tensor.detach().cpu(), source):
                    raise ValueError(
                        f"group-shared validation prefix state is not bit-equal for {key!r}.{name}; the frozen prefix must stay identical across the group"
                    )


def _group_validation_target(config: StatefulFrozenConfigV1, models: Sequence[Any]) -> Any:
    import torch as _torch
    from swiftgnas.execution.trainers.full_graph_eval import model_owner_device

    owners = {str(model_owner_device(model)) for model in models}
    if len(owners) != 1:
        raise ValueError(f"group-shared validation requires one owner device across the group, got {sorted(owners)!r}")
    owner = model_owner_device(models[0])
    if config.eval_device is None:
        if owner.type != "cpu":
            raise ValueError(
                f"group-shared validation (first release) supports eval_device=None only for CPU-resident groups; this group trains on {str(owner)!r}. Set eval_device='cpu' or keep the option off."
            )
        return owner
    if str(config.eval_device).strip().lower() != "cpu":
        raise ValueError(
            f"group-shared validation (first release) supports only eval_device='cpu' or None-on-CPU, got {config.eval_device!r}"
        )
    return _torch.device("cpu")


def _group_shared_milestone_scores(
    models: Sequence[Any], dataset: Any, *, config: StatefulFrozenConfigV1, warm_state: WarmState
) -> list[float]:
    from swiftgnas.execution.trainers import eval_timing as _eval_timing
    from swiftgnas.execution.trainers.full_graph_eval import (
        _assert_view_co_resident,
        _clear_runtime_fused_cache,
        build_val_only_eval_view,
    )

    if not models:
        raise ValueError("group-shared validation requires at least one member")
    target = _group_validation_target(config, models)

    @timed_eval
    def _scoped(lead_model: Any, dataset: Any, *, config: StatefulFrozenConfigV1, models: Sequence[Any]) -> list[float]:
        del lead_model
        _verify_group_prefix_state_equality(models, warm_state)
        _eval_timing.record_eval_observation(requested=config.eval_device, actual=str(target))
        moved: list[tuple[Any, Any]] = []
        try:
            for model in models:
                origin = next(model.parameters()).device
                if origin != target:
                    model.to(target)
                    moved.append((model, origin))
            view = build_val_only_eval_view(dataset, device=target)
            for model in models:
                model.eval()
                _assert_view_co_resident(model, view, target)
            runtime_context = view.runtime_context()
            scores: list[float] = []
            with torch.no_grad():
                prefix_activations = models[0].forward_prefix(view.x, **runtime_context)
                prefix_tensors = (
                    prefix_activations.values() if isinstance(prefix_activations, Mapping) else (prefix_activations,)
                )
                if any((not bool(torch.isfinite(t).all()) for t in prefix_tensors)):
                    raise ReferenceNumericalFailure(
                        "non-finite shared validation prefix",
                        detail={
                            "kind": "non_finite_logits",
                            "phase": "reference",
                            "location": "shared_prefix_validation",
                        },
                    )
                if isinstance(prefix_activations, Mapping):
                    prefix_reference = {key: tensor.detach().clone() for key, tensor in prefix_activations.items()}
                else:
                    prefix_reference = prefix_activations.detach().clone()
                for member_position, model in enumerate(models):
                    logits = model.forward_suffix(prefix_activations, **runtime_context)
                    if any((not bool(torch.isfinite(t).all()) for t in prefix_tensors)):
                        raise ReferenceNumericalFailure(
                            "suffix corrupted shared validation prefix",
                            detail={
                                "kind": "non_finite_logits",
                                "phase": "reference",
                                "location": "shared_prefix_validation",
                            },
                        )
                    try:
                        scores.append(accuracy(logits[view.val_mask], view.labels[view.val_mask]))
                    except CandidateNumericalFailure as error:
                        detail = dict(getattr(error, "detail", {}) or {})
                        detail["member_position"] = member_position
                        raise CandidateNumericalFailure(str(error), detail=detail) from error
                    if isinstance(prefix_activations, Mapping):
                        for key, tensor in prefix_activations.items():
                            if not torch.equal(tensor, prefix_reference[key]):
                                raise ValueError(
                                    f"group-shared validation shared prefix activation {key!r} was modified by a member suffix forward"
                                )
                    elif not torch.equal(prefix_activations, prefix_reference):
                        raise ValueError(
                            "group-shared validation shared prefix activation was modified by a member suffix forward"
                        )
            GROUP_SHARED_VALIDATION_TRACE.append(
                {
                    "members": len(models),
                    "prefix_calls": 1,
                    "suffix_calls": len(models),
                    "requested_eval_device": config.eval_device,
                    "actual_device": str(target),
                    "moved_models": len(moved),
                }
            )
            return scores
        finally:
            for model, origin in moved:
                model.to(origin)
                _clear_runtime_fused_cache(model)

    return _scoped(models[0], dataset, config=config, models=models)


def run_budget_frozen_coexec_v1(
    *,
    candidates: Sequence[BudgetFrozenCoexecCandidateV1],
    dataset: Any,
    warm_state: WarmState,
    config: StatefulFrozenConfigV1,
    target_epochs: int,
    eval_epochs: Sequence[int],
    screen_epoch: int | None = None,
    survivor_count: int | None = None,
    numerical_failure_protocol: str | None = None,
    worker_id: int = 0,
    run_telemetry: Any = None,
) -> tuple[BudgetFrozenResultV1, ...]:
    protocol = normalize_numerical_failure_protocol(numerical_failure_protocol)
    if not candidates:
        raise ValueError("budget frozen coexec requires at least one candidate")
    if isinstance(target_epochs, bool) or not isinstance(target_epochs, int) or target_epochs < 1:
        raise ValueError("budget target_epochs must be a positive integer")
    eval_set = tuple(sorted({int(value) for value in eval_epochs}))
    if not eval_set or any(
        (
            isinstance(value, bool) or not isinstance(value, int) or value < 1 or (value > target_epochs)
            for value in eval_set
        )
    ):
        raise ValueError("budget eval_epochs must be non-empty epochs within [1, target_epochs]")
    staged = screen_epoch is not None or survivor_count is not None
    if staged:
        if screen_epoch is None or survivor_count is None:
            raise ValueError("staged budget execution requires both screen_epoch and survivor_count")
        if (
            isinstance(screen_epoch, bool)
            or not isinstance(screen_epoch, int)
            or screen_epoch < 1
            or (screen_epoch >= target_epochs)
        ):
            raise ValueError("staged budget screen_epoch must satisfy 1 <= screen_epoch < target_epochs")
        if (
            isinstance(survivor_count, bool)
            or not isinstance(survivor_count, int)
            or (not 1 <= survivor_count <= len(candidates))
        ):
            raise ValueError("staged budget survivor_count must be a positive integer no greater than the group size")
        if eval_set != (screen_epoch, target_epochs):
            raise ValueError("staged budget eval_epochs must be exactly (screen_epoch, target_epochs)")
    ids = [item.proposal_id for item in candidates]
    if any((not proposal_id for proposal_id in ids)) or len(ids) != len(set(ids)):
        raise ValueError("budget frozen coexec proposal ids must be non-empty and unique")
    if len({item.data_seed for item in candidates}) != 1:
        raise ValueError("budget frozen coexec candidates must share one loader data_seed")
    _preflight_prefix_once_models([item.model for item in candidates], warm_state)
    caller = _caller_rng(config)
    try:
        optimizers: list[torch.optim.Adam] = []
        candidate_rng: list[RNGStateV1] = []
        for item in candidates:
            _seed_candidate(item.model_seed, config)
            optimizers.append(_prepare(item.model, warm_state, config))
            candidate_rng.append(capture_rng_state(include_cuda=_include_cuda(config)))
        generator = None
        if config.batch_size is not None:
            generator = torch.Generator().manual_seed(candidates[0].data_seed)
        scores: list[dict[int, float]] = [{} for _ in candidates]
        eval_boundary = set(eval_set)
        failures: dict[int, dict[str, Any]] = {}
        work_progress = [{"completed_batches": 0, "seed_exposures": 0, "completed_epochs": 0} for _ in candidates]
        group_started = time.perf_counter()
        screen_survivors: set[int] = set()

        def _record_failure(
            index: int, error: CandidateNumericalFailure, *, milestone_epoch: int | None = None
        ) -> None:
            detail = dict(getattr(error, "detail", {}) or {})
            detail.update(
                {
                    "instance": candidates[index].proposal_id,
                    "phase": "search",
                    "worker_id": int(worker_id),
                    "location": "budget_group_training"
                    if milestone_epoch is None and detail.get("kind") == "non_finite_loss"
                    else "budget_milestone_validation"
                    if milestone_epoch is not None
                    else "budget_group_training",
                }
            )
            detail.pop("member_position", None)
            if milestone_epoch is not None:
                detail["milestone_epoch"] = int(milestone_epoch)
            detail.update(work_progress[index])
            detail["elapsed_seconds"] = time.perf_counter() - group_started
            detail["screen_survivor"] = index in screen_survivors
            detail["numerical_failure_protocol"] = NUMERICAL_FAILURE_PROTOCOL_V1
            failures[index] = detail
            if run_telemetry is not None:
                run_telemetry.terminal(
                    candidates[index].proposal_id,
                    status="numerical_failure",
                    epoch=int(detail.get("completed_epochs", 0)),
                    reason=str(error),
                    workload=dict(work_progress[index]),
                )

        def _milestone(completed_epochs: int, *, member_indices: Sequence[int]) -> None:
            from swiftgnas.execution.trainers.timing_profile import profiled_call, profiled_host_call

            if completed_epochs not in eval_boundary:
                return
            pending = [index for index in member_indices if index not in failures]
            for index in pending:
                for module in warm_state._strict_targets(candidates[index].model).values():
                    require_finite_module_state(
                        module,
                        detail={
                            "phase": "reference",
                            "location": "budget_prefix_pre_eval",
                            "instance": candidates[index].proposal_id,
                            **work_progress[index],
                            "elapsed_seconds": time.perf_counter() - group_started,
                        },
                        reference=True,
                    )
                try:
                    require_finite_module_state(candidates[index].model, detail={"location": "budget_pre_eval"})
                except CandidateNumericalFailure as error:
                    if protocol is None:
                        raise
                    _record_failure(index, error, milestone_epoch=completed_epochs)
            pending = [index for index in pending if index not in failures]
            if not pending:
                return
            if run_telemetry is not None:
                for index in pending:
                    run_telemetry.trained(
                        candidates[index].proposal_id, completed_epochs, workload=work_progress[index]
                    )
            if config.group_shared_validation:
                while True:
                    members = [candidates[index] for index in pending]

                    def eval_group():
                        try:
                            return _group_shared_milestone_scores(
                                [item.model for item in members], dataset, config=config, warm_state=warm_state
                            )
                        finally:
                            for item in members:
                                item.model.train()

                    try:
                        member_scores, _ = profiled_host_call(
                            "SCREEN_EVAL_CPU", _with_candidate_rng, candidate_rng[pending[0]], eval_group
                        )
                    except CandidateNumericalFailure as error:
                        if protocol is None:
                            raise
                        position = int((getattr(error, "detail", {}) or {}).get("member_position", -1))
                        if not 0 <= position < len(pending):
                            raise
                        _record_failure(pending[position], error, milestone_epoch=completed_epochs)
                        pending = [index for index in pending if index not in failures]
                        if not pending:
                            return
                        continue
                    if len(member_scores) != len(pending):
                        raise ValueError(
                            f"group-shared validation returned an incomplete score vector: {len(member_scores)} scores for {len(pending)} members"
                        )
                    for index, score in zip(pending, member_scores, strict=True):
                        scores[index][completed_epochs] = score
                        if run_telemetry is not None:
                            run_telemetry.scored(
                                candidates[index].proposal_id, completed_epochs, candidates[index].model, score
                            )
                    return
            for index in pending:
                item = candidates[index]

                def eval_item(item=item, index=index):
                    try:
                        return _eval_configured(item.model, dataset, config)
                    except CandidateNumericalFailure as error:
                        if protocol is None:
                            raise
                        _record_failure(index, error, milestone_epoch=completed_epochs)
                        return None
                    finally:
                        item.model.train()

                measure_eval = profiled_host_call if str(config.eval_device).startswith("cpu") else profiled_call
                score, _ = measure_eval("SCREEN_EVAL", _with_candidate_rng, candidate_rng[index], eval_item)
                if score is not None:
                    scores[index][completed_epochs] = score
                    if run_telemetry is not None:
                        run_telemetry.scored(item.proposal_id, completed_epochs, item.model, score)

        survivor_flags = [True] * len(candidates)
        train_epochs = target_epochs
        if staged:
            train_epochs = int(screen_epoch)
        failure_records: list[dict[str, Any]] = []

        def _milestone_all(completed_epochs: int) -> None:
            _milestone(completed_epochs, member_indices=tuple(range(len(candidates))))

        _coexec_train_restored(
            models=[item.model for item in candidates],
            optimizers=optimizers,
            candidate_rng=candidate_rng,
            dataset=dataset,
            config=config,
            start_epoch=0,
            epoch_count=train_epochs,
            generator=generator,
            collect_diagnostics=False,
            milestone=_milestone_all,
            numerical_failure_protocol=protocol,
            instance_labels=ids,
            worker_id=worker_id,
            failures=failure_records,
            work_progress=work_progress,
            failure_callback=_record_failure,
            failed_predicate=lambda index: index in failures,
        )
        if staged:
            alive_at_screen = [index for index in range(len(candidates)) if index not in failures]
            ranked = sorted(
                alive_at_screen, key=lambda index: (-scores[index][int(screen_epoch)], candidates[index].proposal_id)
            )
            survivor_set = set(ranked[: int(survivor_count)])
            screen_survivors.update(survivor_set)
            if run_telemetry is not None:
                for index in alive_at_screen:
                    if index not in survivor_set:
                        run_telemetry.terminal(candidates[index].proposal_id, status="pruned", epoch=train_epochs)
            survivor_flags = [index in survivor_set for index in range(len(candidates))]
            survivors = [index for index in range(len(candidates)) if survivor_flags[index]]
            survivor_eval_boundary = {epoch for epoch in eval_boundary if epoch > int(screen_epoch)}

            def _milestone_survivors(completed_epochs: int) -> None:
                if completed_epochs in survivor_eval_boundary:
                    _milestone(completed_epochs, member_indices=survivors)

            continuation_failures: list[dict[str, Any]] = []
            _coexec_train_restored(
                models=[candidates[index].model for index in survivors],
                optimizers=[optimizers[index] for index in survivors],
                candidate_rng=[candidate_rng[index] for index in survivors],
                dataset=dataset,
                config=config,
                start_epoch=int(screen_epoch),
                epoch_count=target_epochs - int(screen_epoch),
                generator=generator,
                collect_diagnostics=False,
                milestone=_milestone_survivors,
                numerical_failure_protocol=protocol,
                instance_labels=[ids[index] for index in survivors],
                worker_id=worker_id,
                failures=continuation_failures,
                work_progress=[work_progress[index] for index in survivors],
                failure_callback=lambda local, error: _record_failure(survivors[local], error),
                failed_predicate=lambda local: survivors[local] in failures,
            )
        rows: list[BudgetFrozenResultV1] = []
        for index, item in enumerate(candidates):
            failure = failures.get(index)
            if failure is not None:
                completed = int(failure.get("completed_epochs", 0))
                rows.append(
                    BudgetFrozenResultV1(
                        proposal_id=item.proposal_id,
                        trained_epochs=completed,
                        scores_by_epoch={epoch: score for epoch, score in scores[index].items() if epoch <= completed},
                        pruned=False,
                        numerical_failure=dict(failure),
                    )
                )
                continue
            rows.append(
                BudgetFrozenResultV1(
                    proposal_id=item.proposal_id,
                    trained_epochs=target_epochs if survivor_flags[index] else int(screen_epoch or target_epochs),
                    scores_by_epoch=scores[index],
                    pruned=staged and (not survivor_flags[index]),
                )
            )
        return tuple(rows)
    finally:
        restore_rng_state(caller)


def continue_frozen_v1(
    *,
    model: Any,
    dataset: Any,
    warm_state: WarmState,
    state: CandidateTrainingStateV1,
    expected_owner_token: CandidateOwnerTokenV1,
    config: StatefulFrozenConfigV1,
    additional_epochs: int = 2,
) -> StatefulFrozenResultV1:
    if isinstance(additional_epochs, bool) or not isinstance(additional_epochs, int) or additional_epochs < 1:
        raise ValueError("additional_epochs must be a positive integer")
    caller = _caller_rng(config)
    try:
        optimizer = _prepare(model, warm_state, config)
        generator = None
        if config.batch_size is not None:
            generator = torch.Generator().manual_seed(0)
        restore_candidate_training_state(
            state,
            model=model,
            optimizer=optimizer,
            loader_generator=generator,
            expected_identity=state.identity,
            expected_owner_token=expected_owner_token,
        )
        losses, trace = _train_epochs(
            model=model,
            optimizer=optimizer,
            dataset=dataset,
            config=config,
            start_epoch=state.identity.next_epoch,
            epoch_count=additional_epochs,
            generator=generator,
        )
        return StatefulFrozenResultV1(
            validation_accuracy=_eval_configured(model, dataset, config),
            losses=losses,
            batch_trace=trace,
            model_state=OrderedDict(((key, value.detach().cpu().clone()) for key, value in model.state_dict().items())),
            optimizer_state=capture_named_adam_state(model, optimizer),
            loader_generator_state=None if generator is None else generator.get_state().detach().cpu().clone(),
            rng_state=capture_rng_state(include_cuda=_include_cuda(config)),
            completed_epochs=state.identity.completed_epochs + additional_epochs,
        )
    finally:
        restore_rng_state(caller)


def run_continuous_frozen_v1(
    *,
    model: Any,
    dataset: Any,
    warm_state: WarmState,
    model_seed: int,
    data_seed: int,
    config: StatefulFrozenConfigV1,
    total_epochs: int = 3,
) -> StatefulFrozenResultV1:
    if isinstance(total_epochs, bool) or not isinstance(total_epochs, int) or total_epochs < 1:
        raise ValueError("total_epochs must be a positive integer")
    caller = _caller_rng(config)
    try:
        _seed_candidate(model_seed, config)
        optimizer = _prepare(model, warm_state, config)
        generator = None
        if config.batch_size is not None:
            generator = torch.Generator().manual_seed(data_seed)
        losses, trace = _train_epochs(
            model=model,
            optimizer=optimizer,
            dataset=dataset,
            config=config,
            start_epoch=0,
            epoch_count=total_epochs,
            generator=generator,
        )
        return StatefulFrozenResultV1(
            validation_accuracy=_eval_configured(model, dataset, config),
            losses=losses,
            batch_trace=trace,
            model_state=OrderedDict(((key, value.detach().cpu().clone()) for key, value in model.state_dict().items())),
            optimizer_state=capture_named_adam_state(model, optimizer),
            loader_generator_state=None if generator is None else generator.get_state().detach().cpu().clone(),
            rng_state=capture_rng_state(include_cuda=_include_cuda(config)),
            completed_epochs=total_epochs,
        )
    finally:
        restore_rng_state(caller)


__all__ = [
    "BudgetFrozenCoexecCandidateV1",
    "BudgetFrozenResultV1",
    "DirectFrozenCoexecCandidateV1",
    "PhaseACoexecCandidateV1",
    "PhaseBCoexecCandidateV1",
    "StatefulFrozenConfigV1",
    "StatefulFrozenResultV1",
    "continue_frozen_coexec_v1",
    "continue_frozen_v1",
    "run_continuous_frozen_v1",
    "run_budget_frozen_coexec_v1",
    "run_direct_frozen_coexec_3_v1",
    "run_phase_a_coexec_v1",
    "run_phase_a_frozen_v1",
]
