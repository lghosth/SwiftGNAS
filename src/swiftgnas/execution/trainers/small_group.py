from __future__ import annotations
import math
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
import numpy as np
import torch
from swiftgnas.execution.runtime.candidate_state import RNGStateV1, capture_rng_state, restore_rng_state
from swiftgnas.execution.trainers import kernels


@dataclass(frozen=True)
class FreshFinalCandidate:
    proposal_id: str
    seed: int
    model_factory: Callable[[int], torch.nn.Module]


@dataclass
class _RNG:
    torch: RNGStateV1
    numpy: tuple[Any, ...]


def _capture(*, include_cuda: bool = False) -> _RNG:
    if include_cuda:
        _require_single_cuda()
    elif torch.cuda.is_initialized():
        raise RuntimeError("CUDA initialized during CPU-only small-group execution")
    numpy_state = np.random.get_state(legacy=True)
    if not isinstance(numpy_state, tuple):
        raise ValueError("legacy NumPy RNG state required")
    return _RNG(capture_rng_state(include_cuda=include_cuda), numpy_state)


def _require_single_cuda() -> None:
    if not torch.cuda.is_initialized():
        raise ValueError("CUDA caller must initialize its single visible device first")
    if torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0:
        raise ValueError("CUDA small group requires exactly one visible GPU, logical cuda:0")
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise ValueError("CUDA small group requires the default stream at execution boundaries")


def _restore(state: _RNG) -> None:
    restore_rng_state(state.torch)
    np.random.set_state(state.numpy)


def _same_non_torch(a: _RNG, b: _RNG) -> bool:
    return (
        a.torch.python_state == b.torch.python_state
        and a.numpy[0] == b.numpy[0]
        and np.array_equal(a.numpy[1], b.numpy[1])
        and (a.numpy[2:] == b.numpy[2:])
    )


def _same_rng(a: _RNG, b: _RNG) -> bool:
    return (
        _same_non_torch(a, b)
        and torch.equal(a.torch.torch_cpu_state, b.torch.torch_cpu_state)
        and (len(a.torch.cuda_states) == len(b.torch.cuda_states))
        and all((torch.equal(x, y) for x, y in zip(a.torch.cuda_states, b.torch.cuda_states, strict=True)))
    )


@dataclass
class _Slot:
    spec: FreshFinalCandidate
    rng: _RNG
    model: Any = None
    optimizer: Any = None
    loader: Any = None
    failure: dict[str, Any] | None = None
    updates: int = 0
    seed_exposures: int = 0
    completed_epochs: int = 0


@contextmanager
def _scope(slot: _Slot) -> Iterator[None]:
    include_cuda = bool(slot.rng.torch.cuda_states)
    caller = _capture(include_cuda=include_cuda)
    _restore(slot.rng)
    before = slot.rng
    try:
        yield
    finally:
        try:
            updated = _capture(include_cuda=include_cuda)
            if not _same_non_torch(before, updated):
                raise RuntimeError("small-group prototype forbids global Python/NumPy RNG consumption")
            slot.rng = updated
        finally:
            _restore(caller)


@dataclass(frozen=True)
class SmallGroupCandidateResult:
    proposal_id: str
    seed: int
    model: torch.nn.Module
    optimizer: torch.optim.Adam
    losses: tuple[float, ...]
    updates: int
    validation_accuracy: float
    final_rng: RNGStateV1


@dataclass(frozen=True)
class SmallGroupResult:
    candidates: tuple[SmallGroupCandidateResult, ...]
    backward_calls: int
    epochs: int
    failures: tuple[dict[str, Any], ...] = ()


def _check_models(slots: Sequence[_Slot], device: torch.device) -> None:
    owners: list[tuple[int, int, int]] = []
    for index, slot in enumerate(slots):
        if not isinstance(slot.model, torch.nn.Module):
            raise TypeError("model_factory must return a fresh torch module")
        if not list(slot.model.parameters()):
            raise ValueError("model must have parameters")
        for tensor in (*slot.model.parameters(), *slot.model.buffers()):
            if torch.nn.parameter.is_lazy(tensor):
                raise ValueError("lazy parameters are not supported")
            if tensor.device != device:
                raise ValueError(f"small-group model must reside entirely on {device}")
            if tensor.numel():
                storage = tensor.untyped_storage()
                start = storage.data_ptr()
                end = start + storage.nbytes()
                if any((owner != index and start < hi and (lo < end) for lo, hi, owner in owners)):
                    raise ValueError("cross-candidate parameter/buffer storage sharing is forbidden")
                owners.append((start, end, index))


def _terminal_losses_and_state(
    model: torch.nn.Module, optimizer: torch.optim.Adam, losses: Sequence[torch.Tensor]
) -> tuple[float, ...]:
    recorded = tuple(torch.stack(list(losses)).cpu().tolist())
    if not all((math.isfinite(value) for value in recorded)):
        raise RuntimeError("nonfinite training loss")
    tensors = list(model.state_dict().values())
    tensors += [p.grad for p in model.parameters() if p.grad is not None]
    tensors += [v for state in optimizer.state.values() for v in state.values() if isinstance(v, torch.Tensor)]
    if any((not bool(torch.isfinite(t).all()) for t in tensors)):
        raise RuntimeError("nonfinite terminal training state")
    return recorded


def _train_small_group(
    candidates: Sequence[FreshFinalCandidate],
    dataset: Any,
    *,
    num_epochs: int,
    device: torch.device,
    diagnostic: bool,
    batch_size: int = 256,
    fan_out: Sequence[int] = (10, 5),
    lr: float = 0.01,
    weight_decay: float = 0.0005,
    eval_streaming: Any = None,
    numerical_failure_protocol: str | None = None,
    run_telemetry: Any = None,
    worker_id: int = 0,
) -> SmallGroupResult:
    if not 1 <= len(candidates) <= 3:
        raise ValueError("small group must contain 1–3 candidates")
    ids = [c.proposal_id for c in candidates]
    if any((not isinstance(i, str) or not i for i in ids)) or len(set(ids)) != len(ids):
        raise ValueError("candidate IDs must be nonempty and unique")
    if any((type(c.seed) is not int or not 0 <= c.seed < 2**63 or (not callable(c.model_factory)) for c in candidates)):
        raise ValueError("invalid candidate seed/factory")
    if type(num_epochs) is not int or num_epochs <= 0 or type(batch_size) is not int or (batch_size <= 0):
        raise ValueError("positive integer epochs and batch_size required")
    if not fan_out or any((type(n) is not int or n <= 0 for n in fan_out)):
        raise ValueError("positive finite fanouts required")
    if any((isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in (lr, weight_decay))):
        raise ValueError("finite nonnegative lr/weight_decay required")
    include_cuda = device.type == "cuda"
    if type(diagnostic) is not bool:
        raise ValueError("diagnostic must be a boolean")
    if include_cuda:
        _require_single_cuda()
        if dataset.x.device != device or dataset.labels.device != device:
            raise ValueError("CUDA data features and labels must reside on cuda:0")
    elif dataset.x.device.type != "cpu" or torch.cuda.is_initialized():
        raise ValueError("CPU-only prototype requires CPU data and no initialized CUDA context")
    if dataset.x.requires_grad:
        raise ValueError("shared dataset features must not require gradients")
    train_mask = dataset.train_mask.detach().cpu()
    train_nodes = int(train_mask.sum())
    if train_nodes <= 0:
        raise ValueError("empty training split")
    batches = (train_nodes + batch_size - 1) // batch_size
    from swiftgnas.execution.eval_streaming import prepare_training_streaming
    from swiftgnas.execution.numerical_failure import (
        CandidateNumericalFailure,
        normalize_failure_detail,
        normalize_numerical_failure_protocol,
        require_finite_loss,
        require_finite_module_state,
    )
    from swiftgnas.execution.trainers.timing_profile import profile_epoch, profiled_call, profiled_host_call

    protocol = normalize_numerical_failure_protocol(numerical_failure_protocol)
    started = time.perf_counter()

    def failure_detail(slot):
        return {
            "instance": slot.spec.proposal_id,
            "phase": "final",
            "worker_id": worker_id,
            "location": "small_group",
            "completed_batches": slot.updates,
            "seed_exposures": slot.seed_exposures,
            "completed_epochs": slot.completed_epochs,
            "elapsed_seconds": time.perf_counter() - started,
        }

    def mark_failure(slot, error):
        if protocol is None:
            raise error
        slot.failure = normalize_failure_detail({**error.detail, **failure_detail(slot)})
        if run_telemetry is not None:
            run_telemetry.terminal(
                slot.spec.proposal_id,
                status="numerical_failure",
                epoch=slot.completed_epochs,
                reason=slot.failure["kind"],
                workload=slot.failure,
            )

    caller = _capture(include_cuda=include_cuda)
    success_rng = None
    slots: list[_Slot] = []
    losses: list[list[torch.Tensor]] = [[] for _ in candidates]
    backward_calls = 0
    try:
        for spec in candidates:
            slot = _Slot(spec, caller)
            with _scope(slot):
                torch.manual_seed(spec.seed)
                slot.model = spec.model_factory(spec.seed)
            slots.append(slot)
        _check_models(slots, device)
        streaming = prepare_training_streaming(eval_streaming, "cpu", [slot.model for slot in slots])
        for slot in slots:
            with _scope(slot):
                slot.optimizer = torch.optim.Adam(slot.model.parameters(), lr=lr, weight_decay=weight_decay)
                slot.loader = profiled_host_call(
                    "DATA_LOADER_BUILD",
                    kernels._create_neighbor_loader,
                    dataset,
                    batch_size=batch_size,
                    fan_out=fan_out,
                    seed=slot.spec.seed,
                )
        for _epoch in range(num_epochs):
            iterators = []
            seen = [torch.zeros(dataset.num_nodes, dtype=torch.int64) for _ in slots]
            for slot in slots:
                with _scope(slot):
                    slot.model.train()
                    iterators.append(iter(slot.loader) if slot.failure is None else None)
            for _batch in range(batches):
                terms = []
                for index, (slot, iterator) in enumerate(zip(slots, iterators, strict=True)):
                    if slot.failure is not None:
                        continue
                    with _scope(slot):
                        try:
                            batch = profiled_host_call("DATA_LOADER_NEXT", next, iterator)
                        except StopIteration as exc:
                            raise RuntimeError("candidate loader ended before full epoch") from exc
                        n_id, edge_index = (batch.n_id, batch.edge_index)
                        if n_id.device.type != "cpu" or edge_index.device.type != "cpu":
                            raise RuntimeError("native loader must yield CPU descriptors")
                        count = int(batch.batch_size)
                        if not 0 < count <= batch_size or count > len(n_id):
                            raise RuntimeError("invalid supervised batch size")
                        seed_ids = n_id[:count]
                        if not bool(train_mask[seed_ids].all()):
                            raise RuntimeError("non-training supervision in batch")
                        seen[index].index_add_(0, seed_ids, torch.ones_like(seed_ids))
                        n_id = profiled_call("DATA_DEVICE_PREPARE", n_id.to, device)
                        edge_index = profiled_call("DATA_DEVICE_PREPARE", edge_index.to, device)
                        x = profiled_call("DATA_FEATURE_GATHER", lambda: dataset.x[n_id])
                        labels = profiled_call("DATA_FEATURE_GATHER", lambda: dataset.labels[n_id[:count]])
                        slot.optimizer.zero_grad()
                        logits = profiled_call("FWD", slot.model, x, edge_index=edge_index)
                        loss = profiled_call("LOSS", kernels.F.cross_entropy, logits[:count], labels)
                        if protocol is not None:
                            try:
                                require_finite_loss(loss, detail=failure_detail(slot))
                            except CandidateNumericalFailure as error:
                                mark_failure(slot, error)
                                continue
                        elif diagnostic and (not bool(torch.isfinite(loss))):
                            raise RuntimeError("nonfinite training loss")
                        losses[index].append(loss.detach())
                        terms.append(loss)
                if terms:
                    before_backward = _capture(include_cuda=include_cuda)
                    profiled_call("BACKWARD", torch.stack(terms).sum().backward)
                    if not _same_rng(before_backward, _capture(include_cuda=include_cuda)):
                        raise RuntimeError("stochastic backward is unsupported by joint small-group execution")
                    backward_calls += 1
                    for index, slot in enumerate(slots):
                        if slot.failure is not None:
                            continue
                        with _scope(slot):
                            profiled_call("UPDATE", slot.optimizer.step)
                            slot.updates += 1
                            slot.seed_exposures = slot.completed_epochs * train_nodes + int(seen[index].sum())
                del terms
            for slot, iterator, coverage in zip(slots, iterators, seen, strict=True):
                if slot.failure is not None:
                    continue
                with _scope(slot):
                    if iterator is None:
                        raise RuntimeError("healthy candidate lost its sampler")
                    try:
                        next(iterator)
                    except StopIteration:
                        pass
                    else:
                        raise RuntimeError("candidate loader produced extra batch")
                if not torch.equal(coverage, train_mask.to(torch.int64)):
                    raise RuntimeError("candidate epoch did not cover each training node exactly once")
                slot.completed_epochs += 1
            profile_epoch()
        results = []
        for index, slot in enumerate(slots):
            if slot.failure is not None:
                continue
            with _scope(slot):
                try:
                    if protocol is not None:
                        require_finite_module_state(slot.model, detail=failure_detail(slot))
                        state = [p.grad for p in slot.model.parameters() if p.grad is not None]
                        state += [
                            v for s in slot.optimizer.state.values() for v in s.values() if isinstance(v, torch.Tensor)
                        ]
                        if any((not bool(torch.isfinite(t).all()) for t in state)):
                            raise CandidateNumericalFailure(
                                "nonfinite training state", detail={**failure_detail(slot), "kind": "non_finite_state"}
                            )
                    if run_telemetry is not None:
                        run_telemetry.trained(
                            slot.spec.proposal_id,
                            slot.completed_epochs,
                            workload={
                                "completed_batches": slot.updates,
                                "seed_exposures": slot.seed_exposures,
                                "completed_epochs": slot.completed_epochs,
                            },
                        )
                    val, test = profiled_host_call(
                        "EVAL",
                        kernels._eval_val_test,
                        slot.model,
                        dataset,
                        evaluation_roles="val_only",
                        eval_device="cpu",
                        **streaming,
                    )
                    if test is not None or not math.isfinite(val):
                        raise RuntimeError("invalid val-only result")
                    recorded_losses = _terminal_losses_and_state(slot.model, slot.optimizer, losses[index])
                    if run_telemetry is not None:
                        run_telemetry.scored(slot.spec.proposal_id, slot.completed_epochs, slot.model, val)
                except CandidateNumericalFailure as error:
                    mark_failure(slot, error)
                    continue
            results.append(
                SmallGroupCandidateResult(
                    slot.spec.proposal_id,
                    slot.spec.seed,
                    slot.model,
                    slot.optimizer,
                    recorded_losses,
                    len(losses[index]),
                    float(val),
                    slot.rng.torch,
                )
            )
        success_rng = slots[-1].rng
        return SmallGroupResult(
            tuple(results),
            backward_calls,
            num_epochs,
            tuple((slot.failure for slot in slots if slot.failure is not None)),
        )
    finally:
        _restore(success_rng if success_rng is not None else caller)


def train_small_group_cpu(
    candidates: Sequence[FreshFinalCandidate],
    dataset: Any,
    *,
    num_epochs: int,
    batch_size: int = 256,
    fan_out: Sequence[int] = (10, 5),
    lr: float = 0.01,
    weight_decay: float = 0.0005,
    eval_streaming: Any = None,
    numerical_failure_protocol: str | None = None,
    run_telemetry: Any = None,
    worker_id: int = 0,
) -> SmallGroupResult:
    return _train_small_group(
        candidates,
        dataset,
        num_epochs=num_epochs,
        device=torch.device("cpu"),
        diagnostic=True,
        batch_size=batch_size,
        fan_out=fan_out,
        lr=lr,
        weight_decay=weight_decay,
        eval_streaming=eval_streaming,
        numerical_failure_protocol=numerical_failure_protocol,
        run_telemetry=run_telemetry,
        worker_id=worker_id,
    )


def train_small_group_cuda(
    candidates: Sequence[FreshFinalCandidate],
    dataset: Any,
    *,
    num_epochs: int,
    batch_size: int = 256,
    fan_out: Sequence[int] = (10, 5),
    lr: float = 0.01,
    weight_decay: float = 0.0005,
    diagnostic: bool = True,
    eval_streaming: Any = None,
    numerical_failure_protocol: str | None = None,
    run_telemetry: Any = None,
    worker_id: int = 0,
) -> SmallGroupResult:
    return _train_small_group(
        candidates,
        dataset,
        num_epochs=num_epochs,
        device=torch.device("cuda:0"),
        diagnostic=diagnostic,
        batch_size=batch_size,
        fan_out=fan_out,
        lr=lr,
        weight_decay=weight_decay,
        eval_streaming=eval_streaming,
        numerical_failure_protocol=numerical_failure_protocol,
        run_telemetry=run_telemetry,
        worker_id=worker_id,
    )
