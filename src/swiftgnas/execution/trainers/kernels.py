from __future__ import annotations
import copy
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any
import torch
import torch.nn.functional as F
from swiftgnas.execution.numerical_failure import (
    CandidateNumericalFailure,
    require_finite_logits,
    require_finite_loss,
    require_finite_module_state,
)
from swiftgnas.execution.runtime.regularization import FeatureDropout, resolve_input_dropout
from swiftgnas.execution.runtime.warm_state import WarmState
from swiftgnas.execution.trainers.eval_timing import timed_eval


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    if labels.numel() == 0:
        return 0.0
    require_finite_logits(logits, detail={"location": "accuracy_argmax"})
    predictions = logits.argmax(dim=-1)
    return float((predictions == labels).float().mean().detach().cpu())


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _create_neighbor_loader(
    dataset: Any,
    *,
    batch_size: int,
    fan_out: Sequence[int],
    shuffle: bool = True,
    seed: int | None = None,
    num_workers: int = 0,
    persistent_workers: bool = False,
    pin_memory: bool = False,
) -> Any:
    from torch_geometric.data import Data
    from torch_geometric.loader import NeighborLoader

    data = Data(edge_index=dataset.edge_index.detach().cpu().long(), num_nodes=dataset.num_nodes)
    input_nodes = torch.where(dataset.train_mask.detach().cpu())[0].long()
    kwargs: dict[str, Any] = {
        "input_nodes": input_nodes,
        "num_neighbors": list(fan_out),
        "batch_size": batch_size,
        "shuffle": shuffle,
        "drop_last": False,
    }
    if seed is not None:
        kwargs["generator"] = torch.Generator().manual_seed(int(seed))
    if num_workers > 0:
        kwargs["num_workers"] = num_workers
        kwargs["persistent_workers"] = persistent_workers
        kwargs["pin_memory"] = pin_memory
    return NeighborLoader(data, **kwargs)


@timed_eval
def _eval_val_test(
    model: Any,
    dataset: Any,
    *,
    evaluation_roles: str = "val_and_test",
    eval_device: str | None = None,
    streaming: Any = None,
) -> tuple[float, float | None]:
    from swiftgnas.execution.trainers.eval_timing import record_eval_observation
    from swiftgnas.execution.trainers.full_graph_eval import endpoint_val_and_test_eval

    if evaluation_roles not in ("val_and_test", "val_only"):
        raise ValueError(f"evaluation_roles must be 'val_and_test' or 'val_only', got {evaluation_roles!r}")
    if eval_device is not None or streaming is not None:
        streaming_kwargs = {} if streaming is None else {"streaming": streaming}
        if evaluation_roles == "val_only":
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
            return (
                full_graph_eval(
                    model, build_val_only_eval_view(dataset, device=target), eval_device=target, **streaming_kwargs
                ),
                None,
            )
        val_acc, test_acc = endpoint_val_and_test_eval(model, dataset, eval_device=eval_device, **streaming_kwargs)
        return (val_acc, test_acc)
    record_eval_observation(requested=None, actual=_same_device_eval_device(model, dataset))
    model.eval()
    with torch.no_grad():
        logits = model(dataset.x, **dataset.runtime_context())
        val_acc = accuracy(logits[dataset.val_mask], dataset.labels[dataset.val_mask])
        if evaluation_roles == "val_only":
            return (val_acc, None)
        test_acc = accuracy(logits[dataset.test_mask], dataset.labels[dataset.test_mask])
    return (val_acc, test_acc)


def _same_device_eval_device(model: Any, dataset: Any) -> str:
    from swiftgnas.execution.trainers.full_graph_eval import model_owner_device

    try:
        return str(model_owner_device(model))
    except ValueError:
        input_device = getattr(dataset.x, "device", None)
        if input_device is not None:
            return str(input_device)
        raise


def train_standalone(
    model: Any,
    dataset: Any,
    *,
    num_epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int | None = None,
    fan_out: Sequence[int] | None = None,
    seed: int = 0,
    device: str = "cpu",
    dropout: float = 0.0,
    input_dropout: float | None = None,
    lr_schedule: str = "constant",
    on_epoch_end: Callable[[int, float, float], None] | None = None,
    evaluation_epochs: Sequence[int] | None = None,
    evaluation_roles: str = "val_and_test",
    eval_device: str | None = None,
    eval_streaming: Any = None,
    run_telemetry: Any = None,
) -> tuple[float, float | None]:
    from swiftgnas.execution.eval_streaming import prepare_training_streaming

    streaming_kwargs = prepare_training_streaming(eval_streaming, eval_device, [model])
    if run_telemetry is not None and evaluation_roles != "val_only":
        raise ValueError("run telemetry candidate scoring is validation-only")
    schedule = None if evaluation_epochs is None else tuple(evaluation_epochs)
    if schedule is not None:
        if on_epoch_end is None or not schedule:
            raise ValueError("evaluation_epochs requires a callback and nonempty schedule")
        if any((type(e) is not int or not 1 <= e <= num_epochs for e in schedule)):
            raise ValueError("evaluation_epochs must contain integer completed epochs within training budget")
        if tuple(sorted(set(schedule))) != schedule:
            raise ValueError("evaluation_epochs must be unique and increasing")
    last_evaluation: tuple[float, float | None] | None = None
    last_evaluated_epoch = 0
    input_dropout = resolve_input_dropout(dropout, input_dropout)
    dag = getattr(getattr(model, "executor", None), "resolved_dag", None)
    if dag is not None and dag.template.metadata.get("regularization_recipe") and (input_dropout != 0):
        raise ValueError("fixed hidden dropout profile forbids additional input dropout")
    dev = torch.device(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    completed_batches = 0
    seed_exposures = 0
    completed_epochs = 0
    train_started = time.perf_counter()

    def _loss_detail(epoch: int, batch_index: int | None) -> dict[str, Any]:
        batch_label = "full_batch" if batch_index is None else f"batch_{batch_index}"
        return {
            "location": "train_standalone",
            "phase": "search",
            "epoch": epoch,
            "batch": batch_label,
            "completed_batches": completed_batches,
            "seed_exposures": seed_exposures,
            "completed_epochs": completed_epochs,
            "elapsed_seconds": time.perf_counter() - train_started,
        }

    def _loss(value: torch.Tensor, epoch: int, batch_index: int | None) -> torch.Tensor:
        require_finite_loss(value, detail=_loss_detail(epoch, batch_index))
        return value

    def _after_step(supervised: int) -> None:
        nonlocal completed_batches, seed_exposures
        completed_batches += 1
        seed_exposures += int(supervised)

    def _checked_eval() -> tuple[float, float | None]:
        try:
            require_finite_module_state(model, detail=_loss_detail(completed_epochs, None))
            if run_telemetry is not None:
                run_telemetry.trained(
                    run_telemetry.instance_ids[0],
                    completed_epochs,
                    workload={
                        "completed_batches": completed_batches,
                        "seed_exposures": seed_exposures,
                        "completed_epochs": completed_epochs,
                    },
                )
            measure_eval = profiled_host_call if str(eval_device).startswith("cpu") else profiled_call
            result = measure_eval(
                "EVAL",
                _eval_val_test,
                model,
                dataset,
                evaluation_roles=evaluation_roles,
                eval_device=eval_device,
                **streaming_kwargs,
            )
            if run_telemetry is not None:
                run_telemetry.scored(run_telemetry.instance_ids[0], completed_epochs, model, result[0])
            return result
        except CandidateNumericalFailure as error:
            raise CandidateNumericalFailure(
                str(error),
                detail={
                    **_loss_detail(completed_epochs, None),
                    **error.detail,
                    "completed_batches": completed_batches,
                    "seed_exposures": seed_exposures,
                    "completed_epochs": completed_epochs,
                    "elapsed_seconds": time.perf_counter() - train_started,
                },
            ) from error

    def _epoch_callback() -> None:
        nonlocal last_evaluation, last_evaluated_epoch
        if on_epoch_end is None or (schedule is not None and completed_epochs not in schedule):
            return
        devices = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == "cuda" else []
        context = torch.random.fork_rng(devices=devices) if schedule is not None else nullcontext()
        with context:
            last_evaluation = _checked_eval()
            last_evaluated_epoch = completed_epochs
            on_epoch_end(completed_epochs - 1, *last_evaluation)

    from swiftgnas.execution.trainers.timing_profile import (
        profile_epoch,
        profiled_batches,
        profiled_call,
        profiled_host_call,
    )

    def prepare_batch(batch):
        n_id = batch.n_id.to(dev)
        edge_index = batch.edge_index.to(dev)
        seed_count = int(batch.batch_size)
        return (n_id, edge_index, seed_count)

    scheduler = None
    if lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    elif lr_schedule == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, num_epochs // 3), gamma=0.5)
    if batch_size is not None and fan_out is not None:
        loader = profiled_host_call(
            "DATA_LOADER_BUILD", _create_neighbor_loader, dataset, batch_size=batch_size, fan_out=fan_out, seed=seed
        )
        for epoch in range(num_epochs):
            model.train()
            for batch_index, batch in enumerate(profiled_batches(loader)):
                n_id, edge_index, seed_count = profiled_call("DATA_DEVICE_PREPARE", prepare_batch, batch)
                x = profiled_call("DATA_FEATURE_GATHER", lambda: dataset.x[n_id])
                if input_dropout > 0:
                    x = F.dropout(x, p=input_dropout, training=True)
                labels = profiled_call("DATA_FEATURE_GATHER", lambda: dataset.labels[n_id[:seed_count]])
                optimizer.zero_grad()
                logits = profiled_call("FWD", model, x, edge_index=edge_index)
                loss = _loss(profiled_call("LOSS", F.cross_entropy, logits[:seed_count], labels), epoch, batch_index)
                profiled_call("BACKWARD", loss.backward)
                profiled_call("UPDATE", optimizer.step)
                _after_step(seed_count)
            if scheduler is not None:
                scheduler.step()
            completed_epochs = epoch + 1
            _epoch_callback()
            profile_epoch()
    else:
        for epoch in range(num_epochs):
            model.train()
            optimizer.zero_grad()
            x = dataset.x
            if input_dropout > 0:
                x = F.dropout(x, p=input_dropout, training=True)
            logits = profiled_call("FWD", model, x, **dataset.runtime_context())
            supervised = int(dataset.train_mask.sum().item())
            loss = _loss(
                profiled_call("LOSS", F.cross_entropy, logits[dataset.train_mask], dataset.labels[dataset.train_mask]),
                epoch,
                None,
            )
            profiled_call("BACKWARD", loss.backward)
            profiled_call("UPDATE", optimizer.step)
            _after_step(supervised)
            if scheduler is not None:
                scheduler.step()
            completed_epochs = epoch + 1
            _epoch_callback()
            profile_epoch()
    require_finite_module_state(
        model,
        detail={
            "location": "train_standalone_pre_eval",
            "phase": "search",
            "completed_batches": completed_batches,
            "seed_exposures": seed_exposures,
            "completed_epochs": completed_epochs,
            "elapsed_seconds": time.perf_counter() - train_started,
        },
    )
    if schedule is not None and last_evaluated_epoch == completed_epochs and (last_evaluation is not None):
        return last_evaluation
    return _checked_eval()


def train_proxy_frozen(
    model: Any,
    dataset: Any,
    prefix_node_ids: Sequence[str],
    warm_state: WarmState,
    *,
    num_epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int | None = None,
    fan_out: Sequence[int] | None = None,
    seed: int = 0,
    device: str = "cpu",
) -> float:
    warm_state.apply_to(model)
    warm_state.freeze_prefix(model, prefix_node_ids)
    trainable = [param for param in model.parameters() if param.requires_grad]
    dev = torch.device(device)
    optimizer = torch.optim.Adam(trainable, lr=lr, weight_decay=weight_decay)
    if batch_size is not None and fan_out is not None:
        loader = _create_neighbor_loader(dataset, batch_size=batch_size, fan_out=fan_out, seed=seed)
        for _epoch in range(num_epochs):
            model.train()
            for batch in loader:
                n_id = batch.n_id.to(dev)
                edge_index = batch.edge_index.to(dev)
                seed_count = int(batch.batch_size)
                x = dataset.x[n_id]
                labels = dataset.labels[n_id[:seed_count]]
                optimizer.zero_grad()
                logits = model(x, edge_index=edge_index)
                loss = F.cross_entropy(logits[:seed_count], labels)
                loss.backward()
                optimizer.step()
    else:
        for _epoch in range(num_epochs):
            model.train()
            optimizer.zero_grad()
            logits = model(dataset.x, **dataset.runtime_context())
            loss = F.cross_entropy(logits[dataset.train_mask], dataset.labels[dataset.train_mask])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        logits = model(dataset.x, **dataset.runtime_context())
        return accuracy(logits[dataset.val_mask], dataset.labels[dataset.val_mask])


def train_grouped(
    models: Sequence[Any],
    dataset: Any,
    *,
    num_epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int | None = None,
    fan_out: Sequence[int] | None = None,
    seed: int = 0,
    device: str = "cpu",
    evaluation_roles: str = "val_and_test",
    eval_device: str | None = None,
    eval_streaming: Any = None,
) -> tuple[list[float], list[float | None]]:
    if evaluation_roles not in ("val_and_test", "val_only"):
        raise ValueError(f"evaluation_roles must be 'val_and_test' or 'val_only', got {evaluation_roles!r}")
    from swiftgnas.execution.eval_streaming import prepare_training_streaming

    streaming_kwargs = prepare_training_streaming(eval_streaming, eval_device, models)
    if eval_device is not None and evaluation_roles != "val_only":
        raise ValueError(
            f"train_grouped eval_device is only supported with evaluation_roles='val_only' (got {evaluation_roles!r}); the val_and_test cross-device path is reserved for the retained-champion endpoint"
        )
    optimizers = [torch.optim.Adam(m.parameters(), lr=lr, weight_decay=weight_decay) for m in models]
    if batch_size is not None and fan_out is not None:
        loader = _create_neighbor_loader(dataset, batch_size=batch_size, fan_out=fan_out, seed=seed)
        dev = torch.device(device)
        for _epoch in range(num_epochs):
            for m in models:
                m.train()
            for batch in loader:
                n_id = batch.n_id.to(dev)
                edge_index = batch.edge_index.to(dev)
                seed_count = int(batch.batch_size)
                x = dataset.x[n_id]
                labels = dataset.labels[n_id[:seed_count]]
                ctx = {"edge_index": edge_index}
                for opt in optimizers:
                    opt.zero_grad()
                losses = []
                for m in models:
                    logits = m(x, **ctx)
                    losses.append(F.cross_entropy(logits[:seed_count], labels))
                total = torch.stack(losses).sum()
                total.backward()
                for opt in optimizers:
                    opt.step()
    else:
        for _epoch in range(num_epochs):
            for opt in optimizers:
                opt.zero_grad()
            losses = []
            for m in models:
                m.train()
                logits = m(dataset.x, **dataset.runtime_context())
                losses.append(F.cross_entropy(logits[dataset.train_mask], dataset.labels[dataset.train_mask]))
            total = torch.stack(losses).sum()
            total.backward()
            for opt in optimizers:
                opt.step()
    if eval_device is not None:
        results = [
            _eval_val_test(m, dataset, evaluation_roles="val_only", eval_device=eval_device, **streaming_kwargs)[0]
            for m in models
        ]
        return (results, [None for _ in models])
    results = []
    test_results = []
    for m in models:
        m.eval()
        with torch.no_grad():
            logits = m(dataset.x, **dataset.runtime_context())
            results.append(accuracy(logits[dataset.val_mask], dataset.labels[dataset.val_mask]))
            if evaluation_roles == "val_only":
                test_results.append(None)
            else:
                test_results.append(accuracy(logits[dataset.test_mask], dataset.labels[dataset.test_mask]))
    return (results, test_results)


def _freeze_prefix_with_merge(model: Any, prefix_node_ids: Sequence[str]) -> None:
    executor = model.executor
    for node_id in prefix_node_ids:
        if node_id in executor.node_ops:
            for param in executor.node_ops[node_id].parameters():
                param.requires_grad_(False)
        if node_id in executor.merge_ops:
            for param in executor.merge_ops[node_id].parameters():
                param.requires_grad_(False)


class PrefixOnceContractError(ValueError):
    pass


def _assert_prefix_once_contract(models: Sequence[Any], prefix_node_ids: Sequence[str]) -> None:
    if not models:
        return
    reference_ids = set(models[0].prefix_node_ids)
    expected = set(prefix_node_ids)
    if reference_ids != expected:
        raise PrefixOnceContractError(
            f"prefix_node_ids mismatch: model has {sorted(reference_ids)!r}, caller passed {sorted(expected)!r}"
        )
    for i, model in enumerate(models):
        if set(model.prefix_node_ids) != reference_ids:
            raise PrefixOnceContractError(
                f"model {i} prefix_node_ids {sorted(model.prefix_node_ids)!r} differs from reference {sorted(reference_ids)!r}"
            )

    def _state_for(model: Any, nid: str) -> dict[str, torch.Tensor]:
        ex = model.executor
        state: dict[str, torch.Tensor] = {}
        if nid in ex.node_ops:
            state.update(copy.deepcopy(ex.node_ops[nid].state_dict()))
        if nid in ex.merge_ops:
            for key, value in ex.merge_ops[nid].state_dict().items():
                state[f"merge.{key}"] = copy.deepcopy(value)
        return state

    for nid in prefix_node_ids:
        ex0 = models[0].executor
        ref_op_name = ex0.node_ops[nid].spec.op_name if nid in ex0.node_ops else None
        for i, model in enumerate(models[1:], start=1):
            ex = model.executor
            cur_op_name = ex.node_ops[nid].spec.op_name if nid in ex.node_ops else None
            if ref_op_name == cur_op_name == "dropout":
                if ex0.node_ops[nid].spec.params != ex.node_ops[nid].spec.params:
                    raise PrefixOnceContractError(f"prefix dropout params mismatch at model {i} node {nid!r}")
            if ref_op_name != cur_op_name:
                raise PrefixOnceContractError(
                    f"prefix node {nid!r} op_name mismatch: model 0 has {ref_op_name!r}, model {i} has {cur_op_name!r}"
                )
        reference_state = _state_for(models[0], nid)
        if not reference_state:
            continue
        for i, model in enumerate(models[1:], start=1):
            cur_state = _state_for(model, nid)
            extra_keys = set(cur_state) - set(reference_state)
            if extra_keys:
                raise PrefixOnceContractError(
                    f"prefix node {nid!r} has extra keys {sorted(extra_keys)!r} in model {i} absent from reference"
                )
            for key, ref_value in reference_state.items():
                if key not in cur_state:
                    raise PrefixOnceContractError(f"prefix node {nid!r} missing key {key!r} in model {i}")
                if not torch.equal(ref_value, cur_state[key]):
                    raise PrefixOnceContractError(f"prefix weight mismatch at model {i} node {nid!r} key {key!r}")
    for i, model in enumerate(models):
        ex = model.executor
        for nid in prefix_node_ids:
            for store_name, store in (("node_ops", ex.node_ops), ("merge_ops", ex.merge_ops)):
                if nid not in store:
                    continue
                for module in store[nid].modules():
                    if isinstance(module, FeatureDropout) and module.p > 0 and (not module.prefix_frozen):
                        raise PrefixOnceContractError(
                            f"model {i} prefix dropout {nid!r} is not frozen; use WarmState.freeze_prefix"
                        )
                for param in store[nid].parameters():
                    if param.requires_grad:
                        raise PrefixOnceContractError(
                            f"model {i} prefix {store_name}[{nid!r}] has requires_grad=True; freeze prefix (including merge_ops) before entering co-execution"
                        )


def train_proxy_frozen_coexec(
    models: Sequence[Any],
    dataset: Any,
    prefix_node_ids: Sequence[str],
    warm_state: WarmState,
    *,
    num_epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int | None = None,
    fan_out: Sequence[int] | None = None,
    seed: int = 0,
    device: str = "cpu",
) -> list[float]:
    for model in models:
        warm_state.apply_to(model)
        warm_state.freeze_prefix(model, prefix_node_ids)
        _freeze_prefix_with_merge(model, prefix_node_ids)
    _assert_prefix_once_contract(models, prefix_node_ids)
    optimizers = [
        torch.optim.Adam(
            [param for param in model.parameters() if param.requires_grad], lr=lr, weight_decay=weight_decay
        )
        for model in models
    ]
    dev = torch.device(device)
    if batch_size is not None and fan_out is not None:
        loader = _create_neighbor_loader(dataset, batch_size=batch_size, fan_out=fan_out, seed=seed)
        for _epoch in range(num_epochs):
            for model in models:
                model.train()
            for batch in loader:
                n_id = batch.n_id.to(dev)
                edge_index = batch.edge_index.to(dev)
                seed_count = int(batch.batch_size)
                x = dataset.x[n_id]
                labels = dataset.labels[n_id[:seed_count]]
                ctx = {"edge_index": edge_index}
                for opt in optimizers:
                    opt.zero_grad()
                prefix_acts = models[0].forward_prefix(x, **ctx)
                losses = []
                for model in models:
                    logits = model.forward_suffix(prefix_acts, **ctx)
                    losses.append(F.cross_entropy(logits[:seed_count], labels))
                total = torch.stack(losses).sum()
                total.backward()
                for opt in optimizers:
                    opt.step()
    else:
        models[0].train()
        with torch.no_grad():
            prefix_acts = models[0].forward_prefix(dataset.x, **dataset.runtime_context())
        for _epoch in range(num_epochs):
            for model in models:
                model.train()
            for opt in optimizers:
                opt.zero_grad()
            losses = []
            for model in models:
                logits = model.forward_suffix(prefix_acts, **dataset.runtime_context())
                losses.append(F.cross_entropy(logits[dataset.train_mask], dataset.labels[dataset.train_mask]))
            total = torch.stack(losses).sum()
            total.backward()
            for opt in optimizers:
                opt.step()
    results: list[float] = []
    for model in models:
        model.eval()
        with torch.no_grad():
            logits = model(dataset.x, **dataset.runtime_context())
            results.append(accuracy(logits[dataset.val_mask], dataset.labels[dataset.val_mask]))
    return results
