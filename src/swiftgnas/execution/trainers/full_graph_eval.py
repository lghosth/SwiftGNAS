from __future__ import annotations
import weakref
from dataclasses import dataclass
from typing import Any

try:
    import torch
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError("full_graph_eval requires torch") from exc
from swiftgnas.execution.numerical_failure import require_finite_logits


def _accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    if labels.numel() == 0:
        return 0.0
    require_finite_logits(logits, detail={"location": "full_graph_eval_argmax"})
    predictions = logits.argmax(dim=-1)
    return float((predictions == labels).float().mean().detach().cpu())


@dataclass(frozen=True, slots=True)
class ValOnlyEvalView:
    x: torch.Tensor
    edge_index: torch.Tensor
    val_mask: torch.Tensor
    labels: torch.Tensor

    def runtime_context(self) -> dict[str, torch.Tensor]:
        return {"edge_index": self.edge_index}


_VIEW_CACHE: dict[int, ValOnlyEvalView] = {}
_VIEW_OWNERS: dict[int, weakref.ReferenceType[Any]] = {}


def build_val_only_eval_view(dataset: Any, *, device: torch.device | str | None = None) -> ValOnlyEvalView:
    target = torch.device("cpu") if device is None else torch.device(device)
    if target.type == "cpu":
        key = id(dataset)
        cached = _VIEW_CACHE.get(key)
        owner = _VIEW_OWNERS.get(key)
        if cached is not None and owner is not None and (owner() is dataset):
            return cached
        view = ValOnlyEvalView(
            x=dataset.x.detach().cpu(),
            edge_index=dataset.edge_index.detach().cpu().long(),
            val_mask=dataset.val_mask.detach().cpu(),
            labels=dataset.labels.detach().cpu(),
        )

        def evict(owner_ref: weakref.ReferenceType[Any]) -> None:
            if _VIEW_OWNERS.get(key) is owner_ref:
                _VIEW_CACHE.pop(key, None)
                _VIEW_OWNERS.pop(key, None)

        try:
            owner_ref = weakref.ref(dataset, evict)
        except TypeError:
            _VIEW_CACHE.pop(key, None)
            _VIEW_OWNERS.pop(key, None)
            return view
        _VIEW_CACHE[key] = view
        _VIEW_OWNERS[key] = owner_ref
        return view
    tensors = {"x": dataset.x, "edge_index": dataset.edge_index, "val_mask": dataset.val_mask, "labels": dataset.labels}
    for name, tensor in tensors.items():
        if tensor.device != target:
            raise ValueError(
                f"GPU-direct val-only eval requires {name} on {str(target)!r}, but it resides on {str(tensor.device)!r}"
            )
    return ValOnlyEvalView(
        x=dataset.x.detach(),
        edge_index=dataset.edge_index.detach().long(),
        val_mask=dataset.val_mask.detach(),
        labels=dataset.labels.detach(),
    )


def resolve_val_only_target(eval_device: str | None, *, model: Any, dataset: Any) -> torch.device:
    return resolve_eval_target_device(
        eval_device, model_device=model_owner_device(model), input_device=getattr(dataset.x, "device", None)
    )


def clear_eval_view_cache() -> None:
    _VIEW_CACHE.clear()
    _VIEW_OWNERS.clear()


def model_owner_device(model: Any) -> torch.device:
    for param in getattr(model, "parameters", lambda: ())():
        return param.device
    for buffer in getattr(model, "buffers", lambda: ())():
        return buffer.device
    raise ValueError("cannot determine model owner device: model has no parameters or buffers")


def resolve_eval_target_device(
    eval_device: str | torch.device | None, *, model_device: torch.device, input_device: torch.device | None = None
) -> torch.device:
    if eval_device is None:
        return model_device
    if isinstance(eval_device, torch.device):
        target = eval_device
    else:
        if not isinstance(eval_device, str) or not eval_device.strip():
            raise ValueError("eval_device must be None or a non-empty device string")
        if eval_device.strip().lower() == "auto":
            raise ValueError("eval_device must be a concrete device, not 'auto'")
        try:
            target = torch.device(eval_device)
        except RuntimeError as exc:
            raise ValueError(f"eval_device {eval_device!r} is not a valid torch device") from exc
    if target.type not in ("cpu", "cuda"):
        raise ValueError(f"eval_device must be cpu or cuda, got {target!s}")
    if target.type == "cuda":
        alias = (
            isinstance(eval_device, torch.device)
            and eval_device.index is None
            or (isinstance(eval_device, str) and eval_device == "cuda")
        )
        if alias:
            if model_device.type != "cuda":
                raise ValueError(
                    f"eval_device='cuda' resolves to the model's actual CUDA device, but the model is not on CUDA (model device {str(model_device)!r}); CPU-side eval must request 'cpu' explicitly"
                )
            return model_device
        if target != model_device:
            raise ValueError(
                f"explicit eval_device {str(target)!r} differs from the model's device {str(model_device)!r}; explicit CUDA eval is a same-device assertion and is never silently remapped"
            )
        if input_device is not None and input_device != target:
            raise ValueError(
                f"explicit eval_device {str(target)!r} requires the dataset tensors to reside on it, but the inputs are on {str(input_device)!r}"
            )
    return target


def _clear_runtime_fused_cache(model: torch.nn.Module) -> None:
    for module in model.modules():
        if hasattr(module, "_fused_sparse_cache_key"):
            try:
                object.__setattr__(module, "_fused_sparse_cache_key", None)
                object.__setattr__(module, "_fused_sparse_adj_t", None)
            except (AttributeError, TypeError):
                pass


def full_graph_eval(
    model: torch.nn.Module, view: ValOnlyEvalView, *, eval_device: str | torch.device | None, streaming: Any = None
) -> float:
    orig = next(model.parameters()).device
    if eval_device is None:
        target = orig
    elif isinstance(eval_device, torch.device):
        target = eval_device
    else:
        target = resolve_eval_target_device(eval_device, model_device=orig, input_device=view.x.device)
    if streaming is not None:
        from .streaming_dag_eval import validate_streaming_request

        validate_streaming_request(model, target, streaming)
    moved = False
    try:
        if target != orig:
            model.to(target)
            moved = True
        model.eval()
        _assert_view_co_resident(model, view, target)
        with torch.no_grad():
            if streaming is None:
                logits = model(view.x, **view.runtime_context())
            else:
                from .streaming_dag_eval import streaming_dag_logits

                logits = streaming_dag_logits(model, view.x, view.runtime_context(), streaming)
            return _accuracy(logits[view.val_mask], view.labels[view.val_mask])
    finally:
        if moved:
            model.to(orig)
            _clear_runtime_fused_cache(model)


def _assert_view_co_resident(model: torch.nn.Module, view: ValOnlyEvalView, target: torch.device) -> None:
    off = [name for name, param in model.named_parameters() if param.device != target]
    off += [name for name, buffer in model.named_buffers() if buffer.device != target]
    if off:
        raise ValueError(f"eval device check failed: model parameters/buffers {off[:4]} are not on {str(target)!r}")
    for name, tensor in (
        ("x", view.x),
        ("edge_index", view.edge_index),
        ("val_mask", view.val_mask),
        ("labels", view.labels),
    ):
        if tensor.device != target:
            raise ValueError(
                f"eval device check failed: view tensor {name!r} is on {str(tensor.device)!r}, expected {str(target)!r}"
            )


def endpoint_val_and_test_eval(
    model: torch.nn.Module, dataset: Any, *, eval_device: str | None, streaming: Any = None
) -> tuple[float, float]:
    owner = model_owner_device(model)
    target = resolve_eval_target_device(
        eval_device, model_device=owner, input_device=getattr(dataset.x, "device", None)
    )
    if streaming is not None:
        from .streaming_dag_eval import validate_streaming_request

        validate_streaming_request(model, target, streaming)
    from swiftgnas.execution.trainers.eval_timing import record_eval_observation

    record_eval_observation(requested=eval_device, actual=str(target))
    moved = target != owner
    endpoint_dataset = dataset.to(target) if moved and hasattr(dataset, "to") else dataset
    try:
        if moved:
            model.to(target)
        model.eval()
        with torch.no_grad():
            if streaming is None:
                logits = model(endpoint_dataset.x, **endpoint_dataset.runtime_context())
            else:
                from .streaming_dag_eval import streaming_dag_logits

                logits = streaming_dag_logits(model, endpoint_dataset.x, endpoint_dataset.runtime_context(), streaming)
            val_acc = _accuracy(logits[endpoint_dataset.val_mask], endpoint_dataset.labels[endpoint_dataset.val_mask])
            test_acc = _accuracy(
                logits[endpoint_dataset.test_mask], endpoint_dataset.labels[endpoint_dataset.test_mask]
            )
        return (val_acc, test_acc)
    finally:
        if moved:
            model.to(owner)
            _clear_runtime_fused_cache(model)
