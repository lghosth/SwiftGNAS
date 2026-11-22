from __future__ import annotations
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from swiftgnas.execution.runtime.executor import DAGRuntimeModel


@dataclass(frozen=True, slots=True)
class WarmState:
    state_dicts: Mapping[str, OrderedDict[str, Any]]

    @classmethod
    def from_model(cls, model: DAGRuntimeModel, prefix_node_ids: Sequence[str]) -> WarmState:
        node_ops = model.executor.node_ops
        snapshot: dict[str, OrderedDict[str, Any]] = {}
        for node_id in prefix_node_ids:
            source_sd = node_ops[node_id].state_dict()
            snapshot[node_id] = OrderedDict(((key, tensor.detach().cpu().clone()) for key, tensor in source_sd.items()))
        return cls(state_dicts=snapshot)

    @classmethod
    def from_model_strict(cls, model: DAGRuntimeModel, prefix_node_ids: Sequence[str]) -> WarmState:
        snapshot: dict[str, OrderedDict[str, Any]] = {}
        executor = model.executor
        for node_id in prefix_node_ids:
            if node_id not in executor.node_ops:
                raise ValueError(f"strict WarmState source is missing node op {node_id!r}")
            snapshot[node_id] = OrderedDict(
                (
                    (key, tensor.detach().cpu().clone())
                    for key, tensor in executor.node_ops[node_id].state_dict().items()
                )
            )
            if hasattr(executor, "merge_ops") and node_id in executor.merge_ops:
                snapshot[f"merge.{node_id}"] = OrderedDict(
                    (
                        (key, tensor.detach().cpu().clone())
                        for key, tensor in executor.merge_ops[node_id].state_dict().items()
                    )
                )
        return cls(state_dicts=snapshot)

    def apply_to(self, model: DAGRuntimeModel) -> None:
        node_ops = model.executor.node_ops
        skipped = 0
        for node_id, stored_sd in self.state_dicts.items():
            if node_id not in node_ops:
                continue
            target = node_ops[node_id]
            device = _module_device(target)
            moved = OrderedDict(
                ((key, tensor.to(device) if device is not None else tensor) for key, tensor in stored_sd.items())
            )
            try:
                target.load_state_dict(moved)
            except RuntimeError:
                skipped += 1
        if skipped:
            import warnings

            warnings.warn(
                f"WarmState.apply_to: {skipped}/{len(self.state_dicts)} prefix nodes skipped due to shape mismatch (expected when warm_state comes from a different prefix group).",
                stacklevel=2,
            )

    def freeze_prefix(self, model: DAGRuntimeModel, prefix_node_ids: Sequence[str]) -> None:
        from swiftgnas.execution.runtime.regularization import freeze_feature_dropout

        node_ops = model.executor.node_ops
        for node_id in prefix_node_ids:
            for param in node_ops[node_id].parameters():
                param.requires_grad_(False)
            freeze_feature_dropout(node_ops[node_id])

    def apply_to_strict(self, model: DAGRuntimeModel) -> None:
        targets = self._strict_targets(model)
        prepared: list[tuple[Any, OrderedDict[str, Any]]] = []
        backups: list[tuple[Any, OrderedDict[str, Any]]] = []
        for key, stored_sd in self.state_dicts.items():
            target = targets[key]
            current = target.state_dict()
            if tuple(current) != tuple(stored_sd):
                raise ValueError(f"strict WarmState keys mismatch for {key!r}")
            device = _module_device(target)
            moved: OrderedDict[str, Any] = OrderedDict()
            for name, current_value in current.items():
                stored_value = stored_sd[name]
                if tuple(current_value.shape) != tuple(stored_value.shape) or current_value.dtype != stored_value.dtype:
                    raise ValueError(f"strict WarmState shape/dtype mismatch for {key!r}.{name}")
                moved[name] = stored_value.to(device) if device is not None else stored_value
            prepared.append((target, moved))
            backups.append((target, OrderedDict(((name, value.detach().clone()) for name, value in current.items()))))
        try:
            for target, state_dict in prepared:
                target.load_state_dict(state_dict, strict=True)
        except Exception:
            for target, state_dict in backups:
                target.load_state_dict(state_dict, strict=True)
            raise

    def freeze_prefix_strict(self, model: DAGRuntimeModel) -> None:
        from swiftgnas.execution.runtime.regularization import freeze_feature_dropout

        targets = self._strict_targets(model)
        for target in targets.values():
            for parameter in target.parameters():
                parameter.requires_grad_(False)
            freeze_feature_dropout(target)

    def _strict_targets(self, model: DAGRuntimeModel) -> dict[str, Any]:
        executor = model.executor
        targets: dict[str, Any] = {}
        for key in self.state_dicts:
            if key.startswith("merge."):
                node_id = key.removeprefix("merge.")
                if not hasattr(executor, "merge_ops") or node_id not in executor.merge_ops:
                    raise ValueError(f"strict WarmState missing merge op {node_id!r}")
                targets[key] = executor.merge_ops[node_id]
            else:
                if key not in executor.node_ops:
                    raise ValueError(f"strict WarmState missing node op {key!r}")
                targets[key] = executor.node_ops[key]
        return targets


def _module_device(module: Any) -> Any:
    try:
        return next(module.parameters()).device
    except StopIteration:
        return None
