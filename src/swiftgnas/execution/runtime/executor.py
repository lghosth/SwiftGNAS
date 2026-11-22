from __future__ import annotations
from collections.abc import Mapping, Sequence

try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "swiftgnas.execution.runtime requires torch. Install the runtime environment before using it."
    ) from exc
from swiftgnas.execution.runtime.domains import get_runtime_domain
from swiftgnas.execution.runtime.layer_trim import (
    LAYER_TRIM_KEY,
    frozen_boundary_nodes,
    trim_plan,
    trimmed_message_passing,
)
from swiftgnas.execution.runtime.node_op import NodeRuntimeSpec, RuntimeNodeOp
from swiftgnas.execution.runtime.shape import Shape, normalize_shape
from swiftgnas.ir.dag import ResolvedDag, ResolvedDagNode
from swiftgnas.ir.registry import RegistryData


class DAGExecutor(nn.Module):
    def __init__(
        self,
        resolved_dag: ResolvedDag,
        registry: RegistryData,
        input_shape: Shape,
        *,
        prefix_node_ids: Sequence[str] | None = None,
    ):
        super().__init__()
        from swiftgnas.ir.dag.regularization import validate_resolved_regularization

        validate_resolved_regularization(resolved_dag, registry)
        self.domain_runtime = get_runtime_domain(resolved_dag.domain)
        self.domain_runtime.validate_registry(registry)
        self.resolved_dag = resolved_dag
        self.registry = registry
        self.input_shape = normalize_shape(input_shape)
        self.node_ops = nn.ModuleDict()
        self.merge_ops = nn.ModuleDict()
        self.node_shapes: dict[str, Shape] = {}
        self.exec_order = list(resolved_dag.template.topological_order())
        self.resolved_nodes = {node.id: node for node in resolved_dag.nodes}
        input_name = resolved_dag.template.input_node
        output_name = resolved_dag.template.output_node
        if not input_name:
            raise ValueError("resolved DAG is missing input_node")
        if not output_name:
            raise ValueError("resolved DAG is missing output_node")
        self.input_name = input_name
        self.output_name = output_name
        self.node_shapes[input_name] = self.input_shape
        self._build_nodes()
        self.output_shape = self.node_shapes[output_name]
        self._build_halo_slots()
        self.prefix_node_ids: tuple[str, ...] = self._resolve_prefix_node_ids(prefix_node_ids)

    def _resolve_prefix_node_ids(self, prefix_node_ids: Sequence[str] | None) -> tuple[str, ...]:
        if prefix_node_ids is None:
            return ()
        ordered = [node_id for node_id in self.exec_order if node_id in set(prefix_node_ids)]
        unknown = set(prefix_node_ids) - set(self.exec_order)
        if unknown:
            raise ValueError(f"prefix_node_ids contains unknown node(s): {sorted(unknown)}")
        if self.input_name not in ordered and self.input_name in prefix_node_ids:
            ordered = [self.input_name, *ordered]
        return tuple(ordered)

    @property
    def domain(self) -> str:
        return self.domain_runtime.name

    @property
    def node_dims(self) -> dict[str, int]:
        return {node_id: self.domain_runtime.representative_dim(shape) for node_id, shape in self.node_shapes.items()}

    @property
    def output_dim(self) -> int:
        return self.domain_runtime.representative_dim(self.output_shape)

    def forward(self, x, **runtime_context):
        output, _ = self._execute(x, **runtime_context)
        return output

    def forward_with_cache(self, x, **runtime_context):
        return self._execute(x, **runtime_context)

    def halo_slot_names(self) -> tuple[str, ...]:
        self._require_gnn_halo_support()
        return self._halo_slot_names

    def halo_slot_shapes(self) -> Mapping[str, Shape]:
        self._require_gnn_halo_support()
        return dict(self._halo_slot_shapes)

    def extract_halo_embeddings(self, x, *, row_ids=None, **runtime_context) -> dict[str, torch.Tensor]:
        self._require_gnn_halo_support()
        _, cache = self.forward_with_cache(x, **runtime_context)
        if row_ids is not None:
            self._validate_row_ids(row_ids, x.shape[0], "row_ids")
        result = {}
        for slot_name, node_id in self._halo_slot_node_map().items():
            value = cache[node_id]
            selected = value if row_ids is None else value[row_ids.to(device=value.device)]
            result[slot_name] = selected.detach().clone()
        return result

    def forward_with_halo(
        self, x, *, halo_embeddings: Mapping[str, torch.Tensor] | None = None, halo_row_ids=None, **runtime_context
    ):
        self._require_gnn_halo_support()
        if halo_embeddings is None:
            halo_embeddings = {}
        self._validate_halo_embedding_keys(halo_embeddings)
        output, _ = self._execute(x, halo_embeddings=halo_embeddings, halo_row_ids=halo_row_ids, **runtime_context)
        return output

    def _execute(
        self, x, *, halo_embeddings: Mapping[str, torch.Tensor] | None = None, halo_row_ids=None, **runtime_context
    ):
        halo_embeddings = halo_embeddings or {}
        self._validate_halo_embedding_keys(halo_embeddings)
        cache = {self.input_name: x}
        self._run_dag_loop(cache, halo_embeddings=halo_embeddings, halo_row_ids=halo_row_ids, **runtime_context)
        return (cache[self.output_name], cache)

    def _run_dag_loop(
        self,
        cache: dict[str, torch.Tensor],
        *,
        compute_only: set[str] | None = None,
        halo_embeddings: Mapping[str, torch.Tensor] | None = None,
        halo_row_ids=None,
        **runtime_context,
    ) -> None:
        halo_embeddings = halo_embeddings or {}
        trim = runtime_context.pop(LAYER_TRIM_KEY, None)
        plan = None if trim is None or halo_embeddings else self._layer_trim_plan()
        if plan is not None and len(plan) > trim.hops:
            plan = None
        boundary = self._frozen_boundary_nodes(plan) if plan is not None and trim.shared_aggregation else ()
        for node_id in self.exec_order:
            if node_id == self.input_name:
                continue
            if node_id in cache:
                continue
            if compute_only is not None and node_id not in compute_only:
                continue
            input_ids = self.resolved_dag.template.predecessors(node_id)
            missing = [input_id for input_id in input_ids if input_id not in cache]
            if missing:
                raise ValueError(
                    f"node {node_id!r} has unresolved predecessor(s): {missing}; cache has {sorted(cache)}"
                )
            inputs = [cache[input_id] for input_id in input_ids]
            if node_id in self.merge_ops:
                merged = self.merge_ops[node_id](inputs)
            elif len(inputs) == 1:
                merged = inputs[0]
            else:
                raise ValueError(f"node {node_id} has no runtime inputs")
            if plan is not None and node_id not in self.prefix_node_ids:
                ordinal = plan.get(node_id)
                if ordinal is not None:
                    cache[node_id] = trimmed_message_passing(
                        self.node_ops[node_id], merged, trim, len(plan) - ordinal, frozen_boundary=node_id in boundary
                    )
                    continue
            node_output = self.node_ops[node_id](merged, **runtime_context)
            slot_name = self._node_id_to_halo_slot.get(node_id)
            if slot_name is not None and halo_embeddings:
                node_output = self._inject_halo(
                    node_id=node_id,
                    slot_name=slot_name,
                    node_output=node_output,
                    halo_embedding=halo_embeddings.get(slot_name),
                    halo_row_ids=halo_row_ids,
                )
            cache[node_id] = node_output

    def _layer_trim_plan(self) -> dict[str, int] | None:
        if "_layer_trim_plan_cache" not in self.__dict__:
            self.__dict__["_layer_trim_plan_cache"] = trim_plan(self)
        return self.__dict__["_layer_trim_plan_cache"]

    def _frozen_boundary_nodes(self, plan: Mapping[str, int]) -> frozenset[str]:
        if "_frozen_boundary_cache" not in self.__dict__:
            self.__dict__["_frozen_boundary_cache"] = frozen_boundary_nodes(self, plan)
        return self.__dict__["_frozen_boundary_cache"]

    def forward_prefix(
        self, x, *, halo_embeddings: Mapping[str, torch.Tensor] | None = None, halo_row_ids=None, **runtime_context
    ) -> dict[str, torch.Tensor]:
        if not self.prefix_node_ids:
            raise ValueError("forward_prefix requires prefix_node_ids to be configured on the executor")
        halo_embeddings = halo_embeddings or {}
        self._validate_halo_embedding_keys(halo_embeddings)
        cache = {self.input_name: x}
        self._run_dag_loop(
            cache,
            compute_only=set(self.prefix_node_ids),
            halo_embeddings=halo_embeddings,
            halo_row_ids=halo_row_ids,
            **runtime_context,
        )
        return cache

    def forward_suffix(
        self,
        prefix_activations: Mapping[str, torch.Tensor],
        *,
        halo_embeddings: Mapping[str, torch.Tensor] | None = None,
        halo_row_ids=None,
        **runtime_context,
    ) -> torch.Tensor:
        if not self.prefix_node_ids:
            raise ValueError("forward_suffix requires prefix_node_ids to be configured on the executor")
        halo_embeddings = halo_embeddings or {}
        self._validate_halo_embedding_keys(halo_embeddings)
        cache = dict(prefix_activations)
        if self.input_name not in cache:
            raise ValueError(f"prefix_activations is missing the input node {self.input_name!r}")
        missing_prefix = [node_id for node_id in self.prefix_node_ids if node_id not in cache]
        if missing_prefix:
            raise ValueError(f"prefix_activations is missing prefix node(s): {missing_prefix}")
        self._run_dag_loop(
            cache, compute_only=None, halo_embeddings=halo_embeddings, halo_row_ids=halo_row_ids, **runtime_context
        )
        return cache[self.output_name]

    def _build_nodes(self) -> None:
        for node_id in self.exec_order:
            if node_id == self.input_name:
                continue
            resolved_node = self.resolved_nodes[node_id]
            input_shapes = [self.node_shapes[input_id] for input_id in self.resolved_dag.template.predecessors(node_id)]
            input_shape = self._build_merge(node_id, resolved_node, input_shapes)
            output_shape = self.domain_runtime.infer_output_shape(
                resolved_node.op_name, resolved_node.params, input_shape, self.registry
            )
            self.node_ops[node_id] = RuntimeNodeOp(
                NodeRuntimeSpec(id=node_id, op_name=resolved_node.op_name, params=resolved_node.params),
                domain=self.domain,
                input_shape=input_shape,
                output_shape=output_shape,
                registry=self.registry,
            )
            self.node_shapes[node_id] = output_shape

    def _build_merge(self, node_id: str, resolved_node: ResolvedDagNode, input_shapes: list[Shape]) -> Shape:
        if len(input_shapes) > 1:
            merge_type = resolved_node.merge or "sum"
            merge, shape = self.domain_runtime.build_merge(merge_type, input_shapes)
            self.merge_ops[node_id] = merge
            return shape
        if len(input_shapes) == 1:
            return input_shapes[0]
        return self.input_shape

    def _build_halo_slots(self) -> None:
        slot_names = []
        slot_node_ids = {}
        slot_shapes = {}
        node_id_to_slot = {}
        if self.domain == "gnn":
            for node_id in self.exec_order:
                if node_id in {self.input_name, self.output_name}:
                    continue
                if node_id in self.merge_ops:
                    continue
                node_op = self.node_ops[node_id] if node_id in self.node_ops else None
                if node_op is None or "edge_index" not in node_op.runtime_inputs:
                    continue
                slot_name = f"node:{node_id}:output"
                slot_names.append(slot_name)
                slot_node_ids[slot_name] = node_id
                slot_shapes[slot_name] = self.node_shapes[node_id]
                node_id_to_slot[node_id] = slot_name
        self._halo_slot_names = tuple(slot_names)
        self._halo_slot_node_ids = slot_node_ids
        self._halo_slot_shapes = slot_shapes
        self._node_id_to_halo_slot = node_id_to_slot

    def _halo_slot_node_map(self) -> Mapping[str, str]:
        self._require_gnn_halo_support()
        return dict(self._halo_slot_node_ids)

    def _require_gnn_halo_support(self) -> None:
        if self.domain != "gnn":
            raise ValueError("hidden-state halo runtime hooks are supported only for gnn domain")

    def _validate_halo_embedding_keys(self, halo_embeddings: Mapping[str, torch.Tensor]) -> None:
        unknown = set(halo_embeddings) - set(self._halo_slot_names)
        if unknown:
            raise ValueError(f"unknown halo slot(s): {sorted(unknown)}")

    def _inject_halo(
        self,
        *,
        node_id: str,
        slot_name: str,
        node_output: torch.Tensor,
        halo_embedding: torch.Tensor | None,
        halo_row_ids,
    ) -> torch.Tensor:
        if halo_embedding is None:
            raise ValueError(f"missing halo embedding for slot {slot_name} at node {node_id}")
        if halo_row_ids is None:
            raise ValueError(f"halo_row_ids is required for slot {slot_name} at node {node_id}")
        self._validate_row_ids(
            halo_row_ids, node_output.shape[0], f"halo_row_ids for slot {slot_name} at node {node_id}"
        )
        if halo_embedding.shape[0] != halo_row_ids.numel():
            raise ValueError(
                f"halo embedding shape mismatch for slot {slot_name} at node {node_id}: expected first dim {halo_row_ids.numel()}, actual {halo_embedding.shape[0]}"
            )
        expected_tail = tuple(node_output.shape[1:])
        actual_tail = tuple(halo_embedding.shape[1:])
        if actual_tail != expected_tail:
            raise ValueError(
                f"halo embedding shape mismatch for slot {slot_name} at node {node_id}: expected tail shape {expected_tail}, actual {actual_tail}"
            )
        patched = node_output.clone()
        index = halo_row_ids.to(device=node_output.device)
        patched[index] = halo_embedding.to(device=node_output.device, dtype=node_output.dtype)
        return patched

    @staticmethod
    def _validate_row_ids(row_ids, num_rows: int, field_name: str) -> None:
        if not torch.is_tensor(row_ids):
            raise ValueError(f"{field_name} must be a tensor")
        if row_ids.dim() != 1:
            raise ValueError(f"{field_name} must be a 1D tensor")
        if row_ids.dtype != torch.long:
            raise ValueError(f"{field_name} must be a torch.long tensor")
        if row_ids.numel() == 0:
            return
        if int(row_ids.min().item()) < 0 or int(row_ids.max().item()) >= num_rows:
            raise ValueError(
                f"{field_name} contains out-of-range row id: expected [0, {num_rows}), actual min={int(row_ids.min().item())}, max={int(row_ids.max().item())}"
            )


class DAGRuntimeModel(nn.Module):
    def __init__(
        self,
        resolved_dag: ResolvedDag,
        registry: RegistryData,
        input_shape: Shape,
        num_classes: int,
        *,
        prefix_node_ids: Sequence[str] | None = None,
    ):
        super().__init__()
        self.executor = DAGExecutor(resolved_dag, registry, input_shape, prefix_node_ids=prefix_node_ids)
        self.head = self.executor.domain_runtime.build_task_head(self.executor.output_shape, num_classes)

    @property
    def domain(self) -> str:
        return self.executor.domain

    @property
    def node_dims(self) -> Mapping[str, int]:
        return self.executor.node_dims

    @property
    def node_shapes(self) -> Mapping[str, Shape]:
        return self.executor.node_shapes

    @property
    def prefix_node_ids(self) -> tuple[str, ...]:
        return self.executor.prefix_node_ids

    def forward_with_cache(self, x, **runtime_context):
        embedding, cache = self.executor.forward_with_cache(x, **runtime_context)
        return (self.head(embedding), cache)

    def halo_slot_names(self) -> tuple[str, ...]:
        return self.executor.halo_slot_names()

    def halo_slot_shapes(self) -> Mapping[str, Shape]:
        return self.executor.halo_slot_shapes()

    def extract_halo_embeddings(self, x, *, row_ids=None, **runtime_context) -> dict[str, torch.Tensor]:
        return self.executor.extract_halo_embeddings(x, row_ids=row_ids, **runtime_context)

    def forward_with_halo(
        self, x, *, halo_embeddings: Mapping[str, torch.Tensor] | None = None, halo_row_ids=None, **runtime_context
    ):
        embedding = self.executor.forward_with_halo(
            x, halo_embeddings=halo_embeddings, halo_row_ids=halo_row_ids, **runtime_context
        )
        return self.head(embedding)

    def forward(self, x, **runtime_context):
        return self.head(self.executor(x, **runtime_context))

    def forward_prefix(
        self, x, *, halo_embeddings: Mapping[str, torch.Tensor] | None = None, halo_row_ids=None, **runtime_context
    ) -> dict[str, torch.Tensor]:
        return self.executor.forward_prefix(
            x, halo_embeddings=halo_embeddings, halo_row_ids=halo_row_ids, **runtime_context
        )

    def forward_suffix(
        self,
        prefix_activations: Mapping[str, torch.Tensor],
        *,
        halo_embeddings: Mapping[str, torch.Tensor] | None = None,
        halo_row_ids=None,
        **runtime_context,
    ) -> torch.Tensor:
        embedding = self.executor.forward_suffix(
            prefix_activations, halo_embeddings=halo_embeddings, halo_row_ids=halo_row_ids, **runtime_context
        )
        return self.head(embedding)
