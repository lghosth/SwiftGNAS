from __future__ import annotations
from dataclasses import asdict, dataclass
import torch
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from swiftgnas.execution.runtime.domains.gnn import ActivationModule
from swiftgnas.execution.runtime.executor import DAGExecutor, DAGRuntimeModel
from swiftgnas.execution.runtime.node_op import RuntimeNodeOp
from swiftgnas.execution.runtime.regularization import FeatureDropout
from swiftgnas.execution.runtime.static_chain import StaticChainModel
from swiftgnas.execution.runtime.task_head import NodeClassificationHead
from .streaming_gat_eval import _positive
from .streaming_graph_eval import _ACTIVATIONS, streaming_chain_eval


@dataclass(frozen=True, slots=True)
class StreamingEvalOptions:
    edge_chunk: int
    node_chunk: int
    feature_chunk: int

    def __post_init__(self):
        for key, value in asdict(self).items():
            _positive(value, key)


def dag_parts(model, *, require_eval=True):
    if type(model) not in (DAGRuntimeModel, StaticChainModel) or type(model.executor) is not DAGExecutor:
        raise ValueError("streaming requires reviewed DAGRuntimeModel/StaticChainModel")
    executor = model.executor
    template = executor.resolved_dag.template
    order = list(template.topological_order())
    if (
        executor.domain != "gnn"
        or len(order) != 7
        or order[0] != executor.input_name
        or (order[-1] != executor.output_name)
        or (order != list(executor.exec_order))
        or executor.merge_ops
        or (set(executor.node_ops) != set(order[1:]))
    ):
        raise ValueError("streaming requires the complete two-layer common-space chain")
    for index, node in enumerate(order):
        before = [] if index == 0 else [order[index - 1]]
        after = [] if index == len(order) - 1 else [order[index + 1]]
        if list(template.predecessors(node)) != before or list(template.successors(node)) != after:
            raise ValueError("streaming rejects branches, merges and disconnected nodes")
    wrappers = [executor.node_ops[node] for node in order[1:]]
    if any((type(w) is not RuntimeNodeOp or w.domain != "gnn" for w in wrappers)):
        raise ValueError("unknown runtime node wrapper")
    layers, activations = ([], [])
    for offset in (0, 3):
        conv, act, drop = wrappers[offset : offset + 3]
        expected = {"gcn": GCNConv, "gat": GATConv, "sage": SAGEConv}.get(conv.spec.op_name)
        if type(conv.op) is not expected or set(conv.runtime_inputs) != {"edge_index"}:
            raise ValueError("unsupported graph operator/runtime inputs")
        if (
            type(act.op) is not ActivationModule
            or act.runtime_inputs
            or act.spec.op_name != act.op.activation_type
            or (act.op.activation_type not in _ACTIVATIONS)
        ):
            raise ValueError("unsupported activation wrapper")
        params = act.op.params
        if (
            set(params) - {"alpha", "negative_slope"}
            or float(params.get("alpha", 1.0)) != 1.0
            or float(params.get("negative_slope", 0.01)) != 0.01
        ):
            raise ValueError("nondefault activation parameters not supported")
        if type(drop.op) is not FeatureDropout or drop.runtime_inputs or drop.spec.op_name != "dropout":
            raise ValueError("unsupported dropout wrapper")
        layers.append(conv.op)
        activations.append(act.op.activation_type)
    if type(model.head) is not NodeClassificationHead or type(model.head.classifier) is not nn.Linear:
        raise ValueError("unsupported classification head")
    if type(model) is StaticChainModel:
        if (
            model._op_nids != order[1:]
            or len(model._ops_flat) != 6
            or model._needs_edge_index != [True, False, False, True, False, False]
            or any((a is not b.op for a, b in zip(model._ops_flat, wrappers, strict=True)))
        ):
            raise ValueError("static-chain aliases/order differ from DAG")
    for module in model.modules():
        if require_eval and module.training:
            raise ValueError("streaming is eval-only")
        if "forward" in vars(module) or module._forward_hooks or module._forward_pre_hooks:
            raise ValueError("custom forward/hooks unsupported")
    return (layers, activations, model.head.classifier)


def validate_streaming_request(model, target, options):
    if type(options) is not StreamingEvalOptions:
        raise ValueError("explicit StreamingEvalOptions required")
    if torch.device(target).type != "cpu":
        raise ValueError("streaming requires an explicitly resolved CPU target; no device fallback")
    dag_parts(model, require_eval=False)


def streaming_dag_logits(model, x, runtime_context, options):
    validate_streaming_request(model, x.device, options)
    if set(runtime_context) != {"edge_index"}:
        raise ValueError("streaming does not accept halo/extra runtime context")
    layers, activations, head = dag_parts(model)
    return streaming_chain_eval(layers, activations, head, x, runtime_context["edge_index"], **asdict(options))
