from __future__ import annotations
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from swiftgnas.runtime.pipeline.record import EvalRecord
_ACTIVATION_OPS: frozenset[str] = frozenset(
    {"relu", "elu", "leaky_relu", "relu6", "sigmoid", "tanh", "softplus", "none"}
)


def extract_op_context(candidate: Any, *, prefix_only: bool = False) -> tuple[str, ...]:
    prefix_ids = set(candidate.prefix.node_ids)
    nodes = candidate.proposal.dag.nodes
    prefix_ops = [node.op_name for node in nodes if node.id in prefix_ids and node.op_name not in _ACTIVATION_OPS]
    if prefix_only:
        return (prefix_ops[0],) if prefix_ops else ("unk",)
    suffix_ops = [node.op_name for node in nodes if node.id not in prefix_ids and node.op_name not in _ACTIVATION_OPS]
    return (prefix_ops[0] if prefix_ops else "unk", suffix_ops[0] if suffix_ops else "unk")


def context_key(record: EvalRecord, granularity: Literal["prefix_only", "op_pair"] = "prefix_only") -> tuple[str, ...]:
    if granularity == "prefix_only":
        return record.context[0:1]
    return tuple(record.context)
