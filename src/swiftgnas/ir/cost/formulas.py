from __future__ import annotations
import ast
import functools
import math
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

STRATEGIES = frozenset({"simple", "static_khop", "hidden_state_halo", "raw_feature_fetch"})
COST_FORMULA_REVISION = "0911B-cheb-input-dim-v1"
COST_KINDS = frozenset(
    {
        "message_passing",
        "chebyshev",
        "attention",
        "linear_project",
        "elementwise",
        "cosine",
        "constant",
        "auto",
        "custom",
    }
)
MESSAGE_PASSING_OPS = frozenset({"gcn", "gat", "sym-gat", "transformer-conv", "sage", "gin", "cheb"})
CHEBYSHEV_OPS = frozenset({"cheb"})
GAT_OPS = frozenset({"gat", "sym-gat", "transformer-conv"})
CONSTANT_OPS = frozenset({"const", "skip"})
ACTIVATION_OPS = frozenset({"relu", "elu", "leaky_relu", "relu6", "sigmoid", "tanh", "softplus", "none"})
LINEAR_OPS = frozenset({"linear", "gene-linear"})
_COST_KIND_MESSAGE_PASSING = {"gcn"}
_COST_KIND_ATTENTION = {"gat", "sym-gat", "transformer-conv"}
_DEFAULT_CHEB_HOPS = 2
_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Name,
    ast.Constant,
    ast.Call,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.USub,
    ast.UAdd,
)
_ALLOWED_NAMES = frozenset(
    {"n_nodes", "n_edges", "e_with_loops", "input_dim", "output_dim", "bytes_per_element", "heads", "head_out"}
)
_ALLOWED_FUNCTIONS = frozenset({"log2", "log", "sqrt", "exp", "pow", "abs", "min", "max", "ceil", "floor"})
_MATH_FUNCTIONS = {
    "log2": math.log2,
    "log": math.log,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "pow": math.pow,
    "abs": abs,
    "min": min,
    "max": max,
    "ceil": math.ceil,
    "floor": math.floor,
}


def _check_ast_whitelist(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(f"disallowed AST node: {type(node).__name__}")
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in _ALLOWED_NAMES and node.id not in _ALLOWED_FUNCTIONS:
                raise ValueError(f"disallowed variable: {node.id!r}; allowed: {sorted(_ALLOWED_NAMES)}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("function calls must be by name (e.g. sqrt(x)), not attribute access")
            if node.func.id not in _ALLOWED_FUNCTIONS:
                raise ValueError(f"disallowed function: {node.func.id!r}; allowed: {sorted(_ALLOWED_FUNCTIONS)}")


@functools.lru_cache(maxsize=128)
def _validate_and_compile(formula_str: str) -> types.CodeType:
    try:
        tree = ast.parse(formula_str, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"cost formula syntax error: {formula_str!r}: {exc}") from exc
    _check_ast_whitelist(tree)
    return compile(tree, "<cost_formula>", "eval")


def _safe_eval(formula_str: str, namespace: dict) -> float:
    code = _validate_and_compile(formula_str)
    safe_ns = {**namespace, **_MATH_FUNCTIONS}
    try:
        result = eval(code, {"__builtins__": {}}, safe_ns)
    except (ValueError, OverflowError, ZeroDivisionError, TypeError, NameError) as exc:
        raise ValueError(f"cost formula error: {formula_str!r}: {exc}") from exc
    if not isinstance(result, (int, float)):
        raise ValueError(f"cost formula produced non-numeric result: {formula_str!r}")
    if not math.isfinite(result):
        raise ValueError(f"cost formula produced non-finite result: {formula_str!r}")
    return float(result)


@dataclass(frozen=True)
class CostVector:
    compute_flops: float = 0.0
    memory_bytes: float = 0.0
    comm_volume: float = 0.0

    def __add__(self, other: CostVector) -> CostVector:
        return CostVector(
            self.compute_flops + other.compute_flops,
            self.memory_bytes + other.memory_bytes,
            self.comm_volume + other.comm_volume,
        )

    def as_dict(self) -> dict[str, float]:
        return {"compute_flops": self.compute_flops, "memory_bytes": self.memory_bytes, "comm_volume": self.comm_volume}


@dataclass(frozen=True)
class GraphStats:
    num_nodes: int
    num_edges: int
    num_halo_rows: int = 0
    num_local_source_rows: int | None = None
    bytes_per_element: int = 4
    row_stats_available: bool = True
    edge_source: str = "explicit"


@dataclass(frozen=True)
class NodeCost:
    node_id: str
    op_name: str
    input_dim: int
    output_dim: int
    num_heads: int | None
    cost: CostVector
    merge_compute_flops: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "node_id": self.node_id,
            "op_name": self.op_name,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "num_heads": self.num_heads,
            "merge_compute_flops": self.merge_compute_flops,
        }
        payload.update(self.cost.as_dict())
        return payload


@dataclass(frozen=True)
class ProposalCost:
    total: CostVector
    nodes: tuple[NodeCost, ...]
    output_dims: Mapping[str, int]


def dag_cost(
    resolved_dag: Mapping[str, Any], *, input_dim: int, graph_stats: GraphStats, strategy: str, registry: Any = None
) -> ProposalCost:
    if strategy not in STRATEGIES:
        raise ValueError(f"unsupported context strategy: {strategy}")
    nodes = {str(node["id"]): node for node in resolved_dag.get("nodes", [])}
    edges = resolved_dag.get("edges", [])
    input_node = str(resolved_dag.get("input_node", "input"))
    order = _topological_order(nodes, edges)
    output_dims: dict[str, int] = {input_node: input_dim}
    total = CostVector()
    node_costs: list[NodeCost] = []
    for node_id in order:
        node = nodes[node_id]
        op_name = str(node.get("op_name"))
        params = node.get("params") if isinstance(node.get("params"), Mapping) else {}
        pred_dims = [
            output_dims.get(pred, input_dim)
            for pred in _predecessors(node_id, edges)
            if pred == input_node or pred in output_dims
        ]
        if not pred_dims:
            pred_dims = [input_dim]
        input_feature_dim = _merged_input_dim(pred_dims, node.get("merge"))
        output_dim = actual_output_dim(op_name, params, input_feature_dim)
        merge_compute = _merge_compute_flops(pred_dims, input_feature_dim, graph_stats.num_nodes)
        cost_kind = None
        cost_formula = None
        if registry is not None:
            op_def = _find_op_def(registry, op_name)
            if op_def is not None:
                cost_kind = op_def.cost_kind
                cost_formula = getattr(op_def, "cost_formula", None)
        op_cost = op_cost_vector(
            op_name,
            params,
            input_dim=input_feature_dim,
            output_dim=output_dim,
            graph_stats=graph_stats,
            strategy=strategy,
            cost_kind=cost_kind,
            cost_formula=cost_formula,
        )
        if merge_compute:
            op_cost = CostVector(op_cost.compute_flops + merge_compute, op_cost.memory_bytes, op_cost.comm_volume)
        total += op_cost
        output_dims[node_id] = output_dim
        node_costs.append(
            NodeCost(
                node_id=node_id,
                op_name=op_name,
                input_dim=input_feature_dim,
                output_dim=output_dim,
                num_heads=_num_heads(params) if op_name in GAT_OPS else None,
                cost=op_cost,
                merge_compute_flops=merge_compute,
            )
        )
    return ProposalCost(total=total, nodes=tuple(node_costs), output_dims=output_dims)


def op_cost_vector(
    op_name: str,
    params: Mapping[str, Any],
    *,
    input_dim: int,
    output_dim: int,
    graph_stats: GraphStats,
    strategy: str,
    cost_kind: str | None = None,
    cost_formula: Mapping[str, str] | None = None,
) -> CostVector:
    n_nodes = graph_stats.num_nodes
    e_with_loops = graph_stats.num_edges + graph_stats.num_nodes
    bytes_per_element = graph_stats.bytes_per_element
    compute = 0.0
    memory = float(n_nodes * output_dim * bytes_per_element)
    if cost_kind is None:
        if op_name in LINEAR_OPS or op_name == "linear":
            cost_kind = "linear_project"
        elif op_name == "cos":
            cost_kind = "cosine"
        elif op_name in ("const", "skip"):
            cost_kind = "constant"
        elif op_name in ("gcn", "sage", "gin"):
            cost_kind = "message_passing"
        elif op_name in CHEBYSHEV_OPS:
            cost_kind = "chebyshev"
        elif op_name in GAT_OPS:
            cost_kind = "attention"
        elif op_name in ACTIVATION_OPS:
            cost_kind = "elementwise"
        else:
            cost_kind = "auto"
    if cost_kind == "constant":
        compute = 0.0
        memory = 0.0
    elif cost_kind == "elementwise":
        compute = 0.0 if op_name == "none" else float(n_nodes * output_dim)
    elif cost_kind == "linear_project":
        compute = 2.0 * n_nodes * input_dim * output_dim
    elif cost_kind == "cosine":
        compute = 2.0 * n_nodes * input_dim * output_dim + 2.0 * n_nodes * output_dim
    elif cost_kind == "message_passing":
        compute = 2.0 * n_nodes * input_dim * output_dim + 2.0 * e_with_loops * output_dim
    elif cost_kind == "chebyshev":
        hops = _cheb_hops(params)
        compute = (
            hops * (2.0 * n_nodes * input_dim * output_dim)
            + (hops - 1) * (2.0 * e_with_loops * input_dim)
            + max(hops - 2, 0) * (2.0 * n_nodes * input_dim)
        )
        if hops > 1:
            memory += float(e_with_loops * input_dim * bytes_per_element)
    elif cost_kind == "attention":
        heads = _num_heads(params)
        head_out = _gat_head_out_features(params, output_dim)
        projected_dim = heads * head_out
        compute = (
            2.0 * n_nodes * input_dim * projected_dim
            + 2.0 * n_nodes * projected_dim
            + 2.0 * e_with_loops * heads
            + 2.0 * e_with_loops * projected_dim
        )
        memory += float(e_with_loops * heads * bytes_per_element)
    elif cost_kind == "auto":
        compute = 2.0 * n_nodes * input_dim * output_dim
    elif cost_kind == "custom":
        if cost_formula is None:
            raise ValueError(f"op {op_name!r} has cost_kind=custom but no cost_formula")
        ns = {
            "n_nodes": n_nodes,
            "n_edges": graph_stats.num_edges,
            "e_with_loops": e_with_loops,
            "input_dim": input_dim,
            "output_dim": output_dim,
            "bytes_per_element": bytes_per_element,
        }
        if "num_heads" in params:
            ns["heads"] = _num_heads(params)
            ns["head_out"] = _gat_head_out_features(params, output_dim)
        compute = _safe_eval(cost_formula.get("compute", "0"), ns)
        if "memory" in cost_formula:
            memory = _safe_eval(cost_formula["memory"], ns)
        else:
            memory = float(n_nodes * output_dim * bytes_per_element)
        if "comm" in cost_formula:
            comm = _safe_eval(cost_formula["comm"], ns)
        else:
            comm = _comm_volume(
                op_name, input_dim=input_dim, output_dim=output_dim, graph_stats=graph_stats, strategy=strategy
            )
        return CostVector(compute, memory, comm)
    else:
        raise ValueError(f"unsupported cost_kind: {cost_kind!r}")
    comm = _comm_volume(op_name, input_dim=input_dim, output_dim=output_dim, graph_stats=graph_stats, strategy=strategy)
    return CostVector(compute, memory, comm)


def actual_output_dim(op_name: str, params: Mapping[str, Any], input_dim: int) -> int:
    requested = _requested_output_dim(params, input_dim)
    if op_name in GAT_OPS and bool(params.get("concat", True)):
        heads = _num_heads(params)
        return max(1, requested // heads) * heads
    return requested


def _find_op_def(registry: Any, op_name: str) -> Any:
    for op_def in registry.operators:
        if op_def.name == op_name:
            return op_def
    return None


def _comm_volume(op_name: str, *, input_dim: int, output_dim: int, graph_stats: GraphStats, strategy: str) -> float:
    if op_name not in MESSAGE_PASSING_OPS:
        return 0.0
    if strategy in {"simple", "static_khop"}:
        return 0.0
    bytes_per_element = graph_stats.bytes_per_element
    if not graph_stats.row_stats_available:
        return 0.0
    if strategy == "hidden_state_halo":
        local_source_rows = graph_stats.num_local_source_rows or graph_stats.num_nodes
        return float((local_source_rows + graph_stats.num_halo_rows) * output_dim * bytes_per_element)
    if strategy == "raw_feature_fetch":
        return float(graph_stats.num_halo_rows * input_dim * bytes_per_element)
    raise ValueError(f"unsupported context strategy: {strategy}")


def _topological_order(nodes: Mapping[str, Mapping[str, Any]], edges: Sequence[Any]) -> list[str]:
    preds: dict[str, set[str]] = {node_id: set() for node_id in nodes}
    succs: dict[str, set[str]] = {node_id: set() for node_id in nodes}
    for edge in edges:
        src, dst = _edge_endpoints(edge)
        if src in nodes and dst in nodes:
            preds[dst].add(src)
            succs[src].add(dst)
    ready = [node_id for node_id in nodes if not preds[node_id]]
    order: list[str] = []
    while ready:
        node_id = ready.pop(0)
        order.append(node_id)
        for succ in sorted(succs[node_id]):
            preds[succ].discard(node_id)
            if not preds[succ] and succ not in order and (succ not in ready):
                ready.append(succ)
    if len(order) != len(nodes):
        raise ValueError("resolved DAG contains a cycle or disconnected cyclic component")
    return order


def _predecessors(node_id: str, edges: Sequence[Any]) -> list[str]:
    preds: list[str] = []
    for edge in edges:
        src, dst = _edge_endpoints(edge)
        if dst == node_id:
            preds.append(src)
    return preds


def _edge_endpoints(edge: Any) -> tuple[str, str]:
    if isinstance(edge, Mapping):
        return (str(edge.get("source")), str(edge.get("target")))
    if isinstance(edge, Sequence) and len(edge) >= 2 and (not isinstance(edge, str)):
        return (str(edge[0]), str(edge[1]))
    raise ValueError(f"unsupported edge format: {edge!r}")


def _merged_input_dim(pred_dims: Sequence[int], merge: Any) -> int:
    if len(pred_dims) == 1:
        return int(pred_dims[0])
    if merge == "concat":
        return int(sum(pred_dims))
    return int(max(pred_dims))


def _merge_compute_flops(pred_dims: Sequence[int], merged_dim: int, num_nodes: int) -> float:
    if len(pred_dims) <= 1:
        return 0.0
    return float(num_nodes * merged_dim)


def _requested_output_dim(params: Mapping[str, Any], input_dim: int) -> int:
    hidden_dims = params.get("hidden_dims")
    if isinstance(hidden_dims, Sequence) and (not isinstance(hidden_dims, (str, bytes))):
        return int(hidden_dims[0]) if hidden_dims else input_dim
    if hidden_dims is not None:
        return int(hidden_dims)
    for key in ("out_features", "output_dim", "dim"):
        if key in params:
            return int(params[key])
    return input_dim


def _num_heads(params: Mapping[str, Any]) -> int:
    return max(1, int(params.get("num_heads", 1)))


def _cheb_hops(params: Mapping[str, Any]) -> int:
    for key in ("K", "k", "hops", "num_hops"):
        value = params.get(key)
        if value is not None:
            return max(1, int(value))
    return _DEFAULT_CHEB_HOPS


def _gat_head_out_features(params: Mapping[str, Any], output_dim: int) -> int:
    heads = _num_heads(params)
    if bool(params.get("concat", True)):
        return max(1, output_dim // heads)
    return output_dim
