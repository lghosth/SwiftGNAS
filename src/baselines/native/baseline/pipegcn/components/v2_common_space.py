from __future__ import annotations
import hashlib
import json
from typing import Any, Dict, List, Optional
from baselines.native.baseline.pipegcn.components import per_head_space, full_axes_space

COMMON_SCHEMA_VERSION_V6 = full_axes_space.SCHEMA
COMMON_SCHEMA_VERSION_V5 = per_head_space.SCHEMA
COMMON_PER_HEAD_PROFILE = per_head_space.PROFILE
COMMON_SCHEMA_VERSION_V1 = "fastgnas_v2_common_space_v1"
COMMON_SCHEMA_VERSION_V2 = "fastgnas_v2_common_space_v2"
COMMON_SCHEMA_VERSION_V3 = "fastgnas_v2_common_space_v3"
COMMON_SCHEMA_VERSION_V4 = "fastgnas_v2_common_space_v4"
COMMON_SCHEMA_VERSION = COMMON_SCHEMA_VERSION_V4
_KNOWN_SCHEMA_VERSIONS = (
    COMMON_SCHEMA_VERSION_V1,
    COMMON_SCHEMA_VERSION_V2,
    COMMON_SCHEMA_VERSION_V3,
    COMMON_SCHEMA_VERSION_V4,
    COMMON_SCHEMA_VERSION_V5,
    COMMON_SCHEMA_VERSION_V6,
)
NUM_COMMON_LAYERS = 2
COMMON_OPS_V1 = ("gcn", "gat")
COMMON_OPS_V2 = ("gcn", "gat", "sage")
COMMON_OPS = COMMON_OPS_V2
COMMON_HIDDENS = (64, 128)
COMMON_ACTIVATION = "relu"
COMMON_ACTIVATIONS_V3 = ("relu", "elu")
COMMON_HEADS = 1
COMMON_GAT_HEADS_V4 = (1, 2, 4)
LOCKED_GCN_PARAMS: Dict[str, Any] = {
    "normalize": True,
    "add_self_loops": True,
    "bias": True,
    "cached": False,
    "improved": False,
}
LOCKED_GAT_PARAMS: Dict[str, Any] = {
    "heads": 1,
    "concat": True,
    "dropout": 0.0,
    "add_self_loops": True,
    "bias": True,
    "negative_slope": 0.2,
    "residual": False,
}
LOCKED_SAGE_PARAMS: Dict[str, Any] = {
    "aggr": "mean",
    "normalize": False,
    "root_weight": True,
    "project": False,
    "bias": True,
}
_OPS_BY_SCHEMA_VERSION: Dict[str, tuple] = {
    COMMON_SCHEMA_VERSION_V1: COMMON_OPS_V1,
    COMMON_SCHEMA_VERSION_V2: COMMON_OPS_V2,
    COMMON_SCHEMA_VERSION_V3: COMMON_OPS_V2,
    COMMON_SCHEMA_VERSION_V4: COMMON_OPS_V2,
}
_HEADS_BY_SCHEMA_VERSION: Dict[str, tuple] = {
    COMMON_SCHEMA_VERSION_V1: (1,),
    COMMON_SCHEMA_VERSION_V2: (1,),
    COMMON_SCHEMA_VERSION_V3: (1,),
    COMMON_SCHEMA_VERSION_V4: COMMON_GAT_HEADS_V4,
}
_ACTIVATIONS_BY_SCHEMA_VERSION: Dict[str, tuple] = {
    COMMON_SCHEMA_VERSION_V1: ("relu",),
    COMMON_SCHEMA_VERSION_V2: ("relu",),
    COMMON_SCHEMA_VERSION_V3: COMMON_ACTIVATIONS_V3,
    COMMON_SCHEMA_VERSION_V4: COMMON_ACTIVATIONS_V3,
}
_MISSING_SCHEMA = object()


def _resolve_schema_version(requested: Optional[str], embedded: Any = _MISSING_SCHEMA) -> str:
    for label, value in (("显式", requested), ("内嵌", embedded)):
        if label == "显式" and value is None or value is _MISSING_SCHEMA:
            continue
        if not isinstance(value, str) or value not in _KNOWN_SCHEMA_VERSIONS:
            raise CommonSpaceError(f"未知或非法{label} schema 版本 {value!r}（已知: {list(_KNOWN_SCHEMA_VERSIONS)}）")
    if requested is not None and embedded is not _MISSING_SCHEMA and (requested != embedded):
        raise CommonSpaceError(f"schema 版本冲突：显式 {requested!r}，内嵌 {embedded!r}")
    if requested is not None:
        return requested
    if embedded is not _MISSING_SCHEMA:
        return embedded
    return COMMON_SCHEMA_VERSION


class CommonSpaceError(ValueError):
    pass


def validate_arch_spec(arch_spec: Dict[str, Any], *, schema_version: Optional[str] = None) -> Dict[str, Any]:
    if not isinstance(arch_spec, dict):
        raise CommonSpaceError(f"arch_spec 必须是 dict，得到 {type(arch_spec).__name__}")
    version = _resolve_schema_version(schema_version, arch_spec.get("schema", _MISSING_SCHEMA))
    if version in (COMMON_SCHEMA_VERSION_V5, COMMON_SCHEMA_VERSION_V6):
        try:
            return (full_axes_space if version == COMMON_SCHEMA_VERSION_V6 else per_head_space).validate(arch_spec)
        except ValueError as exc:
            raise CommonSpaceError(str(exc)) from exc
    allowed_ops = _OPS_BY_SCHEMA_VERSION[version]
    arch_spec = {k: v for k, v in arch_spec.items() if k != "schema"}
    unknown_top = set(arch_spec) - {"layers", "num_layers", "aggregation"}
    if unknown_top:
        raise CommonSpaceError(f"arch_spec 含未知顶层键: {sorted(unknown_top)}")
    if arch_spec.get("num_layers") is not None and int(arch_spec["num_layers"]) != NUM_COMMON_LAYERS:
        raise CommonSpaceError(f"共同空间固定 {NUM_COMMON_LAYERS} 层，得到 {arch_spec.get('num_layers')}")
    if arch_spec.get("aggregation") not in (None, "mean"):
        raise CommonSpaceError(f"aggregation 轴已移除，仅接受缺省或 'mean'，得到 {arch_spec.get('aggregation')!r}")
    layers = arch_spec.get("layers")
    if not isinstance(layers, list) or len(layers) != NUM_COMMON_LAYERS:
        raise CommonSpaceError(f"layers 必须是长度 {NUM_COMMON_LAYERS} 的列表，得到 {layers!r}")
    normalized_layers: List[Dict[str, Any]] = []
    for idx, layer in enumerate(layers):
        if not isinstance(layer, dict):
            raise CommonSpaceError(f"layers[{idx}] 必须是 dict")
        allowed = {"encoding", "hidden_dim", "activation", "num_heads", "aggregation"}
        unknown = set(layer) - allowed
        if unknown:
            raise CommonSpaceError(f"layers[{idx}] 含未知键: {sorted(unknown)}")
        if layer.get("aggregation") not in (None, "mean"):
            raise CommonSpaceError(f"layers[{idx}].aggregation 仅接受缺省或 'mean'")
        encoding = layer.get("encoding", layer.get("type"))
        if encoding not in allowed_ops:
            raise CommonSpaceError(
                f"layers[{idx}].encoding 必须是 {list(allowed_ops)} 之一（无别名映射，schema {version}），得到 {encoding!r}"
            )
        hidden = layer.get("hidden_dim")
        if hidden not in COMMON_HIDDENS:
            raise CommonSpaceError(f"layers[{idx}].hidden_dim 必须是 {list(COMMON_HIDDENS)} 之一，得到 {hidden!r}")
        activation = layer.get("activation", layer.get("act"))
        allowed_activations = _ACTIVATIONS_BY_SCHEMA_VERSION[version]
        if activation not in allowed_activations:
            raise CommonSpaceError(
                f"layers[{idx}].activation 必须是 {list(allowed_activations)} 之一（schema {version}），得到 {activation!r}"
            )
        heads = int(layer.get("num_heads", layer.get("heads", COMMON_HEADS)))
        allowed_heads = _HEADS_BY_SCHEMA_VERSION[version] if encoding == "gat" else (COMMON_HEADS,)
        if heads not in allowed_heads:
            raise CommonSpaceError(
                f"layers[{idx}].num_heads 必须是 {list(allowed_heads)}（encoding={encoding!r}, schema {version}），得到 {heads!r}"
            )
        if heads != COMMON_HEADS and (heads > int(hidden) or int(hidden) % heads != 0):
            raise CommonSpaceError(f"layers[{idx}].num_heads={heads} 与 hidden_dim={hidden} 不满足 heads≤width 且整除")
        normalized_layers.append(
            {"encoding": encoding, "hidden_dim": int(hidden), "activation": activation, "num_heads": heads}
        )
    return {"schema": version, "layers": normalized_layers}


def enumerate_common_structures(*, schema_version: Optional[str] = None) -> List[Dict[str, Any]]:
    version = _resolve_schema_version(schema_version)
    if version in (COMMON_SCHEMA_VERSION_V5, COMMON_SCHEMA_VERSION_V6):
        return (full_axes_space if version == COMMON_SCHEMA_VERSION_V6 else per_head_space).enumerate_structures()
    ops = _OPS_BY_SCHEMA_VERSION[version]
    acts = _ACTIVATIONS_BY_SCHEMA_VERSION[version]
    heads_by_op = lambda op: _HEADS_BY_SCHEMA_VERSION[version] if op == "gat" else (COMMON_HEADS,)
    structures: List[Dict[str, Any]] = []
    for op1 in ops:
        for hidden1 in COMMON_HIDDENS:
            for act1 in acts:
                for h1 in heads_by_op(op1):
                    for op2 in ops:
                        for hidden2 in COMMON_HIDDENS:
                            for act2 in acts:
                                for h2 in heads_by_op(op2):
                                    spec = {
                                        "layers": [
                                            {
                                                "encoding": op1,
                                                "hidden_dim": hidden1,
                                                "activation": act1,
                                                "num_heads": h1,
                                            },
                                            {
                                                "encoding": op2,
                                                "hidden_dim": hidden2,
                                                "activation": act2,
                                                "num_heads": h2,
                                            },
                                        ]
                                    }
                                    structures.append(validate_arch_spec(spec, schema_version=version))
    return structures


def canonical_arch_json(normalized_spec: Dict[str, Any]) -> str:
    return json.dumps(normalized_spec, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def model_schema_digest(normalized_spec: Dict[str, Any]) -> str:
    return hashlib.sha256(canonical_arch_json(normalized_spec).encode("utf-8")).hexdigest()


def _layer_token(layer: Dict[str, Any]) -> str:
    token = f"{layer['encoding']}{layer['hidden_dim']}"
    if int(layer.get("num_heads", COMMON_HEADS)) != COMMON_HEADS:
        token += f"h{int(layer['num_heads'])}"
    return token


def arch_name(normalized_spec: Dict[str, Any]) -> str:
    if normalized_spec.get("schema") == COMMON_SCHEMA_VERSION_V6:
        return full_axes_space.arch_name(normalized_spec)
    if normalized_spec.get("schema") == COMMON_SCHEMA_VERSION_V5:
        return per_head_space.arch_name(normalized_spec)
    layers = normalized_spec["layers"]
    if all((layer["activation"] == COMMON_ACTIVATION for layer in layers)):
        return "-".join((_layer_token(layer) for layer in layers))
    return "-".join((f"{_layer_token(layer)}-{layer['activation']}" for layer in layers))


def spec_from_arch_name(name: str, *, schema_version: Optional[str] = None) -> Dict[str, Any]:
    if name.strip().lower().startswith("v6-"):
        if schema_version not in (None, COMMON_SCHEMA_VERSION_V6):
            raise CommonSpaceError("v6 name conflicts with requested schema")
        return full_axes_space.from_name(name)
    if name.strip().lower().startswith("v5-"):
        if schema_version not in (None, COMMON_SCHEMA_VERSION_V5):
            raise CommonSpaceError("v5 name conflicts with requested schema")
        return per_head_space.from_name(name)
    version = _resolve_schema_version(schema_version)
    if version in (COMMON_SCHEMA_VERSION_V5, COMMON_SCHEMA_VERSION_V6):
        return (full_axes_space if version == COMMON_SCHEMA_VERSION_V6 else per_head_space).from_name(name)
    ops = _OPS_BY_SCHEMA_VERSION[version]
    acts = _ACTIVATIONS_BY_SCHEMA_VERSION[version]
    parts = name.strip().lower().split("-")
    activation_ok = version in (COMMON_SCHEMA_VERSION_V3, COMMON_SCHEMA_VERSION_V4)
    if len(parts) == NUM_COMMON_LAYERS:
        pairs = [(part, COMMON_ACTIVATION) for part in parts]
    elif len(parts) == 2 * NUM_COMMON_LAYERS and activation_ok:
        pairs = [(parts[i], parts[i + 1]) for i in range(0, len(parts), 2)]
    else:
        raise CommonSpaceError(
            f"架构名必须是两层 '{{{','.join(ops)}}}{{64,128}}'"
            + ("[h{1,2,4}]" if version == COMMON_SCHEMA_VERSION_V4 else "")
            + ("[-{relu,elu}]" if activation_ok else "")
            + " 形式，得到 {name!r}"
        )
    layers = []
    for part, activation in pairs:
        if activation not in acts:
            raise CommonSpaceError(f"无法解析激活段 {activation!r}（schema {version} 期望 {list(acts)}）")
        for op in ops:
            if part.startswith(op):
                tail = part[len(op) :]
                heads = COMMON_HEADS
                if "h" in tail and version == COMMON_SCHEMA_VERSION_V4:
                    width_raw, _, heads_raw = tail.partition("h")
                    if not (heads_raw.isdigit() and int(heads_raw) in COMMON_GAT_HEADS_V4):
                        raise CommonSpaceError(
                            f"无法解析 heads 段 {heads_raw!r}（v4 GAT 期望 h{{{','.join(map(str, COMMON_GAT_HEADS_V4))}}}）"
                        )
                    heads = int(heads_raw)
                else:
                    width_raw = tail
                if width_raw.isdigit() and int(width_raw) in COMMON_HIDDENS:
                    layers.append(
                        {"encoding": op, "hidden_dim": int(width_raw), "activation": activation, "num_heads": heads}
                    )
                    break
        else:
            raise CommonSpaceError(f"无法解析架构层 {part!r}（期望 {{{','.join(ops)}}}{{64,128}}）")
    return validate_arch_spec({"layers": layers}, schema_version=version)


def arch_to_u_dag(normalized_spec: Dict[str, Any], hidden_dropout: float) -> Dict[str, Any]:
    layers = normalized_spec["layers"]
    if len(layers) != 2:
        raise CommonSpaceError("arch_to_u_dag 仅支持两层结构")
    op1, hidden1, act1 = (
        layers[0]["encoding"],
        effective_output_dim(layers[0], schema_version=normalized_spec.get("schema")),
        layers[0]["activation"],
    )
    h1 = int(layers[0].get("num_heads", 1))
    op2, hidden2, act2 = (
        layers[1]["encoding"],
        effective_output_dim(layers[1], schema_version=normalized_spec.get("schema")),
        layers[1]["activation"],
    )
    h2 = int(layers[1].get("num_heads", 1))
    nodes: List[Dict[str, Any]] = [
        {"id": "input", "name": "input", "op_search_space": []},
        {"id": "gnn1", "name": "gnn1", "op_search_space": [op1]},
        {"id": "act1", "name": "act1", "op_search_space": [act1]},
        {"id": "drop1", "name": "drop1", "op_search_space": ["dropout"]},
        {"id": "gnn2", "name": "gnn2", "op_search_space": [op2]},
        {"id": "act2", "name": "act2", "op_search_space": [act2]},
        {"id": "drop2", "name": "drop2", "op_search_space": ["dropout"]},
    ]
    edges = [
        {"source": "input", "target": "gnn1"},
        {"source": "gnn1", "target": "act1"},
        {"source": "act1", "target": "drop1"},
        {"source": "drop1", "target": "gnn2"},
        {"source": "gnn2", "target": "act2"},
        {"source": "act2", "target": "drop2"},
    ]
    fixed1: Dict[str, Any] = {"hidden_dims": hidden1}
    if h1 != 1:
        fixed1["num_heads"] = h1
    fixed2: Dict[str, Any] = {"hidden_dims": hidden2}
    if h2 != 1:
        fixed2["num_heads"] = h2
    return {
        "domain": "gnn",
        "nodes": nodes,
        "edges": edges,
        "input_node": "input",
        "output_node": "drop2",
        "fixed_params": {
            "gnn1": fixed1,
            "gnn2": fixed2,
            "drop1": {"p": float(hidden_dropout)},
            "drop2": {"p": float(hidden_dropout)},
        },
    }


def effective_output_dim(layer, *, schema_version=None):
    if schema_version == COMMON_SCHEMA_VERSION_V6:
        return full_axes_space.effective_output_dim(layer)
    if schema_version == COMMON_SCHEMA_VERSION_V5:
        return per_head_space.effective_output_dim(layer)
    return int(layer["hidden_dim"])
