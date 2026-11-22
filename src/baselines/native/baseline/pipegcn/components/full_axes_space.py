from __future__ import annotations
from itertools import product
import re

SCHEMA = "fastgnas_v2_common_space_v6"
PROFILE = "common_gat_per_head_full_axes_v1"
OPS = ("gcn", "gat", "sage")
WIDTHS = (8, 16, 32, 64, 128, 256)
ACTIVATIONS = ("relu", "elu", "leaky_relu", "relu6", "sigmoid", "tanh", "softplus", "none")
HEADS = (1, 2, 4, 6, 8)


def positive_int(value, field):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field} must be a positive integer, got {value!r}")
    return value


def per_head_output_dim(width, heads):
    return positive_int(width, "per_head_dim") * positive_int(heads, "num_heads")


def validate(spec):
    if not isinstance(spec, dict) or set(spec) - {"schema", "space_profile", "layers", "num_layers"}:
        raise ValueError("invalid v6 spec fields")
    if spec.get("schema") != SCHEMA or spec.get("space_profile") != PROFILE:
        raise ValueError("v6 requires explicit schema and space_profile")
    if "num_layers" in spec and (type(spec["num_layers"]) is not int or spec["num_layers"] != 2):
        raise ValueError("v6 requires two layers")
    layers = spec.get("layers")
    if not isinstance(layers, list) or len(layers) != 2:
        raise ValueError("v6 requires two layers")
    normalized = []
    for layer in layers:
        if not isinstance(layer, dict) or layer.get("encoding") not in OPS:
            raise ValueError("invalid v6 encoding")
        op = layer["encoding"]
        width_key = "per_head_dim" if op == "gat" else "hidden_dim"
        if set(layer) != {"encoding", width_key, "num_heads", "activation"}:
            raise ValueError(f"v6 {op} requires exactly {width_key}, num_heads, activation, encoding")
        width = positive_int(layer[width_key], width_key)
        heads = positive_int(layer["num_heads"], "num_heads")
        if width not in WIDTHS or heads not in (HEADS if op == "gat" else (1,)):
            raise ValueError("width/heads outside common_gat_per_head_full_axes_v1 profile")
        if layer["activation"] not in ACTIVATIONS:
            raise ValueError("activation outside common_gat_per_head_full_axes_v1 profile")
        normalized.append({"encoding": op, width_key: width, "activation": layer["activation"], "num_heads": heads})
    return {"schema": SCHEMA, "space_profile": PROFILE, "layers": normalized}


def layer_options():
    return [
        {"encoding": op, "per_head_dim" if op == "gat" else "hidden_dim": width, "activation": act, "num_heads": heads}
        for op in OPS
        for width in WIDTHS
        for act in ACTIVATIONS
        for heads in (HEADS if op == "gat" else (1,))
    ]


def enumerate_structures():
    return [
        validate({"schema": SCHEMA, "space_profile": PROFILE, "layers": [a, b]})
        for a, b in product(layer_options(), repeat=2)
    ]


def effective_output_dim(layer):
    if layer["encoding"] == "gat":
        return per_head_output_dim(layer["per_head_dim"], layer["num_heads"])
    return positive_int(layer["hidden_dim"], "hidden_dim")


def arch_name(spec):
    spec = validate(spec)
    tokens = []
    for layer in spec["layers"]:
        token = (
            f"gatph{layer['per_head_dim']}h{layer['num_heads']}"
            if layer["encoding"] == "gat"
            else f"{layer['encoding']}{layer['hidden_dim']}"
        )
        tokens.extend((token, layer["activation"]))
    return "v6-" + "-".join(tokens)


def from_name(name):
    parts = name.strip().lower().split("-")
    if len(parts) != 5 or parts[0] != "v6":
        raise ValueError("v6 name requires v6-<layer>-<activation>-<layer>-<activation>")
    layers = []
    for token, act in ((parts[1], parts[2]), (parts[3], parts[4])):
        match = re.fullmatch("gatph([0-9]+)h([0-9]+)|(gcn|sage)([0-9]+)", token)
        if match is None:
            raise ValueError(f"invalid v6 layer token {token!r}")
        if match[1]:
            layer = {"encoding": "gat", "per_head_dim": int(match[1]), "num_heads": int(match[2])}
        else:
            layer = {"encoding": match[3], "hidden_dim": int(match[4]), "num_heads": 1}
        layers.append({**layer, "activation": act})
    return validate({"schema": SCHEMA, "space_profile": PROFILE, "layers": layers})
