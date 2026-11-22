from __future__ import annotations
from baselines.common import streaming_model
import hashlib
import importlib.util
import sys
from pathlib import Path

IMPLEMENTATION = "cpu_streaming_full_neighbor_v1"


def validate_options(value):
    if value is None:
        return None
    keys = {"implementation", "edge_chunk", "node_chunk", "feature_chunk"}
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError("eval_streaming requires implementation and exactly three chunks")
    if value["implementation"] != IMPLEMENTATION:
        raise ValueError("unsupported eval_streaming implementation")
    if any((type(value[k]) is not int or value[k] <= 0 for k in keys - {"implementation"})):
        raise ValueError("eval_streaming chunks must be positive integers")
    return dict(value)


def make_view(model, config):
    options = validate_options(config)
    if options is None:
        raise ValueError("streaming view requires explicit configuration")
    chunks = {k: v for k, v in options.items() if k != "implementation"}
    return _streaming_module().NativeStreamingView(model, **chunks).eval()


def _streaming_module():
    return streaming_model
