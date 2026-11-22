from __future__ import annotations
from collections.abc import Mapping

IMPLEMENTATION = "cpu_streaming_full_neighbor_v1"
CHUNKS = ("edge_chunk", "node_chunk", "feature_chunk")


def normalize_eval_streaming(value):
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {"implementation", *CHUNKS}:
        raise ValueError("eval_streaming requires implementation and exactly three chunk sizes")
    if value["implementation"] != IMPLEMENTATION:
        raise ValueError("unsupported eval_streaming implementation")
    if any((type(value[k]) is not int or value[k] <= 0 for k in CHUNKS)):
        raise ValueError("eval_streaming chunk sizes must be positive integers")
    return {"implementation": IMPLEMENTATION, **{k: value[k] for k in CHUNKS}}


def training_streaming_kwargs(value):
    config = normalize_eval_streaming(value)
    return {} if config is None else {"eval_streaming": config}


def evaluation_streaming_kwargs(value):
    config = normalize_eval_streaming(value)
    if config is None:
        return {}
    from swiftgnas.execution.trainers.streaming_dag_eval import StreamingEvalOptions

    return {"streaming": StreamingEvalOptions(**{k: config[k] for k in CHUNKS})}


def validate_training_streaming(value, eval_device):
    config = normalize_eval_streaming(value)
    if config is not None and eval_device != "cpu":
        raise ValueError("eval_streaming requires explicit eval_device='cpu'")
    return config


def prepare_training_streaming(value, eval_device, models):
    config = validate_training_streaming(value, eval_device)
    kwargs = evaluation_streaming_kwargs(config)
    if kwargs:
        from swiftgnas.execution.trainers.streaming_dag_eval import validate_streaming_request

        for model in models:
            validate_streaming_request(model, "cpu", kwargs["streaming"])
    return kwargs


def bind_streaming_inference(value, row):
    receipt = streaming_inference_receipt(value)
    if row.get("inference") != receipt.get("inference"):
        raise ValueError("retained endpoint streaming implementation/config mismatch")
    return receipt


def streaming_inference_receipt(value):
    config = normalize_eval_streaming(value)
    if config is None:
        return {}
    return {
        "inference": {
            "implementation": IMPLEMENTATION,
            "device": "cpu",
            "dtype": "float32",
            "full_neighbors": True,
            "chunks": {k: config[k] for k in CHUNKS},
        }
    }
