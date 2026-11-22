from __future__ import annotations
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

PathEncoder = Callable[[Path], str]


def to_json_safe(value: Any, *, path_encoder: PathEncoder | None = None, context: str = "value") -> Any:
    if isinstance(value, Path):
        if path_encoder is None:
            raise TypeError(f"{context} contains Path; provide path_encoder")
        return path_encoder(value)
    if isinstance(value, Mapping):
        return {str(key): to_json_safe(item, path_encoder=path_encoder, context=context) for key, item in value.items()}
    if isinstance(value, tuple):
        return [to_json_safe(item, path_encoder=path_encoder, context=context) for item in value]
    if isinstance(value, list):
        return [to_json_safe(item, path_encoder=path_encoder, context=context) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"unsupported {context} type: {type(value).__name__}")
