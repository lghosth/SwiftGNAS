from __future__ import annotations

Shape = tuple[int, ...]


def normalize_shape(shape: int | Shape) -> Shape:
    if isinstance(shape, int):
        return (shape,)
    if not shape:
        raise ValueError("shape must not be empty")
    return tuple((int(dim) for dim in shape))


def feature_dim(shape: Shape) -> int:
    return shape[-1]


def channel_dim(shape: Shape) -> int:
    return shape[0]


def spatial_dims(shape: Shape) -> tuple[int, ...]:
    return shape[1:]


def ensure_shape_arity(shape: int | Shape, arity: int, *, domain: str) -> Shape:
    normalized = normalize_shape(shape)
    if len(normalized) != arity:
        raise ValueError(f"{domain} domain expects logical shape of arity {arity}, got {normalized}")
    return normalized
