from __future__ import annotations
import json
import math
from collections.abc import Mapping
from typing import Any
import torch

NUMERICAL_FAILURE_PROTOCOL_V1 = "numerical_failure_v1"
NUMERICAL_FAILURE_PROTOCOLS = frozenset({NUMERICAL_FAILURE_PROTOCOL_V1})
NUMERICAL_FAILURE_KIND = "candidate_numerical_failure"
REFERENCE_NUMERICAL_FAILURE_KIND = "reference_numerical_failure"
NON_FINITE_LOSS = "non_finite_loss"
NON_FINITE_STATE = "non_finite_state"
NON_FINITE_LOGITS = "non_finite_logits"
NUMERICAL_FAILURE_KINDS = frozenset({NON_FINITE_LOSS, NON_FINITE_STATE, NON_FINITE_LOGITS})


def normalize_numerical_failure_protocol(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or value not in NUMERICAL_FAILURE_PROTOCOLS:
        raise ValueError(
            f"numerical_failure_protocol must be None or one of {sorted(NUMERICAL_FAILURE_PROTOCOLS)}, got {value!r}"
        )
    return value


class NumericalFailureError(RuntimeError):
    swiftgnas_failure_kind: str = ""

    def __init__(self, message: str, *, detail: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.detail = dict(detail or {})

    def __str__(self) -> str:
        return f"{self.args[0]} | numerical_failure_detail={json.dumps(self.detail, sort_keys=True, default=str)}"


class CandidateNumericalFailure(NumericalFailureError):
    swiftgnas_failure_kind = NUMERICAL_FAILURE_KIND

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (_rebuild_candidate_failure, (self.args[0], dict(self.detail)))


def _rebuild_candidate_failure(message: str, detail: dict[str, Any]) -> CandidateNumericalFailure:
    return CandidateNumericalFailure(message, detail=detail)


class ReferenceNumericalFailure(NumericalFailureError):
    swiftgnas_failure_kind = REFERENCE_NUMERICAL_FAILURE_KIND

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (_rebuild_reference_failure, (self.args[0], dict(self.detail)))


def _rebuild_reference_failure(message: str, detail: dict[str, Any]) -> ReferenceNumericalFailure:
    return ReferenceNumericalFailure(message, detail=detail)


def _walk_exception_chain(exc: BaseException):
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        for attr in ("__cause__", "__context__"):
            nxt = getattr(current, attr, None)
            if isinstance(nxt, BaseException):
                stack.append(nxt)


def failure_detail_of(exc: BaseException, *, kind: str) -> dict[str, Any] | None:
    for current in _walk_exception_chain(exc):
        if getattr(type(current), "swiftgnas_failure_kind", None) == kind:
            detail = getattr(current, "detail", None)
            return dict(detail) if isinstance(detail, Mapping) else {"message": str(current)}
    return None


def numerical_failure_detail(exc: BaseException) -> dict[str, Any] | None:
    return failure_detail_of(exc, kind=NUMERICAL_FAILURE_KIND)


def reference_numerical_failure_detail(exc: BaseException) -> dict[str, Any] | None:
    return failure_detail_of(exc, kind=REFERENCE_NUMERICAL_FAILURE_KIND)


def normalize_failure_detail(detail: Mapping[str, Any] | None) -> dict[str, Any]:
    raw = dict(detail or {})
    kind = raw.get("kind")
    if kind not in NUMERICAL_FAILURE_KINDS:
        raise ValueError("unknown numerical failure kind")

    def _int(name: str) -> int:
        value = raw.get(name)
        if type(value) is not int or value < 0:
            raise ValueError(f"numerical failure requires actual non-negative {name}; missing work is incomplete")
        return value

    def _float(name: str) -> float:
        value = raw.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"numerical failure requires actual {name}")
        result = float(value)
        if not math.isfinite(result) or result < 0:
            raise ValueError(f"numerical failure requires finite non-negative {name}")
        return result

    envelope = {
        "numerical_failure_protocol": NUMERICAL_FAILURE_PROTOCOL_V1,
        "kind": kind,
        "instance": str(raw.get("instance", "")),
        "phase": str(raw.get("phase", "search")),
        "worker_id": _int("worker_id"),
        "location": str(raw.get("location", "")),
        "completed_batches": _int("completed_batches"),
        "seed_exposures": _int("seed_exposures"),
        "completed_epochs": _int("completed_epochs"),
        "elapsed_seconds": _float("elapsed_seconds"),
    }
    for name in ("fidelity_mode", "attempt_id"):
        if raw.get(name) is not None:
            envelope[name] = str(raw[name])
    return envelope


def require_finite_loss(loss: torch.Tensor, *, detail: Mapping[str, Any], reference: bool = False) -> float:
    value = float(loss.detach().item())
    if not math.isfinite(value):
        error_class = ReferenceNumericalFailure if reference else CandidateNumericalFailure
        raise error_class(
            f"non-finite training loss ({value}) at {detail.get('location', 'unknown location')}",
            detail={**dict(detail), "kind": NON_FINITE_LOSS},
        )
    return value


def require_finite_module_state(module: Any, *, detail: Mapping[str, Any], reference: bool = False) -> None:
    bad: list[str] = []
    for name, tensor in list(module.named_parameters()) + list(module.named_buffers()):
        if not torch.is_floating_point(tensor):
            continue
        if not bool(torch.isfinite(tensor.detach()).all()):
            bad.append(name)
    if bad:
        error_class = ReferenceNumericalFailure if reference else CandidateNumericalFailure
        raise error_class(
            f"non-finite model state in {sorted(bad)[:4]} at {detail.get('location', 'unknown location')}",
            detail={**dict(detail), "kind": NON_FINITE_STATE},
        )


def require_finite_logits(logits: torch.Tensor, *, detail: Mapping[str, Any]) -> torch.Tensor:
    if not bool(torch.isfinite(logits.detach()).all()):
        raise CandidateNumericalFailure(
            f"non-finite logits at {detail.get('location', 'unknown location')}",
            detail={**dict(detail), "kind": NON_FINITE_LOGITS},
        )
    return logits


__all__ = [
    "NUMERICAL_FAILURE_KIND",
    "NUMERICAL_FAILURE_KINDS",
    "NUMERICAL_FAILURE_PROTOCOL_V1",
    "NUMERICAL_FAILURE_PROTOCOLS",
    "NON_FINITE_LOGITS",
    "NON_FINITE_LOSS",
    "NON_FINITE_STATE",
    "REFERENCE_NUMERICAL_FAILURE_KIND",
    "CandidateNumericalFailure",
    "NumericalFailureError",
    "ReferenceNumericalFailure",
    "failure_detail_of",
    "normalize_failure_detail",
    "normalize_numerical_failure_protocol",
    "numerical_failure_detail",
    "reference_numerical_failure_detail",
    "require_finite_logits",
    "require_finite_loss",
    "require_finite_module_state",
]
