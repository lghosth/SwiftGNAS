from __future__ import annotations
import hashlib
import math
from typing import Any
import torch

POLICY_ROW_NORMALIZE_NONNEG_V1 = "row_normalize_nonneg_v1"
POLICY_AS_STORED_V1 = "as_stored_v1"
FEATURE_RECEIPT_SCHEMA = "unisearch.feature_policy_receipt.v1"
MIN_NORMALIZED_CONTRAST_V1 = 0.2
_POLICY_BY_DATASET = {
    "flickr": POLICY_ROW_NORMALIZE_NONNEG_V1,
    "amazon-computers": POLICY_ROW_NORMALIZE_NONNEG_V1,
    "amazon-photo": POLICY_ROW_NORMALIZE_NONNEG_V1,
    "coauthor-cs": POLICY_ROW_NORMALIZE_NONNEG_V1,
    "coauthor-physics": POLICY_ROW_NORMALIZE_NONNEG_V1,
    "reddit": POLICY_AS_STORED_V1,
}


class FeaturePolicyViolation(ValueError):
    pass


class DegenerateFeatureNormalization(FeaturePolicyViolation):
    pass


def feature_policy_for_dataset(dataset: str) -> str:
    canonical = dataset.lower().replace("_", "-")
    try:
        return _POLICY_BY_DATASET[canonical]
    except KeyError as exc:
        raise FeaturePolicyViolation(f"dataset={dataset!r}: no explicit feature policy") from exc


def row_normalize_nonnegative_features_v1(x: torch.Tensor) -> torch.Tensor:
    return x / x.sum(-1, keepdim=True).clamp_min(1.0)


def _float32_digest(x_cpu: torch.Tensor) -> str:
    array = x_cpu.detach().to(torch.float32).contiguous().numpy().astype("<f4", copy=False)
    view = memoryview(array).cast("B")
    digest = hashlib.sha256()
    for offset in range(0, len(view), 8 * 1024 * 1024):
        digest.update(view[offset : offset + 8 * 1024 * 1024])
    return digest.hexdigest()


def _feature_stats(x_cpu: torch.Tensor) -> dict[str, float]:
    std = x_cpu.std(dim=0, correction=0)
    mean_abs = x_cpu.abs().mean(dim=0)
    denominator = torch.where(mean_abs > 0, mean_abs, torch.ones_like(mean_abs))
    return {
        "min": float(x_cpu.min()),
        "max": float(x_cpu.max()),
        "rowsum_mean": float(x_cpu.sum(-1).mean()),
        "contrast": float((std / denominator).median()),
    }


def apply_feature_policy(x: torch.Tensor, policy: str, *, dataset: str) -> tuple[torch.Tensor, dict[str, Any]]:
    if policy not in {POLICY_ROW_NORMALIZE_NONNEG_V1, POLICY_AS_STORED_V1}:
        raise FeaturePolicyViolation(f"dataset={dataset!r}: unknown feature policy {policy!r}")
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.numel() == 0 or (not x.is_floating_point()):
        raise FeaturePolicyViolation(f"dataset={dataset!r}: expected a nonempty floating feature matrix")
    if not bool(torch.isfinite(x).all()):
        raise FeaturePolicyViolation(f"dataset={dataset!r}: nonfinite feature input")
    input_min = float(x.min())
    if policy == POLICY_ROW_NORMALIZE_NONNEG_V1 and input_min < 0:
        raise FeaturePolicyViolation(
            f"dataset={dataset!r}: min={input_min:.9g} < 0 for {policy}; centered features must use {POLICY_AS_STORED_V1}"
        )
    with torch.no_grad():
        input_cpu = x.detach().to(device="cpu", dtype=torch.float32)
        if not bool(torch.isfinite(input_cpu).all()):
            raise FeaturePolicyViolation(f"dataset={dataset!r}: features overflow float32 receipt representation")
        if policy == POLICY_ROW_NORMALIZE_NONNEG_V1 and (not bool(torch.isfinite(x.sum(-1)).all())):
            raise FeaturePolicyViolation(f"dataset={dataset!r}: nonfinite row sums before normalization")
        output = x if policy == POLICY_AS_STORED_V1 else row_normalize_nonnegative_features_v1(x)
        output_cpu = input_cpu if output is x else output.detach().to(device="cpu", dtype=torch.float32)
        if not bool(torch.isfinite(output_cpu).all()):
            raise FeaturePolicyViolation(f"dataset={dataset!r}: nonfinite feature output")
        stats = _feature_stats(output_cpu)
        if not all((math.isfinite(value) for value in stats.values())):
            raise FeaturePolicyViolation(f"dataset={dataset!r}: nonfinite feature statistics")
        if policy == POLICY_ROW_NORMALIZE_NONNEG_V1 and stats["contrast"] < MIN_NORMALIZED_CONTRAST_V1:
            raise DegenerateFeatureNormalization(
                f"dataset={dataset!r}: contrast={stats['contrast']:.9g} < {MIN_NORMALIZED_CONTRAST_V1} after {policy}; suspected feature collapse (check global min-shift/centering)"
            )
        input_digest = _float32_digest(input_cpu)
        output_digest = input_digest if output is x else _float32_digest(output_cpu)
    receipt = {
        "schema": FEATURE_RECEIPT_SCHEMA,
        "dataset": dataset.lower().replace("_", "-"),
        "policy": policy,
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        **stats,
        "input_min": input_min,
        "input_digest": input_digest,
        "output_digest": output_digest,
        "digest_encoding": "sha256-float32-little-endian-c-order-full-v1",
        "stats_scope": "all_nodes_all_columns_float32_population_std_zero_column_ratio0_v1",
    }
    return (output, receipt)
