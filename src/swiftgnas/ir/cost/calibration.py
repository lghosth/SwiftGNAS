from __future__ import annotations
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from swiftgnas.ir.cost.formulas import CostVector

KAPPA_MIN = 0.1
KAPPA_MAX = 10.0
KAPPA_DEFAULT = 1.0


@dataclass(frozen=True)
class CalibrationResult:
    alpha_compute: float
    beta_memory: float
    gamma_comm: float
    delta: float
    rank: int
    residual_sum_squares: float
    kappas: Mapping[str, float] = field(default_factory=dict)
    kappa_sample_counts: Mapping[str, int] = field(default_factory=dict)

    def predict(self, cost: CostVector) -> float:
        return (
            self.alpha_compute * cost.compute_flops
            + self.beta_memory * cost.memory_bytes
            + self.gamma_comm * cost.comm_volume
            + self.delta
        )

    def base_seconds(self, cost: CostVector) -> float:
        return self.predict(cost)

    def predict_with_kappa(
        self, cost: CostVector, group_key: str | None = None, group_key2: str | None = None
    ) -> float:
        base = self.predict(cost)
        has_k1 = group_key is not None and group_key in self.kappas
        has_k2 = group_key2 is not None and group_key2 in self.kappas
        if not (has_k1 or has_k2):
            return base
        k1 = self.kappas[group_key] if has_k1 else KAPPA_DEFAULT
        if group_key2 is None:
            return self.delta + k1 * (base - self.delta)
        k2 = self.kappas[group_key2] if has_k2 else KAPPA_DEFAULT
        return k1 * k2 * base

    def as_dict(self) -> dict[str, Any]:
        return {
            "alpha_compute": self.alpha_compute,
            "beta_memory": self.beta_memory,
            "gamma_comm": self.gamma_comm,
            "delta": self.delta,
            "rank": self.rank,
            "residual_sum_squares": self.residual_sum_squares,
            "kappas": dict(self.kappas),
            "kappa_sample_counts": dict(self.kappa_sample_counts),
        }


def calibrate_linear_model(costs: Sequence[CostVector], targets: Sequence[float]) -> CalibrationResult:
    if len(costs) != len(targets):
        raise ValueError("cost and target lengths must match")
    if not costs:
        raise ValueError("calibration requires at least one sample")
    import numpy as np

    matrix = np.asarray([[cost.compute_flops, cost.memory_bytes, cost.comm_volume, 1.0] for cost in costs], dtype=float)
    y = np.asarray(targets, dtype=float)
    coeffs, residuals, rank, _singular_values = np.linalg.lstsq(matrix, y, rcond=None)
    residual_sum = float(residuals[0]) if len(residuals) else float(((matrix @ coeffs - y) ** 2).sum())
    return CalibrationResult(
        alpha_compute=float(coeffs[0]),
        beta_memory=float(coeffs[1]),
        gamma_comm=float(coeffs[2]),
        delta=float(coeffs[3]),
        rank=int(rank),
        residual_sum_squares=residual_sum,
    )


def update_kappas(
    calibration: CalibrationResult,
    samples: Sequence[tuple[CostVector, str, float]],
    *,
    ridge_alpha: float = 0.0,
    min_samples_per_group: int = 3,
) -> CalibrationResult:
    if not samples:
        return calibration
    import numpy as np

    group_keys: list[str] = []
    group_index: dict[str, int] = {}
    group_counts: dict[str, int] = {}
    for _cost, key, _actual in samples:
        if key not in group_index:
            group_index[key] = len(group_keys)
            group_keys.append(key)
            group_counts[key] = 0
        group_counts[key] += 1
    eligible_keys = [k for k in group_keys if group_counts[k] >= min_samples_per_group]
    if not eligible_keys:
        return calibration
    eligible_index = {k: i for i, k in enumerate(eligible_keys)}
    n = len(samples)
    g = len(eligible_keys)
    X = np.zeros((n, g), dtype=float)
    y = np.zeros(n, dtype=float)
    for i, (cost, key, actual) in enumerate(samples):
        base = calibration.base_seconds(cost) - calibration.delta
        y[i] = actual - calibration.delta - base
        if key in eligible_index:
            X[i, eligible_index[key]] = base
    try:
        from sklearn.linear_model import Ridge
    except ImportError:
        sklearn_available = False
    else:
        sklearn_available = True
    XtX = X.T @ X
    data_scale = float(np.trace(XtX)) / max(g, 1)
    effective_alpha = ridge_alpha * data_scale if data_scale > 0 else ridge_alpha
    if sklearn_available:
        model = Ridge(alpha=effective_alpha, positive=False, fit_intercept=False)
        model.fit(X, y)
        fitted_epsilons = model.coef_
    else:
        XtX_reg = XtX + effective_alpha * np.eye(g)
        Xty = X.T @ y
        fitted_epsilons = np.linalg.solve(XtX_reg, Xty)
    new_kappas = dict(calibration.kappas)
    new_counts = dict(calibration.kappa_sample_counts)
    for key in eligible_keys:
        idx = eligible_index[key]
        kappa = 1.0 + float(fitted_epsilons[idx])
        kappa = max(KAPPA_MIN, min(KAPPA_MAX, kappa))
        new_kappas[key] = kappa
        new_counts[key] = group_counts[key]
    for key in group_keys:
        if key not in new_kappas:
            new_kappas[key] = calibration.kappas.get(key, KAPPA_DEFAULT)
            new_counts[key] = group_counts.get(key, 0)
    return CalibrationResult(
        alpha_compute=calibration.alpha_compute,
        beta_memory=calibration.beta_memory,
        gamma_comm=calibration.gamma_comm,
        delta=calibration.delta,
        rank=calibration.rank,
        residual_sum_squares=calibration.residual_sum_squares,
        kappas=new_kappas,
        kappa_sample_counts=new_counts,
    )


def update_kappas_factorized(
    calibration: CalibrationResult,
    samples: Sequence[tuple[CostVector, str, str, float]],
    *,
    ridge_alpha: float = 0.1,
    min_samples_per_group: int = 3,
) -> CalibrationResult:
    if not samples:
        return calibration
    import numpy as np

    suffix_counts: dict[str, int] = {}
    prefix_counts: dict[str, int] = {}
    for _cost, skey, pkey, _actual in samples:
        suffix_counts[skey] = suffix_counts.get(skey, 0) + 1
        prefix_counts[pkey] = prefix_counts.get(pkey, 0) + 1
    eligible_suffix = [k for k, n in suffix_counts.items() if n >= min_samples_per_group]
    eligible_prefix = [k for k, n in prefix_counts.items() if n >= min_samples_per_group]
    if not eligible_suffix or not eligible_prefix:
        return calibration
    s_idx = {k: i for i, k in enumerate(eligible_suffix)}
    p_idx = {k: i for i, k in enumerate(eligible_prefix)}
    n_s = len(eligible_suffix)
    width = n_s + len(eligible_prefix)
    rows: list[list[float]] = []
    y_vals: list[float] = []
    for cost, skey, pkey, actual in samples:
        if skey not in s_idx or pkey not in p_idx:
            continue
        base = calibration.predict(cost)
        if base <= 0:
            continue
        ratio = float(actual) / base
        row = [0.0] * width
        row[s_idx[skey]] = 1.0
        row[n_s + p_idx[pkey]] = 1.0
        rows.append(row)
        y_vals.append(float(np.log(ratio)))
    if not rows:
        return calibration
    x_mat = np.asarray(rows, dtype=float)
    y_vec = np.asarray(y_vals, dtype=float)
    xtx = x_mat.T @ x_mat
    data_scale = float(np.trace(xtx)) / max(width, 1)
    effective_alpha = ridge_alpha * data_scale if data_scale > 0 else ridge_alpha
    try:
        effects = np.linalg.solve(xtx + effective_alpha * np.eye(width), x_mat.T @ y_vec)
    except np.linalg.LinAlgError:
        effects, *_ = np.linalg.lstsq(x_mat, y_vec, rcond=None)
    new_kappas = dict(calibration.kappas)
    new_counts = dict(calibration.kappa_sample_counts)
    for k in eligible_suffix:
        kappa = max(KAPPA_MIN, min(KAPPA_MAX, float(np.exp(effects[s_idx[k]]))))
        new_kappas[f"suffix:{k}"] = kappa
        new_counts[f"suffix:{k}"] = suffix_counts[k]
    for k in eligible_prefix:
        kappa = max(KAPPA_MIN, min(KAPPA_MAX, float(np.exp(effects[n_s + p_idx[k]]))))
        new_kappas[f"prefix:{k}"] = kappa
        new_counts[f"prefix:{k}"] = prefix_counts[k]
    return CalibrationResult(
        alpha_compute=calibration.alpha_compute,
        beta_memory=calibration.beta_memory,
        gamma_comm=calibration.gamma_comm,
        delta=calibration.delta,
        rank=calibration.rank,
        residual_sum_squares=calibration.residual_sum_squares,
        kappas=new_kappas,
        kappa_sample_counts=new_counts,
    )


def calibration_result_from_dict(data: Mapping[str, Any]) -> CalibrationResult:
    return CalibrationResult(
        alpha_compute=float(data["alpha_compute"]),
        beta_memory=float(data["beta_memory"]),
        gamma_comm=float(data["gamma_comm"]),
        delta=float(data["delta"]),
        rank=int(data.get("rank", 0)),
        residual_sum_squares=float(data.get("residual_sum_squares", 0.0)),
        kappas=dict(data.get("kappas", {})),
        kappa_sample_counts=dict(data.get("kappa_sample_counts", {})),
    )


def save_calibration(
    calibration: CalibrationResult,
    path: Path,
    *,
    registry_hash: str = "",
    device_class: str = "",
    execution_mode: str = "",
    code_version: str = "",
) -> None:
    payload = {
        **calibration.as_dict(),
        "_version": {
            "registry_hash": registry_hash,
            "device_class": device_class,
            "execution_mode": execution_mode,
            "code_version": code_version,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def load_calibration(
    path: Path,
    *,
    expected_registry_hash: str | None = None,
    expected_device_class: str | None = None,
    expected_execution_mode: str | None = None,
) -> CalibrationResult:
    data = json.loads(path.read_text(encoding="utf-8"))
    version = data.get("_version", {})
    if expected_registry_hash is not None:
        stored_hash = version.get("registry_hash", "")
        if stored_hash and stored_hash != expected_registry_hash:
            raise ValueError(
                f"calibration registry_hash mismatch: stored={stored_hash!r} expected={expected_registry_hash!r}"
            )
    if expected_device_class is not None:
        stored_device = version.get("device_class", "")
        if stored_device and stored_device != expected_device_class:
            raise ValueError(
                f"calibration device_class mismatch: stored={stored_device!r} expected={expected_device_class!r}"
            )
    if expected_execution_mode is not None:
        stored_mode = version.get("execution_mode", "")
        if stored_mode and stored_mode != expected_execution_mode:
            raise ValueError(
                f"calibration execution_mode mismatch: stored={stored_mode!r} expected={expected_execution_mode!r}"
            )
    return calibration_result_from_dict(data)


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or len(a) < 2:
        return 0.0
    ra, rb = (_rank_indices(a), _rank_indices(b))
    mean_ra = _mean(ra)
    mean_rb = _mean(rb)
    cov = sum(((ra[i] - mean_ra) * (rb[i] - mean_rb) for i in range(len(a))))
    var_a = sum(((value - mean_ra) ** 2 for value in ra))
    var_b = sum(((value - mean_rb) ** 2 for value in rb))
    if var_a <= 0 or var_b <= 0:
        return 0.0
    return cov / math.sqrt(var_a * var_b)


def mape(targets: Sequence[float], predictions: Sequence[float]) -> float | None:
    errors = [abs((predicted - target) / target) for target, predicted in zip(targets, predictions) if target != 0]
    return _mean(errors) if errors else None


def r_squared(targets: Sequence[float], predictions: Sequence[float]) -> float:
    if len(targets) != len(predictions) or not targets:
        return 0.0
    mean_target = _mean(targets)
    total = sum(((target - mean_target) ** 2 for target in targets))
    if total <= 0:
        return 0.0
    residual = sum(((target - predicted) ** 2 for target, predicted in zip(targets, predictions)))
    return 1.0 - residual / total


def _rank_indices(scores: Sequence[float]) -> list[float]:
    order = sorted(range(len(scores)), key=lambda index: scores[index])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        shared_rank = (i + j) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = shared_rank
        i = j + 1
    return ranks


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
