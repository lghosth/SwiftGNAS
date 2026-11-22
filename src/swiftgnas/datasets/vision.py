from __future__ import annotations
import importlib
from pathlib import Path
from typing import Any
import torch
from swiftgnas.datasets.tensor import TensorClassificationDataset

_DATASET_ALIASES = {
    "mnist": "mnist",
    "fashion_mnist": "fashion_mnist",
    "fashionmnist": "fashion_mnist",
    "cifar10": "cifar10",
    "cifar_10": "cifar10",
}
_DATASET_CLASSES = {"mnist": "MNIST", "fashion_mnist": "FashionMNIST", "cifar10": "CIFAR10"}
_NUM_CLASSES = {"mnist": 10, "fashion_mnist": 10, "cifar10": 10}
_NORMALIZATION = {
    "mnist": ((0.1307,), (0.3081,)),
    "fashion_mnist": ((0.286,), (0.353,)),
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.247, 0.2435, 0.2616)),
}


def load_vision_classification_dataset(
    name: str,
    *,
    root: str | Path = "dataset",
    domain: str,
    download: bool = False,
    train_limit: int | None = 2000,
    val_limit: int | None = 500,
    test_limit: int | None = 500,
    seed: int = 0,
    normalize: bool = True,
) -> TensorClassificationDataset:
    canonical = _canonical_name(name)
    domain = _canonical_domain(domain)
    if canonical == "cifar10" and domain == "dnn":
        raise ValueError("cifar10 currently supports only cnn domain view")
    datasets = _import_torchvision_datasets()
    dataset_cls = getattr(datasets, _DATASET_CLASSES[canonical])
    train_source = dataset_cls(root=str(root), train=True, download=download)
    test_source = dataset_cls(root=str(root), train=False, download=download)
    train_images, train_labels = _extract_tensors(canonical, train_source)
    test_images, test_labels = _extract_tensors(canonical, test_source)
    train_idx, val_idx = _train_val_indices(len(train_labels), train_limit=train_limit, val_limit=val_limit, seed=seed)
    test_idx = _test_indices(len(test_labels), limit=test_limit, seed=seed)
    x = torch.cat([train_images[train_idx], train_images[val_idx], test_images[test_idx]], dim=0)
    labels = torch.cat([train_labels[train_idx], train_labels[val_idx], test_labels[test_idx]], dim=0)
    if normalize:
        x = _normalize(canonical, x)
    if domain == "dnn":
        x = x.flatten(start_dim=1)
        input_shape = (int(x.shape[1]),)
    else:
        input_shape = tuple((int(dim) for dim in x.shape[1:]))
    num_train = len(train_idx)
    num_val = len(val_idx)
    num_test = len(test_idx)
    total = num_train + num_val + num_test
    train_mask = torch.zeros(total, dtype=torch.bool)
    val_mask = torch.zeros(total, dtype=torch.bool)
    test_mask = torch.zeros(total, dtype=torch.bool)
    train_mask[:num_train] = True
    val_mask[num_train : num_train + num_val] = True
    test_mask[num_train + num_val :] = True
    return TensorClassificationDataset(
        domain=domain,
        x=x,
        labels=labels.to(torch.long),
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        input_shape=input_shape,
        num_classes=_NUM_CLASSES[canonical],
        num_samples=total,
    )


def _import_torchvision_datasets() -> Any:
    try:
        return importlib.import_module("torchvision.datasets")
    except ImportError as exc:
        raise ImportError(
            "torchvision is required for vision datasets; install project dependencies with: uv sync"
        ) from exc


def _canonical_name(name: str) -> str:
    normalized = name.lower().replace("-", "_")
    try:
        return _DATASET_ALIASES[normalized]
    except KeyError as exc:
        raise ValueError(f"unsupported vision dataset: {name!r}; supported: mnist, fashion_mnist, cifar10") from exc


def _canonical_domain(domain: str) -> str:
    normalized = domain.lower()
    if normalized not in {"dnn", "cnn"}:
        raise ValueError(f"vision datasets support only dnn/cnn domains, got {domain!r}")
    return normalized


def _extract_tensors(canonical: str, dataset: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if not hasattr(dataset, "data") or not hasattr(dataset, "targets"):
        raise ValueError(f"torchvision dataset {type(dataset).__name__} must expose data and targets")
    x = torch.as_tensor(dataset.data)
    labels = torch.as_tensor(dataset.targets, dtype=torch.long)
    if canonical in {"mnist", "fashion_mnist"}:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        elif x.ndim == 4 and x.shape[-1] == 1:
            x = x.permute(0, 3, 1, 2)
        elif x.ndim != 4:
            raise ValueError(f"{canonical} data must have shape [N,H,W] or [N,1,H,W], got {tuple(x.shape)}")
    elif canonical == "cifar10":
        if x.ndim != 4:
            raise ValueError(f"cifar10 data must have shape [N,H,W,C] or [N,C,H,W], got {tuple(x.shape)}")
        if x.shape[-1] in {1, 3}:
            x = x.permute(0, 3, 1, 2)
    else:
        raise ValueError(f"unsupported vision dataset: {canonical!r}")
    x = x.to(torch.float32)
    if x.numel() and float(x.max()) > 1.0:
        x = x / 255.0
    if x.shape[0] != labels.shape[0]:
        raise ValueError(f"data/target length mismatch: {x.shape[0]} != {labels.shape[0]}")
    return (x.contiguous(), labels.contiguous())


def _normalize(canonical: str, x: torch.Tensor) -> torch.Tensor:
    mean_values, std_values = _NORMALIZATION[canonical]
    mean = torch.tensor(mean_values, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
    std = torch.tensor(std_values, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
    return (x - mean) / std


def _train_val_indices(
    total: int, *, train_limit: int | None, val_limit: int | None, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if total < 2:
        raise ValueError("train split must contain at least two samples for train/val")
    if train_limit is None and val_limit is None:
        raise ValueError("train_limit and val_limit cannot both be None because train and val share one split")
    generator = torch.Generator().manual_seed(seed)
    shuffled = torch.randperm(total, generator=generator)
    if train_limit is None:
        num_val = _checked_limit(val_limit, total, "val_limit")
        num_train = total - num_val
    elif val_limit is None:
        num_train = _checked_limit(train_limit, total, "train_limit")
        num_val = total - num_train
    else:
        num_train = _checked_limit(train_limit, total, "train_limit")
        num_val = _checked_limit(val_limit, total - num_train, "val_limit")
    if num_train < 1 or num_val < 1:
        raise ValueError(f"train and val splits must be non-empty, got train={num_train}, val={num_val}")
    return (shuffled[:num_train], shuffled[num_train : num_train + num_val])


def _test_indices(total: int, *, limit: int | None, seed: int) -> torch.Tensor:
    if total < 1:
        raise ValueError("test split must contain at least one sample")
    generator = torch.Generator().manual_seed(seed)
    shuffled = torch.randperm(total, generator=generator)
    num_test = _checked_limit(limit, total, "test_limit")
    if num_test < 1:
        raise ValueError("test split must be non-empty")
    return shuffled[:num_test]


def _checked_limit(limit: int | None, available: int, field_name: str) -> int:
    if limit is None:
        return available
    if not isinstance(limit, int):
        raise ValueError(f"{field_name} must be an integer or None")
    if limit < 1:
        raise ValueError(f"{field_name} must be at least 1")
    if limit > available:
        raise ValueError(f"{field_name}={limit} exceeds available samples {available}")
    return limit
