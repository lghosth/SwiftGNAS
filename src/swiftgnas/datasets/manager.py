from __future__ import annotations
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from swiftgnas.datasets.ogbn import load_ogbn_graph_dataset
from swiftgnas.datasets.planetoid import load_planetoid_graph_dataset
from swiftgnas.datasets.protocol import SearchDataset
from swiftgnas.datasets.pyg_builtin import load_pyg_graph_dataset
from swiftgnas.datasets.simple import SimpleGraphDataset, create_simple_graph_dataset
from swiftgnas.datasets.tensor import create_toy_cnn_dataset, create_toy_dnn_dataset
from swiftgnas.datasets.vision import load_vision_classification_dataset

_VISION_DATASETS = {"mnist", "fashion_mnist", "fashionmnist", "cifar10", "cifar_10"}
_OGBN_DATASETS = {"ogbn_arxiv", "ogbn-arxiv", "arxiv", "ogbn_products", "ogbn-products", "products"}
_PYG_DATASETS = {
    "flickr",
    "reddit",
    "amazon-computers",
    "amazon-photo",
    "amazon_computers",
    "amazon_photo",
    "coauthor-cs",
    "coauthor-physics",
    "coauthor_cs",
    "coauthor_physics",
}


def load_graph_dataset(
    name: str, *, root: str | Path = "dataset", options: Mapping[str, Any] | None = None
) -> SimpleGraphDataset:
    normalized = name.lower()
    dataset_options = dict(options or {})
    if normalized == "simple":
        allowed = {"num_nodes", "num_classes", "train_ratio", "val_ratio"}
        unknown = sorted(set(dataset_options) - allowed)
        if unknown:
            raise ValueError(f"unsupported simple dataset options: {unknown}")
        return create_simple_graph_dataset(**dataset_options)
    if normalized in {"cora", "pubmed", "citeseer"}:
        if dataset_options:
            raise ValueError(f"dataset {name!r} does not accept options yet")
        return load_planetoid_graph_dataset(normalized, root=root)
    if normalized in _OGBN_DATASETS:
        allowed = {"make_undirected"}
        unknown = sorted(set(dataset_options) - allowed)
        if unknown:
            raise ValueError(f"unsupported ogbn dataset options: {unknown}")
        return load_ogbn_graph_dataset(name, root=root, **dataset_options)
    if normalized in _PYG_DATASETS:
        if dataset_options:
            raise ValueError(f"dataset {name!r} does not accept options yet")
        return load_pyg_graph_dataset(normalized, root=root)
    raise ValueError(
        f"unsupported dataset: {name!r}; supported: simple, cora, pubmed, citeseer, ogbn-arxiv, ogbn-products, flickr, reddit, amazon-computers, amazon-photo, coauthor-cs, coauthor-physics"
    )


def load_search_dataset(
    name: str,
    *,
    root: str | Path = "dataset",
    options: Mapping[str, Any] | None = None,
    expected_domain: str | None = None,
) -> SearchDataset:
    normalized = name.lower().replace("-", "_")
    dataset_options = dict(options or {})
    option_domain = dataset_options.pop("domain", None)
    requested_domain = _resolve_requested_domain(expected_domain, option_domain)
    if normalized in {"simple", "cora", "pubmed", "citeseer"}:
        _ensure_expected_domain("gnn", requested_domain)
        return load_graph_dataset(name, root=root, options=dataset_options)
    if normalized in _OGBN_DATASETS:
        _ensure_expected_domain("gnn", requested_domain)
        return load_graph_dataset(name, root=root, options=dataset_options)
    if normalized in _PYG_DATASETS:
        _ensure_expected_domain("gnn", requested_domain)
        return load_graph_dataset(name, root=root, options=dataset_options)
    if normalized in {"toy_dnn", "dnn_toy"}:
        _ensure_expected_domain("dnn", requested_domain)
        allowed = {"num_samples", "num_features", "num_classes", "train_ratio", "val_ratio", "seed"}
        unknown = sorted(set(dataset_options) - allowed)
        if unknown:
            raise ValueError(f"unsupported toy_dnn dataset options: {unknown}")
        return create_toy_dnn_dataset(**dataset_options)
    if normalized in {"toy_cnn", "cnn_toy"}:
        _ensure_expected_domain("cnn", requested_domain)
        allowed = {"num_samples", "channels", "height", "width", "num_classes", "train_ratio", "val_ratio", "seed"}
        unknown = sorted(set(dataset_options) - allowed)
        if unknown:
            raise ValueError(f"unsupported toy_cnn dataset options: {unknown}")
        return create_toy_cnn_dataset(**dataset_options)
    if normalized in _VISION_DATASETS:
        if requested_domain is None:
            raise ValueError(f"vision dataset {name!r} requires expected_domain or options.domain")
        allowed = {"download", "train_limit", "val_limit", "test_limit", "seed", "normalize"}
        unknown = sorted(set(dataset_options) - allowed)
        if unknown:
            raise ValueError(f"unsupported {name!r} dataset options: {unknown}")
        return load_vision_classification_dataset(normalized, root=root, domain=requested_domain, **dataset_options)
    raise ValueError(
        f"unsupported dataset: {name!r}; supported: simple, cora, pubmed, citeseer, ogbn-arxiv, ogbn-products, flickr, reddit, toy_dnn, toy_cnn, mnist, fashion_mnist, cifar10"
    )


def _resolve_requested_domain(expected_domain: str | None, option_domain: Any) -> str | None:
    expected = _normalize_domain(expected_domain, "expected_domain") if expected_domain is not None else None
    option = _normalize_domain(option_domain, "options.domain") if option_domain is not None else None
    if expected is not None and option is not None and (expected != option):
        raise ValueError(f"options.domain {option!r} does not match expected domain {expected!r}")
    return expected or option


def _ensure_expected_domain(actual_domain: str, expected_domain: str | None) -> None:
    if expected_domain is None:
        return
    expected = _normalize_domain(expected_domain, "expected_domain")
    if actual_domain != expected:
        raise ValueError(f"dataset domain {actual_domain!r} does not match expected domain {expected!r}")


def _normalize_domain(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.lower()
