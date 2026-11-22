from __future__ import annotations
from pathlib import Path
import torch
from swiftgnas.datasets.simple import SimpleGraphDataset

_PLANETOID_NAMES = {"cora": "Cora", "pubmed": "PubMed", "citeseer": "CiteSeer"}


def load_planetoid_graph_dataset(name: str, *, root: str | Path = "dataset") -> SimpleGraphDataset:
    canonical_name = _PLANETOID_NAMES.get(name.lower())
    if canonical_name is None:
        supported = ", ".join(sorted(_PLANETOID_NAMES))
        raise ValueError(f"unsupported Planetoid dataset: {name!r}; supported: {supported}")
    try:
        from torch_geometric.datasets import Planetoid
    except ImportError as exc:
        raise RuntimeError("torch_geometric is required to load Planetoid datasets") from exc
    dataset = Planetoid(root=str(root), name=canonical_name)
    data = dataset[0]
    train_mask = _mask_vector(data.train_mask)
    val_mask = _mask_vector(data.val_mask)
    test_mask = _mask_vector(data.test_mask)
    return SimpleGraphDataset(
        x=data.x.float(),
        edge_index=data.edge_index.long(),
        labels=data.y.long(),
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_features=int(dataset.num_features),
        num_classes=int(dataset.num_classes),
        num_nodes=int(data.num_nodes),
    )


def _mask_vector(mask: torch.Tensor) -> torch.Tensor:
    if mask.dim() == 2:
        return mask[:, 0].bool()
    return mask.bool()
