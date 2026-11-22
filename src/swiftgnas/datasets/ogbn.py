from __future__ import annotations
from pathlib import Path
import torch
from swiftgnas.datasets.simple import SimpleGraphDataset

_OGBN_NAMES = {
    "ogbn_arxiv": "ogbn-arxiv",
    "ogbn-arxiv": "ogbn-arxiv",
    "arxiv": "ogbn-arxiv",
    "ogbn_products": "ogbn-products",
    "ogbn-products": "ogbn-products",
    "products": "ogbn-products",
}


def load_ogbn_graph_dataset(
    name: str, *, root: str | Path = "dataset", make_undirected: bool = True
) -> SimpleGraphDataset:
    canonical_name = _OGBN_NAMES.get(name.lower())
    if canonical_name is None:
        supported = ", ".join(sorted(_OGBN_NAMES))
        raise ValueError(f"unsupported OGB dataset: {name!r}; supported: {supported}")
    try:
        from ogb.nodeproppred import PygNodePropPredDataset
    except ImportError as exc:
        raise RuntimeError("ogb is required to load ogbn datasets; install with `pip install ogb`") from exc
    dataset = PygNodePropPredDataset(name=canonical_name, root=str(root))
    data = dataset[0]
    split_idx = dataset.get_idx_split()
    num_nodes = int(data.num_nodes)
    edge_index = data.edge_index.long()
    if make_undirected:
        edge_index = _to_undirected(edge_index, num_nodes)
    labels = data.y.view(-1).long()
    train_mask = _index_to_mask(split_idx["train"], num_nodes)
    val_mask = _index_to_mask(split_idx["valid"], num_nodes)
    test_mask = _index_to_mask(split_idx["test"], num_nodes)
    return SimpleGraphDataset(
        x=data.x.float(),
        edge_index=edge_index,
        labels=labels,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_features=int(data.x.size(1)),
        num_classes=int(dataset.num_classes),
        num_nodes=num_nodes,
    )


def _index_to_mask(index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    mask = torch.zeros(num_nodes, dtype=torch.bool)
    mask[index.view(-1).long()] = True
    return mask


def _to_undirected(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    reversed_edges = edge_index.flip(0)
    both = torch.cat([edge_index, reversed_edges], dim=1)
    keys = both[0] * num_nodes + both[1]
    unique_keys = torch.unique(keys)
    src = (unique_keys // num_nodes).long()
    dst = (unique_keys % num_nodes).long()
    return torch.stack([src, dst], dim=0).contiguous()
