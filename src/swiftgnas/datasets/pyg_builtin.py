from __future__ import annotations
from pathlib import Path
import torch
from swiftgnas.datasets.feature_norm import apply_feature_policy, feature_policy_for_dataset
from swiftgnas.datasets.simple import SimpleGraphDataset

_PYG_DATASETS = {"flickr": "Flickr", "reddit": "Reddit"}
_AMAZON_DATASETS = {
    "amazon-computers": "Computers",
    "amazon-photo": "Photo",
    "amazon_computers": "Computers",
    "amazon_photo": "Photo",
}
_COAUTHOR_DATASETS = {
    "coauthor-cs": "CS",
    "coauthor-physics": "Physics",
    "coauthor_cs": "CS",
    "coauthor_physics": "Physics",
}


def _make_random_split(
    num_nodes: int,
    num_classes: int,
    labels: torch.Tensor,
    *,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import numpy as np

    rng = np.random.RandomState(seed)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    for cls in range(num_classes):
        idx = np.where(labels.numpy() == cls)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio))
        train_mask[torch.tensor(idx[:n_train])] = True
        val_mask[torch.tensor(idx[n_train : n_train + n_val])] = True
        test_mask[torch.tensor(idx[n_train + n_val :])] = True
    return (train_mask, val_mask, test_mask)


def load_pyg_graph_dataset(name: str, *, root: str | Path = "dataset") -> SimpleGraphDataset:
    canonical = _PYG_DATASETS.get(name.lower())
    amazon_name = _AMAZON_DATASETS.get(name.lower())
    coauthor_name = _COAUTHOR_DATASETS.get(name.lower())
    if canonical is None and amazon_name is None and (coauthor_name is None):
        supported = ", ".join(sorted(list(_PYG_DATASETS) + list(_AMAZON_DATASETS) + list(_COAUTHOR_DATASETS)))
        raise ValueError(f"unsupported PyG dataset: {name!r}; supported: {supported}")
    try:
        from torch_geometric.datasets import Amazon, Coauthor, Flickr, Reddit
    except ImportError as exc:
        raise RuntimeError(
            "torch_geometric is required to load PyG datasets; install with `pip install torch_geometric`"
        ) from exc
    if canonical:
        dataset_root = Path(root) / canonical
        dataset_cls = Flickr if canonical == "Flickr" else Reddit
        dataset = dataset_cls(root=str(dataset_root))
        data = dataset[0]
        features, feature_receipt = apply_feature_policy(data.x.float(), feature_policy_for_dataset(name), dataset=name)
        num_nodes = int(data.num_nodes)
        edge_index = data.edge_index.long()
        labels = data.y.view(-1).long()
        train_mask = data.train_mask.bool()
        val_mask = data.val_mask.bool() if hasattr(data, "val_mask") else torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = data.test_mask.bool() if hasattr(data, "test_mask") else torch.zeros(num_nodes, dtype=torch.bool)
        return SimpleGraphDataset(
            x=features,
            edge_index=edge_index,
            labels=labels,
            train_mask=train_mask,
            val_mask=val_mask,
            test_mask=test_mask,
            num_features=int(features.size(1)),
            num_classes=int(dataset.num_classes),
            num_nodes=num_nodes,
            feature_receipt=feature_receipt,
        )
    if amazon_name is not None:
        dataset_root = Path(root) / "Amazon" / amazon_name
        dataset = Amazon(root=str(dataset_root), name=amazon_name)
        data = dataset[0]
        features, feature_receipt = apply_feature_policy(data.x.float(), feature_policy_for_dataset(name), dataset=name)
        num_nodes = int(data.num_nodes)
        edge_index = data.edge_index.long()
        labels = data.y.view(-1).long()
        num_classes = int(labels.max().item()) + 1
        train_mask, val_mask, test_mask = _make_random_split(num_nodes, num_classes, labels, seed=42)
        return SimpleGraphDataset(
            x=features,
            edge_index=edge_index,
            labels=labels,
            train_mask=train_mask,
            val_mask=val_mask,
            test_mask=test_mask,
            num_features=int(features.size(1)),
            num_classes=num_classes,
            num_nodes=num_nodes,
            feature_receipt=feature_receipt,
        )
    dataset_root = Path(root) / "Coauthor" / coauthor_name
    dataset = Coauthor(root=str(dataset_root), name=coauthor_name)
    data = dataset[0]
    features, feature_receipt = apply_feature_policy(data.x.float(), feature_policy_for_dataset(name), dataset=name)
    num_nodes = int(data.num_nodes)
    edge_index = data.edge_index.long()
    labels = data.y.view(-1).long()
    num_classes = int(labels.max().item()) + 1
    train_mask, val_mask, test_mask = _make_random_split(num_nodes, num_classes, labels, seed=42)
    return SimpleGraphDataset(
        x=features,
        edge_index=edge_index,
        labels=labels,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_features=int(features.size(1)),
        num_classes=num_classes,
        num_nodes=num_nodes,
        feature_receipt=feature_receipt,
    )
