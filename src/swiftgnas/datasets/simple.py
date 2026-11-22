from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import torch


@dataclass(slots=True)
class SimpleGraphDataset:
    x: torch.Tensor
    edge_index: torch.Tensor
    labels: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    num_features: int
    num_classes: int
    num_nodes: int
    feature_receipt: dict[str, Any] | None = None

    @property
    def domain(self) -> str:
        return "gnn"

    @property
    def input_shape(self) -> tuple[int, ...]:
        return (self.num_features,)

    def runtime_context(self) -> dict[str, torch.Tensor]:
        return {"edge_index": self.edge_index}

    def to(self, device: torch.device | str) -> SimpleGraphDataset:
        return SimpleGraphDataset(
            x=self.x.to(device),
            edge_index=self.edge_index.to(device),
            labels=self.labels.to(device),
            train_mask=self.train_mask.to(device),
            val_mask=self.val_mask.to(device),
            test_mask=self.test_mask.to(device),
            num_features=self.num_features,
            num_classes=self.num_classes,
            num_nodes=self.num_nodes,
            feature_receipt=self.feature_receipt,
        )


def create_simple_graph_dataset(
    *, num_nodes: int = 10, num_classes: int = 3, train_ratio: float = 0.6, val_ratio: float = 0.2
) -> SimpleGraphDataset:
    if num_nodes < 3:
        raise ValueError("num_nodes must be at least 3")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be less than 1")
    x = torch.eye(num_nodes, dtype=torch.float32)
    edges = []
    for index in range(num_nodes - 1):
        edges.append([index, index + 1])
        edges.append([index + 1, index])
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    labels = torch.tensor([index % num_classes for index in range(num_nodes)], dtype=torch.long)
    num_train = int(num_nodes * train_ratio)
    num_val = int(num_nodes * val_ratio)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[:num_train] = True
    val_mask[num_train : num_train + num_val] = True
    test_mask[num_train + num_val :] = True
    return SimpleGraphDataset(
        x=x,
        edge_index=edge_index,
        labels=labels,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_features=x.size(1),
        num_classes=num_classes,
        num_nodes=num_nodes,
    )
