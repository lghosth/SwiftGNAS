import os
import torch
import shutil
from typing import Tuple
from torch_geometric.datasets import Planetoid, Amazon, Reddit, Flickr
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.data import Dataset, Data
import torch_geometric.transforms as T

SUPPORTED_DATASETS = ["Cora", "PubMed", "Amazon-Computers", "Reddit", "ogbn-products", "ogbn-arxiv", "Flickr"]
DATASET_SPLIT_SEED = 56


def get_dataset(
    name: str,
    root: str = "dataset",
    force_reload: bool = False,
    train_ratio: float = 0.0,
    val_ratio: float = 0.0,
    test_ratio: float = 0.0,
) -> Tuple[Dataset, Data]:
    import random
    import numpy as np

    _torch_rng_state = torch.get_rng_state()
    _random_state = random.getstate()
    _np_state = np.random.get_state()
    torch.manual_seed(DATASET_SPLIT_SEED)
    random.seed(DATASET_SPLIT_SEED)
    np.random.seed(DATASET_SPLIT_SEED)
    if name not in SUPPORTED_DATASETS:
        raise ValueError(f"不支持的数据集: '{name}'. 支持列表: {SUPPORTED_DATASETS}")
    dataset_path = os.path.join(root, name)
    if force_reload and os.path.exists(dataset_path):
        print(f"检测到 force_reload=True, 正在删除旧数据: {dataset_path}")
        shutil.rmtree(dataset_path)
    print(f"正在从 '{dataset_path}' 加载/下载数据集 '{name}'...")
    if name in ["Cora", "Citeseer", "PubMed"]:
        dataset = Planetoid(
            root=root,
            name=name,
            transform=T.Compose(
                [T.NormalizeFeatures(), T.RandomNodeSplit(split="train_rest", num_val=0.1, num_test=0.1)]
            ),
        )
    elif name in ["Amazon-Computers", "Photo"]:
        if name == "Amazon-Computers":
            name = f"computers"
        dataset = Amazon(
            root=root,
            name=name,
            transform=T.Compose(
                [T.NormalizeFeatures(), T.RandomNodeSplit(split="train_rest", num_val=0.1, num_test=0.1)]
            ),
        )
    elif name == "Reddit":
        root = os.path.join(root, name)
        dataset = Reddit(root=root, transform=T.NormalizeFeatures())
    elif name == "Flickr":
        root = os.path.join(root, name)
        dataset = Flickr(root=root, transform=T.NormalizeFeatures())
    elif name.startswith("ogbn-"):
        dataset = PygNodePropPredDataset(name=name, root=root, transform=T.ToUndirected())
    else:
        raise NotImplementedError(f"数据集 '{name}' 的加载逻辑尚未实现")
    data = dataset[0]
    if hasattr(data, "y") and isinstance(data.y, torch.Tensor):
        if data.y.dim() > 1:
            data.y = data.y.view(-1)
        data.y = data.y.to(torch.long)
    if name.startswith("ogbn-"):
        split_idx = dataset.get_idx_split()

        def _build_mask(indices_key: str) -> torch.Tensor:
            split_tensor = split_idx.get(indices_key)
            if split_tensor is None:
                raise KeyError(f"OGB 数据集缺少 '{indices_key}' 划分索引")
            if not torch.is_tensor(split_tensor):
                split_tensor = torch.tensor(split_tensor, dtype=torch.long)
            mask = torch.zeros(data.num_nodes, dtype=torch.bool)
            mask[split_tensor] = True
            return mask

        official_train_mask = _build_mask("train")
        official_val_mask = _build_mask("valid")
        official_test_mask = _build_mask("test")
        use_custom_split = train_ratio > 0 and val_ratio > 0 and (test_ratio > 0)
        if use_custom_split:
            total_ratio = train_ratio + val_ratio + test_ratio
            if abs(total_ratio - 1.0) > 0.001:
                raise ValueError(f"train_ratio + val_ratio + test_ratio 必须等于1.0，当前为 {total_ratio}")
            num_nodes = data.num_nodes
            official_train_num = official_train_mask.sum().item()
            target_train_num = int(num_nodes * train_ratio)
            if target_train_num < official_train_num:
                raise ValueError(
                    f"train_ratio={train_ratio} 对应的训练节点数({target_train_num}) 低于官方划分的训练节点数({official_train_num})。请设置 train_ratio >= {official_train_num / num_nodes:.4f}"
                )
            if hasattr(data, "node_year") and data.node_year is not None:
                extra_needed = target_train_num - official_train_num
                if extra_needed > 0:
                    test_indices = official_test_mask.nonzero(as_tuple=False).view(-1)
                    test_years = data.node_year[test_indices].view(-1)
                    sorted_order = test_years.argsort()
                    sorted_test_indices = test_indices[sorted_order]
                    extra_train_indices = sorted_test_indices[:extra_needed]
                    data.train_mask = official_train_mask.clone()
                    data.train_mask[extra_train_indices] = True
                    data.val_mask = official_val_mask.clone()
                    data.test_mask = official_test_mask.clone()
                    data.test_mask[extra_train_indices] = False
                    year_min = data.node_year[extra_train_indices].min().item()
                    year_max = data.node_year[extra_train_indices].max().item()
                    print(f"扩展训练集（按时间顺序从test补充旧论文）:")
                    print(
                        f"  - 官方train: {official_train_num}, 补充: {extra_needed}, 新train: {data.train_mask.sum().item()}"
                    )
                    print(f"  - 补充节点年份范围: {year_min}-{year_max}")
                    print(f"  - val: {data.val_mask.sum().item()} (不变), test: {data.test_mask.sum().item()}")
                else:
                    data.train_mask = official_train_mask
                    data.val_mask = official_val_mask
                    data.test_mask = official_test_mask
                    print(f"train_ratio 等于官方比例，使用官方划分")
            else:
                extra_needed = target_train_num - official_train_num
                if extra_needed > 0:
                    test_indices = official_test_mask.nonzero(as_tuple=False).view(-1)
                    perm = torch.randperm(test_indices.size(0))
                    shuffled_test_indices = test_indices[perm]
                    extra_train_indices = shuffled_test_indices[:extra_needed]
                    data.train_mask = official_train_mask.clone()
                    data.train_mask[extra_train_indices] = True
                    data.val_mask = official_val_mask.clone()
                    data.test_mask = official_test_mask.clone()
                    data.test_mask[extra_train_indices] = False
                    print(f"扩展训练集（随机从test补充，无node_year属性）:")
                    print(
                        f"  - 官方train: {official_train_num}, 补充: {extra_needed}, 新train: {data.train_mask.sum().item()}"
                    )
                    print(f"  - val: {data.val_mask.sum().item()} (不变), test: {data.test_mask.sum().item()}")
                else:
                    data.train_mask = official_train_mask
                    data.val_mask = official_val_mask
                    data.test_mask = official_test_mask
                    print(f"train_ratio 等于官方比例，使用官方划分")
        else:
            data.train_mask = official_train_mask
            data.val_mask = official_val_mask
            data.test_mask = official_test_mask
    print(f"'{name}' 数据集加载成功!")
    torch.set_rng_state(_torch_rng_state)
    random.setstate(_random_state)
    np.random.set_state(_np_state)
    return (dataset, data)
