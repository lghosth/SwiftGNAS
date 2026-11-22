from __future__ import annotations


def canonical_dataset_final_epochs(dataset: str) -> int:
    return 20 if (dataset or "").lower() == "ogbn-arxiv" else 50
