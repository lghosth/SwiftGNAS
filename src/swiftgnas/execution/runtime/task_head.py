from __future__ import annotations

try:
    import torch.nn as nn
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "swiftgnas.execution.runtime requires torch. Install the runtime environment before using it."
    ) from exc


class NodeClassificationHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.classifier(x)
