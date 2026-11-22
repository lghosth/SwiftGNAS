from __future__ import annotations
from dataclasses import dataclass
import torch
from swiftgnas.execution.runtime.shape import Shape


@dataclass(slots=True)
class TensorClassificationDataset:
    domain: str
    x: torch.Tensor
    labels: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    input_shape: Shape
    num_classes: int
    num_samples: int

    def to(self, device: torch.device | str) -> TensorClassificationDataset:
        return TensorClassificationDataset(
            domain=self.domain,
            x=self.x.to(device),
            labels=self.labels.to(device),
            train_mask=self.train_mask.to(device),
            val_mask=self.val_mask.to(device),
            test_mask=self.test_mask.to(device),
            input_shape=self.input_shape,
            num_classes=self.num_classes,
            num_samples=self.num_samples,
        )

    def runtime_context(self) -> dict[str, torch.Tensor]:
        return {}


def create_toy_dnn_dataset(
    *,
    num_samples: int = 32,
    num_features: int = 8,
    num_classes: int = 2,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 0,
) -> TensorClassificationDataset:
    _validate_common(num_samples, num_classes, train_ratio, val_ratio)
    if num_features < 1:
        raise ValueError("num_features must be at least 1")
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(num_samples, num_features, generator=generator)
    weights = torch.randn(num_features, num_classes, generator=generator)
    labels = (x @ weights).argmax(dim=-1).to(torch.long)
    train_mask, val_mask, test_mask = _split_masks(num_samples, train_ratio, val_ratio)
    return TensorClassificationDataset(
        domain="dnn",
        x=x,
        labels=labels,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        input_shape=(num_features,),
        num_classes=num_classes,
        num_samples=num_samples,
    )


def create_toy_cnn_dataset(
    *,
    num_samples: int = 32,
    channels: int = 3,
    height: int = 8,
    width: int = 8,
    num_classes: int = 2,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 0,
) -> TensorClassificationDataset:
    _validate_common(num_samples, num_classes, train_ratio, val_ratio)
    if channels < 1:
        raise ValueError("channels must be at least 1")
    if height < 2 or width < 2:
        raise ValueError("height and width must be at least 2")
    generator = torch.Generator().manual_seed(seed)
    labels = torch.arange(num_samples, dtype=torch.long) % num_classes
    x = 0.05 * torch.randn(num_samples, channels, height, width, generator=generator)
    half_h = max(1, height // 2)
    half_w = max(1, width // 2)
    for index, label in enumerate(labels.tolist()):
        channel = label % channels
        if label % 2 == 0:
            x[index, channel, :half_h, :half_w] += 1.0
        else:
            x[index, channel, half_h:, half_w:] += 1.0
    train_mask, val_mask, test_mask = _split_masks(num_samples, train_ratio, val_ratio)
    return TensorClassificationDataset(
        domain="cnn",
        x=x,
        labels=labels,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        input_shape=(channels, height, width),
        num_classes=num_classes,
        num_samples=num_samples,
    )


ThreeTensorTuple = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _split_masks(num_samples: int, train_ratio: float, val_ratio: float) -> ThreeTensorTuple:
    num_train = int(num_samples * train_ratio)
    num_val = int(num_samples * val_ratio)
    train_mask = torch.zeros(num_samples, dtype=torch.bool)
    val_mask = torch.zeros(num_samples, dtype=torch.bool)
    test_mask = torch.zeros(num_samples, dtype=torch.bool)
    train_mask[:num_train] = True
    val_mask[num_train : num_train + num_val] = True
    test_mask[num_train + num_val :] = True
    return (train_mask, val_mask, test_mask)


def _validate_common(num_samples: int, num_classes: int, train_ratio: float, val_ratio: float) -> None:
    if num_samples < 3:
        raise ValueError("num_samples must be at least 3")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be less than 1")
