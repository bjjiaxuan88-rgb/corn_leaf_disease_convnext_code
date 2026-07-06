from __future__ import annotations

from pathlib import Path


def build_transforms(image_size: int = 224):
    from torchvision import transforms

    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomResizedCrop(image_size, scale=(0.72, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(12),
            transforms.ColorJitter(brightness=0.16, contrast=0.16, saturation=0.12),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.08)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_transform, eval_transform


def load_datasets(data_dir: str | Path, image_size: int = 224):
    from torchvision.datasets import ImageFolder

    data_dir = Path(data_dir)
    train_transform, eval_transform = build_transforms(image_size)
    train_set = ImageFolder(data_dir / "train", transform=train_transform)
    val_set = ImageFolder(data_dir / "val", transform=eval_transform)
    test_set = None
    if (data_dir / "test").exists():
        test_set = ImageFolder(data_dir / "test", transform=eval_transform)
    return train_set, val_set, test_set


def class_counts(dataset) -> list[int]:
    counts = [0] * len(dataset.classes)
    for _, label in dataset.samples:
        counts[label] += 1
    return counts
