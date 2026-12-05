
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def load_waste_data(
    data_dir="data/garbage",
    image_size=224,
    batch_size=8,
    val_split=0.2
):
    data_dir = Path(data_dir)

    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir.resolve()}")

    normalize = transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.10
        ),
        transforms.ToTensor(),
        normalize
    ])

    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize
    ])

    train_base = datasets.ImageFolder(
        data_dir, transform=train_transform
    )

    val_base = datasets.ImageFolder(
        data_dir, transform=val_transform
    )

    if len(train_base.classes) < 2 or len(train_base) < 10:
        raise ValueError("Dataset must contain at least two classes and 10 images.")

    count = len(train_base)
    val_size = max(1, int(count * val_split))

    indices = torch.randperm(
        count,
        generator=torch.Generator().manual_seed(42)
    ).tolist()

    train_data = Subset(train_base, indices[:-val_size])
    val_data = Subset(val_base, indices[-val_size:])

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, train_base.classes
