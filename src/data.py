import os
from io import BytesIO

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

# Standard CIFAR-10 per-channel statistics.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(_PROJECT_ROOT, "data")

class CIFAR10Dataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        image_bytes = row["img"]["bytes"]
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        label = int(row["label"])

        if self.transform:
            image = self.transform(image)

        return image, label


def build_transforms():
    """Return ``(train_transform, eval_transform)``.

    Training images get a fairly aggressive augmentation stack (crop, flip, small
    rotation, color jitter, random erasing) to reduce overfitting. Validation and
    test images are only converted to tensors and normalized.
    """
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(
                degrees=10, interpolation=InterpolationMode.BILINEAR
            ),
            transforms.ColorJitter(
                brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
            transforms.RandomErasing(
                p=0.15, scale=(0.02, 0.12), ratio=(0.5, 2.0), value=0
            ),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        ]
    )

    return train_transform, eval_transform


def get_datasets(data_dir=DEFAULT_DATA_DIR, val_split=0.2, seed=42):
    """Load and split the parquet files into train / val / test datasets.

    The train and validation sets are drawn from ``train.parquet`` via a
    reproducible random split. They share the same underlying rows but use
    different transforms (augmentation for train, plain normalization for val).

    Returns ``(train_dataset, val_dataset, test_dataset)``.
    """
    train_transform, eval_transform = build_transforms()

    train_df = pd.read_parquet(os.path.join(data_dir, "train.parquet"))
    test_df = pd.read_parquet(os.path.join(data_dir, "test.parquet"))

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(train_df), generator=generator).tolist()

    train_size = int((1.0 - val_split) * len(indices))
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    full_train_dataset = CIFAR10Dataset(train_df, transform=train_transform)
    full_val_dataset = CIFAR10Dataset(train_df, transform=eval_transform)

    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = Subset(full_val_dataset, val_indices)
    test_dataset = CIFAR10Dataset(test_df, transform=eval_transform)

    return train_dataset, val_dataset, test_dataset


def get_dataloaders(
    data_dir=DEFAULT_DATA_DIR,
    batch_size=64,
    val_split=0.2,
    num_workers=0,
    seed=42,
):
    """Build train / val / test ``DataLoader`` objects.

    Args:
        data_dir: Directory containing ``train.parquet`` and ``test.parquet``.
        batch_size: Number of images per batch.
        val_split: Fraction of the training set held out for validation.
        num_workers: Data-loading subprocesses. On Windows keep this at 0 unless
            the entry point is guarded by ``if __name__ == "__main__"``.
        seed: Seed for the reproducible train/val split.

    Returns:
        ``(train_loader, val_loader, test_loader)``.
    """
    train_dataset, val_dataset, test_dataset = get_datasets(
        data_dir=data_dir,
        val_split=val_split,
        seed=seed,
    )

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader
