import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def _build_transform(image_size):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )


def _pick_class_indices(samples, class_idx):
    return [i for i, (_, y) in enumerate(samples) if y == class_idx]


def build_imagefolder_subset(root, num_classes, images_per_class, image_size=512, seed=42):
    root = Path(root)
    if not root.exists():
        return None, f"dataset root not found: {root}"

    dataset = datasets.ImageFolder(str(root), transform=_build_transform(image_size))
    if len(dataset.classes) == 0:
        return None, f"no classes found in dataset: {root}"

    rng = random.Random(seed)
    class_indices = list(range(len(dataset.classes)))
    rng.shuffle(class_indices)
    class_indices = class_indices[: min(num_classes, len(class_indices))]

    indices = []
    for class_idx in class_indices:
        pool = _pick_class_indices(dataset.samples, class_idx)
        rng.shuffle(pool)
        indices.extend(pool[: min(images_per_class, len(pool))])

    if len(indices) == 0:
        return None, f"no images selected from dataset: {root}"

    subset = Subset(dataset, indices)
    return subset, None


def build_loader(dataset, batch_size=1, num_workers=0):
    if dataset is None:
        return None
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def build_dummy_loader(num_samples=4, image_size=512, batch_size=1, seed=42):
    rng = torch.Generator().manual_seed(seed)
    data = torch.rand((num_samples, 3, image_size, image_size), generator=rng)
    dataset = torch.utils.data.TensorDataset(data, torch.zeros(num_samples))
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)
