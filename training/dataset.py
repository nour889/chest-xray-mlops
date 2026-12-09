"""Chargement du dataset Chest X-Ray : transformations, split et empreinte."""
import hashlib
from collections import Counter
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from torchvision import datasets, transforms

CLASSES = ["COVID19", "NORMAL", "PNEUMONIA"]

# Moyenne et écart-type d'ImageNet : MobileNetV2 a été pré-entraîné avec
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(img_size: int, train: bool) -> transforms.Compose:
    """Transformations appliquées à chaque image."""
    steps = [
        # Certaines radios sont en couleur, d'autres en gris : on uniformise
        # en gris sur 3 canaux (le format attendu par MobileNetV2)
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
    ]
    if train:
        # Augmentation légère, uniquement à l'entraînement
        steps += [
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(steps)


def load_datasets(data_dir: Path, img_size: int, val_size: float, seed: int):
    """Renvoie (train, val, test). La validation est prise dans train, de façon stratifiée."""
    train_full = datasets.ImageFolder(data_dir / "train", transform=build_transforms(img_size, True))
    train_eval = datasets.ImageFolder(data_dir / "train", transform=build_transforms(img_size, False))
    test = datasets.ImageFolder(data_dir / "test", transform=build_transforms(img_size, False))

    if train_full.classes != CLASSES or test.classes != CLASSES:
        raise ValueError(f"Classes inattendues : {train_full.classes} / {test.classes}")

    indices = list(range(len(train_full)))
    train_idx, val_idx = train_test_split(
        indices, test_size=val_size, stratify=train_full.targets, random_state=seed
    )
    # La validation n'utilise pas l'augmentation (train_eval)
    return Subset(train_full, train_idx), Subset(train_eval, val_idx), test


def class_weights(subset: Subset, power: float = 1.0) -> torch.Tensor:
    """Poids inversement proportionnels à la fréquence de chaque classe.
    power=1 : pondération complète ; power=0.5 : adoucie (racine carrée) ; power=0 : aucune."""
    targets = [subset.dataset.targets[i] for i in subset.indices]
    counts = Counter(targets)
    total = len(targets)
    weights = [(total / (len(CLASSES) * counts[c])) ** power for c in range(len(CLASSES))]
    return torch.tensor(weights, dtype=torch.float32)


def dataset_fingerprint(data_dir: Path) -> str:
    """Empreinte du dataset (chemins + tailles des fichiers) pour la traçabilité."""
    h = hashlib.sha256()
    for f in sorted(p for p in data_dir.rglob("*") if p.is_file() and p.name != ".gitkeep"):
        h.update(str(f.relative_to(data_dir)).encode())
        h.update(str(f.stat().st_size).encode())
    return h.hexdigest()[:16]
