"""Entraînement du classifieur de radiographies thoraciques (COVID19 / NORMAL / PNEUMONIA).

Pipeline : chargement -> MobileNetV2 pré-entraîné (fine-tuning des derniers blocs) ->
entraînement -> évaluation sur le test -> quality gate -> sauvegarde des artefacts.
"""
import argparse
import json
import logging
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from dataset import CLASSES, IMAGENET_MEAN, IMAGENET_STD, class_weights, dataset_fingerprint, load_datasets

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("train")


class QualityGateError(Exception):
    """Levée quand le modèle ne respecte pas les seuils de qualité."""


def parse_args(argv=None) -> argparse.Namespace:
    env = os.environ.get
    p = argparse.ArgumentParser(description="Entraînement Chest X-Ray")
    p.add_argument("--data-dir", default=env("DATA_DIR", "data"))
    p.add_argument("--model-dir", default=env("MODEL_DIR", "models"))
    p.add_argument("--epochs", type=int, default=int(env("EPOCHS", 5)))
    p.add_argument("--batch-size", type=int, default=int(env("BATCH_SIZE", 32)))
    p.add_argument("--lr", type=float, default=float(env("LR", 1e-3)))
    p.add_argument("--lr-backbone", type=float, default=float(env("LR_BACKBONE", 1e-4)))
    p.add_argument("--img-size", type=int, default=int(env("IMG_SIZE", 224)))
    p.add_argument("--val-size", type=float, default=float(env("VAL_SIZE", 0.15)))
    p.add_argument("--seed", type=int, default=int(env("SEED", 42)))
    p.add_argument("--num-workers", type=int, default=int(env("NUM_WORKERS", 2)))
    p.add_argument("--pretrained", type=int, default=int(env("PRETRAINED", 1)),
                   help="1 = poids ImageNet, 0 = poids aléatoires (utilisé par les tests)")
    p.add_argument("--unfreeze-blocks", type=int, default=int(env("UNFREEZE_BLOCKS", 3)),
                   help="nombre de derniers blocs de MobileNetV2 réentraînés (fine-tuning)")
    p.add_argument("--class-weight-power", type=float, default=float(env("CLASS_WEIGHT_POWER", 0.5)),
                   help="1 = poids complets, 0.5 = racine carrée, 0 = pas de pondération")
    # Seuils du quality gate
    p.add_argument("--min-recall-covid", type=float, default=float(env("MIN_RECALL_COVID", 0.90)))
    p.add_argument("--min-recall-pneumonia", type=float, default=float(env("MIN_RECALL_PNEUMONIA", 0.90)))
    p.add_argument("--min-f1-macro", type=float, default=float(env("MIN_F1_MACRO", 0.85)))
    return p.parse_args(argv)


def git_commit() -> str:
    if os.environ.get("GIT_COMMIT"):
        return os.environ["GIT_COMMIT"]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def build_model(pretrained: bool, unfreeze_blocks: int = 0) -> nn.Module:
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    for param in model.features.parameters():   # on gèle l'extracteur de caractéristiques
        param.requires_grad = False
    if unfreeze_blocks > 0:                      # fine-tuning : on dégèle les derniers blocs
        for param in model.features[-unfreeze_blocks:].parameters():
            param.requires_grad = True
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))  # nouvelle tête : 3 classes
    return model


def predict_all(model: nn.Module, loader: DataLoader):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            y_pred += model(x).argmax(dim=1).tolist()
            y_true += y.tolist()
    return np.array(y_true), np.array(y_pred)


def compute_metrics(y_true, y_pred) -> dict:
    labels = list(range(len(CLASSES)))
    recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    precision = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": round(float((y_true == y_pred).mean()), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "recall": {c: round(float(r), 4) for c, r in zip(CLASSES, recall)},
        "precision": {c: round(float(p), 4) for c, p in zip(CLASSES, precision)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def check_quality_gate(metrics: dict, args: argparse.Namespace) -> list:
    failures = []
    if metrics["recall"]["COVID19"] < args.min_recall_covid:
        failures.append(f"rappel COVID19 {metrics['recall']['COVID19']:.3f} < {args.min_recall_covid}")
    if metrics["recall"]["PNEUMONIA"] < args.min_recall_pneumonia:
        failures.append(f"rappel PNEUMONIA {metrics['recall']['PNEUMONIA']:.3f} < {args.min_recall_pneumonia}")
    if metrics["f1_macro"] < args.min_f1_macro:
        failures.append(f"F1 macro {metrics['f1_macro']:.3f} < {args.min_f1_macro}")
    return failures


def train(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    data_dir, model_dir = Path(args.data_dir), Path(args.model_dir)

    log.info("Chargement du dataset depuis %s", data_dir)
    train_ds, val_ds, test_ds = load_datasets(data_dir, args.img_size, args.val_size, args.seed)
    log.info("Train: %d | Val: %d | Test: %d", len(train_ds), len(val_ds), len(test_ds))

    loaders = {
        "train": DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers),
        "val": DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.num_workers),
        "test": DataLoader(test_ds, batch_size=args.batch_size, num_workers=args.num_workers),
    }

    model = build_model(bool(args.pretrained), args.unfreeze_blocks)
    weights = class_weights(train_ds, args.class_weight_power)
    log.info("Poids de classes : %s", dict(zip(CLASSES, [round(w, 3) for w in weights.tolist()])))
    log.info("Blocs dégelés (fine-tuning) : %d", args.unfreeze_blocks)
    criterion = nn.CrossEntropyLoss(weight=weights)

    param_groups = [{"params": model.classifier.parameters(), "lr": args.lr}]
    backbone_params = [p for p in model.features.parameters() if p.requires_grad]
    if backbone_params:   # learning rate plus petit pour les blocs dégelés
        param_groups.append({"params": backbone_params, "lr": args.lr_backbone})
    optimizer = torch.optim.Adam(param_groups)

    best_f1, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.features.eval()  # BatchNorm figée : stable avec de petits batchs sur CPU
        running = 0.0
        for x, y in loaders["train"]:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        y_true, y_pred = predict_all(model, loaders["val"])
        val_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        log.info("Epoch %d/%d | loss %.4f | val F1 macro %.4f",
                 epoch, args.epochs, running / len(train_ds), val_f1)
        if val_f1 > best_f1:  # on garde la meilleure epoch selon la validation
            best_f1, best_epoch = val_f1, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    log.info("Meilleure epoch (validation) : %d (F1 macro %.4f)", best_epoch, best_f1)
    model.load_state_dict(best_state)
    y_true, y_pred = predict_all(model, loaders["test"])
    metrics = compute_metrics(y_true, y_pred)
    log.info("Métriques test : %s", {k: v for k, v in metrics.items() if k != "confusion_matrix"})
    log.info("\n%s", classification_report(y_true, y_pred, labels=list(range(len(CLASSES))),
                                           target_names=CLASSES, zero_division=0))
    log.info("Matrice de confusion (lignes = vraie classe) : %s", metrics["confusion_matrix"])

    failures = check_quality_gate(metrics, args)
    if failures:
        raise QualityGateError(" ; ".join(failures))

    now = datetime.now(timezone.utc)
    metadata = {
        "model_version": now.strftime("%Y%m%d%H%M%S"),
        "trained_at": now.isoformat(),
        "git_commit": git_commit(),
        "algorithm": "MobileNetV2 (transfer learning + fine-tuning des derniers blocs)",
        "pretrained": bool(args.pretrained),
        "classes": CLASSES,
        "img_size": args.img_size,
        "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "hyperparameters": {"epochs": args.epochs, "best_epoch": best_epoch,
                            "batch_size": args.batch_size, "lr": args.lr,
                            "lr_backbone": args.lr_backbone, "unfreeze_blocks": args.unfreeze_blocks,
                            "class_weight_power": args.class_weight_power,
                            "val_size": args.val_size, "seed": args.seed},
        "quality_gate": {"min_recall_covid": args.min_recall_covid,
                         "min_recall_pneumonia": args.min_recall_pneumonia,
                         "min_f1_macro": args.min_f1_macro},
        "dataset": {"fingerprint": dataset_fingerprint(data_dir),
                    "n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds)},
        "metrics": metrics,
        "torch_version": torch.__version__,
    }

    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "model.pt")
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    log.info("Modèle v%s sauvegardé dans %s", metadata["model_version"], model_dir)
    return metadata


def main() -> int:
    args = parse_args()
    try:
        train(args)
    except QualityGateError as exc:
        log.error("Quality gate échoué : %s -> modèle rejeté", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
