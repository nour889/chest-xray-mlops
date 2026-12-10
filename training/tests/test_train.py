"""Tests du pipeline d'entraînement, sur un faux mini-dataset généré à la volée."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import CLASSES, class_weights, load_datasets  # noqa: E402
from train import QualityGateError, parse_args, train  # noqa: E402


@pytest.fixture
def fake_data(tmp_path):
    """Crée data/train et data/test avec quelques images aléatoires par classe."""
    rng = np.random.default_rng(0)
    for split, n in [("train", 8), ("test", 3)]:
        for cls in CLASSES:
            folder = tmp_path / "data" / split / cls
            folder.mkdir(parents=True)
            for i in range(n):
                pixels = rng.integers(0, 255, (64, 64), dtype=np.uint8)
                Image.fromarray(pixels, mode="L").save(folder / f"img{i}.png")
    return tmp_path / "data"


def fast_args(data_dir, model_dir, **gate):
    """Réglages rapides : petit modèle aléatoire, petites images, 1 epoch."""
    argv = ["--data-dir", str(data_dir), "--model-dir", str(model_dir),
            "--epochs", "1", "--batch-size", "4", "--img-size", "64",
            "--num-workers", "0", "--pretrained", "0", "--val-size", "0.25",
            "--min-recall-covid", str(gate.get("covid", 0)),
            "--min-recall-pneumonia", str(gate.get("pneumonia", 0)),
            "--min-f1-macro", str(gate.get("f1", 0))]
    return parse_args(argv)


def test_dataset_split_and_classes(fake_data):
    train_ds, val_ds, test_ds = load_datasets(fake_data, 64, 0.25, 42)
    assert len(train_ds) + len(val_ds) == 8 * len(CLASSES)
    assert len(test_ds) == 3 * len(CLASSES)
    x, _ = train_ds[0]
    assert tuple(x.shape) == (3, 64, 64)


def test_class_weights_power(fake_data):
    train_ds, _, _ = load_datasets(fake_data, 64, 0.25, 42)
    assert class_weights(train_ds, power=0).tolist() == [1.0, 1.0, 1.0]


def test_training_produces_artifacts(fake_data, tmp_path):
    model_dir = tmp_path / "models"
    meta = train(fast_args(fake_data, model_dir))

    assert (model_dir / "model.pt").exists()
    assert (model_dir / "metrics.json").exists()
    saved = json.loads((model_dir / "metadata.json").read_text())
    assert saved["classes"] == CLASSES
    assert saved["dataset"]["fingerprint"] == meta["dataset"]["fingerprint"]
    assert "recall" in saved["metrics"] and "confusion_matrix" in saved["metrics"]


def test_quality_gate_rejects_bad_model(fake_data, tmp_path):
    model_dir = tmp_path / "models"
    with pytest.raises(QualityGateError):
        train(fast_args(fake_data, model_dir, covid=1.01))  # seuil impossible
    assert not (model_dir / "model.pt").exists()  # rien n'est publié
