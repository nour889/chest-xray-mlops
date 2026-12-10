"""Tests d'intégration de l'API, avec un mini-modèle entraîné sur de fausses images."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "backend"))


def make_png(size=64) -> bytes:
    pixels = np.random.default_rng(0).integers(0, 255, (size, size), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from dataset import CLASSES
    from train import parse_args, train

    # 1) Faux mini-dataset
    data_dir = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    for split, n in [("train", 8), ("test", 3)]:
        for cls in CLASSES:
            folder = data_dir / split / cls
            folder.mkdir(parents=True)
            for i in range(n):
                Image.fromarray(rng.integers(0, 255, (64, 64), dtype=np.uint8)).save(folder / f"{i}.png")

    # 2) Mini-modèle (poids aléatoires, quality gate désactivé)
    model_dir = tmp_path_factory.mktemp("models")
    train(parse_args(["--data-dir", str(data_dir), "--model-dir", str(model_dir), "--epochs", "1",
                      "--batch-size", "4", "--img-size", "64", "--num-workers", "0", "--pretrained", "0",
                      "--val-size", "0.25", "--min-recall-covid", "0", "--min-recall-pneumonia", "0",
                      "--min-f1-macro", "0"]))

    # 3) L'API charge ce mini-modèle
    from app.model import xray_model
    xray_model.model_dir = model_dir
    from app.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    r = client.get("/model/info")
    assert r.status_code == 200
    assert r.json()["classes"] == ["COVID19", "NORMAL", "PNEUMONIA"]


def test_predict_image(client):
    r = client.post("/predict", files={"file": ("radio.png", make_png(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] in ["COVID19", "NORMAL", "PNEUMONIA"]
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3


def test_predict_rejects_non_image(client):
    r = client.post("/predict", files={"file": ("notes.txt", b"bonjour", "text/plain")})
    assert r.status_code == 400


def test_predict_rejects_corrupted_image(client):
    r = client.post("/predict", files={"file": ("radio.png", b"pas une vraie image", "image/png")})
    assert r.status_code == 400
