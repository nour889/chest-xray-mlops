"""Chargement du modèle entraîné et prédiction sur une image."""
import io
import json
import logging
import os
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

log = logging.getLogger("api")


class XrayModel:
    def __init__(self, model_dir: str | None = None):
        self.model_dir = Path(model_dir or os.getenv("MODEL_DIR", "models"))
        self.model = None
        self.metadata: dict = {}
        self.transform = None

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        meta_path = self.model_dir / "metadata.json"
        weights_path = self.model_dir / "model.pt"
        if not meta_path.exists() or not weights_path.exists():
            raise FileNotFoundError(f"Modèle introuvable dans {self.model_dir}")

        self.metadata = json.loads(meta_path.read_text())
        classes = self.metadata["classes"]

        # Même architecture que pendant l'entraînement, sans télécharger de poids :
        # les poids viennent de model.pt
        net = models.mobilenet_v2(weights=None)
        net.classifier[1] = nn.Linear(net.last_channel, len(classes))
        net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        net.eval()
        self.model = net

        # Mêmes transformations que la validation/test (sans augmentation),
        # lues dans metadata.json pour rester cohérentes avec l'entraînement
        size = self.metadata["img_size"]
        norm = self.metadata["normalization"]
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(norm["mean"], norm["std"]),
        ])
        log.info("Modèle v%s chargé (%s)", self.metadata["model_version"], ", ".join(classes))

    def predict(self, image_bytes: bytes) -> dict:
        image = Image.open(io.BytesIO(image_bytes))
        x = self.transform(image).unsqueeze(0)   # ajoute la dimension « batch »
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=1)[0].tolist()
        classes = self.metadata["classes"]
        best = max(range(len(classes)), key=lambda i: probs[i])
        return {
            "predicted_class": classes[best],
            "confidence": round(probs[best], 4),
            "probabilities": {c: round(p, 4) for c, p in zip(classes, probs)},
            "model_version": self.metadata["model_version"],
        }


xray_model = XrayModel()
