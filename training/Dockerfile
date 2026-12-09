# ---- Image d'entraînement du classifieur Chest X-Ray ----
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data \
    MODEL_DIR=/models \
    TORCH_HOME=/opt/torch

WORKDIR /app

# 1) Dépendances d'abord (meilleur cache Docker) : PyTorch version CPU
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) Poids pré-entraînés de MobileNetV2 téléchargés au build :
#    l'entraînement n'a plus besoin d'Internet
RUN python -c "from torchvision import models; models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)"

# 3) Code ensuite
COPY . .

# Commit Git injecté au build pour la traçabilité
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=${GIT_COMMIT}

CMD ["python", "train.py"]
