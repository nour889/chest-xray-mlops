"""Formats des réponses de l'API (validés par Pydantic et affichés dans /docs)."""
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class PredictionResponse(BaseModel):
    predicted_class: str            # COVID19, NORMAL ou PNEUMONIA
    confidence: float               # probabilité de la classe prédite
    probabilities: dict[str, float] # probabilité de chaque classe
    model_version: str
