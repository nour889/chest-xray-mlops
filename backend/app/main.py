"""API FastAPI de classification de radiographies thoraciques."""
import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import UnidentifiedImageError

from app.model import xray_model
from app.schemas import HealthResponse, PredictionResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
log = logging.getLogger("api")

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", 10))


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Chargement du modèle une seule fois au démarrage
    try:
        xray_model.load()
    except FileNotFoundError as exc:
        log.error(str(exc))   # l'API démarre quand même, mais répond 503
    yield


app = FastAPI(
    title="Chest X-Ray MLOps API",
    description="Classification de radiographies thoraciques : COVID19, NORMAL ou PNEUMONIA. "
                "Outil pédagogique : ne remplace pas un diagnostic médical.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    log.info("%s %s -> %s (%.1f ms)", request.method, request.url.path, response.status_code, ms)
    return response


def _require_model():
    if not xray_model.loaded:
        raise HTTPException(status_code=503, detail="Modèle non disponible")


@app.get("/health", response_model=HealthResponse, tags=["monitoring"])
def health():
    return {"status": "ok", "model_loaded": xray_model.loaded}


@app.get("/model/info", tags=["model"])
def model_info():
    _require_model()
    return xray_model.metadata


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
async def predict(file: UploadFile = File(..., description="Radiographie thoracique (JPEG ou PNG)")):
    _require_model()

    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(status_code=400, detail="Le fichier doit être une image (JPEG ou PNG)")

    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Image trop lourde (max {MAX_UPLOAD_MB} Mo)")

    try:
        return xray_model.predict(data)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Image illisible ou corrompue")
