"""GluCare API and static frontend server."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.predictor import ModelNotReadyError, Predictor
from app.schemas import PredictionRequest

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent
FRONTEND_DIR = PROJECT_DIR / "frontend"
predictor = Predictor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading GluCare model artifacts from %s", BACKEND_DIR / "models")
    predictor.load_all()
    logger.info("Loaded %s/11 model configurations", predictor.ready_count)
    for item in predictor.model_status():
        if not item["available"]:
            logger.warning("Model %s unavailable: %s", item["id"], item["reason"])
    app.state.predictor = predictor
    yield


app = FastAPI(
    title="GluCare Prediction API",
    description="API dự đoán Outcome từ 8 chỉ số Pima Indians Diabetes Dataset.",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://127.0.0.1:5500,http://localhost:5500",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
def health(request: Request):
    service: Predictor = request.app.state.predictor
    return {
        "status": "ok" if service.ready_count == 11 else "degraded",
        "models_ready": service.ready_count,
        "models_total": 11,
    }


@app.get("/models")
def models(request: Request):
    service: Predictor = request.app.state.predictor
    return {"models": service.model_status()}


@app.post("/predict")
def predict(payload: PredictionRequest, request: Request):
    service: Predictor = request.app.state.predictor
    features = payload.features.model_dump()

    try:
        result = service.predict(payload.model, features)
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected prediction error")
        raise HTTPException(
            status_code=500,
            detail="Có lỗi nội bộ khi thực hiện dự đoán.",
        ) from exc

    return result


# Serve the existing frontend from the same origin as the API. This removes
# local CORS complications and lets deployment run as one web service.
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
