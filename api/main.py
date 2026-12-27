"""Heart disease risk prediction service."""

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from api.monitoring import LATENCY, PREDICTIONS, REQUESTS, log_event
from api.schemas import Patient, Prediction

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "heart_model.joblib"
MAX_BODY_BYTES = 4096
LABELS = {0: "no disease", 1: "disease"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Only ever loads the model file produced by our own training script.
    model_path = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    app.state.model = joblib.load(model_path) if model_path.exists() else None
    log_event(event="startup", model_loaded=app.state.model is not None)
    yield


app = FastAPI(title="Heart Disease Risk API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def track_requests(request: Request, call_next):
    if int(request.headers.get("content-length", 0)) > MAX_BODY_BYTES:
        return JSONResponse({"detail": "Request body too large"}, status_code=413)

    started = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - started

    # Unknown URLs share one label so random 404s can't create unlimited metric series.
    path = "unmatched" if response.status_code == 404 else request.url.path
    REQUESTS.labels(request.method, path, response.status_code).inc()
    LATENCY.labels(path).observe(duration)
    log_event(
        event="request",
        method=request.method,
        path=path,
        status=response.status_code,
        duration_ms=round(duration * 1000, 1),
    )
    return response


@app.get("/health")
def health(request: Request):
    if request.app.state.model is None:
        return JSONResponse({"status": "unavailable", "model_loaded": False}, status_code=503)
    return {"status": "ok", "model_loaded": True}


@app.post("/predict", response_model=Prediction)
def predict(patient: Patient, request: Request) -> Prediction:
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    features = pd.DataFrame([patient.model_dump()]).astype(float)
    probabilities = model.predict_proba(features)[0]
    predicted = int(probabilities.argmax())
    confidence = round(float(probabilities[predicted]), 4)

    PREDICTIONS.labels(LABELS[predicted]).inc()
    # Patient details are health data, so only the outcome is logged.
    log_event(event="prediction", prediction=predicted, confidence=confidence)
    return Prediction(prediction=predicted, label=LABELS[predicted], confidence=confidence)


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
