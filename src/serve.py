"""API de prédiction instrumentée pour Prometheus/Grafana."""
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.joblib"))

PREDICTIONS = Counter("model_predictions_total", "Prédictions", ["label"])
LATENCY = Histogram("model_prediction_seconds", "Temps de prédiction",
                    buckets=(.001, .005, .01, .025, .05, .1, .25, 1))
PROBA = Histogram("model_positive_probability", "Probabilité de la classe 1",
                  buckets=[i / 10 for i in range(11)])
ERRORS = Counter("model_errors_total", "Requêtes invalides")
MODEL_LOADED_AT = Gauge("model_loaded_timestamp_seconds", "Date de chargement du modèle")

state: dict = {}


def load_model() -> None:
    bundle = joblib.load(MODEL_PATH)
    state["model"], state["features"] = bundle["model"], bundle["features"]
    MODEL_LOADED_AT.set(time.time())


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    yield


app = FastAPI(title="Breast cancer classifier", lifespan=lifespan)


class Sample(BaseModel):
    features: dict[str, float]
    label: int | None = None  # vérité terrain, si connue (retour tardif)


@app.get("/health")
def health():
    return {"status": "ok", "n_features": len(state["features"])}


@app.post("/reload")
def reload_model():
    load_model()
    return {"status": "reloaded"}


@app.post("/predict")
def predict(sample: Sample):
    missing = set(state["features"]) - set(sample.features)
    if missing:
        ERRORS.inc()
        raise HTTPException(422, f"Features manquantes: {sorted(missing)[:3]}...")
    row = pd.DataFrame([sample.features])[state["features"]]
    start = time.perf_counter()
    p = float(state["model"].predict_proba(row)[0, 1])
    LATENCY.observe(time.perf_counter() - start)
    label = int(p >= 0.5)
    PREDICTIONS.labels(label=str(label)).inc()
    PROBA.observe(p)
    _log_input(sample.features, sample.label)
    return {"label": label, "probability": round(p, 4)}


def _log_input(features: dict, label: int | None) -> None:
    """Journalise les entrées pour la surveillance de dérive (projet 4)."""
    path = os.getenv("INPUT_LOG")
    if path:
        import json
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({**features, "_label": label}) + "\n")


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
