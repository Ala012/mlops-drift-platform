"""Surveillance de dérive + réentraînement automatique.

Boucle: lit les dernières entrées journalisées par l'API, compare chaque feature à la
référence (test de Kolmogorov-Smirnov), expose les métriques à Prometheus, et réentraîne
le modèle quand une part suffisante des features a dérivé.
"""
import json
import os
import time
import urllib.request
from pathlib import Path

import joblib
import pandas as pd
from prometheus_client import Counter, Gauge, start_http_server
from scipy.stats import ks_2samp

from src import train

SHARED = Path(os.getenv("ARTIFACTS_DIR", "/shared"))
INPUT_LOG = Path(os.getenv("INPUT_LOG", SHARED / "inputs.jsonl"))
API_URL = os.getenv("API_URL", "http://api:8000")
WINDOW = int(os.getenv("WINDOW", "300"))
MIN_WINDOW = int(os.getenv("MIN_WINDOW", "100"))
INTERVAL = float(os.getenv("INTERVAL", "15"))
P_VALUE = float(os.getenv("P_VALUE", "0.01"))
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "0.3"))
COOLDOWN = float(os.getenv("COOLDOWN", "120"))

DRIFT_SHARE = Gauge("drift_share_features", "Part des features en dérive (0-1)")
DRIFT_FEATURES = Gauge("drift_features_count", "Nombre de features en dérive")
FEATURE_P = Gauge("drift_feature_pvalue", "p-value KS par feature", ["feature"])
ACCURACY = Gauge("model_recent_accuracy", "Précision sur la fenêtre récente étiquetée")
WINDOW_SIZE = Gauge("monitor_window_size", "Taille de la fenêtre analysée")
RETRAINS = Counter("model_retrains_total", "Réentraînements déclenchés")
LAST_RETRAIN = Gauge("model_last_retrain_timestamp_seconds", "Dernier réentraînement")


def read_window(path: Path, n: int) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    lines = path.read_text(encoding="utf-8").splitlines()[-n:]
    return pd.DataFrame([json.loads(line) for line in lines])


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, p_value: float = P_VALUE):
    """p-value KS par feature, et part des features dont p < seuil."""
    pvals = {c: float(ks_2samp(reference[c], current[c]).pvalue) for c in reference.columns}
    share = sum(p < p_value for p in pvals.values()) / len(pvals)
    return pvals, share


def accuracy_on(window: pd.DataFrame, model_path: Path) -> float | None:
    labeled = window.dropna(subset=["_label"])
    if len(labeled) < 20:
        return None
    bundle = joblib.load(model_path)
    X = labeled[bundle["features"]]
    return float((bundle["model"].predict(X) == labeled["_label"].astype(int)).mean())


def retrain(window: pd.DataFrame) -> None:
    """Réentraîne sur le jeu d'origine + les données récentes étiquetées."""
    base = train.prepare_data(SHARED / "dataset.csv")
    labeled = window.dropna(subset=["_label"]).rename(columns={"_label": "target"})
    labeled["target"] = labeled["target"].astype(int)
    df = pd.concat([base, labeled[base.columns]], ignore_index=True)
    train.ARTIFACTS = SHARED
    train.train(df, tag=f"auto-retrain-{int(time.time())}")
    urllib.request.urlopen(urllib.request.Request(API_URL + "/reload", method="POST"), timeout=10)
    print(f"[monitor] réentraîné sur {len(df)} lignes, modèle rechargé", flush=True)


def main() -> None:
    start_http_server(int(os.getenv("METRICS_PORT", "9100")))
    reference = pd.read_csv(SHARED / "reference.csv")
    last = 0.0
    while True:
        time.sleep(INTERVAL)
        window = read_window(INPUT_LOG, WINDOW)
        WINDOW_SIZE.set(len(window))
        if len(window) < MIN_WINDOW:
            continue
        current = window[reference.columns]
        pvals, share = drift_report(reference, current)
        DRIFT_SHARE.set(share)
        DRIFT_FEATURES.set(round(share * len(pvals)))
        for f, p in pvals.items():
            FEATURE_P.labels(feature=f).set(p)
        acc = accuracy_on(window, SHARED / "model.joblib")
        if acc is not None:
            ACCURACY.set(acc)
        print(f"[monitor] dérive={share:.0%} précision={acc}", flush=True)

        if share >= DRIFT_THRESHOLD and time.time() - last > COOLDOWN:
            retrain(window)
            RETRAINS.inc()
            last = time.time()
            LAST_RETRAIN.set(last)
            reference = current.reset_index(drop=True)  # nouvelle référence


if __name__ == "__main__":
    main()
