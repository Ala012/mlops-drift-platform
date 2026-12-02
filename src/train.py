"""Entraînement reproductible: suivi MLflow, artefacts versionnables avec DVC."""
import json
import os
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

SEED = 42
ARTIFACTS = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))


def prepare_data(path: Path = Path("data/dataset.csv")) -> pd.DataFrame:
    """Jeu de données Wisconsin (diagnostic du cancer du sein), exporté en CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = load_breast_cancer(as_frame=True)
    df = ds.frame
    df.to_csv(path, index=False)
    return df


def train(df: pd.DataFrame, n_estimators: int = 200, max_depth: int = 8, tag: str = "baseline"):
    X, y = df.drop(columns="target"), df["target"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment("breast-cancer")
    with mlflow.start_run(run_name=tag):
        params = {"n_estimators": n_estimators, "max_depth": max_depth, "random_state": SEED}
        model = RandomForestClassifier(**params).fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics = {
            "accuracy": accuracy_score(y_te, pred),
            "f1": f1_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, proba),
        }
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "model")

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": list(X.columns)}, ARTIFACTS / "model.joblib")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    # Statistiques de référence, utiles pour la détection de dérive (projet 4)
    X_tr.to_csv(ARTIFACTS / "reference.csv", index=False)
    return model, metrics


if __name__ == "__main__":
    data = prepare_data(ARTIFACTS / "dataset.csv")
    _, m = train(data)
    print(json.dumps({k: round(float(np.float64(v)), 4) for k, v in m.items()}, indent=2))
