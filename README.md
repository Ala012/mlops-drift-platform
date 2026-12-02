# Plateforme MLOps : détection de dérive et réentraînement automatique

[![CI](https://github.com/Ala012/mlops-drift-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Ala012/mlops-drift-platform/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)

Un modèle en production se dégrade quand les données réelles s'éloignent de celles de l'entraînement. Cette plateforme le détecte seule, déclenche une alerte, réentraîne le modèle et le remet en service, sans intervention humaine.

![Dashboard Grafana : dérive détectée, réentraînement, retour à la normale](docs/grafana-drift.png)

*Capture d'une exécution réelle. Les données dérivent vers 17 h 00 (courbe verte à 100 %) ; la précision chute brièvement à 75 %, le modèle est réentraîné automatiquement (pics bleus), puis la dérive retombe à 0 % et la précision remonte au-dessus de 90 %.*

## Architecture

```mermaid
flowchart LR
    traffic[Clients simulés<br/>+ vérité terrain] -->|/predict| api[API FastAPI]
    api -->|entrées + étiquettes| log[(inputs.jsonl)]
    log --> monitor[Moniteur<br/>test de Kolmogorov-Smirnov]
    ref[(Données de référence)] --> monitor
    monitor -- /metrics --> prom[Prometheus<br/>+ règles d'alerte] --> graf[Grafana]
    monitor -->|si >= 30 % des features dérivent| retrain[Réentraînement<br/>suivi MLflow]
    retrain -->|POST /reload| api
    retrain -->|nouvelle référence| ref
```

## La boucle en 4 étapes

1. **Collecte** : l'API journalise chaque entrée et, quand elle arrive, la vraie étiquette (retour tardif, comme en production).
2. **Détection** : toutes les 15 s, le moniteur compare la distribution des 300 dernières entrées à la référence, feature par feature (test KS, p < 0,01).
3. **Décision** : si au moins 30 % des features ont dérivé, et qu'aucun réentraînement n'a eu lieu depuis 2 minutes, il réentraîne sur les données d'origine et les données récentes étiquetées.
4. **Déploiement** : l'API recharge le modèle à chaud (`POST /reload`), sans interruption ; la fenêtre récente devient la nouvelle référence.

## Démonstration

Prérequis : Docker Desktop.

```bash
git clone https://github.com/Ala012/mlops-drift-platform.git && cd mlops-drift-platform
docker compose up --build
```

Ouvrez Grafana sur http://localhost:3000 (admin / admin), dashboard « MLOps - Dérive et réentraînement ». Les données restent normales pendant 3 minutes, puis le simulateur décale toutes les mesures de 1,5 écart-type. Le réentraînement se voit en direct.

| Service | Adresse |
|---|---|
| Grafana | http://localhost:3000 |
| Alertes Prometheus | http://localhost:9090/alerts |
| API (Swagger) | http://localhost:8000/docs |
| Métriques du moniteur | http://localhost:9100/metrics |

## Paramètres

| Variable | Défaut | Rôle |
|---|---|---|
| `WINDOW` | 300 | nombre d'entrées récentes analysées |
| `P_VALUE` | 0.01 | seuil du test KS par feature |
| `DRIFT_THRESHOLD` | 0.3 | part de features en dérive qui déclenche le réentraînement |
| `COOLDOWN` | 120 | délai minimal entre deux réentraînements (s) |
| `SHIFT_AFTER` / `SHIFT` | 180 / 3 | moment et ampleur de la dérive simulée |

## Alertes

| Alerte | Condition | Gravité |
|---|---|---|
| `DataDrift` | ≥ 30 % des features en dérive pendant 30 s | warning |
| `ModelAccuracyLow` | précision récente < 85 % pendant 1 min | critical |

## Tests et CI

```bash
pip install -r requirements-dev.txt
pytest -q
```

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) lance les tests unitaires de la détection, puis démarre toute la plateforme avec Docker Compose et vérifie que l'API et le moniteur répondent.

## Limites et pistes

- **Dérive simulée** : un décalage uniforme des mesures. Une dérive réelle est souvent plus subtile.
- **Test univarié** : le test KS ne voit pas une dérive qui ne touche que les corrélations entre features ; un test multivarié ou Evidently AI irait plus loin.
- **Stockage** : un fichier partagé suffit pour la démonstration ; en production, il faudrait une file de messages ou une base, et une validation du nouveau modèle (test A/B ou *shadow*) avant de remplacer l'ancien.

Ce projet prolonge [mlops-pipeline](https://github.com/Ala012/mlops-pipeline).
