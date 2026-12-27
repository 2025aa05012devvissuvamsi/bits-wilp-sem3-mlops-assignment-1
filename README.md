# Heart Disease Risk: MLOps Pipeline

Predicts heart-disease risk from the UCI Heart Disease data and serves it as a containerised, monitored API on Kubernetes.

The dataset combines all four UCI collection sites (Cleveland, Hungary, Switzerland, VA Long Beach), 920 patients in total. Most course examples use only the 303 Cleveland rows; using all four gives more data and realistic missing values for the pipeline to handle.

## Setup

Requires Python 3.15, Docker Desktop with Kubernetes enabled, and Helm.

```powershell
py -3.15 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Data

```powershell
python -m src.data
```

Downloads the four raw files from the UCI repository into `data/raw/`, verifies each SHA-256 checksum, validates every column against the documented value ranges and writes `data/processed/heart_uci_combined.csv`.

## Training

```powershell
python -m src.train
```

Compares two models on an 80/20 stratified split:

- **Logistic Regression**: simple, interpretable baseline
- **Random Forest**: captures non-linear effects and interactions

Both share one preprocessing pipeline (median imputation and scaling for numeric features, most-frequent imputation and one-hot encoding for categorical ones). Each model is tuned with `GridSearchCV` using 5-fold stratified cross-validation on ROC-AUC, then scored on the held-out test set for accuracy, precision, recall, F1 and ROC-AUC. Results are written to `report/model_comparison.csv`.

The model with the best cross-validated ROC-AUC is saved, preprocessing included, to `models/heart_model.joblib`. This single file is what the API loads.

### Experiment tracking

Every model is logged to MLflow as its own run (experiment `heart-disease-risk`): best hyperparameters, CV and test metrics, ROC curve, confusion matrix and the fitted pipeline. Runs are stored locally in `mlflow.db` and `mlruns/`.

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Then open http://127.0.0.1:5000.

## API

```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Patient details in, `prediction` (0/1), `label` and `confidence` out |
| `GET /health` | `200` when the model is loaded, `503` otherwise |
| `GET /metrics` | Prometheus metrics: request counts, latency, predictions by label |
| `GET /docs` | Interactive API documentation |

Input is validated strictly: every field is required, values must be within the documented UCI ranges, and unknown fields are rejected with `422`. Each request is written to stdout as one JSON log line; patient details are never logged.

Example request:

```powershell
$patient = @{ age = 63; sex = 1; chest_pain_type = 1; resting_bp = 145; cholesterol = 233;
  fasting_blood_sugar = 1; rest_ecg = 2; max_heart_rate = 150; exercise_angina = 0;
  st_depression = 2.3; st_slope = 3; major_vessels = 0; thalassemia = 6 } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -Body $patient -ContentType "application/json"
```

## Docker

```powershell
docker build -t heart-api:dev .
docker run --rm -p 127.0.0.1:8000:8000 heart-api:dev
```

The image is based on `python:3.15-slim`, installs only the serving dependencies from `requirements-api.txt` (same versions as training, so the model loads cleanly) and contains just the `api/` code and the saved model. It runs as a non-root user. Publishing on `127.0.0.1` keeps the API reachable from this machine only.

## CI pipeline

`.github/workflows/ci.yml` runs on every push and pull request to `main`, on GitHub-hosted runners:

1. **test-and-train**: install dependencies, lint (`ruff`), run the tests with coverage, then train both models. Training fails the run if the best model's test ROC-AUC is below 0.85 (the quality gate). The model, MLflow runs, comparison table, test results and coverage report are uploaded as the `training-results` artifact.
2. **docker**: build the image with the model trained in step 1, start the container and call `/health` and `/predict`. On pushes to `main` the image is pushed to `ghcr.io/<owner>/heart-api` tagged with the commit SHA and `latest`.

Any lint error, failing test, quality-gate failure or failed smoke test stops the pipeline. The workflow uses only the built-in `GITHUB_TOKEN`; package write access is granted to the docker job alone.

## Kubernetes deployment

Runs on Docker Desktop's built-in Kubernetes using the image CI pushed to GHCR.

```powershell
kubectl config use-context docker-desktop
kubectl apply -f k8s/
kubectl rollout status deployment/heart-api
kubectl get pods,svc -l app=heart-api
```

- `k8s/deployment.yaml`: 2 replicas of the CI-built image (pinned to its commit SHA), readiness and liveness probes on `/health`, CPU and memory limits, non-root and read-only container.
- `k8s/service.yaml`: a `LoadBalancer` Service; Docker Desktop publishes it at http://localhost:8080.

To deploy a newer build, replace the image tag in `k8s/deployment.yaml` with the commit SHA from the CI run summary and apply again. To remove everything: `kubectl delete -f k8s/`.

## Tests and lint

```powershell
ruff check .
ruff format --check .
pytest --cov=src
```

## Repository layout

| Path | Contents |
|---|---|
| `src/` | data download, features, training, evaluation, prediction |
| `api/` | FastAPI service |
| `notebooks/` | EDA and modelling notebooks |
| `tests/` | pytest suite |
| `data/processed/` | cleaned dataset (raw files are re-downloaded, not committed) |
| `models/` | trained pipeline |
| `helm/`, `k8s/` | Kubernetes deployment |
| `monitoring/` | Prometheus and Grafana configuration |
| `.github/workflows/` | CI pipeline |
| `screenshots/`, `report/` | report material |
