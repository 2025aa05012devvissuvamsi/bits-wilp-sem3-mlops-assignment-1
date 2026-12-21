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
