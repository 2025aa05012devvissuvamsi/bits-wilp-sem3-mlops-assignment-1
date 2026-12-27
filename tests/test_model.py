import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src import evaluate, features, train


def sample_patients() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [63, 67, 37, np.nan],
            "resting_bp": [145, 160, np.nan, 130],
            "cholesterol": [233, np.nan, 250, 204],
            "max_heart_rate": [150, 108, 187, 172],
            "st_depression": [2.3, 1.5, 3.5, 1.4],
            "sex": [1, 1, 1, 0],
            "chest_pain_type": [1, 4, 3, 2],
            "fasting_blood_sugar": [1, 0, np.nan, 0],
            "rest_ecg": [2, 2, 0, 2],
            "exercise_angina": [0, 1, 0, 0],
            "st_slope": [3, 2, np.nan, 1],
            "major_vessels": [0, 3, np.nan, 0],
            "thalassemia": [6, 3, np.nan, 3],
        }
    )


def test_preprocessor_fills_every_missing_value():
    transformed = features.build_preprocessor().fit_transform(sample_patients())
    assert not np.isnan(transformed).any()


def test_preprocessor_ignores_unseen_categories():
    preprocessor = features.build_preprocessor().fit(sample_patients())
    unseen = sample_patients().head(1).assign(chest_pain_type=9)
    assert preprocessor.transform(unseen).shape[0] == 1


def test_load_dataset_drops_duplicates_and_site():
    x, y = features.load_dataset()
    assert len(x) == len(y) == 918
    assert list(x.columns) == features.FEATURES
    assert set(y.unique()) == {0, 1}


def test_evaluate_reports_all_metrics_between_zero_and_one():
    x, y = features.load_dataset()
    search = train.tune(LogisticRegression(max_iter=1000), {"model__alpha": [1.0]}, x, y)
    metrics = evaluate.evaluate(search, x, y)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert all(0 <= value <= 1 for value in metrics.values())
    assert metrics["roc_auc"] > 0.8


@pytest.fixture
def quick_training(tmp_path, monkeypatch):
    """Point training at a temporary folder and a single fast model."""
    monkeypatch.setattr(train, "TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setattr(train, "ARTIFACT_DIR", tmp_path / "mlruns")
    monkeypatch.setattr(train, "MODEL_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(train, "COMPARISON_CSV", tmp_path / "comparison.csv")
    monkeypatch.setattr(
        train,
        "CANDIDATES",
        {"logistic_regression": (LogisticRegression(max_iter=1000), {"model__alpha": [1.0]})},
    )
    return tmp_path


def test_training_logs_runs_and_saves_a_working_model(quick_training):
    train.main()

    runs = mlflow.search_runs(experiment_names=[train.EXPERIMENT_NAME])
    assert len(runs) == 1
    assert runs.loc[0, "metrics.test_roc_auc"] > 0.8

    model = joblib.load(quick_training / "model.joblib")
    x, _ = features.load_dataset()
    assert set(model.predict(x.head(5))) <= {0, 1}


def test_quality_gate_blocks_a_weak_model(quick_training, monkeypatch):
    monkeypatch.setattr(train, "MIN_TEST_ROC_AUC", 0.99)
    with pytest.raises(SystemExit, match="Quality gate failed"):
        train.main()
    assert not (quick_training / "model.joblib").exists()
