"""Tune and compare the candidate models, track every run in MLflow and save the best one."""

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.data import REPO_ROOT
from src.evaluate import confusion_matrix_figure, evaluate, roc_curve_figure
from src.features import build_preprocessor, load_dataset

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
# The best model must reach this on the held-out test set, otherwise training fails.
MIN_TEST_ROC_AUC = 0.85

TRACKING_URI = f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}"
ARTIFACT_DIR = REPO_ROOT / "mlruns"
EXPERIMENT_NAME = "heart-disease-risk"
MODEL_PATH = REPO_ROOT / "models" / "heart_model.joblib"
COMPARISON_CSV = REPO_ROOT / "report" / "model_comparison.csv"

CANDIDATES = {
    "logistic_regression": (
        LogisticRegression(max_iter=1000),
        # alpha is the regularisation strength (larger = simpler model)
        {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
    ),
    "random_forest": (
        RandomForestClassifier(random_state=RANDOM_STATE),
        {
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 6, 12],
            "model__min_samples_leaf": [1, 5],
        },
    ),
}


def tune(estimator, grid: dict, features: pd.DataFrame, target: pd.Series) -> GridSearchCV:
    """Grid search over the full pipeline so preprocessing is refit inside every CV fold."""
    pipeline = Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
    search = GridSearchCV(
        pipeline,
        grid,
        scoring="roc_auc",
        cv=StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
    )
    return search.fit(features, target)


def use_experiment() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=ARTIFACT_DIR.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)


def train_and_log(name, estimator, grid, x_train, y_train, x_test, y_test) -> dict:
    with mlflow.start_run(run_name=name):
        search = tune(estimator, grid, x_train, y_train)
        model = search.best_estimator_
        metrics = evaluate(model, x_test, y_test)

        mlflow.log_params({"model_type": name, "cv_folds": CV_FOLDS, "test_size": TEST_SIZE})
        mlflow.log_params(
            {key.removeprefix("model__"): v for key, v in search.best_params_.items()}
        )
        mlflow.log_metric("cv_roc_auc", search.best_score_)
        mlflow.log_metrics({f"test_{key}": value for key, value in metrics.items()})
        mlflow.log_figure(roc_curve_figure(model, x_test, y_test, name), "roc_curve.png")
        mlflow.log_figure(
            confusion_matrix_figure(model, x_test, y_test, name), "confusion_matrix.png"
        )
        # MLflow stores sklearn models with skops, which only loads types listed as trusted.
        # These models are produced by this script, so their internal types are safe to trust.
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=x_test.head(3),
            skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
        )

    return {
        "model": name,
        "cv_roc_auc": search.best_score_,
        **{f"test_{key}": value for key, value in metrics.items()},
        "best_params": search.best_params_,
        "pipeline": model,
    }


def main() -> None:
    features, target = load_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=TEST_SIZE, stratify=target, random_state=RANDOM_STATE
    )

    use_experiment()
    results = [
        train_and_log(name, estimator, grid, x_train, y_train, x_test, y_test)
        for name, (estimator, grid) in CANDIDATES.items()
    ]

    comparison = pd.DataFrame(results).set_index("model")
    best = comparison["cv_roc_auc"].idxmax()

    table = comparison.drop(columns="pipeline").round(3)
    COMPARISON_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(COMPARISON_CSV)
    print(table.drop(columns="best_params").to_string())
    print(f"\nBest model by cross-validated ROC-AUC: {best}")

    best_auc = comparison.loc[best, "test_roc_auc"]
    if best_auc < MIN_TEST_ROC_AUC:
        raise SystemExit(
            f"Quality gate failed: test ROC-AUC {best_auc:.3f} is below {MIN_TEST_ROC_AUC}"
        )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(comparison.loc[best, "pipeline"], MODEL_PATH)
    print(f"Quality gate passed (test ROC-AUC {best_auc:.3f}). Saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
