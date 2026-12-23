"""Tune and compare the candidate models, then report test-set metrics."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.data import REPO_ROOT
from src.features import build_preprocessor, load_dataset

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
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


def evaluate(model, features: pd.DataFrame, target: pd.Series) -> dict:
    predicted = model.predict(features)
    probability = model.predict_proba(features)[:, 1]
    return {
        "accuracy": accuracy_score(target, predicted),
        "precision": precision_score(target, predicted),
        "recall": recall_score(target, predicted),
        "f1": f1_score(target, predicted),
        "roc_auc": roc_auc_score(target, probability),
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


def main() -> None:
    features, target = load_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=TEST_SIZE, stratify=target, random_state=RANDOM_STATE
    )

    rows = []
    for name, (estimator, grid) in CANDIDATES.items():
        search = tune(estimator, grid, x_train, y_train)
        rows.append(
            {
                "model": name,
                "cv_roc_auc": search.best_score_,
                **{f"test_{k}": v for k, v in evaluate(search, x_test, y_test).items()},
                "best_params": search.best_params_,
            }
        )

    comparison = pd.DataFrame(rows).set_index("model")
    COMPARISON_CSV.parent.mkdir(parents=True, exist_ok=True)
    comparison.round(3).to_csv(COMPARISON_CSV)

    best = comparison["cv_roc_auc"].idxmax()
    print(comparison.drop(columns="best_params").round(3).to_string())
    print(f"\nBest model by cross-validated ROC-AUC: {best}")
    print(f"Parameters: {comparison.loc[best, 'best_params']}")


if __name__ == "__main__":
    main()
