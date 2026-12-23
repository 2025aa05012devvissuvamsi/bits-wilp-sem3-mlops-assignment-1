"""Test-set metrics and the two plots logged for every run."""

import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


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


def roc_curve_figure(model, features: pd.DataFrame, target: pd.Series, title: str) -> Figure:
    figure = Figure(figsize=(5, 5))
    ax = figure.subplots()
    RocCurveDisplay.from_estimator(model, features, target, ax=ax)
    ax.plot([0, 1], [0, 1], color="grey", linewidth=1)
    ax.set_title(title)
    return figure


def confusion_matrix_figure(model, features: pd.DataFrame, target: pd.Series, title: str) -> Figure:
    figure = Figure(figsize=(5, 4.5))
    ax = figure.subplots()
    ConfusionMatrixDisplay.from_estimator(
        model,
        features,
        target,
        display_labels=["No disease", "Disease"],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title(title)
    return figure
