"""Feature lists and the preprocessing used by every model."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import PROCESSED_CSV

NUMERIC_FEATURES = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression"]
CATEGORICAL_FEATURES = [
    "sex",
    "chest_pain_type",
    "fasting_blood_sugar",
    "rest_ecg",
    "exercise_angina",
    "st_slope",
    "major_vessels",
    "thalassemia",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "target"


def load_dataset(path=PROCESSED_CSV) -> tuple[pd.DataFrame, pd.Series]:
    """Return features and target, with exact duplicate records removed."""
    frame = pd.read_csv(path).drop_duplicates()
    # All features as float so any of them can hold a missing value at prediction time.
    return frame[FEATURES].astype(float), frame[TARGET]


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )
