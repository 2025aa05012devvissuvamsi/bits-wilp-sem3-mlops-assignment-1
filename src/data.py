"""Download the UCI Heart Disease data for all four sites and build one tidy CSV."""

import hashlib
import logging
import urllib.request
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_CSV = REPO_ROOT / "data" / "processed" / "heart_uci_combined.csv"

UCI_BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"

# Checksums recorded on 2026-12-21. A mismatch means UCI changed a file and it should be
# reviewed before it is trusted.
SITE_FILES = {
    "cleveland": (
        "processed.cleveland.data",
        "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8",
    ),
    "hungary": (
        "processed.hungarian.data",
        "d1ad108f785768cd3d7e82dc522e6f5a61eea93cccfb3a46ee8076f73fc3d796",
    ),
    "switzerland": (
        "processed.switzerland.data",
        "834a405ccf5b66ab4056bb77794adc8df0b7125186454c0a1d002d33c6c3b314",
    ),
    "va_long_beach": (
        "processed.va.data",
        "e7c93d8d0d2acdadfa4c5e8de768e2191e7f618b952e29623f1f0d5949ff6b8f",
    ),
}

MAX_DOWNLOAD_BYTES = 1_000_000
TIMEOUT_SECONDS = 30

# UCI attribute order, renamed to readable names used everywhere downstream.
RAW_COLUMNS = [
    "age",
    "sex",
    "chest_pain_type",
    "resting_bp",
    "cholesterol",
    "fasting_blood_sugar",
    "rest_ecg",
    "max_heart_rate",
    "exercise_angina",
    "st_depression",
    "st_slope",
    "major_vessels",
    "thalassemia",
    "diagnosis",
]

# Allowed values per column; NaN is always allowed here and handled by the model pipeline.
CATEGORY_VALUES = {
    "sex": {0, 1},
    "chest_pain_type": {1, 2, 3, 4},
    "fasting_blood_sugar": {0, 1},
    "rest_ecg": {0, 1, 2},
    "exercise_angina": {0, 1},
    "st_slope": {1, 2, 3},
    "major_vessels": {0, 1, 2, 3},
    "thalassemia": {3, 6, 7},
    "diagnosis": {0, 1, 2, 3, 4},
}
NUMERIC_RANGES = {
    "age": (18, 100),
    "resting_bp": (0, 250),
    "cholesterol": (0, 700),
    "max_heart_rate": (50, 250),
    "st_depression": (-3.0, 7.0),
}

# A reading of 0 is physically impossible for these; some sites used 0 to mean "not measured".
ZERO_MEANS_MISSING = ["resting_bp", "cholesterol"]


def fetch_bytes(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        if response.status != 200:
            raise RuntimeError(f"{url} returned HTTP {response.status}")
        body = response.read(MAX_DOWNLOAD_BYTES + 1)
    if len(body) > MAX_DOWNLOAD_BYTES:
        raise RuntimeError(f"{url} is larger than {MAX_DOWNLOAD_BYTES} bytes")
    return body


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download_raw_files(raw_dir: Path = RAW_DIR) -> None:
    """Download each site file once, verifying its checksum before it is written."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for site, (filename, expected_sha) in SITE_FILES.items():
        target = raw_dir / filename
        if target.exists() and sha256_of(target.read_bytes()) == expected_sha:
            log.info("%s: already downloaded", site)
            continue

        body = fetch_bytes(UCI_BASE_URL + filename)
        actual_sha = sha256_of(body)
        if actual_sha != expected_sha:
            raise ValueError(f"{filename}: checksum mismatch (got {actual_sha})")
        target.write_bytes(body)
        log.info("%s: downloaded %d bytes", site, len(body))


def read_site_file(source, site: str) -> pd.DataFrame:
    """Parse one UCI processed file; `source` is a path or a file-like object."""
    frame = pd.read_csv(
        source,
        header=None,
        names=RAW_COLUMNS,
        na_values="?",
        dtype=float,
        skipinitialspace=True,
    )
    frame["site"] = site
    return frame


def validate(frame: pd.DataFrame) -> None:
    """Raise ValueError if any value falls outside what the UCI documentation allows."""
    problems = []
    for column, allowed in CATEGORY_VALUES.items():
        bad = frame[column].dropna()
        bad = bad[~bad.isin(allowed)]
        if not bad.empty:
            problems.append(f"{column}: unexpected values {sorted(bad.unique())}")
    for column, (low, high) in NUMERIC_RANGES.items():
        values = frame[column].dropna()
        if not values.between(low, high).all():
            problems.append(f"{column}: values outside [{low}, {high}]")
    if problems:
        raise ValueError("Invalid heart disease data: " + "; ".join(problems))


def tidy(frame: pd.DataFrame) -> pd.DataFrame:
    """Mark impossible zeros as missing and turn the 0-4 diagnosis into a binary target."""
    frame = frame.copy()
    for column in ZERO_MEANS_MISSING:
        frame.loc[frame[column] == 0, column] = float("nan")
    frame["target"] = (frame["diagnosis"] > 0).astype(int)
    return frame.drop(columns="diagnosis")


def build_dataset(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    frames = [
        read_site_file(raw_dir / filename, site) for site, (filename, _) in SITE_FILES.items()
    ]
    combined = pd.concat(frames, ignore_index=True)
    validate(combined)
    return tidy(combined)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    download_raw_files()
    dataset = build_dataset()
    PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(PROCESSED_CSV, index=False)
    log.info(
        "Wrote %d rows to %s (positive rate %.1f%%)",
        len(dataset),
        PROCESSED_CSV.relative_to(REPO_ROOT),
        100 * dataset["target"].mean(),
    )


if __name__ == "__main__":
    main()
