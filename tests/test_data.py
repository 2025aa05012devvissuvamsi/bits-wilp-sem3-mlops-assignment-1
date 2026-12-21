import io

import pandas as pd
import pytest

from src import data

CLEAN_ROW = "63.0,1.0,1.0,145.0,233.0,1.0,2.0,150.0,0.0,2.3,3.0,0.0,6.0,0\n"
SICK_ROW = "67.0,1.0,4.0,160.0,286.0,0.0,2.0,108.0,1.0,1.5,2.0,3.0,3.0,2\n"
SPARSE_ROW = "54,1,4,0,0,?,0,154,0,0,?,?,?,1\n"


def parse(text: str, site: str = "test") -> pd.DataFrame:
    return data.read_site_file(io.StringIO(text), site)


def test_question_marks_become_missing():
    frame = parse(SPARSE_ROW)
    assert (
        frame[["fasting_blood_sugar", "st_slope", "major_vessels", "thalassemia"]]
        .isna()
        .all(axis=None)
    )


def test_site_is_recorded():
    assert parse(CLEAN_ROW, "hungary")["site"].tolist() == ["hungary"]


def test_tidy_treats_zero_bp_and_cholesterol_as_missing():
    tidied = data.tidy(parse(SPARSE_ROW))
    assert tidied[["resting_bp", "cholesterol"]].isna().all(axis=None)


def test_tidy_makes_binary_target_and_drops_diagnosis():
    tidied = data.tidy(parse(CLEAN_ROW + SICK_ROW + SPARSE_ROW))
    assert tidied["target"].tolist() == [0, 1, 1]
    assert "diagnosis" not in tidied.columns


def test_validate_accepts_real_looking_rows():
    data.validate(parse(CLEAN_ROW + SICK_ROW + SPARSE_ROW))


@pytest.mark.parametrize(
    "bad_row, column",
    [
        ("63,1,9,145,233,1,2,150,0,2.3,3,0,6,0\n", "chest_pain_type"),
        ("63,1,1,145,233,1,2,150,0,2.3,3,0,5,0\n", "thalassemia"),
        ("250,1,1,145,233,1,2,150,0,2.3,3,0,6,0\n", "age"),
        ("63,1,1,145,233,1,2,150,0,2.3,3,0,6,7\n", "diagnosis"),
    ],
)
def test_validate_rejects_out_of_range_values(bad_row, column):
    with pytest.raises(ValueError, match=column):
        data.validate(parse(bad_row))


def test_download_rejects_checksum_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "fetch_bytes", lambda url: b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        data.download_raw_files(tmp_path)
    assert not any(tmp_path.iterdir())


def test_download_skips_files_already_present(tmp_path, monkeypatch):
    payloads = {
        filename: f"{site} payload".encode() for site, (filename, _) in data.SITE_FILES.items()
    }
    fake_files = {
        site: (filename, data.sha256_of(payloads[filename]))
        for site, (filename, _) in data.SITE_FILES.items()
    }
    monkeypatch.setattr(data, "SITE_FILES", fake_files)
    for filename, body in payloads.items():
        (tmp_path / filename).write_bytes(body)

    def fail_if_called(url):
        raise AssertionError("should not download")

    monkeypatch.setattr(data, "fetch_bytes", fail_if_called)
    data.download_raw_files(tmp_path)
