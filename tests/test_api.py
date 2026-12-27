import pytest
from fastapi.testclient import TestClient

from api.main import app

PATIENT = {
    "age": 63,
    "sex": 1,
    "chest_pain_type": 1,
    "resting_bp": 145,
    "cholesterol": 233,
    "fasting_blood_sugar": 1,
    "rest_ecg": 2,
    "max_heart_rate": 150,
    "exercise_angina": 0,
    "st_depression": 2.3,
    "st_slope": 3,
    "major_vessels": 0,
    "thalassemia": 6,
}


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_prediction_and_confidence(client):
    response = client.post("/predict", json=PATIENT)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert body["label"] == {0: "no disease", 1: "disease"}[body["prediction"]]
    assert 0.5 <= body["confidence"] <= 1


def test_high_risk_patient_is_predicted_as_disease(client):
    high_risk = PATIENT | {
        "age": 67,
        "chest_pain_type": 4,
        "max_heart_rate": 108,
        "exercise_angina": 1,
        "st_slope": 2,
        "major_vessels": 3,
        "thalassemia": 7,
    }
    assert client.post("/predict", json=high_risk).json()["prediction"] == 1


@pytest.mark.parametrize(
    "change",
    [
        {"age": 150},
        {"chest_pain_type": 5},
        {"cholesterol": "high"},
        {"unexpected_field": 1},
    ],
)
def test_predict_rejects_invalid_input(client, change):
    assert client.post("/predict", json=PATIENT | change).status_code == 422


def test_predict_rejects_missing_field(client):
    incomplete = {k: v for k, v in PATIENT.items() if k != "thalassemia"}
    assert client.post("/predict", json=incomplete).status_code == 422


def test_predict_rejects_oversized_body(client):
    response = client.post(
        "/predict", content=b"x" * 5000, headers={"content-type": "application/json"}
    )
    assert response.status_code == 413


def test_metrics_count_requests_and_predictions(client):
    client.post("/predict", json=PATIENT)
    client.get("/no-such-page")
    text = client.get("/metrics").text
    assert 'path="/predict",status="200"' in text
    assert 'path="unmatched",status="404"' in text
    assert "heart_api_predictions_total" in text


def test_service_reports_unavailable_without_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(app) as no_model:
        assert no_model.get("/health").status_code == 503
        assert no_model.post("/predict", json=PATIENT).status_code == 503
