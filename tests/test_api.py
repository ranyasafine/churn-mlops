import pytest

from fastapi.testclient import TestClient
from app.main import app, get_model


@pytest.fixture
def client(small_model):
    app.dependency_overrides[get_model] = lambda: small_model
    yield TestClient(app)
    app.dependency_overrides.clear()


VALID = {
    "age": 35,
    "gender": "M",
    "tenure": 12,
    "monthly_charges": 50.0
}


def test_predict_valid_input(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200

    body = r.json()

    assert body["churn_prediction"] in (0, 1)
    assert 0.0 <= body["churn_probability"] <= 1.0


def test_predict_invalid_type(client):
    r = client.post("/predict", json={"age": "invalid"})
    assert r.status_code == 422


def test_predict_out_of_range(client):
    r = client.post("/predict", json={**VALID, "age": 7})
    assert r.status_code == 422


def test_metrics_endpoint(client):
    client.post("/predict", json=VALID)
    r = client.get("/metrics")
    assert "predictions_total" in r.text