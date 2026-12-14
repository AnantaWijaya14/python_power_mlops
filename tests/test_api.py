import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.schemas import EXAMPLE_HOUSE
from src.models.model import ModelArtifact, load_model


def test_prediction_matches_serving_artifact_and_openapi(model_settings):
    payload = EXAMPLE_HOUSE | {"1stFlrSF": 1210, "MSSubClass": 20, "GarageYrBlt": None}
    with TestClient(create_app(model_settings)) as client:
        result = client.post("/predict", json=payload)
        assert result.status_code == 200
        expected = load_model(model_settings.model_path).predict(pd.DataFrame([payload]))[0]
        assert result.json() == {
            "sale_price": round(float(expected), 2), "currency": "USD", "model_run_id": "test-run",
        }
        assert result.headers["X-Request-ID"]
        schema = client.get("/openapi.json").json()["components"]["schemas"]["HouseFeatures"]
        assert len(schema["properties"]) == 79
        assert set(schema["required"]) == set(EXAMPLE_HOUSE)
        assert "1stFlrSF" in schema["properties"]


@pytest.mark.parametrize("payload", [
    {},
    EXAMPLE_HOUSE | {"OverallQual": 11},
    EXAMPLE_HOUSE | {"OverallQual": "7"},
    EXAMPLE_HOUSE | {"GrLivArea": True},
    EXAMPLE_HOUSE | {"GrLivArea": -1},
    EXAMPLE_HOUSE | {"Neighborhood": "  "},
    EXAMPLE_HOUSE | {"GarageArea": [400]},
    EXAMPLE_HOUSE | {"SalePrice": 123456},
])
def test_invalid_requests_return_structured_422(model_settings, payload):
    with TestClient(create_app(model_settings)) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    assert set(response.json()["detail"][0]) == {"loc", "msg"}


def test_monitoring_counts_successes_and_validation_errors(model_settings):
    with TestClient(create_app(model_settings)) as client:
        before = client.get("/metrics")
        prediction = client.post("/predict", json=EXAMPLE_HOUSE | {"Neighborhood": "Unseen"})
        client.post("/predict", content="{", headers={"Content-Type": "application/json"})
        response = client.get("/metrics")
    assert response.status_code == 200
    assert prediction.status_code == 200
    assert 'house_price_http_requests_total{method="POST",route="/predict",status="200"} 0.0' in before.text
    assert 'house_price_http_requests_total{method="POST",route="/predict",status="200"} 1.0' in response.text
    assert 'house_price_http_requests_total{method="POST",route="/predict",status="422"} 1.0' in response.text
    assert "house_price_http_request_duration_seconds_bucket" in response.text
    assert "house_price_process_cpu_seconds_total" in response.text
    assert "house_price_process_resident_memory_bytes" in response.text
    assert "house_price_model_ready 1.0" in response.text
    assert "house_price_prediction_usd_count 1.0" in response.text
    assert f"house_price_prediction_usd_sum {prediction.json()['sale_price']}" in response.text


def test_liveness_and_readiness_when_artifact_missing(model_settings, tmp_path):
    settings = model_settings.model_copy(update={"model_path": tmp_path / "missing.joblib"})
    with TestClient(create_app(settings)) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 503
        assert client.post("/predict", json=EXAMPLE_HOUSE).status_code == 503
        metrics = client.get("/metrics").text
        assert "house_price_model_ready 0.0" in metrics
        assert "house_price_prediction_usd_count 0.0" in metrics


def test_unexpected_inference_error_is_sanitized(model_settings, monkeypatch):
    def fail(self, features):
        raise RuntimeError("internal model details")

    monkeypatch.setattr(ModelArtifact, "predict", fail)
    with TestClient(create_app(model_settings)) as client:
        response = client.post("/predict", json=EXAMPLE_HOUSE)
    assert response.status_code == 500
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    assert "internal model details" not in response.text
