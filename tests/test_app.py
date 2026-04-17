import json


def test_health_returns_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert json.loads(response.data)["status"] == "ok"


def test_metrics_endpoint_reachable(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert b"inference_requests_total" in response.data


def test_predict_without_file_returns_400(client):
    response = client.post("/predict")
    assert response.status_code == 400
    assert "error" in json.loads(response.data)
