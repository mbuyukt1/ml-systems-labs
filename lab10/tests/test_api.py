import json
from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True


def test_predict_valid_and_logs(tmp_path, monkeypatch):
    log_file = tmp_path / "requests.jsonl"
    monkeypatch.setattr("app.main.LOG_PATH", log_file)

    valid_image = [[0.1] * 28 for _ in range(28)]
    with TestClient(app) as client:
        resp = client.post("/predict", json={"image": valid_image})
        assert resp.status_code == 200
        data = resp.json()
        assert 0 <= data["predicted_class"] <= 9
        assert len(data["probabilities"]) == 10
        assert abs(sum(data["probabilities"]) - 1.0) < 1e-3
        assert data["latency_ms"] >= 0.0

    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert {"time", "input_hash", "prediction", "confidence", "latency_ms"}.issubset(entry.keys())


def test_predict_invalid_shape_returns_400():
    bad_image = [[0.0] * 10 for _ in range(10)]
    with TestClient(app) as client:
        resp = client.post("/predict", json={"image": bad_image})
        assert resp.status_code == 400
        assert "Invalid input shape" in resp.json()["detail"]


def test_predict_out_of_range_returns_400():
    extreme_image = [[99.0] * 28 for _ in range(28)]
    with TestClient(app) as client:
        resp = client.post("/predict", json={"image": extreme_image})
        assert resp.status_code == 400
        assert "out of expected normalized range" in resp.json()["detail"]