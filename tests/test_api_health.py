from fastapi.testclient import TestClient

from app.api import app


def test_health_reports_index_flag():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert "index_ready" in body


def test_ask_without_index_returns_503(monkeypatch):
    monkeypatch.setattr("app.api.index_ready", lambda: False)
    client = TestClient(app)
    response = client.post("/ask", json={"question": "How many PTO days?"})
    assert response.status_code == 503
