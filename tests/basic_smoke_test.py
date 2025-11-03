\
import json
from fastapi.testclient import TestClient
from main import app

def test_health():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_chat_smoke():
    client = TestClient(app)
    r = client.post("/chat", json={"message": "What is LangChain used for?", "mode": "pipeline"})
    assert r.status_code == 200
    data = r.json()
    assert "answer" in data
