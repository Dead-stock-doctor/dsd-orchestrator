from fastapi.testclient import TestClient

from app.main import app
from app.settings import settings

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"service": "orchestrator", "status": "ok"}


def test_endpoints_are_todo():
    r = client.post("/runs", json={'batch_id': 'B1'})
    assert r.status_code == 501 and r.json() == {"todo": "B"}


def test_settings_load():
    assert settings.env == "dev" and settings.log_level
