from fastapi.testclient import TestClient

from app.main import app
from app.settings import settings


def test_health():
    app.state.consumers = []  # without the lifespan there are no event consumers
    assert TestClient(app).get("/health").json() == {"service": "orchestrator", "status": "ok"}


def test_settings_load():
    assert settings.env == "dev" and settings.log_level
