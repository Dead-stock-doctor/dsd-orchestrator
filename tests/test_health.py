from fastapi.testclient import TestClient

from app.main import app
from app.settings import settings


def test_health():
    app.state.consumers = []  # without the lifespan there are no event consumers
    assert TestClient(app).get("/health").json() == {"service": "orchestrator", "status": "ok"}


def test_settings_load():
    assert settings.env == "dev" and settings.log_level


def test_metrics_endpoint():
    """D61: every service serves Prometheus metrics at /metrics."""
    from fastapi.testclient import TestClient as _Client

    r = _Client(app).get("/metrics")
    assert r.status_code == 200 and "dsd_llm_calls_total" in r.text
