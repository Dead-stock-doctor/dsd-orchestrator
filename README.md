# orchestrator

Orchestrator: builds AgentTasks, calls agents, guardrails decide.

- **Owner:** B
- **Port:** 8010

## Endpoints

- `GET /health`
- `POST /runs`
- `GET /runs/{run_id}`

Stub endpoints answer **501** `{"todo": "B"}`; request and response models come from `dsd_contracts.api` (see `docs/spec/03-http-apis.md`).

## Run

```bash
uv sync --all-packages            # from the repo root
cd services/orchestrator
uv run pytest
uv run uvicorn app.main:app --reload --port 8010
```
