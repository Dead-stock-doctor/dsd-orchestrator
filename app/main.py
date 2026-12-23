"""orchestrator (B, :8010): Orchestrator: builds AgentTasks, calls agents, guardrails decide. Stub: endpoints answer 501 until B builds them."""
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from dsd_contracts import api as A

SERVICE, OWNER = "orchestrator", "B"
app = FastAPI(title="orchestrator", description="Orchestrator: builds AgentTasks, calls agents, guardrails decide")


def todo() -> JSONResponse:
    return JSONResponse(status_code=501, content={"todo": OWNER})


@app.get("/health")
async def health() -> dict:
    return {"service": SERVICE, "status": "ok"}


@app.post("/runs", response_model=A.RunView, status_code=201)
async def create_run(body: A.RunCreate):
    return todo()


@app.get("/runs/{run_id}", response_model=A.RunView)
async def get_run(run_id: str):
    return todo()
