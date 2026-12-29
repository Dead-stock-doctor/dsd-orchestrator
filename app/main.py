"""orchestrator (B, :8010): builds AgentTasks, calls agents, guardrails decide."""
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Literal
from uuid import uuid4

import httpx
import redis.asyncio as redis
from fastapi import FastAPI, HTTPException
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from dsd_common.metrics import instrument
from dsd_contracts import api as A

from .bus import Bus
from .clients import Agents, DirectExecutor, Inventory, McpContextLoader, McpExecutor, Simulator
from .dispatcher import Dispatcher
from .graph import build_graph
from .guardrails import TierRules
from .log import setup_logging
from .runner import Runner, make_run_id
from .settings import settings
from .store import Store, open_pool

SERVICE = "orchestrator"
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(settings.log_level)
    pool = await open_pool(settings.database_url)
    redis_client = redis.from_url(settings.redis_url, decode_responses=True)
    async with pool, redis_client, httpx.AsyncClient(timeout=10) as http:
        store = Store(pool)
        await store.setup()
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()
        bus = Bus(redis_client)
        inventory = Inventory(http, settings.inventory_url)
        executor = (
            McpExecutor(settings.pos_esl_mcp_url, settings.outreach_mcp_url)
            if settings.dispatch_via_mcp
            else DirectExecutor(Simulator(http, settings.simulator_url))
        )
        dispatcher = Dispatcher(store, bus, inventory, executor)
        graph = build_graph(
            McpContextLoader(settings.domain_mcp_url, settings),
            Agents(http, settings.agent_urls, settings.agent_timeout_s),
            dispatcher,
            store,
            TierRules(
                max_batch_value=settings.auto_max_batch_value,
                min_confidence=settings.auto_min_confidence,
                morning_plan_until_hour=settings.morning_plan_until_hour,
            ),
            checkpointer,
        )
        runner = Runner(graph, store, settings.max_parallel_runs)
        await runner.resume_unfinished()
        consumers = [
            asyncio.create_task(bus.consume(event_type, handler), name=event_type)
            for event_type, handler in (
                ("checkpoint.due", runner.on_checkpoint_due),
                ("price.approved", dispatcher.on_price_approved),
                ("sale.completed", dispatcher.on_sale_completed),
                ("b2b.reply.received", dispatcher.on_b2b_reply),
            )
        ]
        app.state.store, app.state.runner, app.state.inventory = store, runner, inventory
        app.state.consumers = consumers
        log.info(
            "orchestrator ready, agents: %s; actions go out %s", ", ".join(settings.agent_urls),
            "through pos_esl_mcp and outreach_mcp" if settings.dispatch_via_mcp else "to the simulator directly",
        )
        yield
        for consumer in consumers:
            consumer.cancel()
        await asyncio.gather(*consumers, return_exceptions=True)
        await runner.stop()


app = FastAPI(
    title=SERVICE,
    description="Orchestrator: builds AgentTasks, calls agents, guardrails decide",
    lifespan=lifespan,
)
instrument(app)


@app.get("/health")
async def health() -> dict:
    stopped = [task.get_name() for task in app.state.consumers if task.done()]
    if stopped:
        raise HTTPException(503, f"consumers stopped: {', '.join(stopped)}")
    return {"service": SERVICE, "status": "ok"}


@app.post("/runs", response_model=A.RunView, status_code=201)
async def create_run(body: A.RunCreate):
    try:
        now = await app.state.inventory.sim_now(body.batch_id)
    except httpx.HTTPError as exc:
        raise HTTPException(502, "inventory did not answer") from exc
    if now is None:
        raise HTTPException(404, "batch not found")
    sim_day, sim_hour = now
    run_id = make_run_id(uuid4().hex, body.batch_id, sim_day, sim_hour)
    await app.state.runner.start(run_id, settings.store_id, body.batch_id, sim_day, sim_hour)
    return A.RunView(run_id=run_id, status="running")


@app.get("/runs/{run_id}", response_model=A.RunView)
async def get_run(run_id: str):
    run = await app.state.store.get_run(run_id)
    if run is None:
        raise HTTPException(404, "run not found")
    return {name: run[name] for name in A.RunView.model_fields}


@app.post("/runs/{run_id}/retry", response_model=A.RunView, status_code=202)
async def retry_run(run_id: str):
    if not await app.state.runner.retry(run_id):
        raise HTTPException(409, "only a failed run can be retried")
    return A.RunView(run_id=run_id, status="running")


@app.get("/offers")
async def list_offers(
    status: Literal["open", "accepted", "declined", "revoked", "all"] = "open", batch_id: str | None = None
) -> list[dict]:
    return await app.state.store.list_offers(status, batch_id)
