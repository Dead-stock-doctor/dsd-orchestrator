"""Stand-ins for A's and C's services, so B can run end to end before theirs exist.

Development only, in memory, one process per role:  python -m devstack.stubs inventory
"""

import asyncio
import os
import sys
from contextlib import asynccontextmanager
from typing import Annotated, Any
from uuid import NAMESPACE_OID, uuid4, uuid5

import redis.asyncio as redis
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Query, Response

from app.bus import Bus
from dsd_contracts import (
    ARMS,
    AgentTask,
    Beta,
    CheckpointDue,
    DayContext,
    Event,
    PriceApproved,
    PriceProposed,
    Proposal,
    SaleCompleted,
    StockItem,
    expiry_bucket,
    hours_to_expiry,
    make_event,
    posterior_key,
    sim_time,
    to_stream,
)
from dsd_contracts.api import (
    ApproveIn,
    BatchRecord,
    CurvePoint,
    Label,
    LabelIn,
    LessonPatch,
    LessonView,
    ProposalCreate,
    ProposalView,
)


def new_app(title: str, lifespan=None) -> FastAPI:
    app = FastAPI(title=f"{title} (stand-in)", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"service": title, "status": "ok"}

    return app


def inventory() -> FastAPI:
    stock = [
        StockItem(sku="MILK-1L", name="Milk 1 L", category="dairy", units=60, price=60),
        StockItem(sku="BREAD-WW", name="Wholewheat bread", category="bakery", units=25, price=45),
        StockItem(sku="BERRIES-200", name="Mixed berries", category="fruit", units=18, price=180),
        StockItem(sku="PANEER-200", name="Paneer 200 g", category="dairy", units=30, price=95),
        StockItem(sku="CURD-400", name="Curd 400 g", category="dairy", units=0, price=50),
    ]
    clock = {"day": 1, "hour": 9}  # follows the last checkpoint
    names = {item.sku: item for item in stock}

    def record(batch_id, sku, units, unit_cost, price, expires_at, floor_price) -> BatchRecord:
        return BatchRecord(
            batch_id=batch_id, sku=sku, name=names[sku].name, category=names[sku].category,
            units=units, unit_cost=unit_cost, list_price=price, price=price, floor_price=floor_price,
            expires_at=expires_at, hours_to_expiry=0, status="active",
        )

    batches = {
        b.batch_id: b
        for b in (
            record("milk-01", "MILK-1L", 60, 42, 60, sim_time(1, 20), 30),
            record("berries-01", "BERRIES-200", 18, 110, 180, sim_time(2, 6), 100),
            record("paneer-01", "PANEER-200", 90, 60, 95, sim_time(2, 20), 55),
        )
    }
    proposals: dict[str, ProposalView] = {}
    client = redis.from_url(os.getenv("REDIS_URL", "redis://redis:6379/0"), decode_responses=True)
    bus = Bus(client, group="inventory")

    def current(batch: BatchRecord) -> BatchRecord:
        hours = hours_to_expiry(batch.expires_at, clock["day"], clock["hour"])
        return batch.model_copy(update={"hours_to_expiry": hours})

    async def on_proposed(event: Event) -> None:
        # The orchestrator has already sent the full record through POST /proposals.
        proposed = PriceProposed.model_validate(event.payload)
        if proposed.proposal_id not in proposals:
            raise LookupError(f"no record of {proposed.proposal_id}")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        consumer = asyncio.create_task(bus.consume("price.proposed", on_proposed))
        yield
        consumer.cancel()

    app = new_app("inventory", lifespan)

    @app.get("/stock")
    def get_stock() -> list[StockItem]:
        return stock

    @app.get("/batches")
    def get_batches() -> list[BatchRecord]:
        return [current(batch) for batch in batches.values()]

    @app.get("/batches/{batch_id}")
    def get_batch(batch_id: str) -> BatchRecord:
        if batch_id not in batches:
            raise HTTPException(404, "batch not found")
        return current(batches[batch_id])

    @app.get("/proposals")
    def get_proposals(status: str | None = None) -> list[ProposalView]:
        return [p for p in proposals.values() if status in (None, p.status)]

    @app.post("/proposals", status_code=201)
    def create_proposal(body: ProposalCreate) -> ProposalView:
        if body.proposal_id not in proposals:
            batch = batches[body.batch_id]
            proposals[body.proposal_id] = ProposalView(
                **body.model_dump(), sku=batch.sku, current_price=batch.price, list_price=batch.list_price,
                floor_price=batch.floor_price, created_at=sim_time(body.sim_day, body.sim_hour),
            )
            if body.status == "auto" and body.action in ("markdown", "bundle"):
                batch.price = body.price
        return proposals[body.proposal_id]

    @app.post("/proposals/{proposal_id}/approve")
    async def approve(
        proposal_id: str, body: ApproveIn, x_user_email: Annotated[str, Header()]
    ) -> ProposalView:
        proposal = proposals.get(proposal_id)
        if proposal is None:
            raise HTTPException(404, "proposal not found")
        if proposal.status != "pending":
            return proposal
        price = proposal.price if body.price is None else body.price
        override = price != proposal.price
        approval = PriceApproved(proposal_id=proposal_id, batch_id=proposal.batch_id, price=price,
                                 override=override, approved_by=x_user_email)
        key = f"{proposal.run_id}:{proposal.batch_id}:shelf:approved"
        await bus.publish_once(make_event("price.approved", approval, key))
        batches[proposal.batch_id].price = price
        proposal.price, proposal.status = price, "overridden" if override else "approved"
        return proposal

    @app.post("/dev/reset-prices")
    def reset_prices() -> dict[str, float]:
        for batch in batches.values():
            batch.price = batch.list_price
        return {key: batch.price for key, batch in batches.items()}

    @app.post("/dev/checkpoint")
    async def raise_checkpoint(
        batch_id: str = "milk-01", sim_day: int = 1, sim_hour: int = 9, key: str | None = None
    ):
        """Do what the Watchdog does. Send the same key twice to test a replay."""
        clock.update(day=sim_day, hour=sim_hour)
        due = CheckpointDue(store_id="store-1", sim_day=sim_day, sim_hour=sim_hour,
                            batch_ids=[batch_id], at_risk_units=24)  # fmt: skip
        event = make_event("checkpoint.due", due, key or uuid4().hex)
        if key:  # the same event id, as when Redis delivers an event again
            event = event.model_copy(update={"event_id": uuid5(NAMESPACE_OID, key)})
        await client.xadd(f"dsd.{event.type}", to_stream(event))
        return {"event_id": event.event_id}

    @app.post("/dev/sale")
    async def raise_sale(sale: SaleCompleted):
        event = make_event("sale.completed", sale, uuid4().hex)
        await client.xadd(f"dsd.{event.type}", to_stream(event))
        return {"event_id": event.event_id}

    return app


def simulator() -> FastAPI:
    app = new_app("simulator")
    start = {"milk-01": 60, "berries-01": 180, "paneer-01": 95}
    labels = {b: Label(batch_id=b, price=p, updated_at=sim_time(1, 0)) for b, p in start.items()}
    history: list[Label] = []

    @app.get("/day/{day}/context")
    def context(day: int) -> DayContext:
        return DayContext(
            sim_day=day, hour=0, event=None, weather=("rainy", "sunny", "cloudy")[day % 3], is_payday=day % 7 == 1
        )

    @app.get("/labels")
    def get_labels() -> list[Label]:
        return list(labels.values())

    @app.post("/labels")
    def set_label(body: LabelIn) -> Label:
        label = Label(**body.model_dump(), updated_at=sim_time(1, 0))
        labels[label.batch_id] = label
        history.append(label)
        return label

    @app.get("/dev/label-history")
    def label_history() -> list[Label]:
        return history

    return app


def memory() -> FastAPI:
    app = new_app("memory")
    lessons = {
        lesson.lesson_id: lesson
        for lesson in (
            LessonView(category=None, lesson_id="L-001", situation="dairy (MILK-1L), 6-12 hours to expiry, rainy weather",
                   advice="Cut milk by 20 % before 11:00; waiting until evening needs 40 %.",
                   evidence="Day 0 regret of ₹310 after a late markdown.",
                   alpha=6, beta=2, status="active", times_used=7),
            LessonView(category=None, lesson_id="L-002", situation="dairy, payday, any weather",
                   advice="Payday shoppers accept a 10 % smaller cut on dairy.",
                   evidence="Two paydays sold out early at 30 % off.",
                   alpha=4, beta=2, status="active", times_used=4),
            LessonView(category=None, lesson_id="L-003", situation="fruit, sunny weather, 12-24 hours to expiry",
                   advice="Pair berries with curd instead of cutting the price.",
                   evidence="One bundle day beat the markdown by ₹180.",
                   alpha=2, beta=1, status="candidate", times_used=1),
            LessonView(category=None, lesson_id="L-004", situation="bakery, evening",
                   advice="Halve bread prices at 18:00.",
                   evidence="Recovered less than a 20 % cut on three days.",
                   alpha=1, beta=5, status="retired", times_used=5),
        )
    }  # fmt: skip

    @app.get("/lessons")
    def get_lessons() -> list[LessonView]:
        return list(lessons.values())

    @app.get("/lessons/search")
    def search(situation: str, k: int = 5) -> list[LessonView]:
        usable = [x for x in lessons.values() if x.status in ("active", "pinned")]
        category = situation.split(" ")[0]
        matching = [x for x in usable if category in x.situation or x.status == "pinned"]
        return sorted(matching, key=lambda x: x.status != "pinned")[:k]

    @app.patch("/lessons/{lesson_id}")
    def patch(lesson_id: str, body: LessonPatch) -> LessonView:
        if lesson_id not in lessons:
            raise HTTPException(404, "lesson not found")
        lessons[lesson_id].status = body.status
        return lessons[lesson_id]

    @app.get("/posteriors")
    def posteriors(keys: Annotated[list[str], Query()]) -> dict[str, Beta]:
        # Sell-through rises with the discount; 20 % gives the best recovery.
        means = dict(zip((round(a * 100) for a in ARMS), (0.35, 0.5, 0.75, 0.8, 0.85, 0.9), strict=True))
        return {
            key: Beta(alpha=20 * means[int(key.rsplit(":", 1)[1])],
                      beta=20 * (1 - means[int(key.rsplit(":", 1)[1])]))
            for key in keys
        }  # fmt: skip

    return app


def learning() -> FastAPI:
    app = new_app("learning")

    @app.get("/curve")
    def curve() -> list[CurvePoint]:
        on = (420, 385, 330, 290, 235, 190, 165, 140, 128, 115)
        off = (420, 405, 430, 398, 415, 402, 425, 396, 410, 404)
        return [
            CurvePoint(sim_day=day, regret_on=a, regret_off=b)
            for day, (a, b) in enumerate(zip(on, off, strict=True), start=1)
        ]

    return app


def _agent_app(title: str, propose) -> FastAPI:
    """An agent with /dev/behaviour to set a delay, a failure or fixed proposal fields."""
    app = new_app(title)
    behaviour: dict[str, Any] = {}
    tasks: list[AgentTask] = []

    @app.post("/a2a/tasks")
    async def tasks_endpoint(task: AgentTask):
        tasks.append(task)
        await asyncio.sleep(behaviour.get("delay_s", 0))
        if behaviour.get("fail"):
            raise HTTPException(500, "told to fail")
        proposal = propose(task)
        if proposal is None:
            return Response(status_code=204)
        return proposal.model_copy(update=behaviour.get("fields", {}))

    @app.put("/dev/behaviour")
    def set_behaviour(body: dict[str, Any]):
        behaviour.clear()
        behaviour.update(body)
        return behaviour

    @app.get("/dev/tasks")
    def received() -> list[AgentTask]:
        return tasks

    return app


def pricing() -> FastAPI:
    def propose(task: AgentTask) -> Proposal:
        batch = task.batch
        bucket = expiry_bucket(batch.hours_to_expiry)

        def sell_through(arm: float) -> float:
            beta = task.posteriors.get(posterior_key(batch.category, bucket, arm), Beta())
            return beta.alpha / (beta.alpha + beta.beta)

        def recovery(arm: float) -> float:
            return sell_through(arm) * batch.units * batch.list_price * (1 - arm)

        arm = max(ARMS, key=recovery)
        cited = [lesson.lesson_id for lesson in task.lessons]
        return Proposal(
            agent="shelf_price", batch_id=batch.batch_id, action="markdown",
            price=round(batch.list_price * (1 - arm), 2), discount=arm, expected_recovery=recovery(arm),
            confidence=0.82, lesson_ids=cited,
            rationale=f"A {arm:.0%} cut should sell {sell_through(arm):.0%} of {batch.units} units "
                      f"before expiry" + (f", in line with {', '.join(cited)}." if cited else "."),
        )  # fmt: skip

    return _agent_app("Shelf-Price agent", propose)


def bundle() -> FastAPI:
    def propose(task: AgentTask) -> Proposal | None:
        partner = next((s for s in task.stock if s.units > 0), None)
        if partner is None:
            return None
        batch = task.batch
        return Proposal(
            agent="bundle", batch_id=batch.batch_id, action="bundle",
            price=round(batch.price * 0.9, 2),
            discount=round(1 - batch.price * 0.9 / batch.list_price, 4), items=[batch.sku, partner.sku],
            bundle_price=round(batch.price * 0.9 + partner.price, 2),
            expected_recovery=0.5 * batch.units * batch.price * 0.9, confidence=0.75,
            rationale=f"Pair with {partner.name} for breakfast.",
        )  # fmt: skip

    return _agent_app("Bundle agent", propose)


ROLES = {
    "inventory": (inventory, 8002),
    "simulator": (simulator, 8004),
    "memory": (memory, 8005),
    "learning": (learning, 8006),
    "pricing_agent": (pricing, 8201),
    "bundle_agent": (bundle, 8202),
}

if __name__ == "__main__":
    factory, port = ROLES[sys.argv[1]]
    uvicorn.run(factory(), host="0.0.0.0", port=port, log_level="warning")
