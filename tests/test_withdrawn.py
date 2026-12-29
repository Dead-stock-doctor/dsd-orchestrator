"""D60: a newer proposal for a batch withdraws the older pending one here too, as inventory does (D34).

Runs on Postgres: set TEST_DATABASE_URL to a throwaway database (the test empties the orchestrator schema there).
"""

import asyncio
import os
import sys
from types import SimpleNamespace

import pytest

from app.clients import DirectExecutor
from app.dispatcher import Dispatcher
from app.guardrails import Decision
from app.store import Store, open_pool

from .test_guardrails import make_proposal

pytestmark = pytest.mark.skipif("TEST_DATABASE_URL" not in os.environ, reason="needs TEST_DATABASE_URL")


@pytest.fixture(scope="module")
def event_loop_policy():
    # psycopg's async mode cannot use Windows' default Proactor loop.
    if sys.platform == "win32":
        return asyncio.WindowsSelectorEventLoopPolicy()
    return asyncio.DefaultEventLoopPolicy()


class FakeInventory:
    async def record(self, proposal):
        return SimpleNamespace(proposal_id=proposal.proposal_id, price=None)


class FakeSimulator:
    def __init__(self):
        self.labels = []

    async def set_label(self, batch_id, price):
        self.labels.append((batch_id, price))


class FakeBus:
    async def publish_once(self, event):
        return True


def decision(pid: str, tier: str, action: str = "markdown", price: float = 80.0) -> Decision:
    return Decision(
        proposal_id=pid, proposal=make_proposal(action=action, price=price), current_price=100,
        price=price, discount=0.2, expected_recovery=1000, tier=tier,
    )


@pytest.fixture
async def store():
    pool = await open_pool(os.environ["TEST_DATABASE_URL"])
    s = Store(pool)
    await s.setup()
    async with pool.connection() as conn:
        await conn.execute("TRUNCATE offer_sale, action, run")
    yield s
    await pool.close()


async def test_a_newer_proposal_withdraws_the_older_pending_one(store):
    d = Dispatcher(store, FakeBus(), FakeInventory(), DirectExecutor(FakeSimulator()))  # D59
    for run_id, hour in (("r1", 10), ("r2", 13), ("r3", 13)):
        await store.create_run(run_id, "s1", "b1", 1, hour)
    await store.create_run("r-other", "s1", "b2", 1, 10)

    await d.dispatch("r1", "b1", 1, 10, decision("p1", "manager"))
    await d.dispatch("r-other", "b2", 1, 10, decision("p-other", "manager"))
    assert (await store.get_action("p1"))["status"] == "pending"

    await d.dispatch("r2", "b1", 1, 13, decision("p2", "manager", price=75.0))
    assert (await store.get_action("p1"))["status"] == "withdrawn"
    assert (await store.get_action("p2"))["status"] == "pending"
    assert (await store.get_action("p-other"))["status"] == "pending"  # another batch keeps its own

    # A retry of the same proposal keeps it pending.
    await d.dispatch("r2", "b1", 1, 13, decision("p2", "manager", price=75.0))
    assert (await store.get_action("p2"))["status"] == "pending"

    # An automatic decision withdraws the pending one too, and is applied itself.
    await d.dispatch("r3", "b1", 1, 13, decision("p3", "auto", price=70.0))
    assert (await store.get_action("p2"))["status"] == "withdrawn"
    assert (await store.get_action("p3"))["status"] == "applied"


async def test_withdrawn_offers_are_not_listed(store):
    d = Dispatcher(store, FakeBus(), FakeInventory(), DirectExecutor(FakeSimulator()))  # D59
    await store.create_run("r1", "s1", "b1", 1, 10)
    await store.create_run("r2", "s1", "b1", 1, 13)
    await d.dispatch("r1", "b1", 1, 10, decision("o1", "manager", action="offer"))
    await d.dispatch("r2", "b1", 1, 13, decision("p2", "manager"))
    assert (await store.get_action("o1"))["status"] == "withdrawn"
    assert await store.list_offers("all", None) == []
