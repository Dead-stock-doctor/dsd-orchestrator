"""D61: the orchestrator counts runs by outcome and decisions by tier."""

import asyncio

from langgraph.checkpoint.memory import InMemorySaver
from prometheus_client import REGISTRY

from app.dispatcher import Dispatcher
from app.graph import build_graph
from app.guardrails import Decision
from app.runner import Runner

from .test_graph import Fakes
from .test_guardrails import RULES, make_proposal


def value(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


class FakeStore:
    def __init__(self):
        self.finished, self.failed = [], []

    async def get_run(self, run_id):
        return {"run_id": run_id, "store_id": "s1", "batch_id": "b1", "sim_day": 1, "sim_hour": 14}

    async def finish_run(self, run_id, state):
        self.finished.append(run_id)

    async def fail_run(self, run_id, error):
        self.failed.append(run_id)


async def test_runs_are_counted_by_outcome():
    fakes, store = Fakes(), FakeStore()
    runner = Runner(build_graph(fakes, fakes, fakes, fakes, RULES, InMemorySaver()), store, 2)
    decided, failed = value("dsd_orchestrator_runs_total", outcome="decided"), value(
        "dsd_orchestrator_runs_total", outcome="failed")
    await runner._execute("m1")

    async def boom(*_):
        raise RuntimeError("inventory down")
    fakes.load = boom
    await runner._execute("m2")
    await asyncio.sleep(0)
    assert (store.finished, store.failed) == (["m1"], ["m2"])
    assert value("dsd_orchestrator_runs_total", outcome="decided") == decided + 1
    assert value("dsd_orchestrator_runs_total", outcome="failed") == failed + 1


class NoPendingStore:
    async def withdraw_pending(self, batch_id, keep):  # D60: nothing older to withdraw
        return 0


class FakeInventory:
    async def record(self, body):
        return body


async def test_decisions_are_counted_by_tier_and_action():
    before = value("dsd_proposals_total", tier="hold", action="markdown")
    decision = Decision(proposal_id="p1", proposal=make_proposal(), current_price=100, price=100, discount=0,
                        expected_recovery=10, tier="hold")
    await Dispatcher(NoPendingStore(), None, FakeInventory(), None).dispatch("r1", "b1", 1, 14, decision)
    assert value("dsd_proposals_total", tier="hold", action="markdown") == before + 1
