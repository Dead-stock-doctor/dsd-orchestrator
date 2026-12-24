"""The graph with in-memory fakes: resume after a crash, and one dispatch."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.graph import build_graph

from .test_guardrails import RULES, make_proposal, make_task

CONFIG = {"configurable": {"thread_id": "r1"}}
START = {"run_id": "r1", "store_id": "s1", "batch_id": "b1", "sim_day": 1, "sim_hour": 14}


class Crash(BaseException):
    """Stands in for the process dying; not an Exception, so nothing handles it."""


class Fakes:
    def __init__(self):
        self.loads = self.asks = 0
        self.dispatched = []
        self.crash = False
        self.answers = [make_proposal()]

    async def load(self, *args):
        self.loads += 1
        return make_task()

    async def ask_all(self, task):
        self.asks += 1
        if self.crash:
            raise Crash
        return self.answers, {"shelf_price": "proposed"}

    async def last_applied(self, batch_id):
        return None

    async def offers_sent(self, batch_id, sim_day):
        return frozenset()

    async def dispatch(self, run_id, batch_id, sim_day, sim_hour, decision):
        self.dispatched.append(decision)
        return decision


async def test_resumes_from_checkpoint_and_dispatches_once():
    fakes = Fakes()
    graph = build_graph(fakes, fakes, fakes, fakes, RULES, InMemorySaver())
    fakes.crash = True
    with pytest.raises(Crash):
        await graph.ainvoke(START, CONFIG, durability="sync")
    fakes.crash = False
    state = await graph.ainvoke(None, CONFIG, durability="sync")
    assert fakes.loads == 1
    assert fakes.asks == 2
    assert [d.tier for d in fakes.dispatched] == ["auto"]
    assert state["decision"]["price"] == 80

    # Resuming a finished run changes nothing.
    again = await graph.ainvoke(None, CONFIG, durability="sync")
    assert again["decision"] == state["decision"]
    assert len(fakes.dispatched) == 1


async def test_no_usable_proposal_dispatches_nothing():
    fakes = Fakes()

    async def nothing(task):
        return [], {"shelf_price": "timed out"}

    fakes.ask_all = nothing
    graph = build_graph(fakes, fakes, fakes, fakes, RULES, InMemorySaver())
    state = await graph.ainvoke(START, CONFIG)
    assert state["decision"] is None
    assert fakes.dispatched == []


@pytest.mark.parametrize(
    ("shelf_confidence", "offer_confidence", "sent"),
    [
        (0.9, 0.9, [("markdown", "auto"), ("offer", "auto")]),
        # Recording a decision withdraws the batch's pending one, so the manager's goes last.
        (0.1, 0.9, [("offer", "auto"), ("markdown", "manager")]),
        (0.9, 0.1, [("markdown", "auto"), ("offer", "manager")]),
        # Only one can wait for the manager: the shelf price.
        (0.1, 0.1, [("markdown", "manager")]),
    ],
)
async def test_an_offer_and_a_shelf_action_never_withdraw_each_other(
    shelf_confidence, offer_confidence, sent
):
    fakes = Fakes()
    fakes.answers = [
        make_proposal(agent="loyalty", action="offer", price=75, confidence=offer_confidence),
        make_proposal(confidence=shelf_confidence),
    ]
    graph = build_graph(fakes, fakes, fakes, fakes, RULES, InMemorySaver())
    state = await graph.ainvoke(START, CONFIG)
    assert [(d.proposal.action, d.tier) for d in fakes.dispatched] == sent
    assert state["record"]["proposal"]["action"] == "markdown"  # the run reports the shelf action
