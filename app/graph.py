"""The run graph: load_context -> ask_agents -> apply_guardrails -> route -> dispatch.

State holds plain JSON so checkpoints stay readable and survive model changes.
"""

import logging
from typing import Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import RetryPolicy

from dsd_contracts import AgentTask, Proposal

from .clients import Agents, BatchNotAtRisk, ContextLoader
from .dispatcher import Dispatcher
from .guardrails import Decision, TierRules, apply_guardrails, choose_tier
from .store import Store

log = logging.getLogger(__name__)


class RunState(TypedDict, total=False):
    run_id: str
    store_id: str
    batch_id: str
    sim_day: int
    sim_hour: int
    task: dict[str, Any]
    proposals: list[dict[str, Any]]
    agents: dict[str, str]
    rejected: list[dict[str, Any]]
    decision: dict[str, Any] | None
    offer: dict[str, Any] | None  # a loyalty offer or bulk deal that goes out beside the decision
    record: dict[str, Any] | None  # the decision as inventory stored it


def build_graph(
    context: ContextLoader,
    agents: Agents,
    dispatcher: Dispatcher,
    store: Store,
    rules: TierRules,
    checkpointer: BaseCheckpointSaver,
) -> CompiledStateGraph:
    async def load_context(state: RunState) -> RunState:
        task = await context.load(
            state["run_id"], state["batch_id"], state["sim_day"], state["sim_hour"]
        )
        log.info(
            "context loaded: %d stock items, %d lessons, %d posteriors",
            len(task.stock), len(task.lessons), len(task.posteriors),
        )
        return {"task": task.model_dump(mode="json")}

    async def ask_agents(state: RunState) -> RunState:
        proposals, outcomes = await agents.ask_all(AgentTask.model_validate(state["task"]))
        log.info("agents answered: %s", outcomes)
        return {"proposals": [p.model_dump(mode="json") for p in proposals], "agents": outcomes}

    async def guardrails(state: RunState) -> RunState:
        decision, offer, rejected = apply_guardrails(
            [Proposal.model_validate(p) for p in state["proposals"]],
            AgentTask.model_validate(state["task"]),
            await store.offers_sent(state["batch_id"], state["sim_day"]),
        )
        for rejection in rejected:
            log.warning("rejected %s: %s", rejection.agent, rejection.reason)
        return {
            "decision": decision.model_dump(mode="json") if decision else None,
            "offer": offer.model_dump(mode="json") if offer else None,
            "rejected": [r.model_dump(mode="json") for r in rejected],
        }

    async def route(state: RunState) -> RunState:
        if state["decision"] is None:
            log.warning("no usable proposal; nothing to dispatch")
            return {}
        task = AgentTask.model_validate(state["task"])
        applied = await store.last_applied(state["batch_id"])

        def with_tier(raw: dict[str, Any]) -> Decision:
            decision = Decision.model_validate(raw)
            tier, reasons = choose_tier(decision, task, rules, applied)
            log.info(
                "tier %s for %s at %.2f: %s", tier, decision.proposal.action, decision.price,
                "; ".join(reasons) or "all clear",
            )
            return decision.model_copy(update={"tier": tier, "reasons": reasons})

        decision = with_tier(state["decision"])
        offer = with_tier(state["offer"]) if state.get("offer") else None
        if offer and offer.tier == decision.tier == "manager":
            # Inventory keeps one pending proposal per batch (D34), and the shelf price matters more.
            log.info("offer held back: the shelf price is waiting for the manager")
            offer = None
        return {
            "decision": decision.model_dump(mode="json"),
            "offer": offer.model_dump(mode="json") if offer else None,
        }

    async def dispatch(state: RunState) -> RunState:
        if state["decision"] is None:
            return {"record": None}
        decision = Decision.model_validate(state["decision"])
        offer = Decision.model_validate(state["offer"]) if state.get("offer") else None
        # Recording a decision withdraws the batch's pending proposal, so one for the manager goes last.
        todo = sorted(filter(None, (decision, offer)), key=lambda d: d.tier == "manager")
        views = {}
        for item in todo:
            views[item.proposal_id] = await dispatcher.dispatch(
                state["run_id"], state["batch_id"], state["sim_day"], state["sim_hour"], item
            )
        return {"record": views[decision.proposal_id].model_dump(mode="json")}

    retry = RetryPolicy(max_attempts=3, retry_on=lambda exc: not isinstance(exc, BatchNotAtRisk))
    graph = StateGraph(RunState)
    graph.add_node("load_context", load_context, retry_policy=retry)
    graph.add_node("ask_agents", ask_agents)
    graph.add_node("apply_guardrails", guardrails, retry_policy=retry)
    graph.add_node("route", route, retry_policy=retry)
    graph.add_node("dispatch", dispatch, retry_policy=retry)
    graph.add_edge(START, "load_context")
    graph.add_edge("load_context", "ask_agents")
    graph.add_edge("ask_agents", "apply_guardrails")
    graph.add_edge("apply_guardrails", "route")
    graph.add_edge("route", "dispatch")
    graph.add_edge("dispatch", END)
    return graph.compile(checkpointer=checkpointer)
