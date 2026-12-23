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
        decision, rejected = apply_guardrails(
            [Proposal.model_validate(p) for p in state["proposals"]],
            AgentTask.model_validate(state["task"]),
        )
        for rejection in rejected:
            log.warning("rejected %s: %s", rejection.agent, rejection.reason)
        return {
            "decision": decision.model_dump(mode="json") if decision else None,
            "rejected": [r.model_dump(mode="json") for r in rejected],
        }

    async def route(state: RunState) -> RunState:
        if state["decision"] is None:
            log.warning("no usable proposal; nothing to dispatch")
            return {}
        decision = Decision.model_validate(state["decision"])
        tier, reasons = choose_tier(
            decision,
            AgentTask.model_validate(state["task"]),
            rules,
            await store.last_applied(state["batch_id"]),
        )
        decision = decision.model_copy(update={"tier": tier, "reasons": reasons})
        log.info("tier %s for %.2f: %s", tier, decision.price, "; ".join(reasons) or "all clear")
        return {"decision": decision.model_dump(mode="json")}

    async def dispatch(state: RunState) -> RunState:
        if state["decision"] is None:
            return {"record": None}
        view = await dispatcher.dispatch(
            state["run_id"], state["batch_id"], state["sim_day"], state["sim_hour"],
            Decision.model_validate(state["decision"]),
        )
        return {"record": view.model_dump(mode="json")}

    retry = RetryPolicy(max_attempts=3, retry_on=lambda exc: not isinstance(exc, BatchNotAtRisk))
    graph = StateGraph(RunState)
    graph.add_node("load_context", load_context, retry_policy=retry)
    graph.add_node("ask_agents", ask_agents)
    graph.add_node("apply_guardrails", guardrails)
    graph.add_node("route", route, retry_policy=retry)
    graph.add_node("dispatch", dispatch, retry_policy=retry)
    graph.add_edge(START, "load_context")
    graph.add_edge("load_context", "ask_agents")
    graph.add_edge("ask_agents", "apply_guardrails")
    graph.add_edge("apply_guardrails", "route")
    graph.add_edge("route", "dispatch")
    graph.add_edge("dispatch", END)
    return graph.compile(checkpointer=checkpointer)
