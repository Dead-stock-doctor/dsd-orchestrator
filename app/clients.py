"""Everything the orchestrator calls: read tools, agents, inventory and the simulator."""

import asyncio
import logging
from collections.abc import Awaitable
from typing import Any, Protocol, TypeVar

import httpx
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from pydantic import TypeAdapter

from dsd_contracts import (
    ARMS,
    SIM_EPOCH,
    AgentTask,
    Batch,
    Beta,
    DayContext,
    Guardrails,
    Lesson,
    Proposal,
    StockItem,
    expiry_bucket,
    hours_to_expiry,
    posterior_key,
    situation_text,
)
from dsd_contracts.api import (
    BatchRecord,
    LabelIn,
    LessonView,
    ProposalCreate,
    ProposalView,
)

from .guardrails import effective_floor

log = logging.getLogger(__name__)

T = TypeVar("T")

_BATCHES = TypeAdapter(list[BatchRecord])
_STOCK = TypeAdapter(list[StockItem])
_LESSONS = TypeAdapter(list[LessonView])
_POSTERIORS = TypeAdapter(dict[str, Beta])


class BatchNotAtRisk(LookupError):
    pass


class LimitSettings(Protocol):
    max_cut: float
    auto_max_cut: float
    step: float
    below_cost_within_hours: float


class ContextLoader(Protocol):
    async def load(
        self, run_id: str, batch_id: str, sim_day: int, sim_hour: int
    ) -> AgentTask: ...


class McpContextLoader:
    """Builds the AgentTask by calling each domain_mcp read tool once."""

    def __init__(self, url: str, limits: LimitSettings) -> None:
        self._url = f"{url.rstrip('/')}/mcp"
        self._limits = limits

    async def load(
        self, run_id: str, batch_id: str, sim_day: int, sim_hour: int
    ) -> AgentTask:
        transport = StreamableHttpTransport(self._url, headers={"X-Run-Id": run_id})
        async with Client(transport, timeout=15) as mcp:
            batches, stock, day = await asyncio.gather(
                self._call(mcp, "get_at_risk_batches", {}),
                self._call(mcp, "get_stock", {}),
                self._call(mcp, "get_day_context", {"sim_day": sim_day}),
            )
            record = next(
                (b for b in _BATCHES.validate_python(batches) if b.batch_id == batch_id), None
            )
            if record is None:
                raise BatchNotAtRisk(f"batch {batch_id} is not at risk")
            hours_left = hours_to_expiry(record.expires_at, sim_day, sim_hour)
            batch = Batch(
                **record.model_dump(exclude={"status", "hours_to_expiry"}),
                hours_to_expiry=hours_left,
            )
            context = DayContext.model_validate(day | {"sim_day": sim_day, "hour": sim_hour})
            bucket = expiry_bucket(hours_left)
            keys = [posterior_key(batch.category, bucket, arm) for arm in ARMS]
            # Learning data improves a proposal but is not needed for one.
            lessons, posteriors = await asyncio.gather(
                self._optional(
                    self._call(
                        mcp,
                        "get_lessons",
                        {
                            "situation": situation_text(batch, context),
                            "category": batch.category,
                            "k": 5,
                        },
                    ),
                    [],
                ),
                self._optional(self._call(mcp, "get_posteriors", {"keys": keys}), {}),
            )
        return AgentTask(
            run_id=run_id,
            batch=batch,
            stock=[s for s in _STOCK.validate_python(stock) if s.sku != batch.sku],
            context=context,
            lessons=[
                Lesson(**view.model_dump(include=set(Lesson.model_fields)))
                for view in _LESSONS.validate_python(lessons)
            ],
            posteriors=_POSTERIORS.validate_python(posteriors),
            limits=Guardrails(
                floor_price=effective_floor(
                    batch, hours_left, self._limits.below_cost_within_hours
                ),
                max_cut=self._limits.max_cut,
                auto_max_cut=self._limits.auto_max_cut,
                step=self._limits.step,
            ),
        )

    @staticmethod
    async def _call(mcp: Client, tool: str, args: dict[str, Any]) -> Any:
        content = (await mcp.call_tool(tool, args)).structured_content
        # MCP requires an object at the top level, so FastMCP wraps lists as {"result": [...]}.
        return content["result"] if content is not None and set(content) == {"result"} else content

    @staticmethod
    async def _optional(call: Awaitable[Any], default: T) -> Any | T:
        try:
            return await call
        except Exception as exc:
            log.warning("memory unavailable, continuing without it: %s", exc)
            return default


class Agents:
    """A2A client. An agent that fails or times out is skipped, never retried in the run."""

    def __init__(self, http: httpx.AsyncClient, urls: dict[str, str], timeout_s: float) -> None:
        self._http = http
        self._urls = urls
        self._timeout_s = timeout_s

    async def ask_all(self, task: AgentTask) -> tuple[list[Proposal], dict[str, str]]:
        """Return the proposals and one outcome per agent for the run record."""
        body = task.model_dump(mode="json")
        answers = await asyncio.gather(
            *(self._ask(name, url, task.run_id, body) for name, url in self._urls.items())
        )
        proposals = [proposal for proposal, _ in answers if proposal is not None]
        outcomes = {name: out for name, (_, out) in zip(self._urls, answers, strict=True)}
        return proposals, outcomes

    async def _ask(
        self, name: str, url: str, run_id: str, body: dict[str, Any]
    ) -> tuple[Proposal | None, str]:
        try:
            async with asyncio.timeout(self._timeout_s):
                response = await self._http.post(
                    f"{url}/a2a/tasks", json=body, headers={"X-Run-Id": run_id}, timeout=None
                )
            response.raise_for_status()
            if response.status_code == 204:
                return None, "no proposal"
            proposal = Proposal.model_validate_json(response.content)
            if proposal.agent != name:
                raise ValueError(f"answered as {proposal.agent}")
            return proposal, "proposed"
        except TimeoutError:
            outcome = f"timed out after {self._timeout_s:g} s"
        except (httpx.HTTPError, ValueError) as exc:
            outcome = f"failed: {type(exc).__name__}"
            log.warning("agent %s error detail: %s", name, exc)
        log.warning("agent %s skipped: %s", name, outcome)
        return None, outcome


class Inventory:
    def __init__(self, http: httpx.AsyncClient, url: str) -> None:
        self._http = http
        self._url = url

    async def record(self, proposal: ProposalCreate) -> ProposalView:
        """Store a decision. Inventory keeps one row per proposal_id, so repeating is safe."""
        response = await self._http.post(
            f"{self._url}/proposals", json=proposal.model_dump(mode="json")
        )
        response.raise_for_status()
        log.info("decision %s recorded as %s", proposal.proposal_id, proposal.status)
        return ProposalView.model_validate_json(response.content)

    async def units_left(self, batch_id: str) -> int:
        response = await self._http.get(f"{self._url}/batches/{batch_id}")
        if response.status_code == 404:
            return 0
        response.raise_for_status()
        return BatchRecord.model_validate_json(response.content).units

    async def sim_now(self, batch_id: str) -> tuple[int, int] | None:
        """The simulated day and hour, or None for an unknown batch.

        No API returns the clock itself, but a batch's expiry and remaining hours give it.
        """
        response = await self._http.get(f"{self._url}/batches/{batch_id}")
        if response.status_code == 404:
            return None
        response.raise_for_status()
        batch = BatchRecord.model_validate_json(response.content)
        until_expiry = (batch.expires_at - SIM_EPOCH).total_seconds() / 3600
        hours = max(0, round(until_expiry - batch.hours_to_expiry))
        return hours // 24 + 1, hours % 24


class Simulator:
    def __init__(self, http: httpx.AsyncClient, url: str) -> None:
        self._http = http
        self._url = url

    async def set_label(self, batch_id: str, price: float) -> None:
        """Set the shelf label. Setting the same price twice has no further effect."""
        body = LabelIn(batch_id=batch_id, price=price).model_dump()
        response = await self._http.post(f"{self._url}/labels", json=body)
        response.raise_for_status()
        log.info("shelf label for %s set to %.2f", batch_id, price)
