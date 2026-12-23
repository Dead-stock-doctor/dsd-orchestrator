import asyncio

import httpx

from app.clients import Agents

from .test_guardrails import make_proposal, make_task


async def ask(handler, names, timeout_s=0.2):
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        agents = Agents(http, {name: f"http://{name}" for name in names}, timeout_s)
        return await agents.ask_all(make_task())


async def test_bad_agents_are_skipped_once_and_the_rest_still_count():
    calls = []

    async def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        calls.append(host)
        if host == "bundle":
            return httpx.Response(500)
        if host == "loyalty":
            await asyncio.sleep(5)
        if host == "b2b":
            return httpx.Response(200, json={"agent": "b2b"})
        return httpx.Response(200, json=make_proposal().model_dump())

    proposals, outcomes = await ask(handler, ["shelf_price", "bundle", "loyalty", "b2b"])
    assert [p.agent for p in proposals] == ["shelf_price"]
    assert outcomes["shelf_price"] == "proposed"
    assert outcomes["bundle"].startswith("failed")
    assert outcomes["loyalty"].startswith("timed out")
    assert outcomes["b2b"].startswith("failed")
    assert sorted(calls) == ["b2b", "bundle", "loyalty", "shelf_price"]


async def test_no_proposal_and_impersonation():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "bundle":
            return httpx.Response(204)
        if request.url.host == "loyalty":
            return httpx.Response(200, json=None, content=b"null")
        return httpx.Response(200, json=make_proposal(agent="bundle").model_dump())

    proposals, outcomes = await ask(handler, ["shelf_price", "bundle", "loyalty"])
    assert proposals == []
    assert outcomes["bundle"] == "no proposal"
    assert outcomes["loyalty"].startswith("failed")  # only 204 means "nothing to propose"
    assert outcomes["shelf_price"].startswith("failed")
