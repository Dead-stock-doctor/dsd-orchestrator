"""What the orchestrator puts in an AgentTask."""

from app import clients
from app.settings import Settings
from dsd_contracts import StockItem, sim_time
from dsd_contracts.api import BatchRecord

BATCH = BatchRecord(
    batch_id="b1", sku="MILK", name="Milk", category="dairy", units=10, unit_cost=38, list_price=60,
    price=60, floor_price=30, expires_at=sim_time(1, 22), hours_to_expiry=8, status="active",
)
REPLIES = {
    "get_at_risk_batches": [BATCH.model_dump(mode="json")],
    "get_stock": [
        StockItem(sku=sku, name=sku, category="dairy", units=units, price=60).model_dump()
        for sku, units in (("MILK", 10), ("BREAD", 5), ("OATS", 0))
    ],
    "get_day_context": {
        "sim_day": 1, "hour": 14, "weather": "rain", "event": None, "is_payday": False,
    },
    "get_lessons": [],
    "get_posteriors": {},
}


class FakeClient:
    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass


async def test_stock_leaves_out_the_at_risk_sku_and_lessons_match_its_category(monkeypatch):
    calls = {}

    async def call(mcp, tool, args):
        calls[tool] = args
        return REPLIES[tool]

    monkeypatch.setattr(clients, "Client", FakeClient)
    monkeypatch.setattr(clients.McpContextLoader, "_call", staticmethod(call))
    loader = clients.McpContextLoader("http://mcp", Settings(_env_file=None))
    task = await loader.load("r1", "b1", 1, 14)
    assert (task.batch.sku, task.batch.units) == ("MILK", 10)
    assert [s.sku for s in task.stock] == ["BREAD", "OATS"]
    assert calls["get_lessons"]["category"] == "dairy"
