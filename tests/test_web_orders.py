"""A business order from the web shop sells on the b2b channel, but no agent's café deal earned it."""
from unittest.mock import AsyncMock

import pytest

from app.dispatcher import Dispatcher
from dsd_contracts import SaleCompleted, make_event


@pytest.mark.parametrize("key,is_credited", [
    ("day-1:B-MILK-001:b2b:p-1:12", True),
    ("day-1:B-MILK-001:b2b:web-3f2a-0:12", False),
])
async def test_only_a_deals_own_sale_is_credited_to_it(key, is_credited):
    store = AsyncMock()
    store.has_open_offers.return_value = False
    dispatcher = Dispatcher.__new__(Dispatcher)
    dispatcher._store, dispatcher._inventory = store, AsyncMock()
    sale = SaleCompleted(batch_id="B-MILK-001", units=12, price=50, channel="b2b")
    await dispatcher.on_sale_completed(make_event("sale.completed", sale, key))
    assert store.record_offer_sale.called is is_credited
