"""sale.completed: an offer is credited with its own sales; the open offers of a sold-out batch are revoked."""

from app.dispatcher import Dispatcher
from dsd_contracts import SaleCompleted, make_event


class FakeStore:
    """The few action rows the dispatcher touches, with the same rules as store.py's SQL."""

    def __init__(self, actions):
        self.actions = {a["proposal_id"]: dict(a) for a in actions}
        self.sales: dict[str, tuple] = {}

    async def record_offer_sale(self, event_id, batch_id, kind, units, price):
        live = [a for a in self.actions.values()
                if a["batch_id"] == batch_id and a["kind"] == kind and a["status"] in ("pending", "open", "accepted")]
        if not live:
            return False
        target = live[-1]
        self.sales.setdefault(event_id, (target["proposal_id"], units, price))
        target["status"] = "accepted"
        return True

    async def has_open_offers(self, batch_id):
        return any(a["batch_id"] == batch_id and a["status"] == "open" for a in self.actions.values())

    async def list_offers(self, status, batch_id):
        return [dict(a) for a in self.actions.values() if a["batch_id"] == batch_id and a["status"] == status]

    async def revoke_offers(self, batch_id):
        found = [a for a in self.actions.values() if a["batch_id"] == batch_id and a["status"] == "open"]
        for a in found:
            a["status"] = "revoked"
        return len(found)


class FakeExecutor:
    """Approved actions leave through an executor (D59); here it only records the revocations."""

    def __init__(self):
        self.revoked: list[str] = []

    async def revoke_offer(self, offer):
        self.revoked.append(offer["proposal_id"])


class FakeInventory:
    def __init__(self, units):
        self.units, self.asked = units, 0

    async def units_left(self, batch_id):
        self.asked += 1
        return self.units[batch_id]


def offer(pid, kind, batch="b1", status="open"):
    return {"proposal_id": pid, "batch_id": batch, "kind": kind, "status": status}


def sale(channel, batch="b1", units=2):
    return make_event("sale.completed", SaleCompleted(batch_id=batch, units=units, price=40, channel=channel),
                      f"sale:{batch}:{channel}:{units}")


def statuses(store):
    return {pid: a["status"] for pid, a in store.actions.items()}


async def test_open_offers_are_revoked_when_a_sale_empties_the_batch():
    store = FakeStore([offer("o1", "offer"), offer("d1", "b2b_deal"), offer("x1", "offer", batch="b2")])
    inventory = FakeInventory({"b1": 10, "b2": 5})
    dispatcher = Dispatcher(store, None, inventory, FakeExecutor())

    await dispatcher.on_sale_completed(sale("offer"))
    assert statuses(store) == {"o1": "accepted", "d1": "open", "x1": "open"}  # units left: the deal stays open

    await dispatcher.on_sale_completed(sale("shelf"))
    assert statuses(store)["d1"] == "open"  # a shelf sale does not end an offer (D46)

    inventory.units["b1"] = 0
    last = sale("shelf", units=8)
    await dispatcher.on_sale_completed(last)
    assert statuses(store) == {"o1": "accepted", "d1": "revoked", "x1": "open"}  # another batch keeps its offer

    await dispatcher.on_sale_completed(last)  # a repeated event changes nothing
    assert statuses(store) == {"o1": "accepted", "d1": "revoked", "x1": "open"}


async def test_a_deal_that_takes_the_last_units_revokes_the_other_offers():
    store = FakeStore([offer("o1", "offer"), offer("o2", "offer"), offer("d1", "b2b_deal")])
    dispatcher = Dispatcher(store, None, FakeInventory({"b1": 0}), FakeExecutor())
    await dispatcher.on_sale_completed(sale("b2b", units=40))
    assert statuses(store) == {"o1": "revoked", "o2": "revoked", "d1": "accepted"}


async def test_no_open_offers_does_not_ask_inventory():
    inventory = FakeInventory({"b1": 0})
    await Dispatcher(FakeStore([]), None, inventory, FakeExecutor()).on_sale_completed(sale("shelf"))
    assert inventory.asked == 0
