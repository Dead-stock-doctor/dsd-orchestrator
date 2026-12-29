"""D59: only approved actions leave the orchestrator, through the execution tool servers, keyed once."""

from app import clients
from app.dispatcher import Dispatcher
from app.guardrails import Decision
from dsd_contracts import PriceApproved, SaleCompleted, make_event
from dsd_contracts.api import ProposalView

from .test_guardrails import make_proposal


class FakeStore:
    def __init__(self):
        self.actions = {}

    async def save_action(self, run_id, batch_id, decision):
        p = decision.proposal
        self.actions.setdefault(decision.proposal_id, {
            "proposal_id": decision.proposal_id, "run_id": run_id, "batch_id": batch_id, "kind": p.action,
            "price": decision.price, "bundle_price": decision.bundle_price, "items": p.items,
            "rationale": p.rationale, "status": "pending",
        })
        return dict(self.actions[decision.proposal_id])

    async def get_action(self, proposal_id):
        return dict(self.actions[proposal_id])

    async def withdraw_pending(self, batch_id, keep):  # D60
        old = [a for a in self.actions.values()
               if a["batch_id"] == batch_id and a["status"] == "pending" and a["proposal_id"] != keep]
        for a in old:
            a["status"] = "withdrawn"
        return len(old)

    async def activate_action(self, proposal_id, price, status):
        self.actions[proposal_id] |= {"status": status, "price": price}

    async def record_offer_sale(self, *args):
        return True

    async def has_open_offers(self, batch_id):
        return any(a["status"] == "open" for a in self.actions.values())

    async def list_offers(self, status, batch_id):
        return [a for a in self.actions.values() if a["status"] == status and a["batch_id"] == batch_id]

    async def revoke_offers(self, batch_id):
        opened = [a for a in self.actions.values() if a["status"] == "open"]
        for a in opened:
            a["status"] = "revoked"
        return len(opened)


class FakeBus:
    def __init__(self):
        self.published = []

    async def publish_once(self, event):
        self.published.append(event)
        return True


class FakeInventory:
    async def record(self, proposal):
        return ProposalView(**proposal.model_dump(exclude={"price"}), price=None, sku="MILK", current_price=100,
                            list_price=100, floor_price=50, created_at="2026-01-05T09:00:00Z")

    async def units_left(self, batch_id):
        return 0


class RecordingExecutor(clients.McpExecutor):
    """The real executor with the MCP transport replaced by a list."""

    def __init__(self):
        super().__init__("http://pos:8105", "http://outreach:8104")
        self.calls = []

    async def _call(self, url, tool, args):
        self.calls.append((url.split("//")[1].split(":")[0], tool, args))
        return {"adapter": "simulator", "repeated": False}


def decision(pid, tier, **proposal):
    p = make_proposal(**proposal)
    return Decision(proposal_id=pid, proposal=p, current_price=100, price=p.price, discount=p.discount,
                    bundle_price=p.bundle_price, expected_recovery=p.expected_recovery, tier=tier)


def setup():
    store, bus, executor = FakeStore(), FakeBus(), RecordingExecutor()
    return Dispatcher(store, bus, FakeInventory(), executor), store, bus, executor


async def test_auto_markdown_sets_the_label_through_pos_esl():
    dispatcher, store, _, executor = setup()
    await dispatcher.dispatch("r1", "b1", 1, 14, decision("p1", "auto"))
    assert executor.calls == [("pos", "set_price", {
        "idempotency_key": "r1:b1:shelf:label", "batch_id": "b1", "price": 80.0})]
    assert store.actions["p1"]["status"] == "applied"


async def test_manager_tier_waits_for_price_approved():
    dispatcher, store, bus, executor = setup()
    await dispatcher.dispatch("r1", "b1", 1, 9, decision("p1", "manager", price=60.0, discount=0.4))
    assert executor.calls == [] and [e.type for e in bus.published] == ["price.proposed"]
    approved = PriceApproved(proposal_id="p1", batch_id="b1", price=55.0, approved_by="m@x.in", override=True)
    event = make_event("price.approved", approved, "p1:b1:shelf:approve")
    await dispatcher.on_price_approved(event)
    await dispatcher.on_price_approved(event)  # redelivered: the action is no longer pending
    assert executor.calls == [("pos", "set_price", {
        "idempotency_key": "r1:b1:shelf:label", "batch_id": "b1", "price": 55.0})]


async def test_bundle_goes_out_as_a_kit_with_the_managers_rupees():
    dispatcher, store, _, executor = setup()
    await dispatcher.dispatch("r1", "b1", 1, 9, decision(
        "p1", "manager", agent="bundle", action="bundle", price=80.0, bundle_price=150.0, items=["MILK", "OATS"]))
    approved = PriceApproved(proposal_id="p1", batch_id="b1", price=70.0, approved_by="m@x.in", override=True)
    await dispatcher.on_price_approved(make_event("price.approved", approved, "p1:b1:bundle:approve"))
    assert executor.calls == [("pos", "publish_bundle", {
        "idempotency_key": "r1:b1:bundle:label", "batch_id": "b1", "price": 70.0, "bundle_price": 140.0,
        "items": ["MILK", "OATS"]})]


async def test_offers_go_through_outreach_and_are_revoked_when_the_batch_sells_out():
    dispatcher, store, _, executor = setup()
    await dispatcher.dispatch("r1", "b1", 1, 15, decision(
        "p1", "auto", agent="loyalty", action="offer", rationale="[families] milk tonight"))
    await dispatcher.dispatch("r1", "b1", 1, 15, decision(
        "p2", "auto", agent="b2b", action="b2b_deal", rationale="cafe-blue: 20 L at 75"))
    assert [(c[0], c[1]) for c in executor.calls] == [("outreach", "send_push"), ("outreach", "send_whatsapp")]
    assert executor.calls[0][2]["segment"] == "families"
    assert executor.calls[0][2]["idempotency_key"] == "r1:b1:offer:send"
    assert executor.calls[1][2]["idempotency_key"] == "r1:b1:b2b:send"
    executor.calls.clear()
    sale = SaleCompleted(batch_id="b1", units=3, price=80.0, channel="shelf")
    await dispatcher.on_sale_completed(make_event("sale.completed", sale, "s:b1:shelf:1"))
    assert sorted((c[1], c[2]["idempotency_key"]) for c in executor.calls) == [
        ("revoke", "r1:b1:b2b:revoke"), ("revoke", "r1:b1:offer:revoke")]
    assert {a["status"] for a in store.actions.values()} == {"revoked"}


async def test_direct_executor_keeps_todays_behaviour():
    labels = []

    class Sim:
        async def set_label(self, batch_id, price):
            labels.append((batch_id, price))

    direct = clients.DirectExecutor(Sim())
    action = {"run_id": "r1", "batch_id": "b1", "kind": "markdown", "price": 80.0, "proposal_id": "p1"}
    await direct.put_on_shelf(action, 80.0)
    await direct.send_offer(action | {"kind": "offer"}, 70.0)
    await direct.revoke_offer(action | {"kind": "offer"})
    assert labels == [("b1", 80.0)]


async def test_a_cafe_gets_the_managers_price_and_never_the_agents_reasoning():
    """B's review: the agent proposed Rs 38, the manager approved Rs 45; the café must be told 45, and nothing of the
    model's words or its private reasoning ("Floor is Rs 30, so there is room to go lower") may go out."""
    dispatcher, store, _, executor = setup()
    await dispatcher.dispatch("r1", "b1", 1, 15, decision(
        "p1", "manager", agent="b2b", action="b2b_deal", price=38.0, items=["BREAD-WHITE"],
        rationale="Crumbs Bakery (bakery_crumbs), 25 units @ Rs 38.00: We can offer 25 units at Rs 38 each. "
                  "- Floor is Rs 30, so there is room to go lower"))
    approved = PriceApproved(proposal_id="p1", batch_id="b1", price=45.0, approved_by="m@x.in", override=True)
    await dispatcher.on_price_approved(make_event("price.approved", approved, "p1:b1:b2b:approve"))
    (target, tool, args), = executor.calls
    assert (target, tool, args["price"], args["partner_id"]) == ("outreach", "send_whatsapp", 45.0, "bakery_crumbs")
    assert args["text"] == "Bulk offer from our store: 25 units of BREAD-WHITE at Rs 45.00 per unit. Reply to accept."
    assert "38" not in args["text"] and "Floor" not in args["text"]


async def test_a_loyalty_push_carries_only_the_code_written_offer():
    dispatcher, store, _, executor = setup()
    await dispatcher.dispatch("r1", "b1", 1, 15, decision(
        "p1", "auto", agent="loyalty", action="offer", price=48.0, items=["MILK-1L"],
        rationale="[fitness] Protein top-up: 20% off milk - gym crowd buys after 6 pm"))
    (_, tool, args), = executor.calls
    assert tool == "send_push" and args["segment"] == "fitness"
    assert args["text"] == "Members' offer: MILK-1L at Rs 48.00 today." and "gym" not in args["text"]
