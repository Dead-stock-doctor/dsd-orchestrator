"""Turns decisions, approvals and sales into side effects. Safe to repeat after a crash."""

import logging

from dsd_common.metrics import PROPOSALS
from dsd_contracts import (
    B2BReplyReceived,
    Event,
    PriceApproved,
    PriceProposed,
    SaleCompleted,
    idempotency_key,
    make_event,
)
from dsd_contracts.api import ProposalCreate, ProposalView

from .bus import Bus
from .clients import Executor, Inventory
from .guardrails import OFFER_KINDS, Decision
from .store import Store

log = logging.getLogger(__name__)

_CHANNELS = {"markdown": "shelf", "bundle": "bundle", "offer": "offer", "b2b_deal": "b2b"}
_KINDS = {"offer": "offer", "b2b": "b2b_deal"}  # which offers sell on a channel
REPLY_MAX = 1000


class Dispatcher:
    def __init__(self, store: Store, bus: Bus, inventory: Inventory, executor: Executor) -> None:
        self._store = store
        self._bus = bus
        self._inventory = inventory
        self._executor = executor  # only approved actions reach it, through _activate and revocation

    async def dispatch(
        self, run_id: str, batch_id: str, sim_day: int, sim_hour: int, decision: Decision
    ) -> ProposalView:
        """Record the decision in inventory first: a label never changes without a record of why."""
        proposal = decision.proposal
        tier = decision.record_tier
        key = idempotency_key(run_id, batch_id, _CHANNELS[proposal.action], "decision")
        view = await self._inventory.record(
            ProposalCreate(
                proposal_id=decision.proposal_id,
                run_id=run_id,
                batch_id=batch_id,
                agent=proposal.agent,
                action=proposal.action,
                price=decision.price,
                discount=decision.discount,
                bundle_price=decision.bundle_price,
                items=proposal.items,
                expected_recovery=decision.expected_recovery,
                confidence=proposal.confidence,
                rationale=proposal.rationale,
                lesson_ids=proposal.lesson_ids,
                tier=tier,
                status="pending" if tier == "manager" else "auto",
                idempotency_key=key,
                sim_day=sim_day,
                sim_hour=sim_hour,
            )
        )
        # Recording it withdrew the batch's older pending proposal in inventory (D34); say so here too.
        if withdrawn := await self._store.withdraw_pending(batch_id, decision.proposal_id):
            log.info("withdrew %d older pending proposal(s) of %s", withdrawn, batch_id)
        PROPOSALS.labels(tier=decision.tier or tier, action=proposal.action).inc()
        if decision.tier == "hold":
            log.info("holding price of %s", batch_id)
            return view
        action = await self._store.save_action(run_id, batch_id, decision)
        if tier == "auto":
            # Inventory answers with a lower price if a manager approved one during this run.
            await self._activate(action, decision.price if view.price is None else view.price)
            return view
        payload = PriceProposed(
            proposal_id=decision.proposal_id,
            run_id=run_id,
            batch_id=batch_id,
            price=decision.price,
            discount=decision.discount,
            tier="manager",
            rationale=proposal.rationale,
            lesson_ids=proposal.lesson_ids,
            agent=proposal.agent,
        )
        sent = await self._bus.publish_once(make_event("price.proposed", payload, key))
        log.info("price.proposed %s", "published" if sent else "was already published")
        return view

    async def on_price_approved(self, event: Event) -> None:
        approval = PriceApproved.model_validate(event.payload)
        action = await self._store.get_action(approval.proposal_id)
        if action is None:
            raise LookupError(f"unknown proposal {approval.proposal_id}")
        log.info(
            "proposal %s approved by %s at %.2f%s", approval.proposal_id, approval.approved_by,
            approval.price, " (override)" if approval.override else "",
        )
        await self._activate(action, approval.price)

    async def on_sale_completed(self, event: Event) -> None:
        """Credit an offer with its own sales, and close the open offers of a batch that is gone.

        An offer runs all day beside the shelf (D46), so an ordinary shelf sale leaves it open.
        """
        sale = SaleCompleted.model_validate(event.payload)
        # A business order from the web shop is a sale of its own, not a café taking up an agent's deal.
        is_web_order = ":web-" in event.idempotency_key
        if not is_web_order and (kind := _KINDS.get(sale.channel)):
            credited = await self._store.record_offer_sale(
                str(event.event_id), sale.batch_id, kind, sale.units, sale.price
            )
            log.info(
                "%d units of %s sold by %s%s", sale.units, sale.batch_id, kind,
                "" if credited else ", which this service did not send",
            )
        if await self._store.has_open_offers(sale.batch_id) and not await self._inventory.units_left(
            sale.batch_id
        ):
            for offer in await self._store.list_offers("open", sale.batch_id):
                await self._executor.revoke_offer(offer)
            closed = await self._store.revoke_offers(sale.batch_id)
            log.info("%s is sold out, closed %d open offers", sale.batch_id, closed)

    async def on_b2b_reply(self, event: Event) -> None:
        """A café turned a deal down. Its text is data: kept for the manager to read, never acted on.

        The B2B agent reads the same event and answers in the batch's next run.
        """
        reply = B2BReplyReceived.model_validate(event.payload)
        partner = reply.thread_id.split(":", 1)[0]
        found = await self._store.decline_deal(reply.batch_id, partner, reply.text[:REPLY_MAX])
        log.info(
            "café reply for %s %s", reply.batch_id, "stored" if found else "matches no open deal"
        )

    async def _activate(self, action: dict, price: float) -> None:
        if action["status"] != "pending":
            log.info("proposal %s was already %s", action["proposal_id"], action["status"])
            return
        if action["kind"] in OFFER_KINDS:
            # A private offer must not change the shelf price for everyone.
            await self._executor.send_offer(action, price)
            await self._store.activate_action(action["proposal_id"], price, "open")
            return
        await self._executor.put_on_shelf(action, price)
        await self._store.activate_action(action["proposal_id"], price, "applied")
