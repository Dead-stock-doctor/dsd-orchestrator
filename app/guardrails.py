"""Price limits, proposal selection and the approval tier. Pure functions, no I/O.

Rules: docs/spec/04-algorithms.md. Every cut is a fraction off ``list_price``, so
earlier markdowns count towards the limits.
"""

import math
from typing import Literal

from pydantic import BaseModel

from dsd_contracts import AgentTask, Batch, Guardrails, Proposal

EPS = 1e-9
KIT_TOLERANCE = 0.02  # rupees: agents round the item price and the kit price separately

# Private deals: they reach some shoppers or one café and leave the shelf price alone.
OFFER_KINDS = frozenset({"offer", "b2b_deal"})

Tier = Literal["auto", "manager", "hold"]


class Rejection(BaseModel):
    agent: str
    reason: str


class Decision(BaseModel):
    """The winning proposal. ``price`` is final; ``proposal`` keeps what the agent asked for."""

    proposal_id: str
    proposal: Proposal
    current_price: float
    price: float
    discount: float  # total, off list_price
    bundle_price: float | None = None  # moved by the same rupees as price
    expected_recovery: float
    tier: Tier | None = None
    reasons: list[str] = []

    @property
    def record_tier(self) -> Literal["auto", "manager"]:
        """The contract knows two tiers; keeping the price is an automatic decision."""
        return "manager" if self.tier == "manager" else "auto"


class AppliedAction(BaseModel):
    """What the shelf shows now: the last action applied to the batch."""

    kind: str
    price: float
    bundle_price: float | None
    items: list[str]


class TierRules(BaseModel):
    max_batch_value: float
    min_confidence: float
    morning_plan_until_hour: int


def effective_floor(batch: Batch, hours_left: float, below_cost_within_hours: float) -> float:
    """Selling below cost only makes sense when the alternative is throwing the units away."""
    if hours_left <= below_cost_within_hours:
        return batch.floor_price
    return max(batch.unit_cost, batch.floor_price)


def _ceil_paise(value: float) -> float:
    return math.ceil(value * 100 - 1e-6) / 100


def clamp_price(batch: Batch, proposed: float, limits: Guardrails) -> float:
    """Return a price on the step grid that never breaks the floor or the maximum cut.

    Both limits are lower bounds; the current price is the upper bound, because an agent
    may discount but never raise a price. If the nearest step would break a lower bound,
    the next smaller cut is used.
    """
    full = batch.list_price
    lower = max(limits.floor_price, full * (1 - limits.max_cut))
    if lower >= batch.price:
        return batch.price
    bounded = min(max(proposed, lower), batch.price)
    nearest = round((1 - bounded / full) / limits.step)
    deepest = math.floor((1 - lower / full) / limits.step + EPS)
    steps = min(nearest, deepest)
    return min(_ceil_paise(full * (1 - steps * limits.step)), batch.price)


def _rest_of_kit(proposal: Proposal, task: AgentTask) -> float:
    """Shelf price of the kit without its at-risk item."""
    prices = {item.sku: item.price for item in task.stock}
    return sum(prices[sku] for sku in proposal.items if sku != task.batch.sku)


def _rejection_reason(proposal: Proposal, task: AgentTask) -> str | None:
    # Agents may be LLMs and the contract does not limit ranges, so check them here.
    numbers = (proposal.price, proposal.bundle_price, proposal.expected_recovery)
    if any(n is not None and not (math.isfinite(n) and n >= 0) for n in numbers):
        return "a price or the expected recovery is not a valid amount"
    if not 0 <= proposal.confidence <= 1:
        return f"confidence {proposal.confidence} is not between 0 and 1"
    if proposal.batch_id != task.batch.batch_id:
        return f"proposal is for batch {proposal.batch_id}"
    if proposal.action == "bundle":
        if not proposal.items:
            return "bundle has no items"
        if task.batch.sku not in proposal.items:
            return "bundle does not contain the at-risk item"
        if len(proposal.items) < 2 or len(set(proposal.items)) != len(proposal.items):
            return "a bundle needs at least two different items"
        available = {item.sku for item in task.stock if item.units > 0}
        if task.batch.units > 0:
            available.add(task.batch.sku)
        missing = sorted(set(proposal.items) - available)
        if missing:
            return f"bundle items not in stock: {', '.join(missing)}"
        unit_price = task.batch.price if proposal.price is None else proposal.price
        if proposal.bundle_price is not None and proposal.bundle_price < unit_price:
            return "bundle price is below the price of its at-risk item"
        if proposal.bundle_price is not None:
            # The at-risk item has its own limits, so the rest of the kit needs them too.
            rest, full = proposal.bundle_price - unit_price, _rest_of_kit(proposal, task)
            if rest > full + KIT_TOLERANCE:
                return "bundle costs more than its items"
            if rest < full * (1 - task.limits.max_cut) - KIT_TOLERANCE:
                return f"bundle cuts its other items by more than {task.limits.max_cut:.0%}"
    elif proposal.price is None:
        return f"{proposal.action} has no price"
    return None


def _check(
    proposals: list[Proposal], task: AgentTask
) -> tuple[list[Decision], list[Rejection]]:
    """Hold every proposal to the limits: the usable ones as decisions, the others with a reason."""
    accepted: list[Decision] = []
    rejected: list[Rejection] = []
    batch = task.batch
    known_lessons = {lesson.lesson_id for lesson in task.lessons}
    for proposal in proposals:
        if reason := _rejection_reason(proposal, task):
            rejected.append(Rejection(agent=proposal.agent, reason=reason))
            continue
        requested = batch.price if proposal.price is None else proposal.price
        price = clamp_price(batch, requested, task.limits)
        bundle_price = None
        if proposal.action == "bundle" and proposal.bundle_price is not None:
            # Without this a kit could undercut the floor that its at-risk item was held to.
            bundle_price = round(proposal.bundle_price + price - requested, 2)
        # Agents may only cite lessons they were given.
        cited = [lesson for lesson in proposal.lesson_ids if lesson in known_lessons]
        accepted.append(
            Decision(
                proposal_id=f"{task.run_id}-p",
                proposal=proposal.model_copy(update={"lesson_ids": cited}),
                current_price=batch.price,
                price=price,
                discount=round(max(0.0, 1 - price / batch.list_price), 4),
                bundle_price=bundle_price,
                # No action can recover more than selling every unit at its price, so an
                # over-optimistic agent cannot win on an impossible number.
                expected_recovery=min(proposal.expected_recovery, price * batch.units),
            )
        )
    return accepted, rejected


def _best(decisions: list[Decision]) -> Decision | None:
    return max(
        decisions, key=lambda d: (d.expected_recovery, d.proposal.confidence), default=None
    )


def apply_guardrails(
    proposals: list[Proposal], task: AgentTask, sent: frozenset[str] = frozenset()
) -> tuple[Decision | None, Decision | None, list[Rejection]]:
    """Check every proposal; return the shelf action, the private offer beside it, and the rejections.

    The shelf action is the markdown or bundle with the highest expected recovery. An offer reaches only some
    shoppers, so it never takes the place of a shelf action; the best one goes out next to it when it beats the
    new shelf price. Without a usable shelf action the offer is the run's only decision. ``sent`` names the kinds
    of offer this batch already has out today: a second one would reach the same people twice.
    """
    accepted, rejected = _check(proposals, task)
    shelf = _best([d for d in accepted if d.proposal.action not in OFFER_KINDS])
    to_beat = task.batch.price if shelf is None else shelf.price
    offer = _best([
        d for d in accepted
        if d.proposal.action in OFFER_KINDS - sent and d.price < to_beat
    ])
    if shelf is None:
        return offer, None, rejected
    if offer is not None:
        offer = offer.model_copy(update={"proposal_id": f"{task.run_id}-o"})
    return shelf, offer, rejected


def _is_same_kit(decision: Decision, applied: AppliedAction | None) -> bool:
    return (
        applied is not None
        and decision.proposal.action == applied.kind == "bundle"
        and set(decision.proposal.items) == set(applied.items)
        and decision.price == decision.current_price == applied.price
        and decision.bundle_price == applied.bundle_price
    )


def choose_tier(
    decision: Decision, task: AgentTask, rules: TierRules, applied: AppliedAction | None = None
) -> tuple[Tier, list[str]]:
    """Return the tier and, for a manager decision, every reason it was not automatic."""
    if decision.proposal.action == "markdown" and decision.price == decision.current_price:
        return "hold", ["best action is to keep the current price"]
    if _is_same_kit(decision, applied):
        return "hold", ["this kit is already on sale at this price"]
    reasons = []
    if decision.discount > task.limits.auto_max_cut + EPS:
        reasons.append(f"total cut {decision.discount:.0%} is above {task.limits.auto_max_cut:.0%}")
    if decision.bundle_price is not None:
        full = task.batch.list_price + _rest_of_kit(decision.proposal, task)
        kit_cut = 1 - (decision.bundle_price + KIT_TOLERANCE) / full
        if kit_cut > task.limits.auto_max_cut + EPS:
            reasons.append(f"kit cut {kit_cut:.0%} is above {task.limits.auto_max_cut:.0%}")
    value = task.batch.units * task.batch.price
    if value > rules.max_batch_value:
        reasons.append(f"batch value ₹{value:,.0f} is above ₹{rules.max_batch_value:,.0f}")
    if decision.proposal.confidence < rules.min_confidence:
        reasons.append(
            f"confidence {decision.proposal.confidence:.2f} is below {rules.min_confidence:.2f}"
        )
    if task.context.hour < rules.morning_plan_until_hour:
        reasons.append("morning plan")
    return ("manager", reasons) if reasons else ("auto", [])
