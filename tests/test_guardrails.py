import pytest

from app.guardrails import (
    AppliedAction,
    TierRules,
    apply_guardrails,
    choose_tier,
    clamp_price,
    effective_floor,
)
from dsd_contracts import (
    AgentTask,
    Batch,
    DayContext,
    Guardrails,
    Lesson,
    Proposal,
    StockItem,
    sim_time,
)

RULES = TierRules(
    max_batch_value=5000, min_confidence=0.7, morning_plan_until_hour=10
)


def make_task(
    price=100.0, units=20, floor=40.0, hour=14, max_cut=0.5, step=0.05, full=None
) -> AgentTask:
    return AgentTask(
        run_id="r1",
        batch=Batch(
            batch_id="b1", sku="MILK", name="Milk", category="dairy", units=units, unit_cost=30,
            price=price, list_price=full or price, floor_price=floor,
            expires_at=sim_time(2, 0), hours_to_expiry=24 - hour,
        ),
        stock=[
            StockItem(sku="BREAD", name="Bread", category="bakery", units=5, price=40),
            StockItem(sku="SALAD", name="Salad", category="produce", units=0, price=80),
        ],
        context=DayContext(sim_day=1, hour=hour, weather="sunny", event=None, is_payday=False),
        lessons=[Lesson(lesson_id="l1", situation="s", advice="a", alpha=1, beta=1, status="active")],
        posteriors={},
        limits=Guardrails(floor_price=floor, max_cut=max_cut, step=step),
    )


def make_proposal(**changes) -> Proposal:
    base = dict(
        agent="shelf_price", batch_id="b1", action="markdown", price=80.0, discount=0.2,
        expected_recovery=1000, confidence=0.9, rationale="r",
    )
    return Proposal(**(base | changes))


def decide(task, *proposals):
    decision, _, rejected = apply_guardrails(list(proposals), task)
    return decision, rejected


@pytest.mark.parametrize(
    ("current", "proposed", "floor", "max_cut", "expected"),
    [
        (100, 80, 40, 0.5, 80),  # allowed, already on the grid
        (100, 82, 40, 0.5, 80),  # nearest step
        (100, 83, 40, 0.5, 85),
        (100, 59, 60, 0.5, 60),  # one rupee below the floor
        (100, 62, 61, 0.5, 65),  # nearest step would break the floor
        (100, 10, 0, 0.5, 50),  # maximum cut
        (100, 120, 40, 0.5, 100),  # never raises a price
        (100, 50, 100, 0.5, 100),  # already at the floor
        (100, 50, 120, 0.5, 100),  # already below the floor
        (33.33, 1, 0, 0.5, 16.67),  # paise round up, never past the limit
    ],
)
def test_clamp_price(current, proposed, floor, max_cut, expected):
    limits = Guardrails(floor_price=floor, max_cut=max_cut, step=0.05)
    assert clamp_price(make_task(price=current).batch, proposed, limits) == pytest.approx(expected)


def test_clamp_never_breaks_a_limit():
    for current in (7.5, 33.33, 60, 99.99, 1249):
        for floor_share in (0, 0.33, 0.61, 0.999):
            for step in (0.01, 0.05, 0.07, 0.1):
                limits = Guardrails(
                    floor_price=current * floor_share, max_cut=0.5, step=step
                )
                for share in (0, 0.2, 0.499, 0.6, 0.77, 1, 1.5):
                    price = clamp_price(make_task(price=current).batch, current * share, limits)
                    assert max(limits.floor_price, current * 0.5) - 1e-6 <= price <= current


def test_bundle_with_missing_or_empty_stock_is_rejected():
    for items in (["MILK", "SALAD"], ["MILK", "GHOST"], []):
        decision, rejected = decide(
            make_task(), make_proposal(agent="bundle", action="bundle", items=items)
        )
        assert decision is None
        assert len(rejected) == 1


def test_bundle_in_stock_without_price_keeps_the_current_price():
    decision, _ = decide(
        make_task(),
        make_proposal(agent="bundle", action="bundle", price=None, items=["MILK", "BREAD"]),
    )
    assert decision.price == 100
    assert choose_tier(decision, make_task(), RULES) == ("auto", [])


def test_wrong_batch_and_missing_price_are_rejected():
    decision, rejected = decide(
        make_task(), make_proposal(batch_id="other"), make_proposal(price=None)
    )
    assert decision is None
    assert len(rejected) == 2


def test_best_expected_recovery_wins():
    decision, _ = decide(
        make_task(),
        make_proposal(expected_recovery=900),
        make_proposal(agent="bundle", action="bundle", items=["MILK", "BREAD"], expected_recovery=1100),
    )
    assert decision.proposal.agent == "bundle"


OFFER = dict(agent="loyalty", action="offer", items=["MILK"], price=75, expected_recovery=1400)
B2B = dict(agent="b2b", action="b2b_deal", items=["MILK"], price=70, expected_recovery=1300)


@pytest.mark.parametrize(
    "shelf",
    [
        dict(expected_recovery=100),
        dict(price=100, expected_recovery=100),  # keeping the price
        dict(agent="bundle", action="bundle", items=["MILK", "BREAD"], bundle_price=120, expected_recovery=100),
    ],
)
def test_offers_never_replace_a_shelf_action(shelf):
    shelf = make_proposal(**shelf)
    for order in ([OFFER, B2B, None], [None, OFFER, B2B]):  # the order of the answers does not matter
        decision, rejected = decide(make_task(), *(make_proposal(**o) if o else shelf for o in order))
        assert decision.proposal.action == shelf.action
        assert rejected == []


def test_the_best_offer_is_used_when_no_shelf_action_is_usable():
    unusable = make_proposal(batch_id="other", expected_recovery=9000)
    decision, rejected = decide(make_task(), make_proposal(**B2B), unusable, make_proposal(**OFFER))
    assert decision.proposal.action == "offer"
    assert [r.agent for r in rejected] == ["shelf_price"]


def test_an_offer_goes_out_beside_the_shelf_action():
    proposals = [make_proposal(**o) for o in ({}, OFFER, B2B)]
    shelf, offer, _ = apply_guardrails(proposals, make_task())
    assert (shelf.proposal.action, offer.proposal.action) == ("markdown", "offer")
    assert shelf.proposal_id != offer.proposal_id


@pytest.mark.parametrize(
    ("sent", "expected"),
    [({"offer"}, "b2b_deal"), ({"b2b_deal"}, "offer"), ({"offer", "b2b_deal"}, None)],
)
def test_a_batch_gets_one_offer_of_each_kind_a_day(sent, expected):
    offers = [make_proposal(**OFFER), make_proposal(**B2B)]
    _, beside, _ = apply_guardrails([make_proposal(), *offers], make_task(), frozenset(sent))
    alone, _, _ = apply_guardrails(offers, make_task(), frozenset(sent))
    for offer in (beside, alone):
        assert (offer.proposal.action if offer else None) == expected


def test_an_offer_must_beat_the_new_shelf_price():
    _, offer, _ = apply_guardrails([make_proposal(price=75), make_proposal(**OFFER)], make_task())
    assert offer is None


def test_impossible_recovery_is_capped():
    decision, _ = decide(make_task(), make_proposal(expected_recovery=1e9))
    assert decision.expected_recovery == 80 * 20


def test_invented_lessons_are_dropped():
    decision, _ = decide(make_task(), make_proposal(lesson_ids=["l1", "made-up"]))
    assert decision.proposal.lesson_ids == ["l1"]


@pytest.mark.parametrize(
    ("task", "changes", "tier"),
    [
        ({}, {"price": 70}, "auto"),  # exactly 30 %
        ({}, {"price": 65}, "manager"),
        ({}, {"price": 50}, "manager"),
        ({"units": 50}, {}, "auto"),  # exactly 5,000 rupees
        ({"units": 51}, {}, "manager"),
        ({}, {"confidence": 0.7}, "auto"),
        ({}, {"confidence": 0.69}, "manager"),
        ({"hour": 9}, {}, "manager"),  # morning plan
        ({"hour": 10}, {}, "auto"),
        ({}, {"price": 100}, "hold"),
    ],
)
def test_tier_rule(task, changes, tier):
    built = make_task(**task)
    decision, _ = decide(built, make_proposal(**changes))
    got, reasons = choose_tier(decision, built, RULES)
    assert got == tier
    assert bool(reasons) == (tier != "auto")


def test_half_price_always_goes_to_the_manager():
    task = make_task(units=1, floor=0)
    decision, _ = decide(task, make_proposal(price=50, confidence=1.0))
    assert decision.discount == 0.5
    assert choose_tier(decision, task, RULES)[0] == "manager"


@pytest.mark.parametrize(
    ("current", "proposed", "price", "tier"),
    [
        (90, 80, 80, "auto"),  # 10 % then 20 %: still within 30 % in total
        (70, 49, 50, "manager"),  # 30 % twice: stopped at half the original price
        (80, 60, 60, "manager"),  # a 25 % step, but 40 % in total
        (50, 35, 50, "hold"),  # already at the maximum total cut
        (47, 47, 47, "hold"),  # an override off the step grid is left alone
    ],
)
def test_earlier_markdowns_count_towards_the_limits(current, proposed, price, tier):
    task = make_task(price=current, full=100, floor=10)
    decision, _ = decide(task, make_proposal(price=proposed))
    assert decision.price == price
    assert decision.discount == pytest.approx(1 - price / 100)
    assert choose_tier(decision, task, RULES)[0] == tier


@pytest.mark.parametrize(
    ("floor", "cost", "hours_left", "expected"),
    [
        (20, 28, 10, 28),  # plenty of time: never below cost
        (20, 28, 6.1, 28),
        (20, 28, 6, 20),  # near expiry: the batch floor applies
        (20, 28, 0, 20),
        (35, 28, 10, 35),  # a floor above cost always holds
        (35, 28, 1, 35),
    ],
)
def test_below_cost_is_allowed_only_near_expiry(floor, cost, hours_left, expected):
    batch = make_task(floor=floor).batch.model_copy(update={"unit_cost": cost})
    assert effective_floor(batch, hours_left, 6) == expected


def test_kit_price_moves_with_the_clamped_item_price():
    kit = dict(agent="bundle", action="bundle", items=["MILK", "BREAD"])
    decision, _ = decide(make_task(floor=80), make_proposal(**kit, price=70, bundle_price=110))
    assert (decision.price, decision.bundle_price) == (80, 120)

    decision, rejected = decide(make_task(), make_proposal(**kit, price=70, bundle_price=60))
    assert decision is None and "below" in rejected[0].reason

    decision, _ = decide(make_task(), make_proposal(price=80, bundle_price=500))
    assert decision.bundle_price is None  # only a bundle has a kit price


@pytest.mark.parametrize(
    "changes",
    [{"price": -5}, {"price": float("nan")}, {"confidence": 82}, {"expected_recovery": float("inf")}],
)
def test_impossible_numbers_from_an_agent_are_rejected(changes):
    decision, rejected = decide(make_task(), make_proposal(**changes))
    assert decision is None and len(rejected) == 1


@pytest.mark.parametrize(
    ("changed", "tier"),
    [
        ({}, "hold"),  # the same kit again
        ({"items": ["BREAD", "MILK"]}, "hold"),  # listed in another order
        ({"bundle_price": 115}, "manager"),
        ({"items": ["MILK"]}, "manager"),
        ({"price": 90}, "manager"),
        ({"kind": "markdown"}, "manager"),  # a markdown has replaced the kit since
        (None, "manager"),  # the first time
    ],
)
def test_only_an_unchanged_kit_is_kept_without_asking(changed, tier):
    task = make_task(price=80, full=100)
    kit = make_proposal(agent="bundle", action="bundle", items=["MILK", "BREAD"], price=80,
                        bundle_price=110, confidence=0.3)
    decision, _ = decide(task, kit)
    applied = dict(kind="bundle", price=80, bundle_price=110, items=["MILK", "BREAD"])
    last = None if changed is None else AppliedAction(**(applied | changed))
    assert choose_tier(decision, task, RULES, last)[0] == tier


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"items": ["BREAD"]}, "at-risk"),
        ({"items": ["MILK"]}, "two different"),
        ({"items": ["MILK", "MILK"]}, "two different"),
        ({"bundle_price": 80}, "other items"),  # the bread for free
        ({"bundle_price": 99}, "other items"),  # bread at 19 of 40
        ({"bundle_price": 121}, "more than its items"),
    ],
)
def test_bad_kits_are_rejected(changes, reason):
    kit = dict(agent="bundle", action="bundle", items=["MILK", "BREAD"], bundle_price=120)
    decision, rejected = decide(make_task(), make_proposal(**(kit | changes)))
    assert decision is None and reason in rejected[0].reason


@pytest.mark.parametrize(("bundle_price", "tier"), [(100, "auto"), (95, "manager")])
def test_a_deep_cut_on_the_whole_kit_goes_to_the_manager(bundle_price, tier):
    """The milk alone is cut by 25 %; the kit is 140 at full price."""
    kit = make_proposal(agent="bundle", action="bundle", items=["MILK", "BREAD"], price=75,
                        bundle_price=bundle_price)
    decision, _ = decide(make_task(), kit)
    assert choose_tier(decision, make_task(), RULES)[0] == tier
