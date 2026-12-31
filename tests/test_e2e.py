"""The plan's done checks against the running dev stack (real Redis, Postgres and MCP).

    cd ../dsd-platform   # a sibling clone (make clone-all); DSD_PLATFORM_DIR overrides it
    docker compose -f docker-compose.yml -f compose.dev.yml -f ../dsd-orchestrator/devstack/compose.yml up -d --build
    cd ../dsd-orchestrator && DSD_E2E=1 uv run pytest tests/test_e2e.py
"""

import os
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import httpx
import psycopg
import pytest
import redis.asyncio as aioredis
from dotenv import dotenv_values
from psycopg.rows import dict_row

from app.bus import Bus
from dsd_contracts import DayClosed, make_event

pytestmark = pytest.mark.skipif(not os.getenv("DSD_E2E"), reason="needs the dev stack")

INVENTORY = "http://127.0.0.1:8002"
SIMULATOR = "http://127.0.0.1:8004"
MEMORY = "http://127.0.0.1:8005"
ORCHESTRATOR = "http://127.0.0.1:8010"
PRICING = "http://127.0.0.1:8201"
BUNDLE = "http://127.0.0.1:8202"
HERE = Path(__file__).resolve().parents[1]
ROOT = Path(os.getenv("DSD_PLATFORM_DIR") or HERE.parent / "dsd-platform")
COMPOSE = ["docker", "compose", "-f", "docker-compose.yml", "-f", "compose.dev.yml", "-f", str(HERE / "devstack" / "compose.yml")]


def host_address(name: str, default: str) -> str:
    """Host address of a compose port. The .env value may include an interface."""
    value = dotenv_values(ROOT / ".env").get(name) or default
    return value if ":" in value else f"127.0.0.1:{value}"


REDIS_URL = f"redis://{host_address('REDIS_HOST_PORT', '6379')}/0"
DATABASE_URL = f"postgresql://dsd:dsd@{host_address('DB_HOST_PORT', '5432')}/dsd"

http = httpx.Client(timeout=10, headers={"X-User-Email": "boss@shop.test"})


def get(url, **params):
    return http.get(url, params=params).raise_for_status().json()


def post(url, json=None, **params):
    return http.post(url, json=json, params=params).raise_for_status().json()


def wait_for(probe, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if value := probe():
                return value
        except httpx.TransportError:
            pass
        time.sleep(0.1)
    raise AssertionError("condition not met in time")


def compose(*args):
    subprocess.run([*COMPOSE, *args], check=True, capture_output=True, cwd=ROOT)


def redis(*args) -> str:
    done = subprocess.run(
        [*COMPOSE, "exec", "-T", "redis", "redis-cli", *args],
        check=True, capture_output=True, text=True, cwd=ROOT,
    )
    return done.stdout.strip()


def rows(query, *params):
    """The run table holds what the API leaves out: agent outcomes, reasons and errors."""
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as db:
        return db.execute(query, params).fetchall()


def known_runs():
    return {run["run_id"] for run in rows("SELECT run_id FROM orchestrator.run")}


def run_row(run_id):
    return rows("SELECT * FROM orchestrator.run WHERE run_id = %s", run_id)[0]


def raise_checkpoint(**params):
    """Publish checkpoint.due and return the run it starts."""
    before = known_runs()
    post(f"{INVENTORY}/dev/checkpoint", **params)
    return wait_for(lambda: known_runs() - before).pop()


def finished(run_id):
    def probe():
        run = get(f"{ORCHESTRATOR}/runs/{run_id}")
        return run if run["status"] != "running" else None

    run = wait_for(probe)
    assert run["status"] == "decided", run_row(run_id)["error"]
    return run


def label(batch_id):
    return {x["batch_id"]: x["price"] for x in get(f"{SIMULATOR}/labels")}[batch_id]


def pending(run_id):
    return [p for p in get(f"{INVENTORY}/proposals", status="pending") if p["run_id"] == run_id]


def recorded(run_id):
    return [p for p in get(f"{INVENTORY}/proposals", status="auto") if p["run_id"] == run_id]


def behave(url, **behaviour):
    http.put(f"{url}/dev/behaviour", json=behaviour).raise_for_status()


@pytest.fixture(autouse=True)
def normal_store():
    for batch_id, price in post(f"{INVENTORY}/dev/reset-prices").items():
        post(f"{SIMULATOR}/labels", {"batch_id": batch_id, "price": price})
    yield
    behave(PRICING)
    behave(BUNDLE)


def test_checkpoint_to_manager_to_shelf_label():
    run_id = raise_checkpoint(batch_id="milk-01", sim_hour=9)
    decision = finished(run_id)["decision"]
    assert decision["tier"] == "manager"
    assert "morning plan" in run_row(run_id)["reasons"]

    (proposal,) = wait_for(lambda: pending(run_id))
    assert proposal["agent"] == "shelf_price"
    before = len(get(f"{SIMULATOR}/dev/label-history"))
    url = f"{INVENTORY}/proposals/{proposal['proposal_id']}/approve"
    post(url, {"price": 47})
    post(url, {"price": 47})
    wait_for(lambda: label("milk-01") == 47, timeout=5)
    time.sleep(0.5)
    assert len(get(f"{SIMULATOR}/dev/label-history")) == before + 1


def test_auto_tier_sets_the_label_without_a_manager():
    behave(PRICING, fields={"price": 144, "expected_recovery": 2500, "confidence": 0.9})
    run = finished(raise_checkpoint(batch_id="berries-01", sim_hour=14))
    assert run["decision"]["tier"] == "auto"
    assert label("berries-01") == run["decision"]["price"]
    assert pending(run["run_id"]) == []
    (record,) = recorded(run["run_id"])
    assert (record["agent"], record["action"]) == ("shelf_price", "markdown")
    batches = {b["batch_id"]: b for b in get(f"{INVENTORY}/batches", at_risk="true")}
    assert batches["berries-01"]["price"] == 144
    assert batches["berries-01"]["list_price"] == 180


def test_keeping_the_price_is_recorded_too():
    behave(PRICING, fields={"price": 180, "expected_recovery": 3000})
    behave(BUNDLE, fail=True)
    run = finished(raise_checkpoint(batch_id="berries-01", sim_hour=14))
    assert run_row(run["run_id"])["reasons"] == ["best action is to keep the current price"]
    assert [r["price"] for r in recorded(run["run_id"])] == [180]


def test_bundle_carries_its_kit_price_to_inventory():
    behave(PRICING, fail=True)
    run = finished(raise_checkpoint(batch_id="berries-01", sim_hour=14))
    (record,) = recorded(run["run_id"])
    assert record["action"] == "bundle"
    assert record["bundle_price"] == record["price"] + 60  # berries plus one milk


def test_no_label_change_without_a_record():
    behave(PRICING, delay_s=2)
    before = label("berries-01")
    run_id = raise_checkpoint(batch_id="berries-01", sim_hour=14)
    wait_for(lambda: get(f"{ORCHESTRATOR}/runs/{run_id}")["status"] == "running")
    time.sleep(0.7)  # the task is with the agent; its stock and batches are already read
    compose("kill", "inventory")
    try:
        wait_for(
            lambda: get(f"{ORCHESTRATOR}/runs/{run_id}")["status"] == "failed", timeout=50
        )
        assert run_row(run_id)["error"]
        assert label("berries-01") == before
    finally:
        compose("start", "inventory")
        wait_for(lambda: http.get(f"{INVENTORY}/health").is_success)
    post(f"{ORCHESTRATOR}/runs/{run_id}/retry")
    decision = finished(run_id)["decision"]
    assert label("berries-01") == decision["price"] != before
    assert len(recorded(run_id)) == 1


def test_two_automatic_cuts_cannot_add_up_past_the_limit():
    behave(BUNDLE, fail=True)
    behave(PRICING, fields={"price": 126, "expected_recovery": 2000, "confidence": 0.9})
    first = finished(raise_checkpoint(batch_id="berries-01", sim_hour=14))
    assert first["decision"]["tier"] == "auto"
    assert label("berries-01") == 126

    behave(PRICING, fields={"price": 117, "expected_recovery": 1900, "confidence": 0.9})
    second = finished(raise_checkpoint(batch_id="berries-01", sim_hour=16))
    assert second["decision"]["discount"] == 0.35  # only 7 % off the last price
    assert second["decision"]["tier"] == "manager"
    assert label("berries-01") == 126


def test_below_cost_is_allowed_only_near_expiry():
    """Milk costs 42, has a floor of 30 and expires at 20:00."""
    behave(PRICING, fields={"price": 30, "expected_recovery": 1700})
    behave(BUNDLE, fail=True)
    early = finished(raise_checkpoint(batch_id="milk-01", sim_hour=11))["decision"]
    late = finished(raise_checkpoint(batch_id="milk-01", sim_hour=16))["decision"]
    assert early["price"] == 42
    assert late["price"] == 30
    assert late["tier"] == "manager"


def test_price_below_floor_is_clamped():
    behave(PRICING, fields={"price": 54, "expected_recovery": 4000})
    behave(BUNDLE, fail=True)
    run = finished(raise_checkpoint(batch_id="paneer-01", sim_hour=14))
    assert run["decision"]["price"] >= 55
    assert run_row(run["run_id"])["agents"]["bundle"].startswith("failed")


def test_replayed_event_changes_nothing():
    key = uuid4().hex
    run_id = raise_checkpoint(batch_id="milk-01", sim_hour=9, key=key)
    finished(run_id)
    wait_for(lambda: pending(run_id))
    runs, proposed = known_runs(), redis("XLEN", "dsd.price.proposed")
    post(f"{INVENTORY}/dev/checkpoint", batch_id="milk-01", sim_hour=9, key=key)
    time.sleep(1.5)
    assert known_runs() == runs
    assert redis("XLEN", "dsd.price.proposed") == proposed


def test_task_carries_context_and_drops_a_retired_lesson():
    def lessons_in_next_task():
        finished(raise_checkpoint(batch_id="milk-01", sim_hour=9))
        task = get(f"{PRICING}/dev/tasks")[-1]
        assert task["stock"] and task["context"]["weather"] and len(task["posteriors"]) == 6
        return {lesson["lesson_id"] for lesson in task["lessons"]}

    http.patch(f"{MEMORY}/lessons/L-001", json={"status": "active"}).raise_for_status()
    try:
        assert "L-001" in lessons_in_next_task()
        http.patch(f"{MEMORY}/lessons/L-001", json={"status": "retired"}).raise_for_status()
        assert "L-001" not in lessons_in_next_task()
    finally:
        http.patch(f"{MEMORY}/lessons/L-001", json={"status": "active"}).raise_for_status()


def test_killed_run_finishes_after_restart_and_dispatches_once():
    behave(PRICING, delay_s=4)
    proposed = int(redis("XLEN", "dsd.price.proposed"))
    asked = len(get(f"{PRICING}/dev/tasks"))
    run_id = raise_checkpoint(batch_id="milk-01", sim_hour=9)
    wait_for(lambda: len(get(f"{PRICING}/dev/tasks")) > asked)
    compose("kill", "-s", "SIGKILL", "orchestrator")
    behave(PRICING)
    compose("start", "orchestrator")
    wait_for(lambda: http.get(f"{ORCHESTRATOR}/health").is_success)
    finished(run_id)
    assert len(wait_for(lambda: pending(run_id))) == 1
    assert int(redis("XLEN", "dsd.price.proposed")) == proposed + 1


def test_memory_outage_does_not_stop_a_run():
    compose("stop", "-t", "1", "memory")
    try:
        finished(raise_checkpoint(batch_id="milk-01", sim_hour=9))
        assert get(f"{PRICING}/dev/tasks")[-1]["lessons"] == []
    finally:
        compose("start", "memory")


def test_offers_and_deals_from_sending_to_sale_and_reply():
    behave(PRICING, fields={"price": 171})
    behave(BUNDLE, fields={"agent": "bundle", "action": "offer", "price": 144, "expected_recovery": 2500})
    run_id = finished(raise_checkpoint(batch_id="berries-01", sim_hour=14))["run_id"]

    def offer(status="all"):
        found = get(f"{ORCHESTRATOR}/offers", status=status, batch_id="berries-01")
        return next((o for o in found if o["run_id"] == run_id), None)

    def sell(channel):
        sale = {"batch_id": "berries-01", "units": 2, "price": 144, "channel": channel}
        return post(f"{INVENTORY}/dev/sale", sale)["event_id"]

    assert offer()["status"] == "open"
    assert label("berries-01") == 171  # the shelf action goes ahead; the private price stays private
    seen = sell("shelf")
    wait_for(lambda: redis("SISMEMBER", "seen:orchestrator", seen) == "1")
    assert offer()["status"] == "open"  # a shelf sale does not end the offer
    sell("offer")
    wait_for(lambda: offer("accepted"))
    assert (offer()["units_sold"], offer()["revenue"]) == (2, 288)


async def test_repeating_a_publish_after_a_crash_adds_no_second_event():
    async with aioredis.from_url(REDIS_URL, decode_responses=True) as client:
        bus = Bus(client)
        event = make_event("day.closed", DayClosed(store_id="test", sim_day=1), uuid4().hex)
        before = await client.xlen("dsd.day.closed")
        assert [await bus.publish_once(event), await bus.publish_once(event)] == [True, False]
        assert await client.xlen("dsd.day.closed") == before + 1


async def test_a_malformed_event_is_set_aside_and_the_next_one_still_runs():
    async with aioredis.from_url(REDIS_URL, decode_responses=True) as client:
        dead = await client.xlen("dsd.dead")
        await client.xadd("dsd.checkpoint.due", {"event": "not json"})
        finished(raise_checkpoint(batch_id="milk-01", sim_hour=9))
        assert await client.xlen("dsd.dead") == dead + 1


def test_a_run_started_by_hand_uses_the_simulated_clock():
    finished(raise_checkpoint(batch_id="berries-01", sim_day=1, sim_hour=17))
    started = post(f"{ORCHESTRATOR}/runs", {"batch_id": "berries-01"})
    decision = finished(started["run_id"])["decision"]
    assert (decision["sim_day"], decision["sim_hour"]) == (1, 17)
    assert http.post(f"{ORCHESTRATOR}/runs", json={"batch_id": "ghost"}).status_code == 404


def test_an_unchanged_kit_does_not_go_back_to_the_manager():
    behave(PRICING, fail=True)
    kit = {"price": 150, "bundle_price": 210, "expected_recovery": 2000, "confidence": 0.3}
    behave(BUNDLE, fields=kit)
    first = finished(raise_checkpoint(batch_id="berries-01", sim_hour=14))
    (proposal,) = pending(first["run_id"])
    post(f"{INVENTORY}/proposals/{proposal['proposal_id']}/approve", {"price": 140})
    wait_for(lambda: label("berries-01") == 140)

    again = finished(raise_checkpoint(batch_id="berries-01", sim_hour=16))
    assert run_row(again["run_id"])["reasons"] == ["this kit is already on sale at this price"]
    assert [r["price"] for r in recorded(again["run_id"])] == [140]

    behave(BUNDLE, fields=kit | {"price": 126, "bundle_price": 186})
    deeper = finished(raise_checkpoint(batch_id="berries-01", sim_hour=17))
    assert len(pending(deeper["run_id"])) == 1
