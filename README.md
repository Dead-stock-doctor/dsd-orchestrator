<!-- repo-header -->
# dsd-orchestrator

Part of Dead Stock Doctor: the whole system, its docs and how to run it are in [dead-stock-doctor/dsd-platform](https://github.com/dead-stock-doctor/dsd-platform).

**In short:**

- Runs one pricing run per flagged batch: asks the agents, collects proposals, sends them on.
- Talks to agents over A2A and to tools over MCP (domain, POS/ESL, outreach).
- Executes approved actions (labels, offers) and revokes open offers when a sale sells a batch out.
- Agents propose; code decides — it never lets model output change a price directly.
- `devstack/` holds the end-to-end test stack.

- **Owner:** Mohammad (B), team `@dead-stock-doctor/team-orchestration`
- **Port:** 8010
- **Image:** `ghcr.io/dead-stock-doctor/dsd-orchestrator:<git sha>` (and `:main`)

## Endpoints

- `GET /health`
- `GET /offers`
- `POST /runs`
- `GET /runs/{run_id}`
- `POST /runs/{run_id}/retry`

## Run

```sh
docker build -t dsd-orchestrator . && docker run --env-file .env -p 8010:8010 dsd-orchestrator
# or the whole system: see dsd-platform (make clone-all && make up)
```

## Test

```sh
uv sync
uv run ruff check .
uv run pytest -q
```

The database tests need Postgres with pgvector: set `DATABASE_URL` and `TEST_DATABASE_URL` to `postgresql+asyncpg://dsd:dsd@localhost:5432/dsd` (CI starts `pgvector/pgvector:pg16`); without them they skip or use SQLite.

<!-- /repo-header -->

# orchestrator

Turns `checkpoint.due` into a price. One LangGraph run per batch:
`load_context → ask_agents → apply_guardrails → route → dispatch`

- **Owner:** B
- **Port:** 8010

| Endpoint | Purpose |
|---|---|
| `GET /health` | 503 if an event consumer has stopped |
| `POST /runs` | Start a run by hand: `{batch_id}`. The simulated time comes from the batch in inventory |
| `GET /runs/{run_id}` | Status, proposals and the decision as inventory stored it |
| `POST /runs/{run_id}/retry` | Continue a failed run from its last checkpoint |
| `GET /offers?status=&batch_id=` | Loyalty and B2B offers with their sales and the café's answer: open (default), accepted, declined, revoked or all |

The last two are not in `dsd_contracts`; nobody else needs them. Agent outcomes, rejections, tier reasons and
errors are in the table `orchestrator.run`.

## Rules

- Price limits: never below `limits.floor_price`, never more than `MAX_CUT` off `list_price`, never above the
  current price, on the `STEP` grid. Cuts are measured from `list_price`, so repeated small cuts add up.
- Never below `unit_cost` until 6 simulated hours before expiry (`BELOW_COST_WITHIN_HOURS`), then only the
  batch's own floor applies. Agents receive the resulting floor in their task.
- A kit holds the at-risk item and at least one other, never costs more than its items, and cuts the other items by at
  most `MAX_CUT`. A kit cut by more than 30 % in total goes to the manager.
- The best proposal has the highest `expected_recovery`, capped at units × price. A batch gets one shelf action
  (markdown or bundle) per run, and `GET /runs/{id}` lists the proposals that were not chosen too.
- The best loyalty or B2B offer goes out **beside** the shelf action if it beats the new shelf price, and never instead
  of one. A batch has one offer of each kind a day; after a café declines, the next run may send it a new deal.
  Inventory keeps one pending proposal per batch, so when both need the manager only the shelf action is sent.
- **auto**: cut ≤ 30 %, batch value ≤ ₹5,000, confidence ≥ 0.7, and not the morning plan (a checkpoint
  before 10:00). Keeping the price is also automatic, and so is a kit that is already on sale with the same
  items and prices. Otherwise **manager**.
- A manager's override is applied as typed, even below the floor; the page warns first.

## Crash safety

- Every decision goes to inventory (`POST /proposals`) before anything else happens. If inventory is down,
  the run fails, the label stays, and a retry finishes it later. A retry sends the same `proposal_id`, so
  inventory must keep one row per id.
- The run row is stored before the event is acknowledged, and unfinished runs resume at start-up.
- `run_id` comes from the event id, so a replayed event starts nothing.
- `price.proposed` is published by an atomic Redis script, once per idempotency key.
- An event that keeps failing goes to `dsd.dead`; an unreachable service is retried until it is back.
- Run one replica: two would resume each other's runs.

`app/bus.py` predates `dsd_common.bus`, which now does the same job and can replace it. A café's answer (`b2b.reply.received`) is
stored as text for the manager to read and never acted on; the B2B agent reads the same event and negotiates.

## Side effects (D59)

Only approved actions (auto, or a manager's `price.approved`) leave the orchestrator, through `pos_esl_mcp`
(`set_price`, `publish_bundle`) and `outreach_mcp` (`send_push`, `send_whatsapp`, and `revoke` when a batch sells out).
Each call is keyed `run_id:batch_id:channel:step` (steps `label`, `send`, `revoke`), so a resumed run or a redelivered
event repeats nothing. `DISPATCH_VIA_MCP=false` goes back to `POST /labels` on the simulator directly.

## Settings

Defaults are in `app/settings.py`; each can be set as an environment variable. Loyalty and B2B join with
`AGENTS=["shelf_price","bundle","loyalty","b2b"]`. Their offers never change the shelf label. Sales on
their own channels are credited to them, and a batch that sells out closes its open offers.

## Run and test

`devstack/` holds stand-ins for A's and C's services, layered on the team's `docker-compose.yml`.

```sh
# from the repo root; needs .env (set DB_HOST_PORT if 5432 is taken)
cd ../dsd-platform && docker compose -f docker-compose.yml -f compose.dev.yml -f ../dsd-orchestrator/devstack/compose.yml up -d --build
curl -X POST "localhost:8002/dev/checkpoint?batch_id=milk-01&sim_hour=9"     # goes to the manager
curl -X POST "localhost:8002/dev/checkpoint?batch_id=berries-01&sim_hour=14" # automatic
# open http://localhost:5173

cd services/orchestrator
uv run pytest               # unit tests
DSD_E2E=1 uv run pytest     # and the plan's done checks, against the stack above
```
