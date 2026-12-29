"""Runs and actions in the ``orchestrator`` schema, next to the LangGraph checkpoints."""

from typing import Any

from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from .guardrails import AppliedAction, Decision

SCHEMA = "orchestrator"

_DDL = """
CREATE TABLE IF NOT EXISTS run (
    run_id      text PRIMARY KEY,
    store_id    text NOT NULL,
    batch_id    text NOT NULL,
    sim_day     int  NOT NULL,
    sim_hour    int  NOT NULL,
    status      text NOT NULL DEFAULT 'running'
                CHECK (status IN ('running', 'decided', 'failed')),
    proposals   jsonb NOT NULL DEFAULT '[]',
    agents      jsonb,
    rejected    jsonb,
    reasons     jsonb,
    decision    jsonb,
    error       text,
    created_at  timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz
);
CREATE TABLE IF NOT EXISTS action (
    proposal_id text PRIMARY KEY,
    run_id      text NOT NULL REFERENCES run,
    batch_id    text NOT NULL,
    agent       text NOT NULL,
    kind        text NOT NULL,
    price       double precision NOT NULL,
    items       jsonb NOT NULL,
    tier        text NOT NULL,
    status      text NOT NULL
                CHECK (status IN ('pending', 'applied', 'open', 'accepted', 'declined', 'revoked')),
    updated_at  timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE action ADD COLUMN IF NOT EXISTS bundle_price double precision;
ALTER TABLE action ADD COLUMN IF NOT EXISTS rationale text NOT NULL DEFAULT '';
ALTER TABLE action ADD COLUMN IF NOT EXISTS reply text;
ALTER TABLE action DROP CONSTRAINT IF EXISTS action_status_check;
ALTER TABLE action ADD CONSTRAINT action_status_check
    CHECK (status IN ('pending', 'applied', 'open', 'accepted', 'declined', 'revoked', 'withdrawn'));
CREATE TABLE IF NOT EXISTS offer_sale (
    event_id    text PRIMARY KEY,
    proposal_id text NOT NULL REFERENCES action,
    units       int  NOT NULL,
    price       double precision NOT NULL
);
CREATE INDEX IF NOT EXISTS action_batch_status ON action (batch_id, status);
"""


async def open_pool(database_url: str) -> AsyncConnectionPool:
    # The shared DATABASE_URL names SQLAlchemy's asyncpg driver; LangGraph needs psycopg.
    database_url = database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
    async with await AsyncConnection.connect(database_url, autocommit=True) as conn:
        await conn.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
    pool = AsyncConnectionPool(
        database_url,
        max_size=20,
        open=False,
        # AsyncPostgresSaver needs autocommit and dict rows. None turns off prepared statements,
        # which cannot hold the multi-statement DDL above.
        kwargs={
            "autocommit": True,
            "prepare_threshold": None,
            "row_factory": dict_row,
            "options": f"-c search_path={SCHEMA}",
        },
    )
    await pool.open(wait=True)
    return pool


class Store:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def setup(self) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(_DDL)

    async def _all(self, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        async with self._pool.connection() as conn:
            return await (await conn.execute(sql, args)).fetchall()

    async def _execute(self, sql: str, args: tuple) -> int:
        async with self._pool.connection() as conn:
            return (await conn.execute(sql, args)).rowcount

    async def create_run(
        self, run_id: str, store_id: str, batch_id: str, sim_day: int, sim_hour: int
    ) -> bool:
        """Return False if the run already exists."""
        return bool(
            await self._execute(
                "INSERT INTO run (run_id, store_id, batch_id, sim_day, sim_hour)"
                " VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                (run_id, store_id, batch_id, sim_day, sim_hour),
            )
        )

    async def get_run(self, run_id: str) -> dict[str, Any] | None:
        rows = await self._all("SELECT * FROM run WHERE run_id = %s", (run_id,))
        return rows[0] if rows else None

    async def unfinished_runs(self) -> list[str]:
        rows = await self._all("SELECT run_id FROM run WHERE status = 'running'")
        return [row["run_id"] for row in rows]

    async def finish_run(self, run_id: str, state: dict[str, Any]) -> None:
        columns = ("proposals", "agents", "rejected", "reasons", "decision")
        await self._execute(
            "UPDATE run SET status = 'decided', proposals = %s, agents = %s, rejected = %s,"
            " reasons = %s, decision = %s, error = NULL, finished_at = now() WHERE run_id = %s",
            (*(Jsonb(state.get(name)) for name in columns), run_id),
        )

    async def fail_run(self, run_id: str, error: str) -> None:
        await self._execute(
            "UPDATE run SET status = 'failed', error = %s, finished_at = now() WHERE run_id = %s",
            (error[:2000], run_id),
        )

    async def reopen_run(self, run_id: str) -> bool:
        return bool(
            await self._execute(
                "UPDATE run SET status = 'running', error = NULL, finished_at = NULL"
                " WHERE run_id = %s AND status = 'failed'",
                (run_id,),
            )
        )

    async def save_action(self, run_id: str, batch_id: str, decision: Decision) -> dict[str, Any]:
        """Insert the action as pending, or return the stored one when a run is resumed."""
        proposal = decision.proposal
        await self._execute(
            "INSERT INTO action (proposal_id, run_id, batch_id, agent, kind, price, bundle_price,"
            " items, tier, rationale, status)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending') ON CONFLICT DO NOTHING",
            (
                decision.proposal_id, run_id, batch_id, proposal.agent, proposal.action,
                decision.price, decision.bundle_price, Jsonb(proposal.items), decision.record_tier,
                proposal.rationale,
            ),
        )
        action = await self.get_action(decision.proposal_id)
        assert action is not None
        return action

    async def withdraw_pending(self, batch_id: str, keep: str) -> int:
        """Inventory keeps one pending proposal per batch (D34): recording a new one withdrew the older (D56)."""
        return await self._execute(
            "UPDATE action SET status = 'withdrawn', updated_at = now()"
            " WHERE batch_id = %s AND status = 'pending' AND proposal_id <> %s",
            (batch_id, keep),
        )

    async def get_action(self, proposal_id: str) -> dict[str, Any] | None:
        rows = await self._all("SELECT * FROM action WHERE proposal_id = %s", (proposal_id,))
        return rows[0] if rows else None

    async def activate_action(self, proposal_id: str, price: float, status: str) -> None:
        """A manager's price moves the kit price by the same rupees, as the guardrails do."""
        await self._execute(
            "UPDATE action SET status = %s, price = %s, updated_at = now(),"
            " bundle_price = round((bundle_price + %s - price)::numeric, 2)"
            " WHERE proposal_id = %s AND status = 'pending'",
            (status, price, price, proposal_id),
        )

    async def last_applied(self, batch_id: str) -> AppliedAction | None:
        rows = await self._all(
            "SELECT kind, price, bundle_price, items FROM action"
            " WHERE batch_id = %s AND status = 'applied' ORDER BY updated_at DESC LIMIT 1",
            (batch_id,),
        )
        return AppliedAction(**rows[0]) if rows else None

    async def offers_sent(self, batch_id: str, sim_day: int) -> frozenset[str]:
        """The kinds of offer this batch has out today. A deal the café declined does not count."""
        rows = await self._all(
            "SELECT DISTINCT a.kind FROM action a JOIN run r USING (run_id)"
            " WHERE a.batch_id = %s AND r.sim_day = %s AND a.kind IN ('offer', 'b2b_deal')"
            " AND a.status IN ('open', 'accepted')",
            (batch_id, sim_day),
        )
        return frozenset(row["kind"] for row in rows)

    async def list_offers(self, status: str, batch_id: str | None) -> list[dict[str, Any]]:
        """Offers that went out, newest first, with what they sold. An offer lasts for its day."""
        return await self._all(
            "SELECT a.proposal_id, a.run_id, a.batch_id, a.agent, a.kind, a.price, a.status,"
            " a.rationale, a.reply, r.sim_day, r.sim_hour, a.updated_at,"
            " coalesce(sum(s.units), 0)::int AS units_sold,"
            " coalesce(sum(s.units * s.price), 0) AS revenue"
            " FROM action a JOIN run r USING (run_id) LEFT JOIN offer_sale s USING (proposal_id)"
            " WHERE a.kind IN ('offer', 'b2b_deal') AND a.status NOT IN ('pending', 'withdrawn')"
            " AND (%s = 'all' OR a.status = %s) AND (%s::text IS NULL OR a.batch_id = %s)"
            " GROUP BY a.proposal_id, r.run_id ORDER BY r.sim_day DESC, r.sim_hour DESC, a.batch_id",
            (status, status, batch_id, batch_id),
        )

    async def record_offer_sale(
        self, event_id: str, batch_id: str, kind: str, units: int, price: float
    ) -> bool:
        """Credit the sale to the batch's newest offer of that kind. The event id makes a repeat harmless."""
        # The approval event can arrive after the sale it allowed, so a pending offer counts too.
        return bool(
            await self._execute(
                "WITH target AS (SELECT a.proposal_id FROM action a JOIN run r USING (run_id)"
                "   WHERE a.batch_id = %s AND a.kind = %s"
                "   AND a.status IN ('pending', 'open', 'accepted')"
                "   ORDER BY a.status = 'pending', r.sim_day DESC, r.sim_hour DESC LIMIT 1),"
                " sale AS (INSERT INTO offer_sale SELECT %s, proposal_id, %s, %s FROM target"
                "   ON CONFLICT DO NOTHING)"
                " UPDATE action SET status = 'accepted', updated_at = now()"
                " WHERE proposal_id = (SELECT proposal_id FROM target)",
                (batch_id, kind, event_id, units, price),
            )
        )

    async def has_open_offers(self, batch_id: str) -> bool:
        return bool(
            await self._all(
                "SELECT 1 AS found FROM action WHERE batch_id = %s AND status = 'open' LIMIT 1",
                (batch_id,),
            )
        )

    async def revoke_offers(self, batch_id: str) -> int:
        return await self._execute(
            "UPDATE action SET status = 'revoked', updated_at = now()"
            " WHERE batch_id = %s AND status = 'open'",
            (batch_id,),
        )

    async def decline_deal(self, batch_id: str, partner: str, reply: str) -> bool:
        """The café turned down the batch's newest open deal; keep its answer."""
        return bool(
            await self._execute(
                "UPDATE action SET status = 'declined', reply = %s, updated_at = now()"
                " WHERE proposal_id = (SELECT a.proposal_id FROM action a JOIN run r USING (run_id)"
                "   WHERE a.batch_id = %s AND a.kind = 'b2b_deal' AND a.status IN ('pending', 'open')"
                "   ORDER BY position(%s in a.rationale) > 0 DESC, a.status = 'pending',"
                "   r.sim_day DESC, r.sim_hour DESC LIMIT 1)",
                (reply, batch_id, partner),
            )
        )
