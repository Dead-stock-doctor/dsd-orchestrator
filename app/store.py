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
                CHECK (status IN ('pending', 'applied', 'open', 'accepted', 'revoked')),
    updated_at  timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE action ADD COLUMN IF NOT EXISTS bundle_price double precision;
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
            " items, tier, status) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending') ON CONFLICT DO NOTHING",
            (
                decision.proposal_id, run_id, batch_id, proposal.agent, proposal.action,
                decision.price, decision.bundle_price, Jsonb(proposal.items), decision.record_tier,
            ),
        )
        action = await self.get_action(decision.proposal_id)
        assert action is not None
        return action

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

    async def list_offers(self, status: str, batch_id: str | None) -> list[dict[str, Any]]:
        return await self._all(
            "SELECT proposal_id, run_id, batch_id, agent, kind, price, status, updated_at"
            " FROM action WHERE kind IN ('offer', 'b2b_deal') AND status = %s"
            " AND (%s::text IS NULL OR batch_id = %s) ORDER BY updated_at DESC",
            (status, batch_id, batch_id),
        )

    async def settle_offers(self, batch_id: str, channel: str) -> int:
        """A sale ends every open offer for its batch; the offer that made the sale is accepted."""
        return await self._execute(
            "UPDATE action SET updated_at = now(),"
            " status = CASE WHEN kind = %s THEN 'accepted' ELSE 'revoked' END"
            " WHERE batch_id = %s AND status = 'open'",
            ({"offer": "offer", "b2b": "b2b_deal"}.get(channel, ""), batch_id),
        )
