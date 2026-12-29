"""Starts, resumes and records runs.

A run row is written before its event is acknowledged, so from that point the run
survives a crash: ``resume_unfinished`` continues it from its last checkpoint.
Run one replica only; two would resume each other's runs.
"""

import asyncio
import hashlib
import logging

from langgraph.graph.state import CompiledStateGraph

from dsd_common.metrics import RUNS
from dsd_contracts import CheckpointDue, Event

from .log import run_id_var
from .store import Store

log = logging.getLogger(__name__)


def make_run_id(seed: str, batch_id: str, sim_day: int, sim_hour: int) -> str:
    """The same event always maps to the same run, so a replay cannot start a second one."""
    digest = hashlib.sha256(f"{seed}:{batch_id}".encode()).hexdigest()[:10]
    return f"d{sim_day}h{sim_hour}-{batch_id}-{digest}"


class Runner:
    def __init__(self, graph: CompiledStateGraph, store: Store, max_parallel: int) -> None:
        self._graph = graph
        self._store = store
        self._slots = asyncio.Semaphore(max_parallel)
        self._tasks: dict[str, asyncio.Task[None]] = {}

    async def on_checkpoint_due(self, event: Event) -> None:
        due = CheckpointDue.model_validate(event.payload)
        for batch_id in dict.fromkeys(due.batch_ids):
            run_id = make_run_id(str(event.event_id), batch_id, due.sim_day, due.sim_hour)
            await self.start(run_id, due.store_id, batch_id, due.sim_day, due.sim_hour)

    async def start(
        self, run_id: str, store_id: str, batch_id: str, sim_day: int, sim_hour: int
    ) -> None:
        if await self._store.create_run(run_id, store_id, batch_id, sim_day, sim_hour):
            self._schedule(run_id)

    async def retry(self, run_id: str) -> bool:
        """Continue a failed run from its last checkpoint."""
        if not await self._store.reopen_run(run_id):
            return False
        self._schedule(run_id)
        return True

    async def resume_unfinished(self) -> None:
        for run_id in await self._store.unfinished_runs():
            log.info("resuming run %s", run_id)
            self._schedule(run_id)

    async def stop(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _schedule(self, run_id: str) -> None:
        if run_id in self._tasks:
            return
        task = asyncio.create_task(self._execute(run_id), name=run_id)
        self._tasks[run_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(run_id, None))

    async def _execute(self, run_id: str) -> None:
        run_id_var.set(run_id)
        async with self._slots:
            try:
                run = await self._store.get_run(run_id)
                assert run is not None
                config = {"configurable": {"thread_id": run_id}}
                checkpoint = await self._graph.aget_state(config)
                fields = ("run_id", "store_id", "batch_id", "sim_day", "sim_hour")
                # None tells LangGraph to continue from the checkpoint; a run whose graph
                # had already finished returns its final state without doing anything.
                start = None if checkpoint.values else {name: run[name] for name in fields}
                # "sync" stores each checkpoint before the next node starts.
                state = await self._graph.ainvoke(start, config, durability="sync")
                await self._store.finish_run(
                    run_id,
                    {
                        "proposals": state["proposals"],
                        "agents": state["agents"],
                        "rejected": state["rejected"],
                        "reasons": state["decision"]["reasons"] if state["decision"] else [],
                        "decision": state["record"],
                    },
                )
                log.info("run decided")
                RUNS.labels(outcome="decided").inc()
            except Exception as exc:
                log.exception("run failed")
                RUNS.labels(outcome="failed").inc()
                await self._store.fail_run(run_id, f"{type(exc).__name__}: {exc}")
