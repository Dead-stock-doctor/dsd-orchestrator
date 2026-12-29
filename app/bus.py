"""Redis Streams consumer and publisher.

Follows docs/spec/02-events.md: one consumer group per service, XACK after the handler
succeeds, and a ``seen:<group>`` set of event ids to skip duplicates. ``dsd_common.bus``
is still a stub; when A builds it, this module can go, provided publishing stays
once-only per idempotency key.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable

import httpx
import psycopg
import redis.asyncio as redis
from redis.exceptions import RedisError, ResponseError

from dsd_common.metrics import EVENTS_CONSUMED, EVENTS_PUBLISHED
from dsd_contracts import Event, EventType, from_stream, stream_name, to_stream

log = logging.getLogger(__name__)

Handler = Callable[[Event], Awaitable[None]]

MAX_ATTEMPTS = 5
DEAD_LETTER_STREAM = "dsd.dead"
SENT_TTL_S = 30 * 24 * 3600
BLOCK_MS = 2000  # must stay below redis-py's socket timeout of 5 s, or every idle read fails

# Atomic, so a crash can never leave the marker set without the event, or the reverse.
_PUBLISH_ONCE = """
if redis.call('SET', KEYS[2], '1', 'NX', 'EX', ARGV[3]) then
  redis.call('XADD', KEYS[1], '*', ARGV[1], ARGV[2])
  return 1
end
return 0
"""


def is_transient(exc: Exception) -> bool:
    """Failures of a dependency that will pass; the event must wait, not be dropped."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500
    return isinstance(exc, httpx.TransportError | psycopg.OperationalError | RedisError)


class Bus:
    def __init__(self, client: redis.Redis, group: str = "orchestrator") -> None:
        self._redis = client
        self._group = group
        # A fixed consumer name lets a restarted process find its own unacknowledged events.
        self._consumer = f"{group}-1"

    async def publish_once(self, event: Event) -> bool:
        """Append the event unless one with the same idempotency key was already published."""
        ((field, body),) = to_stream(event).items()
        sent_key = f"sent:{event.type}:{event.idempotency_key}"
        added = await self._redis.eval(
            _PUBLISH_ONCE, 2, stream_name(event.type), sent_key, field, body, SENT_TTL_S
        )
        if added:
            EVENTS_PUBLISHED.labels(type=event.type).inc()
        return bool(added)

    async def consume(self, event_type: EventType, handler: Handler) -> None:
        """Run forever, handling events of one type in order."""
        stream = stream_name(event_type)
        ready = False
        while True:
            try:
                if not ready:
                    await self._ensure_group(stream)
                    ready = True
                # "0" returns events delivered earlier but not acknowledged; ">" new ones.
                entries = await self._read(stream, "0") or await self._read(stream, ">", BLOCK_MS)
                for entry_id, fields in entries:
                    await self._process(stream, entry_id, fields, handler)
            except RedisError as exc:
                log.warning("bus: %s unavailable, retrying: %s", stream, exc)
                ready = False
                await asyncio.sleep(1)

    async def _ensure_group(self, stream: str) -> None:
        try:
            await self._redis.xgroup_create(stream, self._group, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def _read(self, stream: str, start: str, block_ms: int | None = None):
        reply = await self._redis.xreadgroup(
            self._group, self._consumer, {stream: start}, count=10, block=block_ms
        )
        if not reply:
            return []
        # redis-py answers with a list of pairs or a dict, depending on the protocol version.
        (entries,) = reply.values() if isinstance(reply, dict) else (reply[0][1],)
        return entries

    async def _process(self, stream: str, entry_id: str, fields: dict, handler: Handler) -> None:
        seen_key = f"seen:{self._group}"
        try:
            event = from_stream(fields)
        except ValueError as exc:
            await self._dead_letter(stream, entry_id, fields, f"invalid event: {exc}")
            return
        event_id = str(event.event_id)
        if await self._redis.sismember(seen_key, event_id):
            log.info("bus: skipped duplicate %s %s", event.type, event_id)
            await self._redis.xack(stream, self._group, entry_id)
            return

        attempt = 0
        while True:
            attempt += 1
            try:
                await handler(event)
                break
            except Exception as exc:
                transient = is_transient(exc)
                if not transient and attempt >= MAX_ATTEMPTS:
                    log.exception("bus: giving up on %s %s", event.type, event_id)
                    await self._dead_letter(stream, entry_id, fields, repr(exc))
                    return
                log.warning("bus: %s attempt %d failed: %r", event.type, attempt, exc)
                await asyncio.sleep(min(30, 2 ** (attempt - 1)))

        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.sadd(seen_key, event_id)
            pipe.xack(stream, self._group, entry_id)
            await pipe.execute()
        EVENTS_CONSUMED.labels(type=event.type).inc()

    async def _dead_letter(self, stream: str, entry_id: str, fields: dict, error: str) -> None:
        log.error("bus: dead-lettered %s %s: %s", stream, entry_id, error)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.xadd(DEAD_LETTER_STREAM, {**fields, "source": stream, "error": error[:1000]})
            pipe.xack(stream, self._group, entry_id)
            await pipe.execute()
