import redis.asyncio as redis

from app.bus import BLOCK_MS


def test_blocking_read_ends_before_the_client_socket_times_out():
    """Equal values race: every quiet stream then logs "Timeout reading from redis"."""
    client = redis.from_url("redis://unused:6379/0")
    timeout_s = client.connection_pool.make_connection().socket_timeout
    assert timeout_s is None or BLOCK_MS / 1000 <= timeout_s / 2
