"""One Redis owner per run. Tokens stay in memory and never enter snapshots."""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from typing import Any

from moduagent.errors import (
    RunInProgressError,
    RunLeaseLostError,
    RunLeaseUnavailableError,
)
from moduagent.persistence._sync import call_maybe_async

# The owner check and the mutation MUST be in the same Redis command.
_ACQUIRE = """
if redis.call('SET', KEYS[1], ARGV[1], 'NX', 'EX', ARGV[2]) then return 1 end
return 0
"""
_RENEW = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] then return 0 end
return redis.call('EXPIRE', KEYS[1], ARGV[2])
"""
_RELEASE = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] then return 0 end
return redis.call('DEL', KEYS[1])
"""
_MUTATE = """
local owner = redis.call('GET', KEYS[1])
if ARGV[1] == '' then
    if owner then return 0 end
elseif owner ~= ARGV[1] then
    return 0
end
if ARGV[2] == 'delete' then
    redis.call('DEL', KEYS[2], KEYS[3], KEYS[4])
elseif ARGV[2] == 'migrate' and redis.call('EXISTS', KEYS[2]) == 1 then
    return 1
elseif tonumber(ARGV[3]) > 0 then
    redis.call('SET', KEYS[2], ARGV[4], 'EX', ARGV[3])
else
    redis.call('SET', KEYS[2], ARGV[4])
end
return 1
"""


def lease_key(prefix: str, run_id: str) -> str:
    encoded = json.dumps([prefix, run_id], separators=(",", ":")).encode()
    return "moduagent:run-lease:" + hashlib.sha256(encoded).hexdigest()


class RedisRunLease:
    """One acquisition, never reused. A failed renewal permanently revokes it."""

    def __init__(self, client: Any, key: str, ttl: int) -> None:
        self.client = client
        self.key = key
        self._ttl = ttl
        self._token = uuid.uuid4().hex
        self.lost = asyncio.get_running_loop().create_future()
        self._heartbeat: asyncio.Task[None] | None = None

    async def _control(self, script: str) -> bool:
        result = await call_maybe_async(
            self.client.eval, script, 1, self.key, self._token, self._ttl
        )
        return int(result) == 1

    async def acquire(self, deadline: float) -> None:
        try:
            claimed = await self._control(_ACQUIRE)
        except Exception:
            raise RunLeaseUnavailableError("run lease unavailable") from None
        if not claimed:
            raise RunInProgressError("another owner is running")
        self._heartbeat = asyncio.create_task(self._renew_until(deadline))

    def revoke(self) -> None:
        if not self.lost.done():
            self.lost.set_result(None)

    def check(self) -> None:
        if self.lost.done():
            raise RunLeaseLostError("run lease lost")

    async def refresh(self) -> None:
        self.check()
        try:
            confirmed = await asyncio.wait_for(self._control(_RENEW), self._ttl / 3)
        except Exception:
            confirmed = False
        if not confirmed:
            self.revoke()
        self.check()

    async def _renew_until(self, deadline: float) -> None:
        loop = asyncio.get_running_loop()
        try:
            while not self.lost.done():
                remaining = deadline - loop.time()
                if remaining <= 0:
                    return
                await asyncio.sleep(min(self._ttl / 3, remaining))
                if loop.time() < deadline:
                    await self.refresh()
        except RunLeaseLostError:
            return

    async def close(self) -> None:
        task = self._heartbeat
        if task is None:
            return
        self._heartbeat = None
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        try:
            await asyncio.wait_for(self._control(_RELEASE), timeout=1)
        except Exception:
            # Redis expires the key even after a client crash or lost response.
            pass
        finally:
            self.revoke()

    async def fenced(self, script: str, keys: tuple[str, ...], *args: Any) -> int:
        """Execute a script whose -2 result denotes an ownership mismatch."""
        self.check()
        try:
            result = await call_maybe_async(
                self.client.eval,
                script,
                len(keys) + 1,
                self.key,
                *keys,
                self._token,
                *args,
            )
            if int(result) != -2:
                self.check()
                return int(result)
        except Exception:
            pass
        self.revoke()
        raise RunLeaseLostError("run lease lost")


async def mutate_checkpoint(
    client: Any,
    key: str,
    lease: RedisRunLease | None,
    operation: str,
    keys: tuple[str, ...],
    ttl: int | None = None,
    payload: str = "",
) -> None:
    args = (operation, ttl or 0, payload)
    if lease is None:
        # Administrative writes are permitted only while no run owns the key.
        result = await call_maybe_async(
            client.eval, _MUTATE, len(keys) + 1, key, *keys, "", *args
        )
        if int(result) != 1:
            raise RunInProgressError("another owner is running")
        return
    if key != lease.key or client is not lease.client:
        raise RunLeaseLostError("checkpoint does not belong to this run")
    if await lease.fenced(_MUTATE, keys, *args) != 1:
        lease.revoke()
        raise RunLeaseLostError("run lease lost")
