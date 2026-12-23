"""Application-controlled review of a specific, single-use tool batch."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from moduagent.errors import ConfigurationError, ModuAgentError
from moduagent.messages import ToolCall


class ApprovalError(ModuAgentError):
    """A stopped approval. Messages never contain tool input."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


class TerminalApprovalError(ApprovalError):
    """Only a verified rejection or expiration can close a pending run."""


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    approval_id: str
    run_id: str
    session_id: str
    expires_at: float
    calls: tuple[ToolCall, ...] = field(repr=False)
    status: str = "pending"
    reviewer: str | None = field(default=None, repr=False)


@runtime_checkable
class ApprovalStore(Protocol):
    """Trusted application boundary. Decisions and consumption must be atomic."""

    async def submit(self, request: ApprovalRequest) -> None: ...

    async def get(self, approval_id: str) -> ApprovalRequest: ...

    async def decide(
        self, approval_id: str, *, approved: bool, reviewer: str
    ) -> None: ...

    async def consume(self, approval_id: str) -> None:
        """Only the first claim of an approved, unexpired batch may succeed."""
        ...


@dataclass(frozen=True, slots=True)
class ApprovalPolicy:
    """Review the whole batch if it contains any listed tool. Empty means all."""

    store: ApprovalStore = field(repr=False)
    tools: tuple[str, ...] = ()
    ttl_seconds: int = 900

    def __post_init__(self) -> None:
        if not isinstance(self.store, ApprovalStore):
            raise ConfigurationError("approval requires an ApprovalStore")
        if type(self.ttl_seconds) is not int or self.ttl_seconds <= 0:
            raise ConfigurationError("approval ttl_seconds must be a positive integer")
        if not isinstance(self.tools, (list, tuple)) or any(
            not isinstance(name, str) or not name.strip() for name in self.tools
        ):
            raise ConfigurationError("approval tools must be a sequence of names")
        object.__setattr__(self, "tools", tuple(sorted(set(self.tools))))

    def required(self, calls: tuple[ToolCall, ...]) -> bool:
        return not self.tools or any(call.name in self.tools for call in calls)


class SQLiteApprovalStore:
    """Store private review inputs separately from conversation and events.

    Use a protected database file and apply your own data retention policy.
    Call close() after all users have stopped. Each worker opens its own store.
    """

    def __init__(self, path: str | Path):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS moduagent_approvals (
                approval_id TEXT PRIMARY KEY, run_id TEXT NOT NULL,
                session_id TEXT NOT NULL, expires_at REAL NOT NULL,
                calls TEXT NOT NULL, status TEXT NOT NULL, reviewer TEXT
            )"""
        )

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _submit(self, request: ApprovalRequest) -> None:
        calls = json.dumps([c.to_dict() for c in request.calls], allow_nan=False)
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO moduagent_approvals VALUES (?,?,?,?,?,?,NULL)",
                (
                    request.approval_id,
                    request.run_id,
                    request.session_id,
                    request.expires_at,
                    calls,
                    "preparing" if request.status == "preparing" else "pending",
                ),
            )

    async def submit(self, request: ApprovalRequest) -> None:
        await asyncio.to_thread(self._submit, request)

    def _get(self, approval_id: str) -> ApprovalRequest:
        with self._lock:
            row = self._db.execute(
                "SELECT run_id,session_id,expires_at,calls,status,reviewer "
                "FROM moduagent_approvals WHERE approval_id=?",
                (approval_id,),
            ).fetchone()
        if row is None:
            raise ApprovalError("approval_missing")
        run_id, session_id, expires_at, calls, status, reviewer = row
        if status in {"preparing", "pending", "approved"} and time.time() >= expires_at:
            status = "expired"
        return ApprovalRequest(
            approval_id,
            run_id,
            session_id,
            expires_at,
            tuple(ToolCall.from_dict(c) for c in json.loads(calls)),
            status,
            reviewer,
        )

    async def get(self, approval_id: str) -> ApprovalRequest:
        return await asyncio.to_thread(self._get, approval_id)

    def _transition(
        self, approval_id: str, source: str, target: str, reviewer: str | None
    ) -> None:
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            changed = self._db.execute(
                "UPDATE moduagent_approvals SET status=?,reviewer=COALESCE(?,reviewer) "
                "WHERE approval_id=? AND status=? AND expires_at>?",
                (target, reviewer, approval_id, source, time.time()),
            ).rowcount
            if changed != 1:
                raise ApprovalError("approval_conflict")

    async def decide(self, approval_id: str, *, approved: bool, reviewer: str) -> None:
        if (
            type(approved) is not bool
            or not isinstance(reviewer, str)
            or not reviewer.strip()
        ):
            raise ValueError("a boolean decision and a reviewer are required")
        await asyncio.to_thread(
            self._transition,
            approval_id,
            "pending",
            "approved" if approved else "rejected",
            reviewer,
        )

    async def activate(self, approval_id: str) -> None:
        """Make a prepared request visible to reviewers after the durable pause."""
        try:
            await asyncio.to_thread(
                self._transition, approval_id, "preparing", "pending", None
            )
        except ApprovalError:
            if (await self.get(approval_id)).status != "pending":
                raise

    def _invalidate(self, approval_id: str) -> None:
        with self._lock, self._db:
            self._db.execute(
                "UPDATE moduagent_approvals SET status='invalidated' "
                "WHERE approval_id=? AND status IN ('preparing','pending','approved')",
                (approval_id,),
            )

    async def invalidate(self, approval_id: str) -> None:
        """Withdraw a request that has no committed pause. Never undo a claim."""
        await asyncio.to_thread(self._invalidate, approval_id)

    async def consume(self, approval_id: str) -> None:
        await asyncio.to_thread(
            self._transition, approval_id, "approved", "consumed", None
        )


class InMemoryApprovalStore(SQLiteApprovalStore):
    """For development in one process only."""

    def __init__(self):
        super().__init__(":memory:")
