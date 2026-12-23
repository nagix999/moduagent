"""Bootstrap, resume and interruption rules for a single engine run."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from moduagent.errors import ExecutionInvariantError, StateMigrationError
from moduagent.execution._approval import activate_approval
from moduagent.execution.base import (
    DurableBoundary,
    EngineContext,
    EngineSnapshot,
    ExecutionEngine,
)
from moduagent.execution._finalization import replay_answer
from moduagent.execution.registry import BUILTIN_ENGINE_IDS
from moduagent.messages import MessageRole
from moduagent.persistence import RunSnapshot
from moduagent.runtime.context import RunContext
from moduagent.runtime.services import RuntimeServices


_ENGINE_INITIALIZED_POLICY_KEY = "_moduagent_engine_initialized"


@dataclass(slots=True)
class RunLifecycle:
    """Keep a failed resume from overwriting its last valid checkpoint."""

    engine: ExecutionEngine[Any]
    services: RuntimeServices
    run: RunContext
    resumed: RunSnapshot | None
    persist_safely: Callable[[RunContext], Awaitable[None]]
    cleanup_writes_allowed: bool
    context: EngineContext | None = field(default=None, init=False)
    state: Any = field(default=None, init=False)

    def bind(self, context: EngineContext) -> None:
        if context.run is not self.run:
            raise ExecutionInvariantError("engine context belongs to another run")
        self.context = context
        self.services.bind(context)

    def prepare(self) -> None:
        # Skills and plan creation can invoke models before engine initialization.
        if self.resumed is None:
            self.run.policy_state.setdefault(_ENGINE_INITIALIZED_POLICY_KEY, False)
        else:
            # Check legacy answers before allowing cleanup to overwrite the
            # source snapshot or running any auxiliary models.
            answer = self.resumed.finalization_markers.response
            if answer is not None and self.engine.engine_id in BUILTIN_ENGINE_IDS:
                if self.context is None:
                    raise ExecutionInvariantError("engine context has not been bound")
                replay_answer(self.context, answer)
            self.services.restore_engine_snapshot(self.resumed.engine)

    async def initialize(self) -> None:
        context = self.context
        if context is None:
            raise ExecutionInvariantError("engine context has not been bound")
        policy = self.run.policy_state
        if self.resumed is None or policy.get(_ENGINE_INITIALIZED_POLICY_KEY) is False:
            policy[_ENGINE_INITIALIZED_POLICY_KEY] = False
            try:
                self.state = await self.engine.initialize(context, self.services)
                policy[_ENGINE_INITIALIZED_POLICY_KEY] = True
                if self.services.checkpointing_enabled:
                    await self.services.checkpoint(
                        context,
                        self._snapshot(),
                        boundary=DurableBoundary.INITIALIZED,
                    )
            except BaseException:
                policy[_ENGINE_INITIALIZED_POLICY_KEY] = False
                raise
        else:
            self.state = self._resume_engine_state(context, self.resumed)
        self.cleanup_writes_allowed = True

    def _resume_engine_state(
        self, context: EngineContext, snapshot: RunSnapshot
    ) -> Any:
        resolved_spec = dict(context.resolved_spec)
        resolved_spec["common_state"] = {
            "step": snapshot.common_state.step,
            "tool_call_count": snapshot.common_state.tool_call_count,
        }
        validation = self.engine.validate_resume(
            snapshot.engine,
            resolved_spec,
        )
        if not validation.compatible:
            raise StateMigrationError(
                "checkpoint cannot be resumed: " + validation.reason
            )
        payload: Mapping[str, Any] = snapshot.engine.state
        try:
            if snapshot.engine.state_version != self.engine.state_version:
                payload = self.engine.migrate_state(
                    snapshot.engine.state_version,
                    payload,
                )
            return self.engine.decode_state(payload)
        except StateMigrationError:
            raise
        except Exception as exc:
            raise StateMigrationError(
                "checkpoint Engine state cannot be decoded"
            ) from exc

    def _snapshot(self) -> EngineSnapshot:
        return EngineSnapshot(
            engine_id=self.engine.engine_id,
            state_version=self.engine.state_version,
            state=self.engine.encode_state(self.state),
        )

    async def pause_for_approval(self) -> None:
        if self.context is None or not self.services.checkpointing_enabled:
            raise ExecutionInvariantError("approval needs a durable checkpoint")
        await self.services.checkpoints.write(
            self.context,
            self._snapshot(),
            boundary=DurableBoundary.APPROVAL_PENDING,
            timeout=self.services.remaining_seconds(self.context),
        )
        if self.run.new_approval_id is not None:
            self.run.new_approval_id = None
            await activate_approval(self.context)

    async def withdraw_rejected(self) -> None:
        ticket = self.run.policy_state.get("_moduagent_pending_approval")
        if self.cleanup_writes_allowed and ticket and self.run.policy_failure:
            self.run.new_approval_id = ticket["id"]
            await self.withdraw_uncommitted()

    async def withdraw_uncommitted(self) -> None:
        key = self.run.new_approval_id
        if key is None or self.context is None:
            return
        policy = self.context.result_contract.policy
        if policy is None or policy.approval is None:
            return
        store = policy.approval.store
        invalidate = getattr(store, "invalidate", None)
        try:
            if callable(invalidate):
                await invalidate(key)
            else:
                await store.decide(key, approved=False, reviewer="runtime.rollback")
        except Exception:
            # An ambiguous write must not advertise a safe retry.
            self.run.metadata["_moduagent_resume_safety"] = "manual_required"
            self.services.checkpoints.invalidate()
        self.run.policy_state.pop("_moduagent_pending_approval", None)
        self.run.new_approval_id = None

    async def checkpoint_safely(self) -> None:
        if (
            not self.cleanup_writes_allowed
            or self.context is None
            or not self.services.checkpointing_enabled
        ):
            return
        if self.state is None:
            # Skill selection may have failed before initialization. Resume
            # uses the bootstrap marker instead of decoding an empty payload.
            snapshot = EngineSnapshot(
                engine_id=self.engine.engine_id,
                state_version=self.engine.state_version,
                state={},
            )
        else:
            try:
                snapshot = self._snapshot()
            except Exception:
                self.services.checkpoints.invalidate()
                return
        await self.services.checkpoint_safely(self.context, snapshot)

    async def save_interrupted(self) -> None:
        if not self.cleanup_writes_allowed:
            return
        # Never append a batch that an older checkpoint could regenerate
        # with different content under the same conversation idempotency key.
        if (
            self.context is not None
            and self.services.checkpointing_enabled
            and self.services.checkpoints.latest is None
            and any(m.role is MessageRole.ASSISTANT for m in self.run.new_messages)
        ):
            await self.checkpoint_safely()
            if self.services.checkpoints.latest is None:
                return
        await self.persist_safely(self.run)
        await self.checkpoint_safely()
