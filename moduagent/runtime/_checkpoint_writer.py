"""Per-run checkpoint storage and write acknowledgements."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from moduagent.errors import PersistenceError
from moduagent.execution.base import DurableBoundary, EngineContext, EngineSnapshot
from moduagent.runtime.context import RunContext

if TYPE_CHECKING:
    from moduagent.persistence import CheckpointStore, RunSnapshot


_ENGINE_OWNED_POLICY_KEYS = frozenset(
    {
        "_moduagent_engine_snapshot",
        "execution_state",
        "plan",
    }
)


@dataclass(slots=True)
class CheckpointWriter:
    """Own native/legacy writes without publishing events or running policies."""

    store: CheckpointStore | None
    fingerprint: str | None
    latest: EngineSnapshot | None = field(default=None, init=False)

    def restore(self, snapshot: EngineSnapshot) -> None:
        self.latest = snapshot

    def invalidate(self) -> None:
        self.latest = None

    def can_resume(self, run: RunContext) -> bool:
        safety = run.metadata.get("_moduagent_resume_safety", "resumable")
        return self.latest is not None and safety in {"resumable", "terminal"}

    async def write(
        self,
        context: EngineContext,
        snapshot: EngineSnapshot,
        *,
        boundary: DurableBoundary,
        timeout: float,
    ) -> None:
        # An older checkpoint may precede a side effect. Never advertise an
        # unconfirmed write, including cancellation and serialization errors.
        self.invalidate()
        if self.store is None:
            return
        state = {
            "engine_id": snapshot.engine_id,
            "state_version": snapshot.state_version,
            "state": dict(snapshot.state),
        }
        run = context.run
        if (
            boundary is DurableBoundary.INTERRUPTED
            and snapshot.engine_id in {"standard", "plan"}
            and run.metadata.get("_moduagent_resume_safety") != "manual_required"
        ):
            # An accepted answer can be persisted even with zero model turns.
            # A failed policy or an exhausted generation cannot advance.
            final = snapshot.state.get("finalization") or {}
            turns = run.metadata.get("_moduagent_model_turns", 0)
            if snapshot.state.get("phase") == "failed" or (
                turns >= context.config.limits.max_model_turns
                and final.get("response") is None
            ):
                run.metadata["_moduagent_resume_safety"] = "not_resumable"
        run.metadata["_moduagent_engine_id"] = snapshot.engine_id
        run.metadata["_moduagent_engine_state_version"] = snapshot.state_version
        run.metadata["_moduagent_engine"] = {
            **state,
            "durable_boundary": boundary.value,
        }
        run.policy_state["_moduagent_engine_snapshot"] = state

        save_snapshot = getattr(self.store, "save_snapshot", None)
        try:
            if callable(save_snapshot):
                pending = save_snapshot(self._envelope(context, snapshot))
            else:
                pending = self.store.save(run.run_id, run)
            await asyncio.wait_for(pending, timeout=timeout)
        except (asyncio.CancelledError, asyncio.TimeoutError, PersistenceError):
            raise
        except Exception as exc:
            raise PersistenceError("checkpoint persistence failed") from exc
        self.latest = snapshot

    def _envelope(
        self, context: EngineContext, snapshot: EngineSnapshot
    ) -> RunSnapshot:
        # Import lazily to keep the Engine contracts below persistence and
        # to avoid a package initialization cycle.
        from moduagent.persistence.checkpoint import _build_run_snapshot

        compatibility_policy_state = {
            key: value
            for key, value in context.run.policy_state.items()
            if key not in _ENGINE_OWNED_POLICY_KEYS
        }
        fingerprint = self.fingerprint
        finalization = snapshot.state.get("finalization")
        if snapshot.engine_id in {"standard", "plan"} and isinstance(
            finalization,
            Mapping,
        ):
            envelope = _build_run_snapshot(
                context.run,
                snapshot,
                compatibility_policy_state=compatibility_policy_state,
                agent_fingerprint=fingerprint,
            )
        else:
            # Bootstrap and custom Engine snapshots retain the 0.4
            # compatibility path until they expose common finalization
            # markers explicitly.
            from moduagent.persistence import RunCheckpoint

            checkpoint = replace(
                RunCheckpoint.from_context(context.run),
                execution_state=None,
                policy_state=compatibility_policy_state,
                engine_id=snapshot.engine_id,
                engine_state_version=snapshot.state_version,
                engine_state=snapshot.state,
            )
            envelope = checkpoint.to_snapshot()
            common_state = replace(
                envelope.common_state,
                compatibility_policy_state=compatibility_policy_state,
            )
            envelope = replace(
                envelope,
                common_state=common_state,
                engine=snapshot,
                **(
                    {"agent_fingerprint": fingerprint}
                    if isinstance(fingerprint, str) and fingerprint
                    else {}
                ),
            )
        return envelope
