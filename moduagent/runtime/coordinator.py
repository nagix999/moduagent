from __future__ import annotations

import asyncio
import copy
from collections.abc import AsyncGenerator, Mapping
from contextlib import aclosing
from dataclasses import replace
from functools import partial
from typing import Any

from moduagent.approvals import ApprovalError, TerminalApprovalError
from moduagent._descriptors import engine_configuration_fingerprint
from moduagent.errors import (
    CheckpointNotFoundError,
    RunLeaseLostError,
    ConfigurationError,
    ExecutionInvariantError,
    PersistenceError,
    StateMigrationError,
)
from moduagent.execution._approval import inspect_approval
from moduagent.execution.base import EngineContext, EngineOutcome
from moduagent.messages import FinishReason, Message
from moduagent.models import ModelCapabilities
from moduagent.output import PydanticOutputCodec
from moduagent.output.replay import public_encoder, replay_fields
from moduagent.persistence import (
    CheckpointStore,
    RedisCheckpointStore,
    RunCheckpoint,
    RunSnapshot,
)
from moduagent.run_state import RunStatusView, checkpoint_action
from moduagent.runtime.context import validated_keys
from moduagent.runtime._delegation import (
    bind_delegation,
    group_deadline,
    run_deadlines,
    validate_delegated_resume,
)
from moduagent.runtime._engine_driver import drive_engine
from moduagent.runtime._failures import (
    UnsafeResume,
    classify_exception,
    mark_terminal,
    outcome_summary,
    project_outcome_metadata,
    public_error,
    recovery_metadata,
)
from moduagent.runtime._identity import (
    AgentIdentity,
    resolve_claims,
    validate_resume_scope,
)
from moduagent.runtime._lifecycle import RunLifecycle
from moduagent.runtime._services.memory import normalize_skill_resource_messages
from moduagent.runtime._support import _RuntimeSupport
from moduagent.runtime.context import (
    AgentResult,
    RunContext,
    RunRequest,
    RunStatus,
)
from moduagent.runtime.events import AgentEvent, EventPublisher, EventType
from moduagent.runtime.metadata import is_runtime_owned_metadata_key
from moduagent.runtime.services import RuntimeServices


_RUN_ID_METADATA_KEY = "moduagent.run_id"


class AgentRuntime(_RuntimeSupport):
    """Run the shared execution loop with the legacy main-model guard scope.

    Direct construction keeps auxiliary clients outside the main model budget.
    Use Agent or RunCoordinator to guard all model clients in the same run.
    """

    _legacy_direct = True

    def _agent_identity(self) -> AgentIdentity:
        return AgentIdentity.from_config(
            self.config.name,
            self.agent_spec,
            getattr(self, "agent_definition", None),
            getattr(self, "runtime_profile", None),
        )

    async def _run(
        self,
        request: RunRequest,
        *,
        stream_model: bool,
        run_id: str,
        admission_error: Exception | None,
        run_started_at: float,
        run_store: CheckpointStore | None,
    ) -> AsyncGenerator[AgentEvent, None]:
        if not isinstance(request, RunRequest):
            raise TypeError("request must be a RunRequest")
        self._validate_engine_descriptor()
        lease = None
        if isinstance(run_store, RedisCheckpointStore):
            lease = run_store._run_lease
        identity = self._agent_identity()
        bindings = getattr(self, "runtime_bindings", None)
        queue_wait = max(0.0, asyncio.get_running_loop().time() - run_started_at)
        deadline, absolute_deadline = run_deadlines(
            request,
            started_at=run_started_at,
            timeout=self.config.limits.timeout_seconds,
        )
        context = self._new_context(request, run_id, history=())
        resumed_snapshot: RunSnapshot | None = None
        setup_error: BaseException | None = None

        # Resume is loaded before the EventPublisher is created so the first
        # new event continues the durable monotonic sequence.
        try:
            if admission_error is not None:
                raise admission_error
            trusted_identity = await self._within(
                deadline, lambda: resolve_claims(request, bindings)
            )
            history_loader = getattr(
                self.conversation_memory_policy, "history_loader", None
            )
            identity.validate_store(
                self.conversation_store, history_loader, trusted_identity
            )
            if request.resume_run_id:
                resumed_snapshot, checkpoint = await self._load_resume(
                    request,
                    deadline,
                    trusted_identity,
                    identity=identity,
                    run_store=run_store,
                )
                context = checkpoint.to_context()
                if not request.store_history:
                    context.policy_state["_moduagent_no_history"] = True
                context.request = replace(
                    context.request,
                    user_context=copy.deepcopy(dict(request.user_context)),
                    store_history=not context.policy_state.get(
                        "_moduagent_no_history", False
                    ),
                    delegation_context=request.delegation_context,
                    budget_ledger=request.budget_ledger,
                    budget_lease=request.budget_lease,
                )
                context.budget_ledger = request.budget_ledger
                context.budget_lease = request.budget_lease
                self._normalize_context_tool_trace(context)
            else:
                history = await self._load_history(request, history_loader, deadline)
                context = self._new_context(request, run_id, history=history)
            if lease is not None:
                context.policy_state["_moduagent_lease_required"] = True
                if run_store.serialize_sessions:
                    context.policy_state["_moduagent_session_required"] = True
            context.metadata.update(trusted_identity)
            await self._within(
                deadline,
                lambda: bind_delegation(
                    context,
                    tuple(getattr(self, "delegation_tools", ())),
                    absolute_deadline=absolute_deadline,
                ),
            )
            deadline = group_deadline(context, deadline)
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            if isinstance(exc, PersistenceError):
                # A bootstrap assembled without durable history must never be
                # resumed as if the conversation had loaded successfully.
                context.metadata["_moduagent_resume_safety"] = "manual_required"
            setup_error = exc

        initial_sequence = (
            resumed_snapshot.common_state.event_sequence
            if resumed_snapshot is not None
            else int(context.metadata.get("_moduagent_event_sequence", 0) or 0)
        )
        event_identity = identity.attach(context)
        publisher = EventPublisher(
            run_id=run_id,
            session_id=request.session_id,
            engine_id=self.engine.engine_id,
            initial_sequence=initial_sequence,
            **event_identity,
        )
        context.diagnostic_reporter = self.diagnostic_reporter
        context.metadata["_moduagent_session_queue_wait_seconds"] = queue_wait
        context.metadata["_moduagent_engine_id"] = self.engine.engine_id
        context.metadata["_moduagent_engine_state_version"] = self.engine.state_version
        context.metadata["_moduagent_event_sequence"] = initial_sequence

        services = RuntimeServices(
            self,
            deadline,
            event_identity=event_identity,
            fingerprint=identity.fingerprint,
            run_store=run_store,
        )
        events = services.events.buffer
        lifecycle = RunLifecycle(
            engine=self.engine,
            services=services,
            run=context,
            resumed=resumed_snapshot,
            persist_safely=partial(self._persist_safely, lease=lease),
            cleanup_writes_allowed=setup_error is None and resumed_snapshot is None,
        )

        terminal_sent = False
        self._dispatcher.open_run(context, publisher)
        try:
            started = await self._dispatcher.publish(
                AgentEvent(
                    EventType.RUN_STARTED,
                    run_id,
                    {
                        "agent": self.config.name,
                        "session_id": request.session_id,
                        "user_context": dict(request.user_context),
                        "queue_wait_seconds": queue_wait,
                    },
                )
            )
            yield started

            engine_context = EngineContext(
                run=context,
                config=self.config,
                stream_model=stream_model,
                resolved_spec=self._engine_spec(identity),
                model_capabilities=self._model_capabilities(),
                output_replay_fields=replay_fields(self.output_codec),
                result_contract=self.result_contract,
                structured_output=isinstance(self.output_codec, PydanticOutputCodec),
                public_encoder=public_encoder(self.output_codec),
            )
            lifecycle.bind(engine_context)
            if setup_error is not None:
                raise setup_error

            lifecycle.prepare()

            if resumed_snapshot is not None:
                loaded = await self._dispatcher.publish(
                    AgentEvent(
                        EventType.CHECKPOINT_LOADED,
                        run_id,
                        {
                            "step": context.step,
                            "status": context.status.value,
                            "state_version": (resumed_snapshot.engine.state_version),
                        },
                    )
                )
                yield loaded

            async for skill_event in self._skill_events(
                context,
                deadline,
                resumed=resumed_snapshot is not None,
            ):
                for pending in events.drain_events():
                    yield pending
                yield self._dispatcher.published_event(skill_event)
            for pending in events.drain_events():
                yield pending

            context.status = RunStatus.RUNNING
            outcome_only = self.result_contract.outcome_only
            if outcome_only:
                messages = list(context.messages)
                pending_messages = list(context.new_messages)
            try:
                await self._within(deadline, lifecycle.initialize)

                for pending in events.drain_events():
                    yield pending

                driver = drive_engine(
                    self.engine.execute(engine_context, lifecycle.state, services),
                    events,
                    run_id=run_id,
                    deadline=deadline,
                    publish=self._dispatcher.publish_engine_event,
                    lease=lease,
                    outcome_only=outcome_only,
                )
                async with aclosing(driver):
                    async for item in driver:
                        if isinstance(item, EngineOutcome):
                            outcome = item
                        else:
                            yield item
            finally:
                if outcome_only:
                    changed = (
                        context.messages != messages
                        or context.new_messages != pending_messages
                    )
                    context.messages[:] = messages
                    context.new_messages[:] = pending_messages
            if context.policy_failure is not None:
                raise context.policy_failure
            if outcome_only:
                if changed:
                    raise ExecutionInvariantError(
                        "outcome-only engines cannot write conversation messages"
                    )
                if outcome.finish_reason is FinishReason.COMPLETED:
                    await self._within(
                        deadline,
                        lambda: self.result_contract.validate(context, outcome.output),
                    )
                else:
                    outcome = replace(outcome, output=None)

            result, event_type = await self._finish_outcome(
                engine_context,
                lifecycle,
                outcome,
                deadline,
            )
            result = self._with_run_usage(
                result,
                context,
                started_at=run_started_at,
            )
            await services.failures.flush(run_id)
            if lease is not None:
                lease.check()
            event = AgentEvent(event_type, run_id, {"result": result})
            if event_type is EventType.RUN_PAUSED:
                # Persist the sequence of the pause before allowing any observer
                # to act on it. A resumed run must start after this event.
                reserved = self._dispatcher.reserve(event)
                try:
                    await self._within(deadline, lifecycle.pause_for_approval)
                    if lease is not None:
                        lease.check()
                except BaseException:
                    self._dispatcher.discard(reserved)
                    raise
                terminal = await self._dispatcher.dispatch_reserved(reserved)
            else:
                terminal = await self._dispatcher.publish_terminal(event)
            if event_type is EventType.RUN_FAILED or self._retain_terminal_checkpoint(
                context
            ):
                await lifecycle.checkpoint_safely()
            terminal_sent = True
            yield terminal
        except (GeneratorExit, asyncio.CancelledError) as exc:
            if terminal_sent:
                raise
            await asyncio.shield(lifecycle.withdraw_uncommitted())
            mark_terminal(context, FinishReason.CANCELLED)
            normalize_skill_resource_messages(context)
            if isinstance(exc, GeneratorExit):
                await asyncio.shield(lifecycle.save_interrupted())
            else:
                await lifecycle.save_interrupted()
            raise
        except Exception as cause:
            await lifecycle.withdraw_uncommitted()
            exc = context.policy_failure or cause
            if lease is not None and lease.lost.done():
                exc = RunLeaseLostError("run lease lost")
                context.primary_failure = None
                lifecycle.cleanup_writes_allowed = False
                services.checkpoints.invalidate()
            if isinstance(exc, TerminalApprovalError):
                context.policy_state.pop("_moduagent_pending_approval", None)
                context.metadata["_moduagent_resume_safety"] = "not_resumable"
            elif (
                isinstance(exc, ApprovalError)
                and exc.code
                in {
                    "approval_activation_failed",
                    "approval_context_unavailable",
                    "approval_store_failed",
                }
                and "_moduagent_pending_approval" in context.policy_state
            ):
                lifecycle.cleanup_writes_allowed = False
                context.metadata["_moduagent_resume_safety"] = "resumable"
            elif isinstance(exc, ApprovalError) and not context.request.resume_run_id:
                context.metadata["_moduagent_resume_safety"] = "not_resumable"
            elif isinstance(exc, ApprovalError):
                # Do not let an invalid or losing claimant replace the pending
                # snapshot or save provisional conversation history.
                lifecycle.cleanup_writes_allowed = False
                services.checkpoints.invalidate()
                context.metadata["_moduagent_resume_safety"] = "not_resumable"
            details = classify_exception(exc)
            if details.category == "result_validation":
                action = details.summary(exc, resumable=False).get("validation_action")
                if action == "review":
                    context.policy_state["_moduagent_manual_review"] = True
                await lifecycle.withdraw_rejected()
                context.metadata["_moduagent_resume_safety"] = "not_resumable"
                context.primary_failure = None
            mark_terminal(context, details.reason)
            diagnostic = await services.failures.capture_terminal(
                context, exc, details, self.output_codec
            )
            normalize_skill_resource_messages(context)
            if isinstance(exc, TerminalApprovalError):
                await lifecycle.checkpoint_safely()
            else:
                await lifecycle.save_interrupted()
            if lease is not None and lease.lost.done():
                # Failure during best-effort cleanup must not advertise resume.
                exc = RunLeaseLostError("run lease lost")
                details = classify_exception(exc)
                services.checkpoints.invalidate()
                diagnostic = {}
            result = self._result(
                context,
                details.reason,
                error=public_error(exc, legacy_direct=self._legacy_direct),
            )
            summary = details.summary(
                exc, resumable=services.checkpoints.can_resume(context)
            )
            summary.update(diagnostic)
            result = replace(
                result, metadata={**result.metadata, "error_summary": summary}
            )
            result = self._with_run_usage(
                result,
                context,
                started_at=run_started_at,
            )
            if not isinstance(exc, RunLeaseLostError):
                for pending in events.drain_events():
                    yield pending
                for pending in events.drain_after_events():
                    yield pending
            await services.failures.flush(run_id)
            terminal = await self._dispatcher.publish_terminal(
                AgentEvent(EventType.RUN_FAILED, run_id, {"result": result})
            )
            await lifecycle.checkpoint_safely()
            yield terminal
        finally:
            await self._dispatcher.close_run(run_id)
            await services.failures.close(run_id)

    async def _load_history(
        self, request: RunRequest, loader: Any, deadline: float
    ) -> tuple[Message, ...]:
        """Load from the store and loader validated together before this read."""

        if not request.store_history:
            return ()
        store = self.conversation_store
        if loader is None:
            history = await self._persistence_within(
                deadline,
                lambda: store.load(request.session_id),
                operation="conversation",
            )
            return tuple(history)
        load_history = getattr(loader, "load_history", None)
        if not callable(load_history):
            raise ConfigurationError(
                "Context Memory history_loader must provide load_history()"
            )
        view = await self._persistence_within(
            deadline,
            lambda: load_history(store, request.session_id),
            operation="conversation",
        )
        history = getattr(view, "messages", None)
        if not isinstance(history, tuple) or not all(
            isinstance(message, Message) for message in history
        ):
            raise ConfigurationError(
                "Context Memory history loader returned an invalid view"
            )
        return history

    async def get_run_status(self, request: RunRequest) -> RunStatusView:
        """Validate ownership without binding an engine, taking a lease or replaying."""
        self._validate_engine_descriptor()
        identity = self._agent_identity()
        deadline, _ = run_deadlines(
            request,
            started_at=asyncio.get_running_loop().time(),
            timeout=self.config.limits.timeout_seconds,
        )
        bindings = getattr(self, "runtime_bindings", None)
        claims = await self._within(deadline, lambda: resolve_claims(request, bindings))
        identity.validate_store(
            self.conversation_store,
            getattr(self.conversation_memory_policy, "history_loader", None),
            claims,
        )
        store = self.checkpoint_store
        if isinstance(store, RedisCheckpointStore):
            store = store._for_run(request.resume_run_id, request.session_id)
        snapshot, checkpoint = await self._load_resume(
            request,
            deadline,
            claims,
            identity=identity,
            run_store=store,
            inspect_only=True,
        )
        common = snapshot.common_state
        run = checkpoint.to_context()
        run.request = replace(run.request, user_context=dict(request.user_context))
        context = EngineContext(
            run=run, config=self.config, result_contract=self.result_contract
        )
        key, approval = await self._within(deadline, lambda: inspect_approval(context))
        action = checkpoint_action(
            common.resume_safety,
            approval=approval,
            attempted=bool(run.policy_state.get("_moduagent_tool_intent")),
            completed=common.status == "completed",
            review=run.policy_state.get("_moduagent_manual_review") is True,
        )
        keys = validated_keys(run.policy_state.get("_moduagent_outcome_keys"))
        return RunStatusView(
            run_id=run.run_id,
            status=common.status,
            resume_safety=common.resume_safety,
            recovery_action=action,
            approval_id=key,
            approval_status=approval,
            reconciliation_keys=keys if action == "RECONCILE" else (),
            model_turns=run.policy_state.get("_moduagent_model_guard", {}).get(
                "model_turns", 0
            ),
            tool_calls=common.tool_call_count,
        )

    async def _load_resume(
        self,
        request: RunRequest,
        deadline: float,
        trusted_identity: Mapping[str, str],
        *,
        identity: AgentIdentity | None = None,
        run_store: CheckpointStore | None = None,
        inspect_only: bool = False,
    ) -> tuple[RunSnapshot, RunCheckpoint]:
        store = self.checkpoint_store if run_store is None else run_store
        if store is None:
            raise RuntimeError("checkpoint_store is required to resume a run")
        run_id = request.resume_run_id
        if run_id is None:
            raise ValueError("resume_run_id is required")

        load_snapshot = getattr(store, "peek_snapshot", None) if inspect_only else None
        if load_snapshot is None:
            load_snapshot = getattr(store, "load_snapshot", None)
        if callable(load_snapshot):
            snapshot = await self._persistence_within(
                deadline,
                lambda: load_snapshot(run_id),
                operation="checkpoint",
            )
            if snapshot is None:
                raise CheckpointNotFoundError("checkpoint not found")
            if not isinstance(snapshot, RunSnapshot):
                raise TypeError("load_snapshot() must return RunSnapshot or None")
            checkpoint = RunCheckpoint.from_snapshot(snapshot)
        else:
            checkpoint = await self._persistence_within(
                deadline,
                lambda: store.load(run_id),
                operation="checkpoint",
            )
            if checkpoint is None:
                raise CheckpointNotFoundError("checkpoint not found")
            if not isinstance(checkpoint, RunCheckpoint):
                raise TypeError("checkpoint load() must return RunCheckpoint or None")
            snapshot = checkpoint.to_snapshot()

        if snapshot.run_id != run_id or checkpoint.run_id != run_id:
            raise StateMigrationError(
                "checkpoint run_id does not match the requested resume run"
            )
        if checkpoint.session_id != request.session_id:
            raise StateMigrationError(
                "checkpoint session_id does not match the request"
            )
        validate_resume_scope(snapshot, trusted_identity)
        if checkpoint.policy_state.get("_moduagent_lease_required") and (
            not isinstance(store, RedisCheckpointStore) or store._run_lease is None
        ):
            raise StateMigrationError("checkpoint requires a Redis run lease")
        if checkpoint.policy_state.get("_moduagent_session_required") and (
            not isinstance(store, RedisCheckpointStore) or not store.serialize_sessions
        ):
            raise StateMigrationError("checkpoint requires session protection")
        if snapshot.engine.engine_id != self.engine.engine_id:
            raise StateMigrationError(
                "checkpoint engine does not match the configured engine"
            )
        # Older Plan workers could persist STEP_RESULT after a failed
        # revision. No reliable evidence remains that the write was settled.
        common = snapshot.common_state
        counts = checkpoint.policy_state.get("_moduagent_tool_counts", {})
        if (
            snapshot.engine.engine_id == "plan"
            and snapshot.engine.state.get("phase") == "step_result"
            and common.status in {"failed", "cancelled"}
            and common.resume_safety == "resumable"
            and checkpoint.policy_state.get("_moduagent_outcome_keys")
            and isinstance(counts, Mapping)
            and counts.get("tool_failures")
        ):
            snapshot = replace(
                snapshot, common_state=replace(common, resume_safety="manual_required")
            )
        if not inspect_only and snapshot.common_state.resume_safety not in {
            "resumable",
            "terminal",
        }:
            safety = snapshot.common_state.resume_safety
            if safety in {"not_resumable", "manual_required"}:
                raise UnsafeResume(f"checkpoint is not safely resumable: {safety}")
            raise StateMigrationError("unknown checkpoint resume safety")
        if identity is None:
            identity = self._agent_identity()
        identity.validate_checkpoint(snapshot)
        if (
            inspect_only or self.result_contract.enabled
        ) and snapshot.agent_fingerprint != identity.fingerprint:
            raise StateMigrationError("result validation requires a bound checkpoint")
        await self._within(
            deadline, lambda: validate_delegated_resume(request, snapshot)
        )
        return snapshot, checkpoint

    async def _finish_outcome(
        self,
        context: EngineContext,
        lifecycle: RunLifecycle,
        outcome: EngineOutcome,
        deadline: float,
    ) -> tuple[AgentResult, EventType]:
        if outcome.finish_reason is FinishReason.WAITING_FOR_APPROVAL:
            if (
                not self.result_contract.policy
                or not self.result_contract.policy.approval
            ):
                raise ExecutionInvariantError("approval policy required")
            context.run.status = RunStatus.WAITING_FOR_APPROVAL
            lifecycle.cleanup_writes_allowed = False
            base = self._result(context.run, outcome.finish_reason)
            return replace(
                base,
                metadata={
                    **base.metadata,
                    "approval_id": outcome.metadata["approval_id"],
                    "recovery_action": "AWAIT_APPROVAL",
                },
            ), EventType.RUN_PAUSED
        outcome = replace(
            outcome,
            metadata=project_outcome_metadata(outcome.metadata),
        )
        failed = mark_terminal(context.run, outcome.finish_reason)
        if outcome.metadata:
            context.run.metadata.update(dict(outcome.metadata))

        normalize_skill_resource_messages(context.run)
        await lifecycle.services.persistence.persist_messages(context.run)
        if failed or self._retain_terminal_checkpoint(context.run):
            await lifecycle.checkpoint_safely()
        elif (store := lifecycle.services.checkpoints.store) is not None:
            await self._persistence_within(
                deadline,
                lambda: store.delete(context.run.run_id),
                operation="checkpoint",
            )

        base = self._result(
            context.run,
            outcome.finish_reason,
            output=outcome.output,
            error=outcome.error,
        )
        metadata = dict(base.metadata)
        metadata.update(dict(outcome.metadata))
        if failed:
            metadata["error_summary"] = outcome_summary(
                context.run,
                outcome,
                resumable=lifecycle.services.checkpoints.can_resume(context.run),
            )
        result = (
            base
            if metadata == dict(base.metadata)
            else replace(base, metadata=metadata)
        )
        return (
            result,
            EventType.RUN_FAILED if failed else EventType.RUN_COMPLETED,
        )

    def _new_context(
        self,
        request: RunRequest,
        run_id: str,
        *,
        history: tuple[Message, ...],
    ) -> RunContext:
        user_message = Message.user(
            request.input,
            metadata=(
                {
                    _RUN_ID_METADATA_KEY: run_id,
                    "moduagent.public_input": True,
                }
                if self._retain_terminal_checkpoint(request)
                else None
            ),
        )
        metadata = {
            "agent": self.config.name,
            **{
                key: value
                for key, value in self.config.metadata.items()
                if not is_runtime_owned_metadata_key(key)
            },
        }
        context = RunContext(
            run_id=run_id,
            request=request,
            messages=[
                Message.system(self.config.instructions),
                *history,
                user_message,
            ],
            new_messages=[user_message],
            metadata=metadata,
            current_run_start=1 + len(history),
            budget_ledger=request.budget_ledger,
            budget_lease=request.budget_lease,
        )
        if not request.store_history:
            context.policy_state["_moduagent_no_history"] = True
        return context

    def _engine_spec(self, identity: AgentIdentity) -> Mapping[str, Any]:
        spec = dict(self.resolved_spec)
        spec["engine_id"] = self.engine.engine_id
        spec["state_version"] = self.engine.state_version
        if identity.fingerprint is not None:
            spec["agent_fingerprint"] = identity.fingerprint
        return spec

    def _model_capabilities(self) -> ModelCapabilities:
        capabilities = getattr(self.model, "capabilities", None)
        if capabilities is None:
            return ModelCapabilities()
        if not isinstance(capabilities, ModelCapabilities):
            raise ConfigurationError("model capabilities are invalid")
        return capabilities

    def _validate_engine_descriptor(self) -> None:
        if self.agent_spec is not None:
            expected = self.agent_spec.output_contract.get("configuration_fingerprint")
            config = getattr(self.output_codec, "configuration", None)
            if config is not None or expected is not None:
                if (
                    not isinstance(config, Mapping)
                    or engine_configuration_fingerprint(config) != expected
                ):
                    raise ConfigurationError(
                        "output codec configuration changed after Agent composition"
                    )
        if self.engine.engine_id != self.resolved_spec.get("engine_id"):
            raise ConfigurationError(
                "execution Engine ID changed after Agent composition"
            )
        if self.engine.state_version != self.resolved_spec.get("state_version"):
            raise ConfigurationError(
                "execution Engine state version changed after Agent composition"
            )
        if self.engine.state_codec.engine_id != self.engine.engine_id:
            raise ConfigurationError(
                "execution Engine codec ID no longer matches the Engine"
            )
        if self.engine.state_codec.state_version != self.engine.state_version:
            raise ConfigurationError(
                "execution Engine codec version no longer matches the Engine"
            )
        details = self.resolved_spec.get("details", {})
        if not isinstance(details, Mapping):
            return
        expected_fingerprint = details.get("configuration_fingerprint")
        if isinstance(expected_fingerprint, str):
            current_fingerprint = engine_configuration_fingerprint(
                self.engine.configuration
            )
            if current_fingerprint != expected_fingerprint:
                raise ConfigurationError(
                    "execution Engine configuration changed after Agent composition"
                )
        expected_requirements = details.get("required_capabilities")
        if isinstance(expected_requirements, Mapping) and dict(
            self.engine.required_capabilities
        ) != dict(expected_requirements):
            raise ConfigurationError(
                "execution Engine capability requirements changed after composition"
            )

    def _retain_terminal_checkpoint(
        self,
        run: RunContext | RunRequest | None = None,
    ) -> bool:
        if bool(self.resolved_spec.get("retain_terminal_checkpoint", False)):
            return True
        request = run.request if isinstance(run, RunContext) else run
        return bool(
            isinstance(request, RunRequest) and request.delegation_context is not None
        )

    @staticmethod
    def _with_run_usage(
        result: AgentResult,
        context: RunContext,
        *,
        started_at: float,
    ) -> AgentResult:
        """Attach ephemeral run counters without checkpointing clock values."""

        if result.metadata.get("error_summary"):
            result = replace(
                result, metadata=recovery_metadata(context, result.metadata)
            )
        raw_model_turns = context.metadata.get("_moduagent_model_turns", 0)
        model_turns = (
            raw_model_turns
            if type(raw_model_turns) is int and raw_model_turns >= 0
            else 0
        )
        tool_calls = (
            context.tool_call_count
            if type(context.tool_call_count) is int and context.tool_call_count >= 0
            else 0
        )
        duration_seconds = max(
            0.0,
            asyncio.get_running_loop().time() - started_at,
        )
        return replace(
            result,
            metadata={
                **dict(result.metadata),
                "run_usage": {
                    "model_turns": model_turns,
                    "tool_calls": tool_calls,
                    **context.tool_counts(),
                    "duration_seconds": duration_seconds,
                },
            },
        )


class RunCoordinator(AgentRuntime):
    """Guard all model clients and track successful tool progress per run."""

    _legacy_direct = False


__all__ = ["AgentRuntime", "RunCoordinator"]
