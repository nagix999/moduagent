from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import re
import uuid
from collections.abc import AsyncGenerator, Mapping
from contextlib import aclosing
from dataclasses import replace
from enum import Enum
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from moduagent.errors import (
    CheckpointNotFoundError,
    ConfigurationError,
    PersistenceError,
    StateMigrationError,
)
from moduagent.execution.base import EngineContext, EngineOutcome
from moduagent.messages import FinishReason, Message
from moduagent.models import ModelCapabilities
from moduagent.output.replay import replay_fields
from moduagent.persistence import RunCheckpoint, RunSnapshot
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
_DESCRIPTOR_SENSITIVE_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "access_token",
        "auth_token",
        "authorization",
        "bearer",
        "bearer_token",
        "client_secret",
        "cookie",
        "credential",
        "credentials",
        "password",
        "private_key",
        "refresh_token",
        "secret",
        "set_cookie",
        "token",
    }
)
_DESCRIPTOR_SENSITIVE_SUFFIXES = (
    "_api_key",
    "_authorization",
    "_credential",
    "_credentials",
    "_password",
    "_private_key",
    "_refresh_token",
    "_secret",
    "_token",
)
_DESCRIPTOR_HEADER_KEYS = frozenset({"header", "headers", "http_headers"})


def _normalize_descriptor_key(value: str) -> str:
    text = re.sub(r"(?<!^)(?=[A-Z])", "_", str(value).strip())
    return text.lower().replace("-", "_").replace(" ", "_")


def _descriptor_plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _descriptor_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_descriptor_plain(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    return value


def _redact_descriptor(value: Any, *, key: str = "") -> Any:
    normalized = _normalize_descriptor_key(key)
    sensitive = normalized in _DESCRIPTOR_SENSITIVE_KEYS or normalized.endswith(
        _DESCRIPTOR_SENSITIVE_SUFFIXES
    )
    if sensitive:
        return "[REDACTED]"
    if isinstance(value, Mapping):
        if normalized in _DESCRIPTOR_HEADER_KEYS:
            return {str(item_key): "[REDACTED]" for item_key in value}
        return {
            str(item_key): _redact_descriptor(item, key=str(item_key))
            for item_key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact_descriptor(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, str):
        try:
            parsed = urlsplit(value)
        except ValueError:
            return value
        if not parsed.scheme or not parsed.netloc:
            return value
        hostname = parsed.hostname or ""
        if ":" in hostname and not hostname.startswith("["):
            hostname = f"[{hostname}]"
        port = f":{parsed.port}" if parsed.port is not None else ""
        netloc = f"{hostname}{port}"
        query = urlencode(
            [
                (
                    query_key,
                    (
                        "[REDACTED]"
                        if (
                            _normalize_descriptor_key(query_key)
                            in _DESCRIPTOR_SENSITIVE_KEYS
                            or _normalize_descriptor_key(query_key).endswith(
                                _DESCRIPTOR_SENSITIVE_SUFFIXES
                            )
                        )
                        else query_value
                    ),
                )
                for query_key, query_value in parse_qsl(
                    parsed.query,
                    keep_blank_values=True,
                )
            ]
        )
        return urlunsplit((parsed.scheme, netloc, parsed.path, query, parsed.fragment))
    return value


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
    ) -> AsyncGenerator[AgentEvent, None]:
        if not isinstance(request, RunRequest):
            raise TypeError("request must be a RunRequest")
        self._validate_engine_descriptor()
        identity = self._agent_identity()
        bindings = getattr(self, "runtime_bindings", None)
        run_id = request.resume_run_id or request.assigned_run_id or uuid.uuid4().hex
        run_started_at = asyncio.get_running_loop().time()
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
                )
                context = checkpoint.to_context()
                context.request = replace(
                    context.request,
                    user_context=copy.deepcopy(dict(request.user_context)),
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
        context.metadata["_moduagent_engine_id"] = self.engine.engine_id
        context.metadata["_moduagent_engine_state_version"] = self.engine.state_version
        context.metadata["_moduagent_event_sequence"] = initial_sequence

        services = RuntimeServices(
            self,
            deadline,
            event_identity=event_identity,
            fingerprint=identity.fingerprint,
        )
        events = services.events.buffer
        lifecycle = RunLifecycle(
            engine=self.engine,
            services=services,
            run=context,
            resumed=resumed_snapshot,
            persist_safely=self._persist_safely,
            cleanup_writes_allowed=setup_error is None and resumed_snapshot is None,
        )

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
                        "queue_wait_seconds": self._session_queue_wait_seconds(),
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
            await self._within(deadline, lifecycle.initialize)

            for pending in events.drain_events():
                yield pending

            driver = drive_engine(
                self.engine.execute(engine_context, lifecycle.state, services),
                events,
                run_id=run_id,
                deadline=deadline,
                publish=self._dispatcher.publish_engine_event,
            )
            async with aclosing(driver):
                async for item in driver:
                    if isinstance(item, EngineOutcome):
                        outcome = item
                    else:
                        yield item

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
            terminal = await self._dispatcher.publish_terminal(
                AgentEvent(event_type, run_id, {"result": result})
            )
            if event_type is EventType.RUN_FAILED or self._retain_terminal_checkpoint(
                context
            ):
                await lifecycle.checkpoint_safely()
            yield terminal
        except (GeneratorExit, asyncio.CancelledError) as exc:
            mark_terminal(context, FinishReason.CANCELLED)
            normalize_skill_resource_messages(context)
            if isinstance(exc, GeneratorExit):
                await asyncio.shield(lifecycle.save_interrupted())
            else:
                await lifecycle.save_interrupted()
            raise
        except Exception as exc:
            details = classify_exception(exc)
            mark_terminal(context, details.reason)
            diagnostic = await services.failures.capture_terminal(
                context, exc, details, self.output_codec
            )
            normalize_skill_resource_messages(context)
            await lifecycle.save_interrupted()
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

    async def _load_resume(
        self,
        request: RunRequest,
        deadline: float,
        trusted_identity: Mapping[str, str],
        *,
        identity: AgentIdentity | None = None,
    ) -> tuple[RunSnapshot, RunCheckpoint]:
        store = self.checkpoint_store
        if store is None:
            raise RuntimeError("checkpoint_store is required to resume a run")
        run_id = request.resume_run_id
        if run_id is None:
            raise ValueError("resume_run_id is required")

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
        if snapshot.engine.engine_id != self.engine.engine_id:
            raise StateMigrationError(
                "checkpoint engine does not match the configured engine"
            )
        if snapshot.common_state.resume_safety not in {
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
        elif self.checkpoint_store is not None:
            await self._persistence_within(
                deadline,
                lambda: self.checkpoint_store.delete(context.run.run_id),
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
            "_moduagent_session_queue_wait_seconds": (
                self._session_queue_wait_seconds()
            ),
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
            encoded = json.dumps(
                _redact_descriptor(_descriptor_plain(self.engine.configuration)),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
            current_fingerprint = f"sha256:{hashlib.sha256(encoded).hexdigest()}"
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
                    "duration_seconds": duration_seconds,
                },
            },
        )


class RunCoordinator(AgentRuntime):
    """Guard all model clients and track successful tool progress per run."""

    _legacy_direct = False


__all__ = ["AgentRuntime", "RunCoordinator"]
