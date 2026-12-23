from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from moduagent.approvals import ApprovalError
from moduagent.decision import DecisionKind, ExecutionDecision
from moduagent.errors import ModuAgentError, UncertainToolOutcome
from moduagent.execution._approval import paused, request_approval, reviewed_calls
from moduagent.execution._finalization import (
    FinalAnswer,
    decode_replay,
    finalize_staged,
    record_answer,
    regeneration_feedback,
    replay_answer,
)
from moduagent.execution._model_turn import ModelTurn, model_turn, validated_deltas
from moduagent.execution.base import (
    _check_policy_adapter,
    CodecBackedEngine,
    DurableBoundary,
    EngineContext,
    EngineEmission,
    EngineOutcome,
    EngineSnapshot,
    EngineStateCodec,
    ExecutionServices,
    ResumeValidation,
)
from moduagent.messages import FinishReason, Message
from moduagent.models import ModelRequest, ModelResponse
from moduagent.output.replay import public_response
from moduagent.output.validation import ResultRejectedError, ValidatorExecutionError
from moduagent.runtime.context import RunContext
from moduagent.runtime.events import AgentEvent, EventType, EventVisibility
from moduagent.tools import ToolError, ToolErrorType, ToolResult


_FINALIZATION_PROMPT = (
    "Using the preceding execution and Tool results, return only the final "
    "answer that matches the requested output contract. Do not call tools."
)


class StandardExecutionPhase(str, Enum):
    ACT = "act"
    FINALIZE = "finalize"
    DONE = "done"
    FAILED = "failed"


@runtime_checkable
class StandardPolicyAdapter(Protocol):
    """The explicit Standard policy surface consumed by the Engine."""

    async def begin(self, context: RunContext) -> None: ...

    async def decide(
        self,
        context: RunContext,
        response: ModelResponse,
    ) -> ExecutionDecision: ...

    async def observe(
        self,
        context: RunContext,
        results: Sequence[ToolResult],
    ) -> ExecutionDecision | None: ...

    def should_stop(self, context: RunContext) -> bool: ...


@dataclass(slots=True)
class StandardEngineState:
    phase: StandardExecutionPhase = StandardExecutionPhase.ACT
    model_turn: int = 0
    tool_call_count: int = 0
    finalization_response: str | None = None
    finalization_count: int = 0
    finalization_persisted: bool = False
    finalization_emitted: bool = False
    terminal_finish_reason: FinishReason | None = None
    terminal_error: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.phase, StandardExecutionPhase):
            self.phase = StandardExecutionPhase(str(self.phase))
        for field_name in ("model_turn", "tool_call_count", "finalization_count"):
            if type(getattr(self, field_name)) is not int:
                raise TypeError(f"{field_name} must be an integer")
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} cannot be negative")
        if self.finalization_response is not None and not isinstance(
            self.finalization_response,
            str,
        ):
            raise TypeError("finalization_response must be a string")
        for field_name in (
            "finalization_persisted",
            "finalization_emitted",
        ):
            if type(getattr(self, field_name)) is not bool:
                raise TypeError(f"{field_name} must be a bool")
        if self.terminal_finish_reason is not None and not isinstance(
            self.terminal_finish_reason,
            FinishReason,
        ):
            self.terminal_finish_reason = FinishReason(str(self.terminal_finish_reason))
        if self.terminal_error is not None and not isinstance(self.terminal_error, str):
            raise TypeError("terminal_error must be a string")
        if (
            self.phase is StandardExecutionPhase.FAILED
            and self.terminal_finish_reason is None
        ):
            self.terminal_finish_reason = FinishReason.ERROR
        if (
            self.finalization_persisted or self.finalization_emitted
        ) and self.finalization_response is None:
            raise ValueError("finalization markers require a response")


class StandardStateCodec(EngineStateCodec[StandardEngineState]):
    engine_id = "standard"
    state_version = 1

    def encode(self, state: StandardEngineState) -> Mapping[str, Any]:
        if not isinstance(state, StandardEngineState):
            raise TypeError("state must be a StandardEngineState")
        return {
            "phase": state.phase.value,
            "model_turn": state.model_turn,
            "tool_call_count": state.tool_call_count,
            "finalization": {
                "started": (
                    state.finalization_count > 0
                    or state.finalization_response is not None
                ),
                "response_generated": (state.finalization_response is not None),
                "response": state.finalization_response,
                "invocation_count": state.finalization_count,
                "persisted": state.finalization_persisted,
                "emitted": state.finalization_emitted,
            },
            "terminal": {
                "finish_reason": (
                    None
                    if state.terminal_finish_reason is None
                    else state.terminal_finish_reason.value
                ),
                "error": state.terminal_error,
            },
        }

    def decode(self, payload: Mapping[str, Any]) -> StandardEngineState:
        if not isinstance(payload, Mapping):
            raise TypeError("Standard state payload must be a mapping")
        raw_finalization = payload.get("finalization")
        if raw_finalization is None:
            finalization: Mapping[str, Any] = {
                "response": payload.get("finalization_response"),
                "invocation_count": payload.get("finalization_count", 0),
                "persisted": payload.get("finalization_persisted", False),
                "emitted": payload.get("finalization_emitted", False),
            }
        elif isinstance(raw_finalization, Mapping):
            finalization = raw_finalization
        else:
            raise ValueError("Standard finalization state must be an object")
        raw_terminal = payload.get("terminal", {})
        if not isinstance(raw_terminal, Mapping):
            raise ValueError("Standard terminal state must be an object")
        return StandardEngineState(
            phase=StandardExecutionPhase(
                str(payload.get("phase", StandardExecutionPhase.ACT.value))
            ),
            model_turn=int(payload.get("model_turn", payload.get("step", 0))),
            tool_call_count=int(payload.get("tool_call_count", 0)),
            finalization_response=(
                None
                if finalization.get("response") is None
                else str(finalization["response"])
            ),
            finalization_count=int(finalization.get("invocation_count", 0)),
            finalization_persisted=bool(finalization.get("persisted", False)),
            finalization_emitted=bool(finalization.get("emitted", False)),
            terminal_finish_reason=(
                None
                if raw_terminal.get("finish_reason") is None
                else FinishReason(str(raw_terminal["finish_reason"]))
            ),
            terminal_error=(
                None
                if raw_terminal.get("error") is None
                else str(raw_terminal["error"])
            ),
        )

    def migrate(
        self,
        from_version: int,
        payload: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        if type(from_version) is not int:
            raise TypeError("from_version must be an integer")
        if not isinstance(payload, Mapping):
            raise TypeError("Standard state payload must be a mapping")
        if from_version in {0, 1, 3}:
            return self.encode(self.decode(payload))
        raise ValueError(f"unsupported Standard state version: {from_version}")


class StandardExecutionEngine(CodecBackedEngine[StandardEngineState]):
    """0.3 DecisionPolicy compatibility adapter with an Engine-owned loop."""

    engine_id = "standard"
    state_version = 1

    def __init__(self, policy: StandardPolicyAdapter) -> None:
        _check_policy_adapter(policy, StandardPolicyAdapter)
        self.policy = policy
        self.state_codec = StandardStateCodec()

    async def initialize(
        self,
        context: EngineContext,
        services: ExecutionServices,
    ) -> StandardEngineState:
        if not isinstance(context, EngineContext):
            raise TypeError("context must be an EngineContext")
        if not isinstance(services, ExecutionServices):
            raise TypeError("services must implement ExecutionServices")
        await self.policy.begin(context.run)
        state = StandardEngineState(
            model_turn=context.run.step,
            tool_call_count=context.run.tool_call_count,
        )
        await self._checkpoint_initial(context, state, services)
        return state

    def validate_resume(
        self,
        snapshot: EngineSnapshot,
        resolved_spec: Mapping[str, Any],
    ) -> ResumeValidation:
        validation = super().validate_resume(snapshot, resolved_spec)
        if not validation.compatible:
            return validation
        raw_common = resolved_spec.get("common_state")
        if raw_common is None:
            return validation
        if not isinstance(raw_common, Mapping):
            return ResumeValidation.rejected("resolved common_state must be a mapping")
        try:
            common_step = raw_common["step"]
            common_tool_calls = raw_common["tool_call_count"]
            if (
                type(common_step) is not int
                or common_step < 0
                or type(common_tool_calls) is not int
                or common_tool_calls < 0
            ):
                raise ValueError
            payload = (
                snapshot.state
                if snapshot.state_version == self.state_version
                else self.migrate_state(
                    snapshot.state_version,
                    snapshot.state,
                )
            )
            state = self.decode_state(payload)
        except (KeyError, TypeError, ValueError, OverflowError):
            return ResumeValidation.rejected("Standard resume counters are invalid")
        if common_step != state.model_turn:
            return ResumeValidation.rejected(
                "Standard model turn does not match common step"
            )
        if common_tool_calls != state.tool_call_count:
            return ResumeValidation.rejected(
                "Standard Tool count does not match common Tool count"
            )
        return validation

    async def execute(
        self,
        context: EngineContext,
        state: StandardEngineState,
        services: ExecutionServices,
    ) -> AsyncIterator[EngineEmission]:
        if not isinstance(context, EngineContext):
            raise TypeError("context must be an EngineContext")
        if not isinstance(state, StandardEngineState):
            raise TypeError("state must be a StandardEngineState")
        if not isinstance(services, ExecutionServices):
            raise TypeError("services must implement ExecutionServices")
        budget = services.budget(context)
        tools = services.tool_schemas(context)
        output_schema = services.output_schema(context)
        staged_finalization = context.config.finalization_mode == "always" or (
            bool(tools and output_schema is not None)
            and (
                context.config.finalization_mode == "structured_only"
                or not (context.model_capabilities.tool_calling_with_structured_output)
            )
        )
        last_turn: ModelTurn | None = None
        last_assistant_message: Message | None = None

        if state.phase is StandardExecutionPhase.DONE:
            if state.finalization_response is None:
                raise RuntimeError("DONE Standard state has no final response")
            response = replay_answer(context, state.finalization_response)
            yield EngineEmission(
                outcome=EngineOutcome(
                    FinishReason.COMPLETED,
                    output=decode_replay(context, services, response),
                )
            )
            return
        if state.phase is StandardExecutionPhase.FAILED:
            yield EngineEmission(
                outcome=EngineOutcome(
                    state.terminal_finish_reason or FinishReason.ERROR,
                    error=state.terminal_error or "Standard execution failed",
                )
            )
            return
        if state.phase is StandardExecutionPhase.FINALIZE:
            yield await self._finalize(context, state, services, output_schema)
            return

        reviewed = await reviewed_calls(context)
        if reviewed == ():
            yield paused(context)
            return
        while reviewed or state.model_turn < budget.max_steps:
            if services.remaining_seconds(context) <= 0:
                raise asyncio.TimeoutError
            if reviewed:
                context.run.add_message(
                    Message.assistant(
                        None, reviewed, metadata={"moduagent.ephemeral": True}
                    ),
                    persist=False,
                )
                decision = ExecutionDecision(DecisionKind.CALL_TOOLS, reviewed)
                reviewed = None
            else:
                if self.policy.should_stop(context.run) and last_turn is not None:
                    if staged_finalization:
                        yield await self._finalize(
                            context, state, services, output_schema
                        )
                        return
                    yield await self._finish_direct(
                        context,
                        state,
                        services,
                        last_turn,
                        last_assistant_message,
                    )
                    return

                state.phase = StandardExecutionPhase.ACT
                state.model_turn += 1
                context.run.step = state.model_turn
                if state.model_turn == budget.max_steps:
                    # A failed final ACT cannot make progress on replay. A
                    # completed answer or transition to FINALIZE can still resume.
                    safety = context.run.metadata.get("_moduagent_resume_safety")
                    if safety != "manual_required":
                        context.run.metadata["_moduagent_resume_safety"] = (
                            "not_resumable"
                        )
                request = ModelRequest(
                    messages=tuple(context.run.messages),
                    tools=tools,
                    output_schema=(None if staged_finalization else output_schema),
                    options={
                        key: value
                        for key, value in context.config.model_options.items()
                        if key != "tools"
                    },
                )
                request = await services.prepare_model_request(
                    context,
                    request,
                    phase="act",
                    skill_phase="act",
                )
                await self._checkpoint(
                    context,
                    state,
                    services,
                    DurableBoundary.BEFORE_MODEL,
                )

                last_turn = await model_turn(
                    context,
                    services,
                    request,
                    phase="act",
                    internal_event=(
                        EventType.MODEL_DELTA if tools or staged_finalization else None
                    ),
                )
                response = last_turn.response
                calls = tuple(response.tool_calls or response.message.tool_calls)
                assistant_message = Message.assistant(
                    response.message.content,
                    calls,
                    metadata={"moduagent.ephemeral": True},
                )
                last_assistant_message = assistant_message
                context.run.add_message(
                    assistant_message,
                    persist=False,
                )

                decision = await self.policy.decide(context.run, response)
            decision_event = AgentEvent(
                EventType.POLICY_DECISION,
                context.run.run_id,
                {
                    "kind": decision.kind.value,
                    "metadata": dict(decision.metadata),
                },
                visibility=EventVisibility.INTERNAL,
            )
            yield await self._publish(context, services, decision_event)

            if decision.kind is DecisionKind.FINISH:
                if staged_finalization and decision.final_output is None:
                    yield await self._finalize(context, state, services, output_schema)
                    return
                if decision.final_output is not None:
                    await context.result_contract.validate(
                        context.run, decision.final_output
                    )
                    # A policy-owned result need not be reproducible from model text.
                    state.phase = StandardExecutionPhase.DONE
                    context.run.metadata["_moduagent_resume_safety"] = "manual_required"
                    yield EngineEmission(
                        outcome=EngineOutcome(
                            FinishReason.COMPLETED,
                            output=decision.final_output,
                        )
                    )
                    return
                yield await self._finish_direct(
                    context, state, services, last_turn, assistant_message
                )
                return

            if decision.kind is DecisionKind.FAIL:
                state.phase = StandardExecutionPhase.FAILED
                state.terminal_finish_reason = FinishReason.ERROR
                state.terminal_error = (
                    decision.error_message or "decision policy failed the run"
                )
                yield EngineEmission(
                    outcome=EngineOutcome(
                        state.terminal_finish_reason,
                        error=state.terminal_error,
                    )
                )
                return

            if decision.kind is DecisionKind.CONTINUE:
                instruction = decision.metadata.get("instruction")
                if instruction:
                    context.run.add_message(
                        Message.system(str(instruction)),
                        persist=False,
                    )
                if (
                    state.model_turn < budget.max_steps
                    and not context.run.policy_state.get("_moduagent_repeat_read")
                    and not context.run.policy_state.get("_moduagent_tool_intent")
                ):
                    context.run.metadata["_moduagent_resume_safety"] = "resumable"
                await self._checkpoint(
                    context,
                    state,
                    services,
                    DurableBoundary.AFTER_TOOL_OUTCOME,
                )
                continue

            if decision.kind is not DecisionKind.CALL_TOOLS:
                raise RuntimeError(
                    "Standard Engine received a Plan-only decision: "
                    f"{decision.kind.value}"
                )

            calls = tuple(decision.tool_calls)
            exempt_tools = {
                schema.name for schema in tools if not schema.counts_toward_tool_limit
            }
            counted_calls = sum(call.name not in exempt_tools for call in calls)
            if state.tool_call_count + counted_calls > budget.max_tool_calls:
                context.run.count_tools("tool_requests", len(calls))
                context.run.count_tools("tool_rejected", len(calls))
                for call in calls:
                    rejected = ToolResult.failed(
                        call_id=call.id,
                        tool_name=call.name,
                        error=ToolError(
                            ToolErrorType.EXECUTION_ERROR,
                            "tool call limit exceeded",
                            reason="tool_call_limit_exceeded",
                        ),
                    )
                    await services.record_tool_result(context, call, rejected)
                    context.run.add_message(
                        Message.tool(
                            self._safe_failure_content(
                                error_type=ToolErrorType.EXECUTION_ERROR,
                                reason="tool_call_limit_exceeded",
                            ),
                            call_id=call.id,
                            name=call.name,
                            metadata={"moduagent.ephemeral": True},
                        ),
                        persist=False,
                    )
                state.phase = StandardExecutionPhase.FAILED
                state.terminal_finish_reason = FinishReason.MAX_TOOL_CALLS
                state.terminal_error = "tool call limit exceeded"
                yield EngineEmission(
                    outcome=EngineOutcome(
                        state.terminal_finish_reason,
                        error=state.terminal_error,
                    )
                )
                return

            if await request_approval(
                context,
                calls,
                services,
                turns=2 if staged_finalization else 1,
                last_step=state.model_turn >= budget.max_steps,
            ):
                yield paused(context)
                return
            state.tool_call_count += counted_calls
            context.run.tool_call_count = state.tool_call_count
            try:
                outcome = await services.execute_tool_batch(
                    context,
                    calls,
                    allowed_tools=None,
                    repair_constraint=None,
                )
            except (
                asyncio.CancelledError,
                ApprovalError,
                UncertainToolOutcome,
                ResultRejectedError,
                ValidatorExecutionError,
            ):
                raise
            except Exception as exc:
                error_message = (
                    "tool execution timed out"
                    if isinstance(exc, asyncio.TimeoutError)
                    else str(exc)
                    if isinstance(exc, ModuAgentError)
                    else "tool execution failed"
                )
                error_type = (
                    ToolErrorType.TIMEOUT
                    if isinstance(exc, asyncio.TimeoutError)
                    else ToolErrorType.EXECUTION_ERROR
                )
                for call in calls:
                    rejected = ToolResult.failed(
                        call_id=call.id,
                        tool_name=call.name,
                        error=ToolError(error_type, error_message),
                    )
                    context.run.add_message(
                        Message.tool(
                            self._safe_failure_content(
                                error_type=error_type,
                                reason=error_type.value,
                                message=error_message,
                            ),
                            call_id=call.id,
                            name=call.name,
                            metadata={"moduagent.ephemeral": True},
                        ),
                        persist=False,
                    )
                await self._checkpoint(
                    context,
                    state,
                    services,
                    DurableBoundary.AFTER_TOOL_OUTCOME,
                )
                raise
            # Tool transcripts are ephemeral. A clean retry can repeat reads,
            # whereas a checkpoint cannot recover their original contents.
            if (
                not context.run.policy_state.get("_moduagent_tool_intent")
                and context.run.metadata.get("_moduagent_resume_safety")
                == "manual_required"
            ):
                context.run.metadata["_moduagent_resume_safety"] = "not_resumable"
                context.run.policy_state["_moduagent_repeat_read"] = True
            safe_views = {
                view.call_id: view for view in outcome.sanitized_failure_views
            }
            for call, result in zip(outcome.calls, outcome.results):
                view = safe_views.get(result.call_id)
                context.run.add_message(
                    Message.tool(
                        (
                            result.model_content()
                            if result.success
                            else self._safe_failure_content(view=view)
                        ),
                        call_id=call.id,
                        name=call.name,
                        metadata={"moduagent.ephemeral": True},
                    ),
                    persist=False,
                )

            await self._checkpoint(
                context,
                state,
                services,
                DurableBoundary.AFTER_TOOL_OUTCOME,
            )
            await self.policy.observe(
                context.run,
                self._policy_result_projection(outcome),
            )

        state.phase = StandardExecutionPhase.FAILED
        state.terminal_finish_reason = FinishReason.MAX_STEPS
        state.terminal_error = "model step limit exceeded"
        yield EngineEmission(
            outcome=EngineOutcome(
                state.terminal_finish_reason,
                error=state.terminal_error,
            )
        )

    @staticmethod
    def _promote_public_response(
        context: RunContext,
        message: Message,
        content: str | None,
    ) -> None:
        metadata = dict(message.metadata)
        metadata.pop("moduagent.ephemeral", None)
        public_message = replace(message, content=content, metadata=metadata)
        for index in range(len(context.messages) - 1, -1, -1):
            if context.messages[index] is message:
                context.messages[index] = public_message
                context.new_messages.append(public_message)
                return
        raise RuntimeError("Standard response disappeared before publication")

    async def _finish_direct(
        self,
        context: EngineContext,
        state: StandardEngineState,
        services: ExecutionServices,
        turn: ModelTurn,
        message: Message | None,
    ) -> EngineEmission:
        # Both FINISH and should_stop come here. A failed decode must leave
        # the draft ephemeral, even when interruption cleanup saves the input.
        response = turn.response
        output = services.decode_output(context, response)
        try:
            await context.result_contract.validate(context.run, output)
        except ResultRejectedError as exc:
            if message is not None and context.run.messages[-1] is message:
                context.run.messages.pop()
            if not context.result_contract.regenerate(context.run, exc):
                raise
            return await self._finalize(
                context,
                state,
                services,
                services.output_schema(context),
                feedback=regeneration_feedback(exc),
            )
        if context.structured_output or context.public_encoder is not None:
            response = public_response(response, output, context.public_encoder)
        content = response.message.content
        has_calls = bool(response.tool_calls or response.message.tool_calls)
        if message is not None and not has_calls:
            self._promote_public_response(context.run, message, content)
        state.phase = StandardExecutionPhase.DONE
        state.finalization_response = content
        record_answer(context, response)
        # The DONE snapshot contains the exact pending conversation batch.
        # Replay can append_once with the original key without another turn.
        await self._checkpoint(
            context, state, services, DurableBoundary.FINALIZATION_RESPONSE
        )
        if turn.buffered_deltas and content and not has_calls:
            for delta in validated_deltas(content, turn.buffered_deltas):
                await services.defer_event(
                    context,
                    AgentEvent(
                        EventType.MODEL_DELTA,
                        context.run.run_id,
                        {"phase": "act", "step": context.run.step, "delta": delta},
                        visibility=EventVisibility.PUBLIC,
                    ),
                )
        return EngineEmission(
            outcome=EngineOutcome(FinishReason.COMPLETED, output=output)
        )

    @staticmethod
    def _safe_failure_content(
        *,
        view: Any | None = None,
        error_type: ToolErrorType = ToolErrorType.EXECUTION_ERROR,
        reason: str = "execution_error",
        message: str | None = None,
    ) -> str:
        error: dict[str, Any]
        if view is None:
            error = {
                "type": error_type.value,
                "reason": reason,
                "retryable": False,
            }
            if message is not None:
                error["message"] = message
        else:
            error = {
                key: value
                for key, value in view.to_dict().items()
                if key
                in {
                    "type",
                    "reason",
                    "recovery",
                    "retryable",
                    "message",
                }
            }
        return json.dumps(
            {"success": False, "error": error},
            ensure_ascii=False,
            separators=(",", ":"),
        )

    @staticmethod
    def _policy_result_projection(
        outcome: Any,
    ) -> tuple[ToolResult, ...]:
        safe_views = {view.call_id: view for view in outcome.sanitized_failure_views}
        projected: list[ToolResult] = []
        for result in outcome.results:
            if result.success:
                projected.append(result)
                continue
            view = safe_views.get(result.call_id)
            if view is None:
                error = ToolError(
                    ToolErrorType.EXECUTION_ERROR,
                    "tool execution failed",
                    reason="execution_error",
                )
            else:
                error = ToolError(
                    view.error_type,
                    view.message or "tool execution failed",
                    retryable=view.retryable,
                    reason=view.reason,
                    recovery=view.recovery,
                )
            projected.append(
                ToolResult.failed(
                    call_id=result.call_id,
                    tool_name=result.tool_name,
                    error=error,
                    attempts=result.attempts,
                    duration_seconds=result.duration_seconds,
                    repair_safe=result.repair_safe,
                )
            )
        return tuple(projected)

    async def _finalize(
        self,
        context: EngineContext,
        state: StandardEngineState,
        services: ExecutionServices,
        output_schema: Mapping[str, Any] | None,
        *,
        feedback: str = "",
    ) -> EngineEmission:
        state.phase = StandardExecutionPhase.FINALIZE
        if context.run.metadata.get(
            "_moduagent_resume_safety"
        ) == "not_resumable" and not context.run.policy_state.get(
            "_moduagent_repeat_read"
        ):
            context.run.metadata["_moduagent_resume_safety"] = "resumable"

        async def prepare(feedback: str) -> ModelRequest:
            request = ModelRequest(
                messages=(
                    *context.run.messages,
                    Message.user(_FINALIZATION_PROMPT + feedback),
                ),
                tools=(),
                output_schema=output_schema,
                options={
                    key: value
                    for key, value in context.config.model_options.items()
                    if key not in {"tools", "tool_choice", "parallel_tool_calls"}
                },
            )
            return await services.prepare_model_request(
                context,
                request,
                phase="finalize",
                skill_phase="finalize",
            )

        async def save(boundary: DurableBoundary, answer: FinalAnswer) -> None:
            if boundary is DurableBoundary.FINALIZATION_STARTED:
                state.finalization_count += 1
            if answer.content is not None:
                state.finalization_response = answer.content
            state.finalization_persisted = answer.persisted
            state.finalization_emitted = answer.emitted
            if answer.emitted:
                state.phase = StandardExecutionPhase.DONE
            await self._checkpoint(context, state, services, boundary)

        output = await finalize_staged(
            context,
            services,
            previous=FinalAnswer(
                state.finalization_response,
                state.finalization_persisted,
                state.finalization_emitted,
            ),
            prepare=prepare,
            save=save,
            feedback=feedback,
        )
        return EngineEmission(
            outcome=EngineOutcome(FinishReason.COMPLETED, output=output)
        )


__all__ = [
    "StandardEngineState",
    "StandardExecutionEngine",
    "StandardExecutionPhase",
    "StandardPolicyAdapter",
    "StandardStateCodec",
]
