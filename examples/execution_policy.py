"""Run with python -m examples.execution_policy. No model endpoint is needed."""

import asyncio

from moduagent import (
    Agent,
    ExecutionPolicy,
    Message,
    ModelCapabilities,
    ModelResponse,
    ResultValidator,
    ValidationResult,
)


class OfflineModel:
    capabilities = ModelCapabilities(streaming=False)

    def __init__(self):
        self.answers = iter(("order shipped", "order pending"))

    async def complete(self, request):
        return ModelResponse(Message.assistant(next(self.answers)))


def build_agent(confirmed_status: str) -> Agent:
    # The caller supplies a value from its own order system for this request.
    def check_status(answer, context):
        if answer == f"order {confirmed_status}":
            return True
        return ValidationResult(
            passed=False,
            code="status_mismatch",
            action="regenerate",
            message="Use the confirmed status in the input.",
        )

    def check_request(request, context):
        if request.tools:
            return ValidationResult(False, "unexpected_tools", "review")
        return True

    return Agent.create(
        instructions="Respond with 'order' followed by the confirmed status.",
        model=OfflineModel(),
        execution_policy=ExecutionPolicy(
            name="order_status",
            version="1",
            before_model=check_request,
            max_regenerations=1,
        ),
        validators=[ResultValidator("status", "1", check_status)],
    )


if __name__ == "__main__":
    status = "pending"
    print(asyncio.run(build_agent(status).ask(f"Confirmed status is {status}.")))
