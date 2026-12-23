# ModuAgent Core API

이 문서는 0.20에서 Agent를 만들고 실행하는 데 필요한 최소 API를 설명합니다. `Agent.create()`는 기존 구성 요소를 대신하는 별도 런타임이 아니라 일반적인 조립 코드를 줄이는 얇은 facade입니다. custom Engine, 저수준 Tool 복구, 저장 schema는 [Advanced API](advanced-api.md), 배포 설정은 [Operations](operations.md)를 참고하세요.

## 설치

```bash
python -m pip install moduagent==0.20.2
```

Python 3.10 이상이 필요합니다. Redis adapter를 사용하면 `redis` 패키지도 설치합니다.

## Quick API

사용자는 모델, 지침, Tool과 출력 계약을 정의하고 프레임워크는 `AgentConfig`, 실행 Profile과 output codec을 조립합니다.

```python
import asyncio

from moduagent import Agent, VLLMClient, tool


@tool(idempotent=True)
def add(a: int, b: int) -> int:
    """두 정수를 더한다."""
    return a + b


async def main() -> None:
    async with VLLMClient.from_env(
        default_options={"temperature": 0, "max_tokens": 256},
    ) as model:
        agent = Agent.create(
            model=model,
            name="calculator",
            instructions="계산에는 add Tool을 사용해 간결하게 답한다.",
            tools=[add],
        )
        answer = await agent.ask("12와 30을 더해줘", session_id="demo")
        print(answer)


asyncio.run(main())
```

`VLLMClient.from_env()`는 `VLLM_MODEL`을 필수로 읽고 `VLLM_BASE_URL`, `VLLM_API_KEY`, `VLLM_TIMEOUT`을 선택적으로 읽습니다. endpoint를 코드나 다른 설정 시스템에서 가져오려면 기존 생성자를 사용합니다. 내장 HTTP client는 `async with` 또는 `aclose()`로 종료합니다.

`tool`은 `function_tool`의 짧은 별칭이며 동작과 안전 기본값이 같습니다. `idempotent`, `repair_safe`, timeout과 오류 분류를 함수 이름이나 구현에서 추론하지 않으므로 필요한 항목은 사용자가 명시해야 합니다.

### 설정 재사용과 확장 코드 검사

지침, 제한, 재시도와 모델 옵션을 여러 곳에서 재사용하면 `AgentConfig`를
한 번 만들고 `Agent.from_config(config, model=model, tools=[...])`에 전달하세요.
모델과 도구, 실행 방식, 출력 타입은 `create()`와 같은 방식으로 지정합니다.
`AgentConfig`의 제한은 명시적인 값으로 처리하므로 프로필의 기본 제한보다
우선합니다. 같은 설정을 두 번 넘기면 오류가 납니다. 간단한 실행에는
`Agent.create()`, 엔진 인스턴스 직접 주입에는 `Agent(...)`를 사용하세요.

저장소와 이벤트 수집기를 여러 에이전트에서 재사용할 때는 필요한 설정만 묶을 수 있습니다.
아래 예제의 저장소와 수집기는 애플리케이션이 생성하고 종료합니다. 복제하지 않으므로
공유할 수 있는 세션과 접근 권한을 먼저 확인하세요.

```python
from moduagent import Agent, AgentConfig
from moduagent.options import ObservabilityConfig, PersistenceConfig

agent = Agent.from_config(
    AgentConfig("support", "문의에 답하세요."),
    model=model,
    persistence=PersistenceConfig(checkpoint_store=checkpoints),
    observability=ObservabilityConfig(event_sink=events),
)
```

묶음을 지정하면 그 묶음의 기본값에 해당하는 개별 인수도 중복 지정할 수 없습니다.
단순 실행에는 기존처럼 `Agent.create`를 사용해도 됩니다.

[실행 예제](../examples/extension_checks.py)는 `python -m examples.extension_checks`로
확인할 수 있습니다. 검사 함수는 `moduagent.testing`에서 가져옵니다.

| 검사 | 기본 동작 | 선택할 수 있는 추가 확인 |
| --- | --- | --- |
| `await verify_model(model)` | 채팅 선언과 메서드 확인 | `check_streaming`, `check_tool_calling`, `check_structured_output`으로 기능 선택 |
| `verify_tool(tool)` | 스키마 직렬화와 메서드 확인 | `sample={...}`로 입력 검증기만 실행 |
| `verify_engine(engine, sample_state=state)` | 엔진 식별자와 상태의 JSON 왕복 확인 | 엔진 실행과 이전 버전 이관은 별도 테스트 필요 |
| `await verify_store(store, kind="checkpoint")` | 스냅샷 메서드 확인 | `kind="conversation"`이면 대화 저장소 검사 |

일반 대화 저장소는 지원 선언을 생략해도 호출 가능한 `append_once`가 있으면 사용합니다.
`supports_idempotent_append=False`이면 사용하지 않습니다. 운영용 어댑터는
`verify_store(store, kind="conversation", require_idempotent_append=True)`로
명시적 지원 선언과 메서드를 모두 확인하세요. 실제 중복 방지 동작을 확인할 때는
빈 테스트 저장소에서만 `exercise=True`를 함께 지정하세요.

기본값으로 모델 요청과 저장소 쓰기를 생략합니다. `live=True`는 채팅과
선택한 지원 기능마다 합성 입력을 한 번씩 모델에 보내므로 비용이 들 수 있습니다.
도구 호출 응답은 검사만 합니다. 저장소의 `exercise=True`는 임의 키를 만들고
읽기, 쓰기, 삭제를 확인합니다. 용량 제한에 따른 기존 데이터 제거, 정리 중
실패 가능성이 있으므로 폐기할 수 있는 테스트 저장소에서만 사용하세요.

`report.ok`는 수행한 검사 중 실패가 없다는 뜻입니다. `report.skipped`도
확인하세요. CI에서 생략도 허용하지 않으려면
`report.assert_passed(require_all=True)`를 사용합니다. 결과에는 검사 이름만
남습니다. 업무 답변의 정확성, 데이터의 영속성, 장애 시 중복 방지는 이 검사로
판단할 수 없습니다.

### 일괄 실행과 텍스트 스트리밍

독립적인 입력을 한 번에 처리하려면 `run_many()`를 사용하세요.
[오프라인 예제](../examples/batch_and_stream.py)는 모델 서버 없이 실행됩니다.

```python
results = await agent.run_many(
    ["주문 A 조회", "주문 B 조회"],
    max_concurrency=2,
    session_ids=["order-a", "order-b"],
)
for result in results:
    if result.approval_id:
        print(result.run_id, result.approval_id)
    elif result.error_summary:
        print(result.explain(), result.recovery_action)
    else:
        print(result.unwrap())
```

- 입력은 문자열 목록이나 튜플입니다. 실행 전에 전체 입력을 확인합니다.
  결과는 입력 순서대로 반환하며 개별 요청이 실패해도 다른 결과를 받을 수 있습니다.
- 세션 ID를 생략하면 입력마다 새 세션을 만들고 `result.session_id`에 담습니다.
  여러 요청이 같은 대화를 이어 가야 한다면 같은 세션에서 `run()`을 순서대로 호출하세요.
- `max_concurrency`의 기본값은 4입니다. 동시에 진행할 실행 수를 제한하며
  모델 호출 횟수와 비용 한도는 각 실행에 적용됩니다. 호출 취소 시 작업을 정리하지만
  외부 서비스가 이미 처리한 변경은 취소되지 않습니다.
- 같은 모델 클라이언트와 도구를 사용하므로 동시 실행을 지원하는지 확인하세요.
  순차 처리가 필요하면 `max_concurrency=1`로 설정합니다.

공개 답변만 필요할 때는 다음처럼 문자열을 받습니다.

```python
async for chunk in agent.stream_text("처리 결과를 알려 주세요."):
    print(chunk, end="", flush=True)
```

`stream_visibility="all"`이어도 내부 단계와 초안을 제외합니다. 검증 완료 전까지
표시가 지연될 수 있습니다. 스트리밍을 지원하지 않는 모델은 승인된 응답을 한 번에
반환합니다. 구조화 출력은 공개 JSON 문자열로 전달합니다. 객체가 필요하면
`ask()`를 사용하세요. 실패하거나 승인 대기 상태가 되면 `AgentRunError`가 발생합니다.
`recovery_action`, `approval_id`, `validation_action`, `validation_code`를 확인하거나
`stream()`으로 종료 이벤트를 직접 처리하세요.

### 스키마 재사용

기본 Pydantic 출력과 Plan 단계 결과의 스키마를 재사용하고 모델 요청마다 복사합니다.
모델을 다시 빌드하면 다음 호출에서 스키마를 새로 생성합니다. 호출마다 바뀌는 출력
계약은 사용자 정의 코덱으로 제공하세요. 답변과 도구 실행 결과는 이 캐시에 저장하지 않습니다.
[반복 실행 벤치마크](../benchmarks/structured_output.py)는 외부 모델 호출 시간을 제외합니다.

### 조립 규칙

`Agent.create()`의 입력은 다음 기존 객체로 결정적으로 변환됩니다.

| Quick API 입력 | 해석 |
|---|---|
| `name`, `instructions`, `limits`, `retry` | 하나의 `AgentConfig` |
| `execution="standard"` | `StandardExecutionProfile()` |
| `execution="plan"` | 같은 모델과 `limits.max_steps`를 사용하는 `PlanExecutionProfile(LLMPlanGenerator(...))` |
| `execution=profile` | 사용자가 만든 `StandardExecutionProfile` 또는 `PlanExecutionProfile`을 그대로 사용 |
| `output=None` | 기본 `TextOutputCodec` |
| `output=SomePydanticModel` | `PydanticOutputCodec(SomePydanticModel)` |
| `output=codec` | 사용자가 만든 `OutputCodec`을 그대로 사용 |
| `memory=policy` | `ConversationMemoryPolicy`로 전달 |
| `conversation_store=store` | 대화 저장소로 전달 |
| `checkpoint_store=store` | 중단 및 재개용 체크포인트 저장소로 전달 |
| `execution_policy` | 모델 및 도구 검사와 승인 대기 정책 |
| `event_sink=sink`, `diagnostic_sink=sink` | 실행 이벤트와 실패 진단 sink로 전달 |
| `diagnostic_timeout_seconds`, `diagnostic_max_pending_deliveries` | 진단 sink 전달의 시간과 대기열 상한 설정 |
| `tool_authorizer=authorizer` | 모든 Tool 실행 전 애플리케이션 인가를 적용 |
| `skill_registry`, `skill_selector`, `skill_limits` | 선택적 Skill 실행 경계를 구성 |
| `model_options`, `metadata`, `finalization_mode`, `stream_visibility` | 기존 `AgentConfig` 필드로 전달 |
| `tool_trace_mode="off"|"summary"|"arguments"` | 결과에 포함할 Tool trace 수준을 선택 |

Plan Quick API는 `max_steps`를 `RunLimits`에 한 번만 지정하면 Planner와 Engine에 같은 값이 적용됩니다. 별도 planning model, custom `PlanGenerator`, custom 정책 또는 custom Engine이 필요하면 아래의 명시적 생성자를 사용합니다.

### 고급 확장 경로

Quick API는 모든 constructor 인자를 숨겨 전달하는 `**kwargs` 통로를 제공하지 않습니다. 지원하지 않는 custom 실행 의미가 필요하면 기존 `Agent(config=..., model=..., ...)`에서 관련 객체를 명시적으로 조립합니다. 프레임워크는 사용자의 지침, Tool 설명, 데이터 의미와 출력 모델 내용을 대신 생성하지 않습니다.

### `ask()`와 `run()`

`ask()`는 성공한 decoded output을 바로 반환하고 실패하면 안전한 `AgentRunError`를 발생시킵니다.

```python
from moduagent import AgentRunError

try:
    answer = await agent.ask("12와 30을 더해줘")
except AgentRunError as exc:
    print(exc.finish_reason, exc.code, exc.run_id)
```

usage, 메시지와 metadata가 필요한 운영 코드는 `run()`을 사용합니다.

```python
result = await agent.run("12와 30을 더해줘")
print(result.explain())
result.raise_for_error()
answer = result.unwrap()
print(result.usage.total_tokens)
print(dict(result.run_usage))
for trace in result.tool_trace:
    print(dict(trace))
```

`run_usage`에는 Coordinator가 관찰한 `model_turns`, `tool_calls`, `duration_seconds`가 성공과 실패 모두에 포함됩니다. `error_summary`, `tool_trace`, `run_usage` 편의 속성은 임의 metadata를 제외한 immutable projection입니다. 실패한 실행은 `dict(result.error_summary)`로 정제된 분류를 확인할 수 있습니다. `tool_trace_mode="arguments"`는 비밀정보로 알려진 키를 마스킹하지만 일반 비즈니스 입력은 노출할 수 있으므로 접근 통제된 환경에서만 사용합니다.

provider가 `timeout`, `length`, `max_tokens`로 부분 응답을 끝내면
`error_summary`의 code는 `model_output_incomplete`이고
`provider_finish_reason`에는 해당 allowlist 값만 포함됩니다. 응답 본문이나
provider metadata는 공개 오류에 포함되지 않습니다.

`raise_for_error()`는 `FinishReason.COMPLETED`가 아니거나 error가 있으면 예외를 발생시키고, `unwrap()`은 같은 검사를 한 뒤 output을 반환합니다. `AgentRunError`와 `explain()`은 allowlist된 요약만 유지하며 원본 프롬프트, 모델 출력, Tool 인자나 임의 metadata를 복제하지 않습니다. 전체 진단은 원래 `AgentResult`와 접근 통제된 sink에서 확인합니다.

0.5에는 `FinishReason.MAX_MODEL_TURNS` (`"max_model_turns"`)와 `FinishReason.NO_PROGRESS` (`"no_progress"`)가 추가됩니다. 둘 다 `RUN_FAILED`이며 각각 전체 provider 시도 예산 소진과 동일 상태·동일 의미 응답의 반복 차단을 뜻합니다.

## 명시적 Standard Agent

`Agent`, `AgentConfig`, 모델만 있으면 Standard Agent를 만들 수 있습니다. Tool은 타입 힌트로 입력 schema를 만들고 docstring을 모델 설명으로 사용합니다.

```python
import asyncio

from moduagent import (
    Agent,
    AgentConfig,
    StandardExecutionProfile,
    VLLMClient,
    function_tool,
)


@function_tool(idempotent=True)
def add(a: int, b: int) -> int:
    """두 정수를 더한다."""
    return a + b


async def main() -> None:
    async with VLLMClient(
        base_url="http://localhost:8000/v1",
        model="company-model",
        api_key="token",
    ) as model:
        agent = Agent(
            config=AgentConfig(
                name="calculator",
                instructions="필요할 때 계산 Tool을 사용해 간결하게 답한다.",
            ),
            model=model,
            tools=[add],
            execution_profile=StandardExecutionProfile(),
        )

        result = await agent.run("12와 30을 더해줘", session_id="demo")
        result.raise_for_error()
        print(result.output)


asyncio.run(main())
```

`execution_profile`을 생략해도 Standard가 기본값입니다. Standard의 일반 호출 수와 최종화 규칙은 0.3.2 동작을 유지합니다.
`pd.read_sql`처럼 blocking I/O를 수행하는 동기 Tool은 운영 환경에서
`SyncToolScheduler`를 공유하도록 설정하세요. 자세한 구성은
[Operations](operations.md)를 참고합니다.

## Plan-and-Execute Agent

여러 단계가 필요하고 각 결과를 검증·커밋해야 하는 작업은 `PlanExecutionProfile`을 사용합니다.

일반적인 구성은 Quick API로 시작할 수 있습니다.

```python
from moduagent import Agent, RunLimits

planning_agent = Agent.create(
    name="research-agent",
    instructions="검증된 단계 결과만 사용해 답한다.",
    model=model,
    tools=[add],
    execution="plan",
    limits=RunLimits(
        max_steps=4,
        max_step_attempts=2,
        max_replans=1,
        max_tool_calls=8,
        timeout_seconds=120,
    ),
)
```

별도 Planner나 상세 복구 설정이 필요하면 같은 구성을 명시적으로 확장합니다.

```python
from moduagent import (
    Agent,
    AgentConfig,
    LLMPlanGenerator,
    PlanExecutionProfile,
    RunLimits,
)

planning_agent = Agent(
    config=AgentConfig(
        name="research-agent",
        instructions="검증된 단계 결과만 사용해 답한다.",
        limits=RunLimits(
            max_steps=4,
            max_step_attempts=2,
            max_replans=1,
            max_tool_calls=8,
            timeout_seconds=120,
        ),
    ),
    model=model,
    tools=[add],
    execution_profile=PlanExecutionProfile(
        plan_generator=LLMPlanGenerator(model=model, max_steps=4),
        revise_on_tool_failure=True,
    ),
)
```

strict Plan의 기본 흐름은 다음과 같습니다.

```text
PLAN → ACT_TOOL → STEP_RESULT → STEP_VALIDATE/COMMIT → VERIFY → FINALIZE
```

`max_steps`는 계획 단계 수, `max_step_attempts`는 단계 검증 재시도, `max_replans`는 미완료 계획 수정, `max_tool_calls`는 전체 Tool 호출 예산입니다. `max_model_turns`는 retry를 포함해 공통 `ModelGateway`를 통과하는 실제 provider 시도 예산이고 `no_progress_model_turn_threshold`는 동일한 의미 상태와 응답의 연속 반복 한도입니다. 모든 모델·Tool·저장소 작업은 하나의 `timeout_seconds` deadline을 공유합니다. 자세한 의미와 custom 구성 요소의 gateway 계약은 [Operations](operations.md)를 참고하세요.

기존 `decision_policy=PlanAndExecutePolicy(...)`도 지원됩니다. 새 코드에는 실행 방식을 더 명시적으로 보여 주는 `execution_profile`을 권장합니다.

## 구성 확인

`Agent.inspect()`는 조립이 끝난 불변 `AgentSpec`을 반환하며 외부 I/O를 수행하지 않습니다.

```python
spec = planning_agent.inspect()

print(spec.execution_profile.kind)       # plan
print(spec.execution_profile.engine_id)  # plan
print(spec.agent_fingerprint)
print(spec.to_dict(include_instructions=False))
```

inspect 결과에는 다음 정보가 들어갑니다.

- 적용된 `RunLimits`와 retry 설정
- 모델 adapter와 capability
- 선택된 실행 Profile과 Engine state version
- Tool schema fingerprint와 `ToolSafetyProfile`
- 출력, 대화·체크포인트, stream, Skill 정책
- 기존 API에서 변환된 경우 compatibility metadata

API key, password, token처럼 민감한 이름의 모델 옵션은 정제됩니다. `include_instructions=False`를 사용하면 system instruction도 숨길 수 있습니다.

## 구조화 출력

`PydanticOutputCodec`을 사용하면 성공한 `result.output`이 Pydantic 객체가 됩니다.

Quick API에서는 Pydantic 모델 클래스를 직접 전달합니다.

```python
from pydantic import BaseModel, Field

class Answer(BaseModel):
    answer: str
    confidence: float = Field(ge=0, le=1)


agent = Agent.create(
    name="structured",
    instructions="요청된 출력 형식을 지킨다.",
    model=model,
    tools=[add],
    output=Answer,
)
```

명시적 구성에서는 codec을 직접 전달합니다.

```python
from moduagent import PydanticOutputCodec

agent = Agent(
    config=AgentConfig(
        name="structured",
        instructions="요청된 출력 형식을 지킨다.",
    ),
    model=model,
    tools=[add],
    output_codec=PydanticOutputCodec(model=Answer),
)
```

Tool 선택 요청에는 Tool schema만, 최종화 요청에는 출력 schema만 전달합니다. vLLM에서 Tool Calling과 구조화 출력 schema가 같은 요청에서 충돌하지 않도록 두 경계를 분리합니다.

## 업무 결과 검증

출력 형식이 맞아도 실제 조회 건수와 답변이 다를 수 있습니다.
Standard와 Plan에서 `requirements`로 필수 도구를 지정하고 `validators`로
답변을 업무 기록과 대조할 수 있습니다. 두 설정 모두 선택 사항입니다.

다음 예제에서는 애플리케이션이 한 요청에 대해 확정한 재고를 사용합니다.
`model`은 앞에서 만든 모델 클라이언트입니다.

```python
from pydantic import BaseModel
from moduagent import Agent, ResultValidator, ToolCalledExactlyOnce, tool


class Inventory(BaseModel):
    count: int


def inventory_agent(model, confirmed_count: int):
    @tool(idempotent=True, side_effect_level="read")
    async def read_inventory() -> int:
        """Read the confirmed stock for this item."""
        return confirmed_count

    def matches_inventory(answer, context):
        return answer.count == confirmed_count

    return Agent.create(
        model=model,
        instructions="read_inventory를 한 번 호출하고 조회한 수량을 반환하세요.",
        tools=[read_inventory],
        output=Inventory,
        requirements=[ToolCalledExactlyOnce("read_inventory")],
        validators=[ResultValidator("inventory", "1", matches_inventory)],
    )
```

- `ToolCalledExactlyOnce`는 실행 하나에서 해당 도구의 논리적 호출이 한 번이고
  성공했는지 확인합니다. 같은 묶음의 중복 요청은 실행 전에 거절하고, 다음 묶음의
  중복 호출도 차단합니다. 도구 내부의 재시도나 외부 쓰기까지 한 번으로 보장하지는 않습니다.
- 검증 함수는 디코딩한 출력의 복사본과 `ResultValidationContext`를 받습니다.
  `run_id`, `session_id`, `input`, 성공한 도구 이름 목록인 `successful_tools`를
  제공합니다. 공개 trace를 꺼도 동작합니다. 실제 조회값은 애플리케이션이 실행별로
  보관한 근거와 비교하세요. 여러 요청이 하나의 전역 변수를 공유하면 안 됩니다.
- 동기 함수와 비동기 함수 모두 등록 순서대로 실행합니다.
  `True` 또는 `ValidationResult(passed=True)`를 반환하면 통과합니다.
  전체 실행 제한 시간을 적용합니다. 동기 함수는 시간 초과 후에도 스레드에서
  계속 실행될 수 있으므로 검증 과정에서 외부 상태를 변경하지 마세요.
- 검증 규칙이나 판단 기준이 바뀌면 `version`을 변경하세요. 함수 본문이나
  클로저 값은 자동 비교하지 않습니다. 식별자와 버전은 공개 설정이므로 비밀값을
  넣지 마세요. 이미 승인된 응답은 같은 구성으로 재개할 때 검증 함수를 다시
  실행하지 않습니다. 외부 근거는 실행별로 고정하고 변경된 근거에는 새 실행을 사용하세요.

| `error_summary["code"]` | 실패 원인 |
| --- | --- |
| `tool_requirement_failed` | 필수 도구 호출 누락, 실패 또는 중복 |
| `result_rejected` | 검증 함수가 `False` 또는 거절 결정을 반환하고 추가 실행이 없거나 한도에 도달함 |
| `validator_error` | 검증 함수에서 예외가 발생하거나 지원하지 않는 결정을 반환함 |

검증에 실패하면 공개 스트림과 대화 기록에 답변을 남기지 않고 `RUN_FAILED`로
종료합니다. 입력과 내부 진단 기록은 남을 수 있습니다. 이미 수행한 도구의 변경은
자동으로 취소되지 않습니다. [복구 지침](operations.md)에 따라 처리하세요.
전체 예시는 [WAF 분석](../examples/triage_waf_logs.py)과
[RAG 인덱스 관리](../examples/14_rag_index_manager/agent.py)에서 확인할 수 있습니다.

## 도구 실행 승인

Standard와 Plan에서 `ExecutionPolicy`의 `approval`에
`ApprovalPolicy(store=reviews, tools=("record_ticket",), ttl_seconds=900)`를
전달하고 `checkpoint_store`를 설정합니다. 도구 목록이 비어 있으면 모든 도구가
대상입니다. 한 묶음에 대상 도구가 하나라도 있으면 전체 묶음을 멈춥니다.
[실행 가능한 예제](../examples/tool_approval.py)를 참고하세요.

1. `agent.run()`이 `FinishReason.WAITING_FOR_APPROVAL`을 반환하면
   `result.approval_id`와 실행 ID를 보관하세요. 공개 스트림의 마지막 이벤트는
   `RUN_PAUSED`입니다. 대기 중에는 도구를 호출하거나 대화에 답변을 추가하지 않습니다.
2. 애플리케이션이 검토자의 권한을 확인하고 `await reviews.get(result.approval_id)`로
   실제 호출 전체를 검토합니다. `await reviews.decide(result.approval_id, approved=True, reviewer=reviewer_id)`로
   승인하거나 `approved=False`로 거절합니다. 검토자 ID는 기록용입니다.
   인증과 권한 확인은 애플리케이션 책임입니다. 모델이 도구로 결정 API에 접근하도록
   노출하지 마세요.
3. 같은 세션과 같은 JSON 형식의 사용자 컨텍스트로 `agent.resume()`을 호출합니다.
   결정 전에는 같은 ID로 대기합니다. 승인 후에는 모델에 호출을 다시 요청하지 않고
   저장된 호출을 사용하며 기존 도구 권한 검사도 적용합니다. 거절이나 만료 시
   실행을 종료합니다. 후속 묶음에는 새 승인이 필요합니다.

`InMemoryApprovalStore`는 단일 프로세스 테스트용입니다. `SQLiteApprovalStore(path)`는
같은 파일을 사용하는 애플리케이션에서 결정과 사용을 원자적으로 처리합니다.
민감한 도구 인수가 원문으로 남을 수 있으므로 저장 위치와 접근 권한, 보관 및 삭제
정책을 설정하고 사용 후 `close()`를 호출하세요. 만료는 자동 삭제를 의미하지 않습니다.
분산 환경에서는 `ApprovalStore` 계약을 구현하는 공유 저장소와 실행권을 관리하는
체크포인트 저장소를 함께 사용하세요. 체크포인트 보존 시간은 검토 시간보다 길어야 합니다.
대기 중에는 세션 잠금을 유지하지 않습니다. 기존 도구의 임시 출력은 체크포인트에
저장되지 않으므로 후속 단계에 필요한 업무 데이터는 애플리케이션에서 관리하세요.

승인 한 건은 한 묶음에 한 번만 사용합니다. 승인 사용 직후 프로세스가 종료되면
도구가 실제로 실행됐는지 외부 시스템에서 확인해야 합니다. `RECONCILE` 응답에는
자동 재시도를 피하세요. 외부 변경에 대한 중복 방지와 도구 내부 재시도 정책은
별도로 설계해야 합니다. 이 기능은 기존 Production 프로필의 쓰기 제한을 해제하지
않습니다. 위임된 자식 실행과 사용자 정의 엔진은 승인 대기를 지원하지 않습니다.

## 실행 정책

`Agent.create(execution_policy=...)`와 `Agent(..., execution_policy=...)`에
`ExecutionPolicy(name="orders", version="1", ...)`를 전달합니다.
업무 데이터와 판정 기준은 애플리케이션이 관리합니다.
[외부 서비스 없이 실행하는 예제](../examples/execution_policy.py)를 참고하세요.

각 함수는 아래 입력의 복사본과 `PolicyContext`를 받습니다.
컨텍스트에는 `run_id`, `session_id`, `stage`, `phase`, `attempt`가 있습니다.
도구 검사는 묶음 단위로 한 번 실행하므로 `attempt`가 1입니다.

| 함수 | 입력 | 검사 시점 |
| --- | --- | --- |
| `before_model` | `ModelRequest` | 공통 모델 호출 경로의 매 시도 전 |
| `after_model` | `ModelResponse` | 완성된 응답을 엔진이 사용하기 전 |
| `before_tools` | 도구 호출 목록 | 묶음을 실행하기 전 |
| `after_tools` | 도구 결과 목록 | 묶음 실행 후 후속 처리 전 |

네 함수는 불리언 또는 `ValidationResult`로 통과, 중단, 수동 검토를 선택합니다.
실패 시 검사를 건너뛰지 않습니다. `ResultValidator`에서는 최종 답변을 다시 만들거나
계획을 수정하도록 요청할 수도 있습니다.

| `ValidationResult.action` | 실행 결과 |
| --- | --- |
| `pass` | 다음 검사로 진행합니다. 모든 검사를 통과하면 결과를 공개합니다. |
| `stop` | 실행을 종료합니다. `False`와 같은 기본 거절 동작입니다. |
| `review` | 실행을 종료하고 `MANUAL_REVIEW`를 반환합니다. 외부 변경 가능성이 있으면 `RECONCILE`이 우선합니다. 승인 대기 상태를 만들지 않습니다. |
| `regenerate` | 모델의 최종 답변만 도구 없이 다시 생성합니다. `max_regenerations`의 기본값은 0이며 실행 전체에 적용합니다. |
| `replan` | Plan의 `allow_replan=True`와 남은 `max_replans` 예산이 필요합니다. 이미 변경 가능성이 있는 도구를 호출했다면 거절합니다. 완료한 단계는 유지합니다. |

추가 작업이 허용되지 않으면 거절로 종료합니다. 모든 시도에는 기존 실행 시간과
모델 호출 한도가 적용됩니다. 거절된 답변은 공개 스트림과 대화 기록에 남지 않습니다.
내부 이벤트와 진단은 신뢰할 수 있는 환경에서만 수집하세요.

`ValidationResult(False, code="status_mismatch", action="regenerate", message="입력의 상태를 확인하세요.")`처럼 사용합니다.
`code`는 오류 요약과 재계획 요청에 전달될 수 있는 공개 식별자입니다.
`message`는 재생성할 때 모델에 보낼 짧은 지침입니다. 두 필드 모두 비밀값을 담지 마세요.
최종 거절 시 `error_summary`의 `validation_action`은 요청한 동작이고
`validation_code`는 제공한 코드입니다. 다음 조치는 `recovery_action`으로 판단하세요.
정책이나 판정 기준을 변경하면 버전을 올리세요. 설정이 달라진 실행은 재개할 수 없습니다.

사용자 정의 엔진은 검사를 적용하려면 `outcome_only = True`를 선언하고
`EngineOutcome` 하나만 반환해야 합니다. 이 모드에서는 엔진의 직접 이벤트 발행,
메시지 저장, 모델 스트리밍, 체크포인트 저장소, 재생성과 재계획을 지원하지 않습니다.
결과를 반환하기 전에 런타임이 성공 출력을 검사합니다. 엔진은 신뢰할 수 있는 코드여야 하며
직접 외부 서비스를 호출하면 공통 경로의 검사가 적용되지 않습니다.

### 구조화된 결과의 저장과 재개

0.8.1부터 기본 Pydantic 코덱은 검증한 객체를 JSON으로 직렬화해 공개하고
저장합니다. 기본값이 포함되고 무시한 추가 필드는 빠집니다. 직렬화 별칭과
입력 별칭을 맞추고 재개가 필요한 필드는 왕복 변환이 가능하도록 선언하세요.
복원 값이 저장한 JSON과 다르면 재개를 거절합니다. 이전 버전의 실행은
업그레이드 전에 종료하세요. 별도 코덱은 자신의 재생 규약을 계속 사용합니다.

## 대화와 스트리밍

같은 `session_id`를 사용하면 `ConversationStore`의 이전 대화가 이어집니다. 개발용 단일 프로세스 저장소는 다음처럼 구성합니다.

```python
from moduagent import (
    InMemoryConversationStore,
    RecentTurnsConversationMemoryPolicy,
)

agent = Agent(
    config=AgentConfig(name="assistant", instructions="간결하게 답한다."),
    model=model,
    conversation_store=InMemoryConversationStore(ttl_seconds=3600),
    conversation_memory_policy=RecentTurnsConversationMemoryPolicy(max_turns=6),
)
```

`Agent.stream()`은 공개 이벤트만 전달합니다. strict Plan의 내부 단계와 진단 이벤트가 필요할 때만 `Agent.stream_all()`을 사용하세요. Memory 정책은 모델에 전달하는 view만 제한하며 저장된 대화 원문을 수정하지 않습니다.
정확한 원격 tokenizer를 반복 호출하면 `CachingTokenCounter`로
`VLLMTokenCounter`를 감싸 bounded TTL/LRU cache를 적용할 수 있습니다.

## 다음 문서

- Tool 안전과 custom 확장: [Advanced API](advanced-api.md)
- timeout, checkpoint, observability: [Operations](operations.md)
- 0.4에서 업그레이드: [0.5 마이그레이션](migration-0.5.md)
- 0.3.2에서 업그레이드: [0.4 마이그레이션](migration-0.4.md)

### 공개 출력과 일괄 실행의 격리

Pydantic 출력은 검증된 객체를 JSON으로 변환합니다. 사용자 정의 코덱은
`encode_public(output) -> str`로 대화 기록과 스트림에 표시할 내용을 정할 수 있습니다.
기본값은 문자열, Pydantic JSON, 첫 항목이 문자열인 튜플의 첫 항목 또는 JSON 값입니다.
별도 변환기가 없는 불투명 객체는 결과 객체로만 반환되며 공개 텍스트는 비어 있습니다.
`run_many`는 항목별로 `user_context`를 깊은 복사하므로 복사 가능한 값만 전달하세요.
검증된 승인 거절과 만료는 대화에 입력을 남기지 않고 실행을 종료합니다.
현재 승인 묶음이 거절, 만료 또는 무효화되어도 앞선 쓰기의 처리 확인이 필요할 수 있습니다.
이 경우 상태 조회와 재개 결과에 모두 `RECONCILE`과 이전 호출 키가 표시됩니다.
입력 오류나 권한 거절로 시도하지 않은 쓰기만 있으면 그 요청 때문에 외부 확인을 요구하지 않습니다.

### 승인 전 검사와 외부 처리 결과 확인

기본 실행기는 승인 요청 전에 입력값의 형을 변환하고 기본값을 확정합니다.
JSON으로 저장하고 다시 검증할 때 값이 달라지는 입력은 승인을 요청하지 않습니다.
도구 입력 검증기와 권한 검사, `before_tools`는 여러 번 실행될 수 있으므로 부수 효과 없이 작성하세요.
승인 후에도 실행 시점의 인수와 권한을 검사합니다. 도구 묶음 전체에 대한 외부 트랜잭션은 제공하지 않습니다.

승인 대상 또는 `side_effect_level="write"` 도구를 호출할 때 남은 모델 호출 예산이
최소 후속 처리에 부족하면 중단합니다. Standard는 후속 응답 한 번, 별도 최종화가 필요하면
두 번, Plan은 미완료 단계당 한 번과 최종화 한 번을 요구합니다. 이후 모델 실패나 추가 호출까지
예측할 수는 없습니다.

### 응답이 유실된 쓰기 도구

기본 실행기에서 `side_effect_level="write"`로 선언한 도구가 호출을 시작한 뒤 최종 실패하면
Standard와 Plan 모두 후속 실행을 멈춥니다. `tool_outcome_unknown`과 `RECONCILE`을 확인하세요.
도구가 실패해도 외부 변경은 이미 끝났을 수 있습니다. 이때 모델에 다음 요청이나 재계획을 맡기지 않습니다.
명시적으로 안전하다고 설정한 동일 호출의 내부 재시도에는 기존 규칙과 같은 호출 키를 사용합니다.

이 보호가 적용되는 도구가 있으면 해당 묶음은 병렬 설정과 무관하게 순서대로 실행합니다.
실패 후 시작하지 않은 호출은 거절로 집계합니다. 묶음이 반환되기 전에 프로세스가 중단되면
실행 후보 전체를 확인해야 합니다. 입력 검증 단계의 거절은 실행을 시작한 실패와 구분합니다.
읽기 전용 및 미분류 도구의 기존 동작은 유지됩니다. 사용자 정의 실행기는 이 정책을 직접 구현해야 합니다.
호스트가 불확실한 결과를 별도로 처리하는 경우에만 쓰기 도구에
`uncertain_outcome="continue"`를 지정해 이전처럼 진행하세요. 정책 변경 시 기존 승인과의 호환성을 다시 검사합니다.

쓰기 도구는 `context.idempotency_key`를 외부 API나 업무 기록에 연결하세요.
여러 실행에 걸친 동일 업무는 인증된 애플리케이션이 부여한 고정 ID를 사용해
`context.operation_key("shop-A:create", order_id)`로 구분할 수 있습니다.
신뢰된 테넌트가 있으면 키에 반영됩니다. 작업 종류와 접근 범위를 포함한 네임스페이스를 사용하세요.
같은 인수로 새 업무를 수행할 때는 새 ID가 필요합니다. 모델이 결정한 ID를 신뢰하지 마세요.
[예제](../examples/write_recovery.py)처럼 호출 키와 업무 키를 연결하고,
외부 시스템이 중복 방지와 처리 확정을 담당합니다. 키 생성만으로 한 번의 처리가 보장되지는 않습니다.
실행 결과가 불확실할 때 아래처럼 애플리케이션의 비동기 조회 함수로 처리 여부를 확인합니다.

```python
from moduagent import ToolOutcome, check_tool_outcomes

async def lookup(key):
    record = await orders.lookup_by_idempotency_key(key)
    return ToolOutcome.APPLIED if record else ToolOutcome.UNKNOWN

if result.reconciliation_keys:
    checks = await check_tool_outcomes(result, lookup)
```

각 키는 실행 후보를 뜻합니다. 기록이 지연될 수 있으므로 조회 실패를 미처리로 간주하지 마세요.
외부 시스템이 미처리를 확정했을 때만 `ToolOutcome.NOT_APPLIED`를 반환하세요.
조회는 실행을 재개하거나 도구를 다시 호출하지 않습니다.

## 승인 후 필요한 문맥 복원

`ExecutionPolicy`에서 `approval`과 함께 `resume_context`를 지정하세요.
애플리케이션이 승인 대기 전에 필요한 정보만 보관하고, 재개할 때 해당 실행과 세션에
허용된 값만 모델에 전달합니다. 콜백은 동기 함수나 비동기 함수로 작성할 수 있습니다.

```python
from moduagent import ApprovalPolicy, ExecutionPolicy, ResumeContextPolicy

async def capture(info):
    return await records.save_context(
        info.run_id, info.session_id, info.previous_ref, info.tool_messages
    )

async def restore(ref, info):
    return await records.read_summary(ref, info.run_id, info.session_id)

policy = ExecutionPolicy(
    "orders", "2",
    approval=ApprovalPolicy(reviews, tools=("save",)),
    resume_context=ResumeContextPolicy("orders", "1", capture, restore),
)
```

`records`는 애플리케이션의 저장소입니다. `capture`는 영문자와 숫자, 밑줄, 마침표,
하이픈으로 구성된 1~128자의 불투명한 참조 ID를 반환합니다. 체크포인트에는 이 ID가
남습니다. 참조에 원문이나 접근 권한을 담지 마세요. 여러 번 대기하면 이전 참조도
전달됩니다. `restore`는 비어 있지 않은 문자열을 반환해야 합니다. 해당 문자열은 모델
입력에 들어가므로 민감한 데이터는 걸러 주세요. 복원 실패 시 승인 사용과 도구 실행을
중단합니다. 콜백의 보관 주기와 접근 통제는 애플리케이션이 관리합니다.

## 대량 입력과 대화 기록

기존 호출은 대화를 저장합니다. `store_history=False`로 실행하면 기존 대화를 읽거나
추가하지 않습니다. 이 설정은 승인 후 재개에도 유지됩니다. 실행 체크포인트, 승인 저장소,
모델 공급자와 별도 진단 기록은 각각의 보관 정책을 따릅니다.

```python
from contextlib import aclosing
from moduagent import BatchUsage

usage = BatchUsage()
async with aclosing(agent.iter_many(source, max_concurrency=4)) as results:
    async for index, result in results:
        usage = usage.add(result)
        await save_result(index, result)
print(usage.model_turns, usage.total_tokens, usage.failed)
```

`iter_many`는 동기 및 비동기 입력에서 완료된 순서로 인덱스와 결과를 돌려주며,
기본적으로 대화를 저장하지 않습니다. 중간에 반복을 끝내면 `aclosing`으로 남은 작업을
정리하세요. 이미 발생한 외부 변경은 취소할 수 없습니다. 전체 입력을 먼저 검증하고
원래 순서대로 결과가 필요하면 `run_many`와 `BatchUsage.from_results(results)`를
사용하세요. 재개 결과는 누적 수치이므로 실행 ID별 마지막 결과 한 건만 합산하세요.
토큰은 공급자가 보고한 값이며, 누락되면 0으로 집계될 수 있습니다.

## 외부 호출 없는 실행 테스트

[승인과 재개 예제](../examples/offline_testing.py)는 모의 모델과 도구만으로 실행합니다.
일반 도구를 등록하면 실제로 호출될 수 있습니다. 테스트 전용 저장소와
`moduagent.testing`의 `ScriptedTool`을 함께 사용하세요.

```python
from moduagent import Agent
from moduagent.testing import RunReport, ScriptedModel, preflight

model = ScriptedModel("ok")
agent = Agent.create(instructions="Reply.", model=model)
findings = preflight(agent)
result = await agent.run("Q", store_history=False)
model.assert_exhausted()
report = RunReport.from_result(result, check_passed=result.unwrap() == "ok")
report.assert_within(model_turns=1, tool_calls=0)
```

- `preflight(agent)`는 확정된 설정만 읽어 도구 분류, 승인 범위, 호출 예산과 추적 설정을 확인합니다.
  경고가 없어도 외부 연결이나 업무 처리 성공이 보장되지는 않습니다.
- `ScriptedModel`은 순서대로 문자열, `ToolCall`, `ModelResponse`, 예외 또는 요청을 받는
  콜백을 처리합니다. `ScriptedTool`은 입력 스키마로 검증한 인수 사전을 콜백에 전달합니다.
  두 객체 모두 호출 횟수와 남은 응답을 추적합니다. 동시 실행에서는 호출 순서가 달라질 수 있습니다.
- `EventRecorder`는 이벤트 종류만 기록합니다. `assert_order`로 중간에 다른 이벤트가 있어도
  지정한 순서를 확인할 수 있습니다. 정확한 횟수는 `assert_count`로 확인하세요.
- `RunReport`에는 버전, 종료 사유, 복구 방법, 도구 이름과 순서, 카운터, 소요 시간,
  선택적인 검증 통과 여부가 들어갑니다. 프롬프트, 인수와 응답 원문은 제외합니다.
  도구 순서는 공개 추적 설정과 한도에 따르며 소요 시간은 해당 실행 구간의 측정값입니다.

같은 입력과 모의 응답, 검증 조건으로 버전별 환경에서 보고서를 만들어 비교하세요.

```bash
python examples/offline_testing.py > baseline.json
# 다른 버전의 환경에서 같은 시나리오를 실행합니다.
python examples/offline_testing.py > candidate.json
moduagent compare baseline.json candidate.json
```

종료 코드는 차이가 허용 범위에 있으면 0, 종료 상태, 복구 방법, 도구 순서, 추적된 성공 여부 또는 검증 결과가
바뀌거나 호출 수와 총 토큰 중 하나라도 증가하면 1입니다. 잘못된 보고서는 2입니다.
공개 스트림과 추적을 끈 실행도 요청, 시도, 성공, 실패, 거절 건수를 비교합니다.
이전 보고서에 없는 건수는 미확인으로 읽습니다. 시간 차이는 참고용입니다. 토큰을 보고하지 않는 모의 응답으로는 실제 요금을 추정할 수 없습니다.

### 기대한 결과 검사

두 버전이 똑같이 실패하면 비교만으로는 실패를 발견할 수 없습니다.
아래처럼 애플리케이션에서 결과를 검증한 뒤 실행 조건과 함께 확인하세요.

```python
from moduagent.testing import RunReport, verify_scenario

report = RunReport.from_result(result, check_passed=order_matches(result.output))
verify_scenario(
    report, tool_invocations=1, tool_failures=0, tool_rejected=0,
    max_model_turns=4, require_check=True,
).assert_passed()
```

기본 기대값은 정상 완료와 복구 조치 없음입니다. 실패 후 외부 확인이 필요한 시나리오는
`finish_reason="error", recovery_action="RECONCILE"`을 지정하세요.
`tool_order=("lookup", "save")`는 추적된 요청 순서를 비교합니다. 병렬 작업이 끝난 순서와는 다릅니다.
요청 건수가 없거나 추적이 잘리면 순서 검사는 실패합니다. `tool_invocations`에는 내부 재시도도 포함됩니다.
`require_check=True`이면 애플리케이션의 검사 결과가 없거나 거짓일 때 실패합니다.
[예제](../examples/approved_scenario.py)와 [검증 범위](scenario-verification.md)를 참고하세요.

## 실행을 재개하기 전 상태 조회

`get_run_status`는 저장된 체크포인트에서 실행 상태를 읽습니다. 세션, 실행 주체,
Agent 구성과 승인 요청의 입력을 확인하며 모델이나 도구를 호출하지 않습니다.
애플리케이션에서 접근 권한을 확인한 후 서버에서만 사용하세요.

```python
view = await agent.get_run_status(
    run_id, session_id=session_id, user_context=user_context
)
if view.requires_reconciliation and view.reconciliation_keys:
    checks = await view.check_tool_outcomes(lookup)
elif view.can_resume:
    result = await agent.resume(
        run_id, session_id=session_id, user_context=user_context
    )
```

0.15 이전의 Plan 저장본에서 실패한 재계획 뒤 외부 처리 후보가 남아 있고
호출 결과 집계가 없으면 원본을 유지하고 재개를 차단합니다.
조회 시점과 재개 시점의 상태는 달라질 수 있습니다. 재개할 때 실행권과 승인 여부를
다시 검사합니다. `can_resume`은 자동 실행 허가를 의미하지 않습니다.
`AWAIT_APPROVAL`이면 기존 요청을 검토하고 `RECONCILE`이면 외부 기록과 대조하세요.
조회 키는 작업 후보를 식별하며 실제 실행을 증명하지 않습니다. 완료 후 삭제됐거나
보관 기한이 지난 실행은 `CheckpointNotFoundError`로 처리합니다.

검증기가 요구한 수동 검토는 체크포인트에 표시만 남겨 조회 시에도
`MANUAL_REVIEW`를 유지합니다. 예전 Plan의 실패 또는 취소된 단계에 변경 작업 키와
도구 실패가 남아 처리 여부가 불분명하면 단계 결과를 자동으로 이어가지 않습니다.

기본 승인 저장소는 `preparing`으로 요청을 준비한 뒤 대기 상태 저장에 성공한 경우에만
승인을 허용합니다. 활성화가 중단되면 같은 실행을 재개해 기존 요청을 활성화합니다.
사용자 정의 저장소는 `activate(approval_id)`와 `invalidate(approval_id)`를 구현하고
준비 중인 요청에 대한 결정을 거부해야 이 동작을 지원합니다. 기존 저장소는 종전의
즉시 제출 방식을 유지합니다.

`run_usage`와 `BatchUsage`에서 `tool_calls`는 기존 예산 차감량입니다.
기본 실행기는 요청 수 `tool_requests`, 재시도를 포함한 실제 호출 시도 `tool_invocations`,
성공과 실패한 호출 결과 `tool_successes`, `tool_failures`, 실행 전 거부 `tool_rejected`를
구분합니다. 중단된 실행에서는 마지막 저장 이후의 변경이 반영되지 않을 수 있습니다.

0.14 계열의 승인 대기처럼 이전 도구 요청의 세부 집계가 없는 저장본을 재개하면
누적 횟수를 확정할 수 없습니다. 이때 위 다섯 항목은 `run_usage`에서 생략되며
`RunReport`와 해당 결과를 포함한 `BatchUsage`에서는 `None`입니다.
합산 전에 `is None`으로 확인하세요. 실제 0회는 정수 `0`으로 유지합니다.
`verify_scenario`는 확인할 수 없는 횟수나 전체 순서를 요구하면 실패합니다.
`tool_calls`는 계속 예산 차감량을 표시하므로 실제 시도 횟수를 대신할 수 없습니다.
