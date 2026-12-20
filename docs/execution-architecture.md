# 실행 구조와 확장 방법

`Agent`로 실행할 때 Standard와 Plan은 다음 행동을 결정합니다. 두 엔진은 모델 호출 방식과
단계별 최종 응답의 저장 및 공개 순서를 공유합니다. 엔진별 프롬프트와 상태 형식은 각 엔진이 관리합니다.

## 기능별 변경 위치

| 바꾸려는 동작 | 구현하거나 설정할 곳 | 확인할 동작 |
| --- | --- | --- |
| 모델 공급자 추가 | [ModelClient](../moduagent/models/base.py) 규약에 맞춰 어댑터를 구현하고 `Agent.create(model=...)`로 주입 | 스트림과 일반 요청이 같은 후보의 본문, 도구 호출, 종료 사유를 반환하는지 |
| 도구 추가 | 함수에 `@tool`을 적용하고 `tools=[...]`에 등록 | 인자 검증, 실패 처리, 외부 작업의 중복 실행 여부 |
| 응답 형식 변경 | `output=`에 Pydantic 모델 또는 `OutputCodec` 전달 | 검증 실패 시 잘못된 응답이 대화 기록에 남지 않는지 |
| 새로운 실행 방식 | `ExecutionEngine`과 상태 코덱을 구현하고 [앱의 레지스트리에 등록](#실행-엔진-등록)하거나 `Agent(..., execution_engine=...)`으로 주입 | 중단한 상태를 복원할 수 있고 실행당 결과가 하나인지 |
| 저장소 추가 | `checkpoint_store=`에 `CheckpointStore` 구현체 전달. 스냅샷을 직접 저장하려면 `SnapshotStore`도 구현 | 저장이 끝난 뒤 성공을 반환하고 재시작 시 같은 상태를 읽는지 |

이 확장에는 코디네이터에 공급자 이름이나 도구 이름에 따른 분기를 추가할 필요가 없습니다.
새 엔진의 상태 형식을 바꿀 때는 버전과 이전 상태의 복원 방법도 함께 결정합니다.

## 실행 엔진 등록

같은 앱에서 여러 실행 방식을 이름으로 선택하려면 [ExecutionRegistry](../moduagent/execution/registry.py)에
엔진을 만드는 함수를 등록합니다. 엔진 클래스의 생성자에 인자가 필요 없다면 클래스 자체를 넘길 수 있습니다.

```python
from moduagent import Agent, ExecutionRegistry
from examples.registered_execution import OfflineModel, WordCountEngine

engines = ExecutionRegistry()
engines.register("word-count", WordCountEngine)
agent = Agent.create(
    model=OfflineModel(),
    instructions="Count whitespace-separated words.",
    execution="word-count",
    execution_registry=engines,
)
```

저장소 루트에서 `python -m examples.registered_execution`을 실행하면 [예제](../examples/registered_execution.py)가
`one two three`의 단어 수인 `3`을 출력합니다. 외부 모델 서버나 API 키는 필요하지 않습니다.

- 등록 범위는 해당 레지스트리입니다. `standard`와 `plan`은 내장 엔진용이며 같은 이름을 두 번 등록할 수 없습니다.
- 등록한 함수는 에이전트 생성 시 호출됩니다. 에이전트마다 새 엔진을 반환하고 실행별 상태는 `initialize`에서 만드세요.
- 등록 이름은 엔진과 코덱의 `engine_id`와 같아야 합니다. 엔진을 직접 주입할 때와 같은 경로에서 코덱 버전과 모델 기능을 검사합니다.
- 결과에 영향을 주는 설정은 `configuration`에 선언하세요. 새 프로세스에서 재개할 때도 같은 엔진을 등록해야 합니다.
  설정이 달라져 에이전트 지문이 바뀌면 기존 체크포인트를 덮어쓰지 않고 재개를 거부합니다.

## 실행 구조

[RunCoordinator](../moduagent/runtime/coordinator.py)는 실행마다 [RuntimeServices](../moduagent/runtime/services.py)를 만듭니다.
엔진은 `ExecutionServices` 인터페이스를 통해 작업을 요청합니다. 실선은 호출 관계이고 점선은 이벤트 전달 경로입니다.

```mermaid
flowchart TD
    A["Agent.create"] -->|이름으로 조회| R[ExecutionRegistry]
    A --> C[RunCoordinator]
    C --> B[공통 실행 루프]
    T[AgentRuntime 직접 생성] --> B
    B --> L[RunLifecycle]
    B --> D[drive_engine]
    L -->|초기화 또는 복원| E[ExecutionEngine]
    D -->|실행| E
    E --> S[RuntimeServices]
    S -.-> H[ServiceEvents]
    H -.-> X[EventDispatcher]
    H -.-> Q[EventBuffer]
    Q -.-> D
    B -.->|종료 이벤트| X
```

[RunLifecycle](../moduagent/runtime/_lifecycle.py)은 엔진의 초기화, 상태 복원과 중단 시 저장을 관리합니다.
저장된 실행을 복원하는 중에 호환성 검사나 디코딩이 실패하면 이전 체크포인트를 덮어쓰지 않습니다.
[drive_engine](../moduagent/runtime/_engine_driver.py)은 엔진 출력과 대기 중인 이벤트를 처리하고
실행 결과가 정확히 하나인지 검사합니다. 코디네이터가 실행 종료 이벤트를 발행합니다.

기존 `AgentRuntime` 직접 생성과 `Agent`를 통한 실행은 [같은 루프](../moduagent/runtime/coordinator.py)를 사용합니다.
[공통 런타임 코드](../moduagent/runtime/_support.py)가 세션별 잠금, 공개 스트림 필터링, 대화 저장을 담당합니다.
직접 생성 시에는 기존과 같이 주 모델 호출만 한도에 포함하며, 도구 성공만으로 연속된 모델 결정의 반복 횟수를 초기화하지 않습니다.
`Agent`와 `RunCoordinator`는 보조 모델도 한도에 포함하고 새로운 도구 결과를 진행으로 인정합니다.

## 실행 준비와 위임 복구

실행이 시작되면 [AgentIdentity](../moduagent/runtime/_identity.py)가 에이전트 이름과 버전, 설정 지문을 고정합니다.
최상위 실행은 설정한 제공자에서 테넌트와 사용자 정보를 읽습니다. 하위 실행은 상위 실행이 넘긴 값을 사용합니다.
대화 기록을 읽거나 체크포인트를 복원하기 전에 저장소의 접근 범위를 확인합니다.

```mermaid
flowchart TD
    A[요청과 실행 주체 확인] --> B[저장소 범위 확인]
    B -->|새 실행| C[대화 불러오기]
    B -->|재개| D[체크포인트와 실행 주체 대조]
    D -->|하위 실행| E[상위 실행과 예산 사용 권한 확인]
    D -->|최상위 실행| F[실행 그룹 연결]
    E --> F
    C --> F
    F --> G[이벤트 식별자 확정]
    G --> H[일반 이벤트]
    G --> I[위임 이벤트]
```

[위임 모듈](../moduagent/runtime/_delegation.py)은 상위 실행의 남은 시간과 실행 그룹의 예산을 적용합니다.
하위 실행을 재개할 때 상위 실행 기록과 예산 사용 권한이 맞지 않거나 예산 저장소 조회가 시간 내에 끝나지 않으면
모델을 호출하지 않고 이전 체크포인트를 보존합니다. 일반 이벤트와 위임 이벤트는 실행 시작 시 확정한 식별자를 공유합니다.

## 공통 동작을 바꿀 때

서비스는 실행 단위로 만들어집니다. 아래 그림은 주요 의존 관계를 보여 줍니다.

```mermaid
flowchart TD
    S[RuntimeServices] --> M[MemoryService]
    S --> F[FinalizationService]
    S --> B[ModelService]
    S --> T[ToolService]
    S --> P[PersistenceService]
    F -->|최종 응답 생성| B
    B --> G[RunProgress]
    T --> G
    B -->|호출 전 기록| P
    T -->|실행 전 기록| P
    P --> W[CheckpointWriter]
```

| 변경하려는 규칙 | 구현 위치 | 지켜야 할 동작 |
| --- | --- | --- |
| 모델 호출, 재시도, 사용량 | [ModelService](../moduagent/runtime/_services/models.py) | 일반 호출과 스트림에 같은 시도 한도를 적용합니다. 공급자에게서 첫 텍스트 조각을 받은 후에는 다시 시도하지 않습니다. |
| 도구 실행, 위임 이벤트 전달, 결과 기록 | [ToolService](../moduagent/runtime/_services/tools.py) | 호출 권한과 범위를 확인하고, 체크포인트를 사용할 때는 실행 의도를 먼저 기록합니다. |
| 요청에 포함할 대화와 Skill | [MemoryService](../moduagent/runtime/_services/memory.py) | 보호할 메시지 범위를 유지하고 요약에 쓴 모델 사용량을 중복 계산하지 않습니다. |
| 출력 검증과 최종 응답 공개 | [FinalizationService](../moduagent/runtime/_services/finalization.py) | 단계별 최종 응답은 대화 저장을 확인한 뒤 공개합니다. |
| 저장 순서 | [PersistenceService](../moduagent/runtime/_services/persistence.py) | 실행 상태를 기록하기 전에 이벤트 순번을 예약하고 저장 성공 후에만 완료 이벤트를 보냅니다. |
| 저장소 호환성과 재개 가능 여부 | [CheckpointWriter](../moduagent/runtime/_checkpoint_writer.py) | 쓰기 실패 시 이전 스냅샷만으로 재개를 권하지 않습니다. |
| 실행 한도와 진행 여부 | [RunProgress](../moduagent/runtime/_services/progress.py) | 모델과 도구가 같은 실행의 진행 상태를 공유합니다. 다른 실행의 한도와 분리합니다. |
| 실행 주체와 이벤트 식별자 | [AgentIdentity와 resolve_claims](../moduagent/runtime/_identity.py) | 실행별로 상위 실행 ID와 에이전트 버전을 고정하고 이벤트 식별자에서 테넌트와 사용자 정보를 제외합니다. |
| 위임 재개와 실행 그룹 예산 | [bind_delegation과 validate_delegated_resume](../moduagent/runtime/_delegation.py) | 기존 그룹의 한도와 권한을 확인하고 상위 실행의 기한을 넘기지 않습니다. |
| 오류 분류와 공개 범위 | [classify_exception과 outcome_summary](../moduagent/runtime/_failures.py) | 종료 사유, 재시도와 재개 가능 여부를 구분합니다. 진단 기록과 공개 결과는 같은 예외 분류를 사용합니다. |
| 오류 기록 | [FailureRecorder](../moduagent/runtime/_services/diagnostics.py) | 진단 기록 실패가 원래 오류를 가리지 않아야 합니다. |
| 스트림 대기열과 이벤트 필드 | [ServiceEvents와 EventBuffer](../moduagent/runtime/_services/events.py) | 도구 인자를 걸러 내고 소비자가 느릴 때 대기열 크기를 제한합니다. |
| 이벤트 순번과 외부 수신자 | [EventDispatcher](../moduagent/runtime/_event_dispatcher.py) | 실행별로 순번과 발행 기록을 관리합니다. 실행 종료 시 해당 실행의 대기열과 작업만 해제합니다. |

예를 들어 모델의 일시적 오류 처리 방식을 바꿀 때는 먼저 `ModelService._invoke`와
재시도 설정을 확인합니다. 일반 요청, 스트리밍, 보조 모델 호출이 이 경로를 공유합니다.
엔진의 요청 순서와 프롬프트는 [Standard](../moduagent/execution/standard.py)와
[Plan](../moduagent/execution/planning/engine.py)에 남아 있습니다.

두 엔진은 [model_turn](../moduagent/execution/_model_turn.py)으로 응답 형식을 통일합니다.
최종 답변을 별도로 생성할 때는 [finalize_staged](../moduagent/execution/_finalization.py)가
생성, 대화 저장, 공개 순서를 결정합니다. 복원된 응답이 있으면 모델 요청 준비도 건너뜁니다.

## 응답 공개와 복구

**Standard 직접 응답**은 종료 사유와 출력 형식을 확인한 뒤 응답을 대화에 포함합니다.
체크포인트 저장소가 있으면 대화 저장 전에 확정된 응답과 저장할 메시지 묶음을 한 번 더 기록합니다.
대화 저장 직후 프로세스가 중단돼도 이 기록으로 재개하면 모델을 다시 호출하지 않습니다.
대화 중복 방지에는 동일한 키에 대한 `append_once`를 지원하는 저장소가 필요합니다.
사용자 정책이 모델 본문과 별도로 만든 결과는 이 경로에서 자동 복원하지 않습니다.

**단계별 최종 응답**은 생성된 본문, 대화 저장 완료, 공개 시작을 순서대로 기록합니다.
공개 시작을 먼저 기록하므로 그 직후 프로세스가 종료되면 클라이언트가 놓친 조각이 재전송되지 않을 수 있습니다.
재개한 실행의 최종 결과에서 전체 본문을 확인하세요.

공개 스트림의 `MODEL_DELTA`와 `FINAL_DELTA`는 검증된 응답만 전달합니다.
직접 응답도 검증이 끝날 때까지 조각을 모으므로 첫 출력이 늦어지고 응답 길이에 비례해 메모리를 사용합니다.
공급자가 보낸 조각을 합친 값과 최종 본문이 다르면 최종 본문을 사용합니다.
`stream_all()`의 내부 단계 이벤트는 실행 도중 전달될 수 있습니다.

### 사용자 정의 출력 코덱

Standard와 Plan은 재개할 때 저장된 본문으로 최종 응답을 복원합니다.
기본 텍스트 및 Pydantic 코덱은 기존 스냅샷을 그대로 읽습니다.
사용자 코덱은 같은 입력에서 항상 같은 결과를 만들 수 있을 때만 `replay_fields`를 선언합니다.

```python
class AnswerWithReason:
    replay_fields = ("finish_reason",)

    def schema(self):
        return None

    def decode(self, response):
        return response.message.content, response.finish_reason
```

본문만 읽는 코덱에는 빈 튜플 `()`을 사용합니다. `"token_counts"`는 해당 응답의 입력, 출력,
전체 토큰 수를 뜻합니다. 두 필드를 함께 선언할 수 있습니다. 원본 공급자 메타데이터와
`usage.provider`는 코덱 복구용 데이터에 넣지 않습니다. 선언이 없거나 지원하지 않는 필드를
지정한 코덱도 실행할 수 있지만, 응답을 생성한 뒤의 체크포인트는 `manual_required`로 남습니다.
이전 스냅샷에 필요한 값이 빠졌다면 원본을 유지하고 재개를 거절합니다.

### 실행 시간과 초기화

런타임은 엔진 초기화와 비동기 반복에 같은 실행 기한을 적용합니다. 스트림 소비자가 멈춘 동안에도
진행 중인 엔진 작업을 기한에 맞춰 취소합니다. 확장 코드는 이벤트 루프를 막지 않고
`CancelledError`를 정리 후 다시 전달해야 합니다. 동기 작업을 강제 중단하는 기능은 없습니다.

기본 엔진을 런타임으로 실행하면 초기화 완료 표시와 엔진 상태를 한 번에 저장합니다.
엔진을 단독으로 실행하는 경우에는 기존 초기화 저장을 유지합니다. 모델 호출 직전의 상태와
모델 사용 예산 예약은 서로 다른 복구 지점입니다.

### 성능 회귀 검사

CI는 단일 직접 응답에서 모델 호출 1회, 체크포인트 저장 4회, 상태 인코딩 3회, 삭제 1회를
확인합니다. 체크포인트가 꺼져 있으면 저장, 인코딩과 삭제 횟수는 모두 0입니다.
PR에서는 Python 3.12로 기준 브랜치와 같은 모의 모델을 사용해 네 가지 설정을 비교합니다.
순서를 바꿔 가며 네 번 측정하고, 세 번 이상 15%를 초과해 느려지고 중앙값 비교도 같은 기준을
넘으면 경고를 표시합니다. 실행 시간은 공유 환경의 영향을 받으므로 호출 횟수 검사를 통과한
빌드를 시간 차이만으로 차단하지 않습니다.

```bash
python -m pytest -q tests/test_performance_regression_gates_v042.py
python benchmarks/compare_runtime.py /path/to/base-checkout
```

## 의존 관계 자동 검사

[아키텍처 테스트](../tests/test_architecture.py)는 패키지 소스를 실행하지 않고 Python의 구문 트리에서
`import`와 `from ... import ...`를 읽습니다. 저장소 루트에서 아래 명령으로 구조만 검사할 수 있습니다.

```bash
python -m pytest -q tests/test_architecture.py
```

| 변경할 때 | 지켜야 할 의존 방향 |
| --- | --- |
| 라이브러리 내부 코드 | 최상위 `moduagent`, `agent`, `composition`, `cli`를 거쳐 가져오지 않고 해당 모듈에서 직접 가져옵니다. |
| 실행 엔진 추가 | 같은 엔진의 하위 모듈, `execution.base`, `execution.state`, `execution.registry`와 공통 헬퍼를 사용합니다. 다른 엔진의 구현에 의존하지 않습니다. |
| 실행 상태와 이벤트 사용 | 런타임 밖에서는 `runtime.context`, `runtime.events`, `runtime.metadata`, `runtime.model_guard`를 사용합니다. 모델이나 도구 호출은 `ExecutionServices`에 요청합니다. |
| 실행 서비스와 정책 변경 | 개별 서비스가 조정 코드나 서비스 조립 코드를 가져오지 않도록 합니다. 실행 주체, 위임, 오류 처리 정책도 개별 서비스 구현과 분리합니다. |

예를 들어 `execution/experimental/engine.py`와 같은 새 엔진은 별도 허용 목록에 등록할 필요가 없습니다.
여러 엔진이 공유하는 코드는 `execution/_model_turn.py`처럼 밑줄로 시작하는 공통 모듈로 분리합니다.

패키지 전체에서 함수 밖의 명시적 import로 생기는 순환을 검사합니다.
`execution`과 `runtime` 두 패키지 내부에서는 함수 안의 import까지 포함해 순환을 검사합니다.
의존 방향 검사는 모든 패키지의 함수 안에도 적용합니다. 타입 검사 전용 `TYPE_CHECKING` 분기와
동적으로 결정되는 import는 검사 대상에서 제외합니다.

실패 메시지에는 파일과 줄 번호, 의존 방향 또는 순환 경로가 표시됩니다.
예를 들어 `runtime/_services/models.py`에서 `RunCoordinator`를 가져오다 실패하면 필요한 실행 정보나
콜백을 `RuntimeServices`에서 전달하도록 수정합니다.

## 회귀 테스트

```bash
python -m pytest -q tests/test_run_boundaries.py tests/test_delegation_runtime_v060.py tests/test_runtime_diagnostics_v041.py
python -m pytest -q tests/test_execution_registry.py tests/test_direct_runtime.py
python -m pytest -q tests/test_runtime_service_boundaries.py tests/test_response_lifecycle.py tests/test_coordinator_v04.py tests/test_models.py
```

응답을 대화에 추가한 직후의 체크포인트를 새 에이전트에 복원하는 테스트가 포함됩니다.
복구 경로를 바꿀 때는 최종 본문과 함께 모델 호출 횟수, 저장된 메시지 수를 확인하세요.
