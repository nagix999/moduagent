# 실행 구조와 확장 방법

`Agent`로 실행할 때 Standard와 Plan은 다음 행동을 결정합니다. 두 엔진은 모델 호출 방식과
단계별 최종 응답의 저장 및 공개 순서를 공유합니다. 엔진별 프롬프트와 상태 형식은 각 엔진이 관리합니다.

## 기능별 변경 위치

| 바꾸려는 동작 | 구현하거나 설정할 곳 | 확인할 동작 |
| --- | --- | --- |
| 모델 공급자 추가 | [ModelClient](../moduagent/models/base.py) 규약에 맞춰 어댑터를 구현하고 `Agent.create(model=...)`로 주입 | 스트림과 일반 요청이 같은 후보의 본문, 도구 호출, 종료 사유를 반환하는지 |
| 도구 추가 | 함수에 `@tool`을 적용하고 `tools=[...]`에 등록 | 인자 검증, 실패 처리, 외부 작업의 중복 실행 여부 |
| 응답 형식 변경 | `output=`에 Pydantic 모델 또는 `OutputCodec` 전달 | 검증 실패 시 잘못된 응답이 대화 기록에 남지 않는지 |
| 새로운 실행 방식 | `ExecutionEngine`과 상태 코덱을 구현하고 `Agent(config=..., model=..., execution_engine=...)`으로 주입 | 중단한 상태를 복원할 수 있고 실행당 결과가 하나인지 |
| 저장소 추가 | `checkpoint_store=`에 `CheckpointStore` 구현체 전달. 스냅샷을 직접 저장하려면 `SnapshotStore`도 구현 | 저장이 끝난 뒤 성공을 반환하고 재시작 시 같은 상태를 읽는지 |

이 확장에는 코디네이터에 공급자 이름이나 도구 이름에 따른 분기를 추가할 필요가 없습니다.
새 엔진의 상태 형식을 바꿀 때는 버전과 이전 상태의 복원 방법도 함께 결정합니다.

## 공통 동작을 바꿀 때

- [model_turn](../moduagent/execution/_model_turn.py)은 일반 호출과 스트림을 같은 응답 형식으로 돌려줍니다.
  재시도와 사용량 계산은 [RuntimeServices](../moduagent/runtime/services.py)가 담당합니다.
- [finalize_staged](../moduagent/execution/_finalization.py)는 최종 응답을 별도로 생성할 때 사용합니다.
  [Standard](../moduagent/execution/standard.py)와 [Plan](../moduagent/execution/planning/engine.py)은
  요청을 만드는 함수와 진행 상태를 저장하는 함수를 제공합니다. 복원한 응답이 있으면 요청 준비도 건너뜁니다.
- [CheckpointWriter](../moduagent/runtime/_checkpoint_writer.py)는 실행마다 하나씩 생성됩니다.
  정상 실행과 중단 처리에 같은 저장 경로를 씁니다. 저장에 실패하면 이전 체크포인트만으로
  재개를 권하지 않습니다. 기록된 상태가 자동 재개를 허용하는지도 함께 확인합니다.
- [drive_engine](../moduagent/runtime/_engine_driver.py)은 서비스 이벤트와 엔진 결과를 순서대로 처리합니다.
  엔진은 결과를 정확히 한 번 반환해야 합니다. [RunCoordinator](../moduagent/runtime/coordinator.py)가
  실행 종료 이벤트를 발행하고 중단 시 정리를 담당합니다.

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

## 회귀 테스트

```bash
python -m pytest -q tests/test_response_lifecycle.py tests/test_coordinator_v04.py tests/test_models.py
```

응답을 대화에 추가한 직후의 체크포인트를 새 에이전트에 복원하는 테스트가 포함됩니다.
복구 경로를 바꿀 때는 최종 본문과 함께 모델 호출 횟수, 저장된 메시지 수를 확인하세요.
