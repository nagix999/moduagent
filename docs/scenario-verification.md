# 실행 시나리오 검증

ModuAgent가 요청을 실행하고 복구하는 과정과 애플리케이션이 확인하는 업무 결과를 구분합니다.
같은 보고서를 두 번 비교하면 같은 오류도 통과할 수 있습니다. 먼저 `verify_scenario`로
기대 결과를 검사하고 버전별 차이는 `moduagent compare`로 확인하세요.

## 외부 서비스 없이 재현하기

저장소 루트에서 테스트 의존성을 설치한 뒤 실행하세요.

```bash
python -m pip install -e '.[test]'
python -m examples.approved_scenario
python -m pytest -q tests/test_scenario_verification_v0200.py tests/test_write_outcomes_v0180.py
python -m benchmarks.operations --seconds 120 --concurrency 8 --trace
```

예제는 두 번 실행합니다. 재고를 읽고 신청 수량을 검토한 뒤 스냅샷을 직렬화합니다.
새 에이전트가 애플리케이션에서 요약을 다시 받아 승인된 도구를 실행합니다.

| 사례 | 기대 결과 | 애플리케이션이 확인하는 값 |
| --- | --- | --- |
| 정상 응답 | 완료, 도구 실행 두 번, 실패 없음 | 수량 3, 예약 번호 R42, 기록 한 건 |
| 기록 후 응답 유실 | 외부 확인 필요, 도구 실행 두 번, 실패 한 번 | 기록 한 건과 그 호출 키, 후속 실행 없음 |

예약 정보와 검토용 요약은 예제의 메모리에만 보관됩니다. 실제 서비스에서는 재시작 후에도 남는
저장소와 접근 제어가 필요합니다. 도구가 실행된 횟수와 외부 변경이 적용된 횟수는 다를 수 있습니다.
애플리케이션에서 판단한 결과만 `check_passed`로 전달합니다. 도구 이름에는 개인정보를 넣지 마세요.

## 자동화된 호환성 검사

| 검사 | 실행 환경 | 확인하는 사항 |
| --- | --- | --- |
| 실제 모델 | vLLM과 Ollama의 독립 CPU 서버 | 채팅, 스트리밍, 도구 요청, SQLite 승인, 에이전트 재구성, 구조화된 영수증 번호 |
| 이전 버전 | PyPI 설치본과 현재 소스를 분리한 프로세스 | 0.14.0, 0.14.1, 0.15.0, 0.16.0, 0.17.0, 0.17.1, 0.18.0, 0.19.0, 0.20.0에서 대기한 요청을 각각 한 번 처리하고 불확실한 Plan 쓰기는 재개 차단 |
| 작업자 중단 | Redis와 SQLite, 별도 Python 프로세스 | 승인 활성화 전 중단, 외부 기록 직후 강제 종료, 재실행 차단과 키 복원 |
| 연속 실행 | 합성 모델과 메모리 저장소 | 120초 동안 동시 호출 상한, 결과 누락, 종료 후 활성 호출과 대화 기록, 메모리 변화 |

실제 모델 검사에는 합성 입력과 로컬 테스트 도구만 사용합니다. 도구 두 개를 연결하는 예제와
작업자 강제 종료 검사는 응답을 미리 정한 모델을 사용합니다. 메모리 변화량과 지연 시간은 관찰값입니다.
장기 누수 여부와 실서비스 처리량, 임의의 모델에서의 성공률은 이 검사로 판단할 수 없습니다.

업그레이드 검사는 PyPI의 버전별 메타데이터에서 배포 시 기록한 SHA-256과 일치하는
wheel을 선택하고 설치할 때 다시 검사합니다. 신규 버전이 전체 패키지 목록에 늦게
반영되더라도 이전 버전으로 대체하거나 해당 검사를 생략하지 않습니다.

[호환성 워크플로](../.github/workflows/runtime-compatibility.yml)에서 서버 구성과 명령을,
[기본 CI](../.github/workflows/ci.yml)에서 Redis 검사 범위를 확인하세요.
직접 실행할 때는 테스트 전용 서버를 지정하세요. 엔드포인트에 따라 요금이 발생할 수 있습니다.
아래 예시는 로컬 Ollama에 해당 모델이 준비된 경우입니다.

```bash
export OLLAMA_BASE_URL=http://127.0.0.1:11434
export OLLAMA_MODEL=qwen2.5:1.5b
MODUAGENT_RUN_LIVE_SCENARIOS=1 python -m pytest -q -rs tests/integration/test_live_models.py -k ollama
moduagent check-model ollama --live --streaming --structured-output --tool-calling
```
