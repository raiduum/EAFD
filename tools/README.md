# 보조 코드

현재 합성·모델 실행에 필요한 준비·캐시·검사 도구만 모았습니다. 과거 버전의 비교 소스는 포함하지 않습니다.

| 위치 | 용도 |
|---|---|
| `prepare_inference.py` | 승인 epoch 28 체크포인트와 현재 추론부의 실제 경로 연결 |
| `prepare_training.py` | 현재 11개 모듈·native22k 캐시·90/10 분할로 새 학습 설정 준비 |
| `cache/` | native22k 캐시 생성과 캐시 형식 검사 |
| `tests/runtime/` | 현재 C 필터·확률·모델 구조·준비 도구 검사 |
| `tests/synthesis/` | 현재 합성 정책·마스크·재개·완료 검사 |
| `verify_release.py` | 보존한 소스·문서 SHA-256 대조 |
| `run_checks.py` | 검사별 독립 프로세스로 실행 |

`python tools/run_checks.py`로 실행합니다. 소스 사진이나 실제 학습 체크포인트 없이 작은 인공 입력으로 검사하며, 학습과 대량 합성을 실행하지 않습니다.
