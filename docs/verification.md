# 이번 코드 묶음의 검사 결과

2026-10-20, 로컬 macOS·Python 3.12와 GitHub Ubuntu·Python 3.12에서 아래 검사를 확인했습니다. GitHub CPU 검사에는 CUDA 패키지를 설치하지 않고 PyTorch 2.8.0+cpu를 사용합니다.

| 검사 | 결과 |
|---|---|
| 합성 회귀 검사 | 254 passed, 3 skipped, 40 subtests passed |
| 캐시 생성 검사 | 13 passed |
| 현재 정책·모델·경로 준비 도구 | 9 passed |
| 현재 추론 자체 검사 | PASS_CURRENT_INFERENCE_SELF_CHECK |
| 복사 소스·문서 SHA-256 | 141개 모두 원본 기록과 일치 |
| Python 구문·JSON 파싱·DOCX ZIP | 통과 |
| 자격 증명 패턴 검사 | private-key·GitHub-token·API-key·AWS-key 패턴 검출 0 |

합계 **276개 검사 및 별도 40개 subtest 통과**, CUDA 전용 3개 건너뜀입니다. 작은 인공 입력으로 1,425,328개 FP32 파라미터와 4채널 마스크 출력 형태를 검사했습니다. 실제 학습 가중치를 불러오거나 서버 작업을 실행하지 않았습니다.

현재 정책 검사는 C 2,321픽셀 제거/2,322픽셀 보존, FGD 비트 보존, C 부재 시 정확한 0점, 최종 마스크 기반 가중합, Frozen 기준점 50%, 고정 점수의 확률 예시를 확인합니다. native2048 학습 설정과 90/10 분할을 준비한 뒤 원래 학습 runner의 계약 검사도 통과했습니다.

이 로컬 CPU 검사는 CUDA 전체 생산 재실행, 22,000장 재생성, 실제 checkpoint 추론 품질 검증을 대신하지 않습니다. 생산 당시 고정 라이브러리 버전은 `requirements-production.txt`에 별도로 기록했습니다.

검사 환경: numpy 2.5.4, scipy 1.18.1, scikit-image 0.26.0, Pillow 12.3.0, torch 2.8.0, pytest 9.1.1. 환경 범위가 허용하는 최신 CPU 검사 환경이며 생산 당시 환경과 구분합니다.

재검사:

```bash
pip install -r requirements-dev.txt
python tools/run_checks.py
```
