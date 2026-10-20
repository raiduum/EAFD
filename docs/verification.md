# 현재 코드 묶음 검사

2026-10-20, 과거 비교 소스를 제외한 현재 실행 코드 묶음을 로컬 macOS·Python 3.12에서 검사했습니다.

| 검사 | 결과 |
|---|---|
| 현재 합성 정책·무결성·재개 | 51 passed, 별도 22 subtests passed |
| 캐시 생성 | 13 passed |
| 현재 추론 정책·모델·준비 도구 | 9 passed |
| 현재 추론 자체 검사 | PASS_CURRENT_INFERENCE_SELF_CHECK |
| 복사 소스·문서 SHA-256 | 69개 원본 기록과 일치 |
| Python·JSON·DOCX 구조 | 통과 |

합계 **73개 검사와 22개 세부 검사 통과**입니다. C 2,321픽셀 제거/2,322픽셀 보존, FGD 유지, C 부재 시 0점, 최종 마스크 가중합, 50% 기준점과 확률 예시, 1,425,328개 FP32 파라미터·4채널 출력 형태를 확인했습니다. 현재 13개 모듈로 준비한 학습 설정도 원래 runner의 계약 검사를 통과했습니다.

과거 버전과의 동일성 비교 검사·참조 코드는 이 묶음에서 제외했습니다. 앞선 전체 소스 묶음에서는 합성 254개·캐시 13개·현재 정책 9개 및 40개 세부 검사가 통과했지만, 이 기록을 현재 줄인 검사 수로 혼동하지 않습니다.

검사는 작은 인공 입력을 사용했습니다. 실제 가중치 로드·서버 학습·대량 합성·CUDA 생산 동일성·현장 성능 검증을 실행한 것은 아닙니다. 생산 환경 고정 버전은 `requirements-production.txt`에 기록했습니다.

검사 환경: numpy 2.5.4, scipy 1.18.1, scikit-image 0.26.0, Pillow 12.3.0, torch 2.8.0, pytest 9.1.1. GitHub의 CPU CI는 PyTorch 2.8.0+cpu로 같은 현재 검사만 실행합니다.

```bash
pip install -r requirements-dev.txt
python tools/run_checks.py
```
