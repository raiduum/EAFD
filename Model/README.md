# CNN 모델·학습·추론

## 구조

현재 모델은 `training/task_cnn_033.py`의 `TaskCNN033`입니다. 회색조 공시체에서 미세 표면 무늬, 넓은 주변 상태, 현재 사진의 명도 단서를 함께 분석하고 네 요인의 위치를 각각 출력합니다. 같은 위치에서 여러 요인이 함께 나타날 수 있습니다.

학습 파라미터는 1,425,328개이며 FP32 저장량은 약 5.70 MB입니다. BF16 혼합정밀 연산을 쓰더라도 저장 파라미터가 모두 BF16이 되는 것은 아닙니다. 학습 체크포인트에는 optimizer 등 추가 상태가 포함됩니다.

## 구성

| 경로 | 내용 |
|---|---|
| `cache/build_cache_22000.py` | 완성된 22,000장 RGB·마스크·점수를 읽어 native 캐시 생성 |
| `training/data_22000.py` | uint8 캐시를 FP32 회색조·Boolean 마스크로 읽음. 확대 배율 1.0 |
| `training/run_training_22000.py` | 처음부터 10에폭 학습 |
| `training/run_continue_22000.py` | 정확한 10에폭 경계에서 추가 20에폭, 5회 연속 미개선 종료 |
| `training/export_validation_22000.py` | 검증 마스크 저장 |
| `probability/` | 당시 detached 점수 추출·학습 자료 기반 확률 fit·Frozen 기준점 적용 코드 |
| `inference/package/` | 현재 원본 추론, 중앙 ROI, C 필터, 최종 마스크 점수 계산 |
| `inference/policy/` | 바이트 단위로 고정된 현재 정책 |
| `inference/reference/` | epoch 28 학습 binding JSON. 이력을 증명하는 참조로 원형 보존 |

학습용 분할은 이미지 기준으로 양성 18,000/2,000장, 음성 1,800/200장입니다. `configs/split_22000.json`에 그때 사용한 ID를 보존했습니다. 같은 원본의 요인이 학습·검증에 함께 등장할 수 있어 원본 계보가 독립인 평가라고 해석하면 안 됩니다.

30에폭까지 완료한 실행에서 epoch 28이 선택되었습니다. 합성 검증 2,200장 기준 macro IoU 약 0.805986, Dice 약 0.890680이었으며, 현재 C 후처리 이후 점수나 현장 일반화 성능을 이 수치로 대신하지 않습니다.

현재 공개 확률은 `inference/package/current_inference_policy_001.py`에서 **최종 마스크를 재계산한 점수**로 얻습니다. 학습된 직접 점수 head나 `probability/`의 과거 변환기를 현재 공개 출력에 대신 연결하지 마세요.

`training/`에는 원래 패키지의 다른 보조·호환 모듈도 원형 보존했습니다. 이 저장소의 새 학습 진입점은 `run_training_22000.py`이며 과거 100,000장용 `run_training_030.py`가 아닙니다.

현재 추론에 필요한 체크포인트는 별도 보관합니다:

```text
epoch: 28
bytes: 17455109
SHA-256: c507fb48bbda364eed389865c45bf07e85a93f0d223995461b44d7b68c93ce39
```

실행 방법은 [실행 안내](../docs/execution.md), 산식은 [현재 점수 기준](../docs/scoring.md)을 참고하세요.
