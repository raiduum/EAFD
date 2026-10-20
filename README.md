# EAFD: 콘크리트 초기동해 요인 분석

공시체 표면 사진에서 C·F·G·D 마스크를 찾고, 최종 마스크를 바탕으로 요인 점수·종합 점수·표시 확률을 계산하는 연구 코드입니다. **2026-10-20 기준 합성·학습·추론 코드를 한곳에 정리했습니다.**

| 위치 | 내용 |
|---|---|
| [Synthesis](Synthesis/README.md) | 실제 production019 생성에 사용한 026판 합성 코드와 회귀 검사 |
| [Model](Model/README.md) | 현재 native2048 CNN, 학습·추가 학습·마스크 출력·현재 추론 |
| [tools](tools/README.md) | 캐시 생성, 경로 준비, 현재 기능 검사 등 보조 코드 |
| [현재 점수 기준](docs/scoring.md) | C 2,322픽셀 필터, 현재 가중합, Frozen 최저점 50% 기준 |
| [실행 안내](docs/execution.md) | 환경 구성, 합성, 캐시·학습, 현재 추론 실행 |
| [명세서·보고서](docs/specifications/) | 연구자가 편집한 명세서·최종본 및 모델 학습 보고서 DOCX |
| [출처와 범위](docs/release_scope.md) | 코드 출처, 보존한 SHA-256, 포함/제외 항목, 기존 저장소 대체 범위 |
| [과거 대비 변경점](docs/history.md) | 이전 코드 없이 문서로만 남긴 비교 요약 |

## 현재 모델

- 입력: 중앙 공시체 ROI, 2048×2048 회색조. 부족한 원본 해상도 보정은 추론 전처리에 있습니다.
- CNN: 사전 학습 백본 없이 학습한 사용자 정의 모델, 학습 파라미터 1,425,328개.
- 출력: 서로 겹칠 수 있는 독립 C·F·G·D 마스크. 공개 점수는 CNN의 직접 점수 출력 대신 **후처리한 마스크에서 재계산**합니다.
- 현재 추론은 epoch 28 체크포인트에 고정되어 있습니다. 코드·정책·가중치 파일의 해시가 다르면 실행을 거부합니다.
- Normal/Frozen/Ambiguous 폴더명은 판정에 사용하지 않습니다. 읽기 불가 파일은 기록하고 건너뜁니다.

## 시작

Python 3.12 가상환경에서:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python tools/run_checks.py
```

서버 학습은 Linux·CUDA GPU 2대가 필요합니다. CUDA 환경에서는 해당 서버에 맞는 PyTorch 휠과 `requirements-cuda.txt`를 설치하세요. CPU 검사는 학습이나 대량 합성을 실행하지 않습니다.

원본 이미지, 합성 22,000장, 캐시 텐서, 체크포인트 바이너리는 이 저장소에 포함하지 않았습니다. 추론에는 별도로 보관한 `epoch_0028.pt`가 필요하며, [실행 안내](docs/execution.md)의 준비 도구로 실제 경로를 연결합니다.

표시 확률은 현재 운영 점수를 변환한 값입니다. 독립 현장 자료로 검증된 물리적 초기동해 발생 확률이나 실제 면적·체적 측정값을 뜻하지 않습니다.
