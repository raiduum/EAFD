# 실행 안내

아래는 사용자가 별도로 실행하는 예시입니다. PR 준비 과정에서는 서버 작업·합성·학습을 시작하지 않았습니다. 모든 명령은 저장소 루트 기준이며, `/absolute/...`는 실제 보관 경로로 바꾸세요.

## 1. 환경

Python 3.12를 사용합니다. Linux 서버에 맞는 CUDA용 PyTorch 2.8.0을 설치하고 나머지 의존성을 설치합니다. CUDA 12 계열 CuPy 가속을 사용할 경우:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-production.txt
```

생산 당시 수치 환경은 아래처럼 고정되어 있습니다. 특히 D 사전 증명·캐시는 버전과 원본 해시를 검사하므로 호환되지 않는 환경이면 중단하며, 해시 검사를 제거해서 진행하면 안 됩니다.

```text
numpy 2.2.6 / scipy 1.15.3 / Pillow 11.3.0
```

검증한 생산 환경을 재현할 때는 이 버전을 사용하세요. `requirements*.txt`의 범위는 CPU 검사 환경도 허용하기 위한 범위이며, 임의 버전의 완전한 생산 결과 동일성을 보장하지 않습니다. 원본 Synthesis_Data의 manifest와 D 증명 대상도 일치해야 합니다.

## 2. 합성

입력은 이미지·ROI·요인 마스크·점수 메타데이터가 준비된 `Synthesis_Data` 묶음입니다. 단순히 원본 사진 폴더를 대신 전달하지 않습니다.

```bash
python Synthesis/run_production.py \
  --bundle /absolute/path/Synthesis_Data \
  --output /absolute/path/new_production \
  --config configs/synthesis_2048.json \
  --policy configs/synthesis_policy.json \
  --workers 32 --positive 20000 --negative 2000 --mode production
```

`--workers`는 서버에 맞게 1~192에서 정합니다. GPU·메모리·디스크에 맞는 값인지 먼저 점검하세요. 생산 실행은 300GB 이상 여유 공간을 요구합니다. 원본 코드의 정확한 수·디스크·마스크·점수 검사는 유지했습니다.

`configs/synthesis_2048.json`은 기존 완료본 가져오기와 서버 로컬 D 캐시 경로만 제거한 새 실행용 설정입니다. CUDA 가속은 활성화되어 있습니다. CPU 실험에서는 별도 설정 사본의 `performance020.exact_cuda`를 false로 바꿀 수 있습니다. `--resume`는 같은 실행의 중단 지점 복구만 지원합니다. 과거 다른 실행의 완료본을 가져오는 옵션은 제거했으며 해당 설정·산출물은 명시적으로 거부합니다.

서버에서 SSH 연결과 독립적으로 실행하려면, user systemd와 linger가 준비된 Linux 환경에서 저장소 절대 경로와 가상환경 Python을 명시합니다:

```bash
systemd-run --user --unit=eafd-synthesis-new --collect \
  --property=WorkingDirectory=/absolute/path/EAFD \
  /absolute/path/EAFD/.venv/bin/python Synthesis/run_production.py \
  --bundle /absolute/path/Synthesis_Data \
  --output /absolute/path/new_production \
  --config configs/synthesis_2048.json --policy configs/synthesis_policy.json \
  --workers 32 --positive 20000 --negative 2000 --mode production
```

자동 재시작은 설정하지 않습니다. 과거 서버 전용 감독 코드는 제외했으며, 현재 서버 경로를 위 명령에 직접 연결합니다.

## 3. 캐시와 학습

`tools/cache/build_cache_22000.py`는 생성 완료 manifest·completion·실제 종료 기록을 SHA-256과 크기로 대조한 다음 캐시를 만듭니다. 다음 명령으로 필요한 인자를 확인하고, 실제 완료 기록의 경로·해시·크기를 전달합니다:

```bash
python tools/cache/build_cache_22000.py --help
```

필수 항목은 `--source`, `--output`, `--actual-return`과 `--manifest-sha256/--manifest-bytes`, `--completion-sha256/--completion-bytes`, `--actual-return-sha256/--actual-return-bytes`입니다. 읽기 불가·미완성 자료를 완성 캐시처럼 처리하지 않습니다. 생성 캐시는 2048 해상도이며, 모델용 회색조 변환에서도 확대 배율은 1.0입니다.

이미 완성된 native22k 캐시가 있으면 새 10에폭 실행용 경로를 연결합니다:

```bash
python tools/prepare_training.py \
  --cache /absolute/path/native22k_cache \
  --output /absolute/path/new_training \
  --spec runs/specs/training.json

torchrun --standalone --nproc_per_node=2 \
  Model/training/run_training_22000.py --spec runs/specs/training.json
```

분할은 보존된 양성·음성별 90/10, 배치는 GPU당 14장, 처음부터 10에폭입니다. 연결 유지가 필요하면 위 torchrun 전체를 systemd user 서비스로 실행합니다. 준비 도구는 코드·분할 해시를 검사하고 새 JSON만 저장하며 학습을 실행하지 않습니다.

추가 학습과 검증 PNG 출력 코드도 포함했습니다. 새 실행에서 추가 학습하려면 그 실행의 checkpoint·binding·completion·cache·split·현재 11개 code refs를 실제 파일 기준으로 연결해야 합니다. 과거 패키지 23개를 전제한 서버 전용 설정 사본은 제외했습니다. 현재 epoch 28 추론에 필요한 원래 학습 binding은 승인 체크포인트 검증을 위해 그대로 보존하며, 추가 학습이나 확률 재-fit 없이 사용할 수 있습니다.

## 4. 현재 epoch 28 원본 추론

별도 보관한 승인 체크포인트의 SHA-256은 `c507fb48bbda364eed389865c45bf07e85a93f0d223995461b44d7b68c93ce39`입니다. 준비 도구는 다른 체크포인트를 거부합니다.

```bash
python tools/prepare_inference.py \
  --checkpoint /absolute/path/checkpoints/epoch_0028.pt \
  --output /absolute/path/new_inference \
  --spec runs/specs/inference.json

python Model/inference/package/infer_current_001.py \
  --spec runs/specs/inference.json --device cuda:0 \
  --image /absolute/path/example.jpg
```

`--image`를 여러 번 쓰거나 `--manifest`로 원본 목록을 전달합니다. manifest 형식은 `{"rows": [...]}`이며 각 row에는 안전한 고유 `id`, 절대 `path`, 실제 원본의 `sha256`·`bytes`, 표시용 `category`를 넣습니다. 범주는 점수에 사용하지 않습니다. 원본이 실제로 읽히지 않으면 SKIPPED 기록을 남기고 건너뜁니다. 원본 해시가 달라진 오류는 데이터 무결성 문제로 구분합니다.

`--validate-only`를 붙이면 체크포인트·정책·코드·입력 계약을 검사하고 모델 추론을 실행하지 않습니다. 정책 자체 검사는 다음과 같습니다:

```bash
python Model/inference/package/infer_current_001.py --self-check
python tools/verify_release.py
```

## 마스크 읽기

합성 RGBA PNG는 R=C, G=F, B=G, A=D입니다. 현재 원본 추론은 별도의 membership 비트 값 C=1, F=2, G=4, D=8도 사용합니다. 두 저장 형식을 혼동하지 마세요. 요인이 겹치면 여러 채널/비트가 동시에 켜집니다.
