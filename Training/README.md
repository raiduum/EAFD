# EAFD segmentation training

학습·데이터 준비·평가·추론의 실행 코드는 **`train_eafd.py` 한 파일**에 있습니다. 기존 합성 이미지, 원본, 요인 마스크, RawSynthesis 코드는 수정하지 않습니다. 학습용 인덱스·캐시·checkpoint·예측은 별도 출력 디렉토리에 저장합니다.

## 구현 범위와 출력 의미

- 입력은 RGB이며, 기본 학습 단위는 512×512 타일입니다. 데이터셋의 기본 샘플은 manifest의 **이미지 한 장**이지 요인별 PNG 파일이 아닙니다.
- 출력은 순서가 고정된 **C, F, G, D 네 개의 독립적인 sigmoid 채널**입니다. 서로 중첩될 수 있으므로 상호배타적인 softmax 분류가 아닙니다.
- EAFD 이진 마스크는 최종 네 요인 이진 마스크의 **정확한 OR 합집합**입니다. 독립적인 다섯 번째 요인으로 학습하지 않습니다.
- ConvNeXt V2-Base의 사전학습 stem과 네 stage를 encoder로 사용합니다. 분류용 global average pooling과 classifier는 분할 경로에서 사용하지 않고 stage별 공간 특징을 skip decoder로 전달합니다. 선택적인 얕은 detail branch와 C refinement는 추가 학습되는 분할 구성 요소입니다.
- 이 버전은 **segmentation만 구현**합니다. C 이미지 등급 head, H/M/L 자동 판정 및 물리적으로 보정된 초기동해 확률은 구현하지 않았습니다. sigmoid 값은 분할 모델의 출력값이지 실험적으로 검증된 동해 확률이나 기존 주석 점수가 아닙니다.
- 추론 결과는 `*_C.png`, `*_F.png`, `*_G.png`, `*_D.png`, `*_EAFD.png`처럼 **H/M/L이 없는 raw mask**입니다. 예측 디렉토리에 별도로 저장하며 기존 `*_C_H.png` 등의 H/M/L 주석으로 가장하지 않습니다.

기존 합성 manifest의 C 점수는 `C_source_max_after_geometry_gate_v1` 출처 점수입니다. C 면적률이나 예측 sigmoid 값으로 대체해서는 안 됩니다. F/G/D의 전체 시편 등급도 잘린 타일의 등급으로 그대로 상속하지 않습니다. 기존 0.25/0.5/0.75 규칙은 입력 주석 계약 검증에 사용되며, 모델의 분할 threshold와 별개입니다.

## 환경과 의존성

Python 3.10 이상을 사용합니다. Linux CUDA, CPU, Apple MPS 실행 장치를 명시적으로 선택합니다. 장치마다 지원되는 정밀도와 재현성이 다르므로 같은 checkpoint를 다른 장치에서 실행한다고 비트 단위 동일 결과를 보장하지 않습니다.

서버에 이미 동작하는 PyTorch/CUDA 환경이 있다면 해당 환경을 불필요하게 교체하지 마십시오. 전용 환경에서 아래 의존성을 설치하는 편이 안전합니다. `requirements.txt`는 CUDA wheel 종류를 고르지 않으므로 torch와 torchvision은 해당 호스트에서 서로 맞는 build를 먼저 준비합니다.

```bash
python -m pip install -r /home/sms/workspace/EAFD/Training/requirements.txt
python /home/sms/workspace/EAFD/Training/train_eafd.py --help
```

위 경로는 이 서버의 저장소 경로 예시입니다. 다른 checkout을 사용하면 그 checkout의 절대 경로로 바꿉니다. 테스트는 Python 기본 `unittest`로 실행하므로 pytest 설치가 필요하지 않습니다.

```bash
python -m unittest discover -s /home/sms/workspace/EAFD/Training/tests -v
```

테스트는 작은 임시 fixture와 다운로드 없는 모델 설정으로 계약·연산·재개를 확인합니다. 테스트 통과는 10만 장 본 학습 완료나 실사 정확도 검증을 뜻하지 않습니다.

사전학습 가중치를 처음 사용할 때 다운로드가 필요할 수 있습니다. 기본 모델인 timm의 `convnextv2_base.fcmae_ft_in22k_in1k_384` 가중치에는 **CC-BY-NC-4.0** 라이선스가 명시되어 있습니다. 저장소 코드의 라이선스와 사전학습 가중치의 조건은 별도로 확인해야 하며, 상업적 이용에 제한 없는 가중치라고 가정하면 안 됩니다. [가중치 모델 카드](https://huggingface.co/timm/convnextv2_base.fcmae_ft_in22k_in1k_384), [원 프로젝트 라이선스](https://github.com/facebookresearch/ConvNeXt-V2/blob/main/LICENSE).

## 데이터 준비 원칙

`prepare`는 합성하거나 마스크를 재판정하는 구간이 아닙니다. manifest를 읽고 입력 계약을 검사하여 이미지 단위 train/validation 인덱스를 만듭니다. 원본 데이터셋은 그대로 둡니다.

- 분할된 `synthetic_manifest_1.jsonl`, `synthetic_manifest_2.jsonl` 같은 manifest도 스트리밍하여 읽습니다. 요인별 파일명 glob으로 학습 샘플을 추정하지 않습니다.
- 음성 이미지도 manifest의 정식 샘플입니다. 기준상 출력하지 않은 요인 마스크는 학습 시 해당 채널의 영 마스크로 취급합니다. 존재해야 하는 마스크 파일의 누락을 음성으로 조용히 바꾸어서는 안 됩니다.
- 시편 ROI는 prepared background manifest 또는 명시적 ROI 디렉토리에서 공급합니다. 이미지 사각형 전체를 시편 분모로 대체하지 않습니다.
- 원본 합성 PNG의 검정 전경은 학습 tensor에서 양성 `1`로 변환합니다. 요인 마스크·ROI·RGB의 공간 변환은 정렬을 유지해야 합니다.
- 인덱스와 캐시는 원본 파일을 수정하는 것이 아니라 학습용 파생 자료입니다. 다른 데이터셋·분할·경로의 인덱스나 캐시를 이름만 바꾸어 재사용하지 마십시오.

### 1. 100,000장 인덱스 준비

아래는 현재 서버의 합성 데이터와 Normal background manifest를 사용하는 경로 예시입니다. `--index-dir`는 새 경로를 지정합니다. 준비 완료 인덱스가 이미 있으면 덮어쓰지 않습니다. 준비 작업은 manifest만 요약하는 것이 아니라 RGB/마스크/ROI를 디코딩하여 계약을 검사하므로 시간이 걸립니다.

```bash
python /home/sms/workspace/EAFD/Training/train_eafd.py prepare \
  --data-dir /home/sms/workspace/data/Raw_data/synthetic_output/normal_Frozen_v115_100000 \
  --background-manifest /home/sms/workspace/data/Raw_data/eafd_work_v050/Normal/background_manifest.json \
  --index-dir /home/sms/workspace/data/Raw_data/training_indexes/frozen_100k_v1 \
  --train-count 90000 --val-count 10000 --seed 42 \
  --prepare-workers 4 --verify-hashes
```

출력은 `dataset.json`, `records.jsonl`, `splits.json`, `rois/`입니다. `dataset.json`의 분할 건수 및 `source_overlap`을 확인합니다. 선택된 전체 기록 수는 `train-count + val-count`와 같아야 합니다. canonical manifest와 numbered manifest가 동시에 있으면 중복 읽기 방지를 위해 `--manifests`로 사용할 한 세트를 지정해야 합니다. 생략하면 번호별 manifest도 자동 발견합니다. 인덱스에 복사된 ROI는 절대 경로로 참조하므로 완성된 인덱스 디렉토리를 이동하지 마십시오. 이동이 필요하면 새 위치에 다시 `prepare`합니다.

원래 background bank를 이동했다면 `--background-artifact-root`로 옮긴 bank 경로를 지정합니다. 경로를 맞추려고 기존 manifest의 내용이나 hash를 임의 수정하지 마십시오. background manifest 대신 `--roi-dir`를 사용할 때는 `<synthetic_id>_ROI.png`가 필요합니다. **ROI는 원본 RGB와 같은 해상도, 0/255 이진값, 흰색이 시편**입니다. 검정색이 양성인 요인 마스크와 극성이 반대입니다.

## 캐시: 성능과 메모리

캐시는 **증강하기 전**의 lossless RGB와 요인·ROI 정보를 저장합니다. 고정된 증강 타일을 캐시하는 방식이 아닙니다. 학습 epoch가 바뀌면 해당 epoch의 샘플링·증강이 다시 적용되고, 평가·추론은 무작위 학습 증강을 적용하지 않습니다.

| 모드 | 저장 위치 | 주의사항 |
|---|---|---|
| `none` | 영구 decode 캐시 없음 | 반복 PNG 디코딩 비용이 발생합니다. RAM 사용량이 0이라는 뜻은 아닙니다. |
| `ram` | DataLoader worker별 크기 제한 캐시 | 기본 한도는 worker당 256 MiB입니다. 전체 데이터셋을 RAM에 올리지 않습니다. |
| `disk` | lossless RGB와 packed mask/ROI `.npy`, mmap 읽기 | 저장 공간을 먼저 확인해야 합니다. mmap도 OS page cache와 페이지 fault 비용을 사용합니다. |

RAM 모드의 decode 캐시 상한은 대략 `worker 수 × worker별 cache MiB`이며 DDP에서는 프로세스/rank 수만큼 추가됩니다. 학습·검증 loader의 worker는 별도이므로 두 loader를 유지하면 각각의 캐시가 추가됩니다. 이 외에 prefetch queue, batch tensor, Python 인덱스, pinned memory, 모델 및 optimizer 메모리가 필요합니다. `persistent_workers`를 사용할 때 worker 캐시가 다음 epoch에도 유지된다는 것은 캐시 크기 제한이 사라진다는 뜻이 아닙니다. 10만 장을 섞어서 순회할 때 작은 RAM 캐시는 이전 epoch의 모든 디코딩을 생략하지 못하며, 장기 반복 디코딩 감소를 원하면 공간을 확보한 뒤 disk 모드를 사용합니다.

1024×1024 이미지 100,000장을 RGB uint8 3 byte + 요인/ROI packed byte 1개로 저장하면 **약 390.6 GiB**의 배열 공간이 필요합니다. `.npy` 헤더·인덱스·파일시스템 여유 공간·checkpoint는 별도입니다. 압축 PNG 폴더보다 캐시가 훨씬 클 수 있습니다. 공간이 부족하면 RAM 또는 `none` 모드로 시작하십시오.

disk 모드는 학습 명령에 `--cache-mode disk --cache-dir /별도/캐시/경로`를 지정하면 필요할 때 생성합니다. 인덱스를 새로 만드는 단계에서 미리 모두 채우려면 위 `prepare` 명령에 같은 두 옵션과 `--build-cache`를 추가합니다. 이미 만들어진 인덱스 위에 `prepare`를 다시 실행하는 방법은 아닙니다. 학습의 `--data-dir`는 데이터가 이동했을 때 원본 RGB/마스크 루트만 명시적으로 재지정하는 옵션입니다.

### 2. 단일 GPU 학습

아래는 Bash 예시입니다. Base 모델과 detail/C refinement를 모두 켠 구성으로 시작하며, 두 추가 분기는 각각 `--no-detail-branch`, `--no-c-refinement`로 끄고 비교할 수 있습니다. 기본값은 둘 다 꺼져 있습니다. 이 구성의 우수성을 미리 보장하지 않으며, 같은 분할·seed에서 비교해야 합니다. `--output-dir`는 새 경로를 사용합니다.

```bash
eafd_train_args=(
  --index-dir /home/sms/workspace/data/Raw_data/training_indexes/frozen_100k_v1
  --output-dir /home/sms/workspace/data/Raw_data/training_runs/base_detail_c_v1
  --encoder convnextv2_base.fcmae_ft_in22k_in1k_384
  --pretrained --detail-branch --c-refinement
  --device cuda --gpu-ids 0 --precision fp16
  --epochs 50 --batch-size 2 --grad-accum 4 --tiles-per-image 1
  --tile-size 512 --tile-stride 256 --val-batch-size 2
  --num-workers 4 --worker-threads 1 --cpu-threads 4
  --cache-mode ram --ram-cache-mb 256
  --optimizer adamw --encoder-lr 1e-5 --lr 1e-4
  --save-every-steps 250 --seed 42
)
python /home/sms/workspace/EAFD/Training/train_eafd.py train "${eafd_train_args[@]}"
```

이 예시의 유효 배치는 보통 `2 × 4 = 8`타일입니다. 메모리에 맞는 batch는 GPU별로 다르므로 예시가 OOM 없이 실행됨을 보장하지 않습니다. 메모리가 부족하면 **새 실행에서** `--batch-size`를 줄이거나 `--gradient-checkpointing`을 검토합니다. CPU는 `--device cpu --precision fp32`, Mac은 `--device mps --precision fp32`로 변경하고 CUDA 전용 `--gpu-ids`를 제거합니다.

주요 설정은 모두 해당 하위 명령의 `--help`에서 확인합니다. loss의 `--factor-weights`, `--pos-weights`, 분할의 `--thresholds`는 항상 **C F G D** 순서입니다. `--crop-c-probability`는 C가 있는 이미지에서 C 중심 crop을 선택할 확률이지 이미지에 없던 C/F/G/D를 생성하거나 요인 동반을 강제하는 옵션이 아닙니다. `--brightness`, `--contrast`, `--saturation`은 학습 타일에 적용하는 증강으로, 합성 코드의 국소 동해 명도 합성 정책을 바꾸지 않습니다.

### 3. 재개 및 다중 GPU

같은 Bash 세션에서 위 배열을 유지했거나 동일한 배열을 복원했다면 다음과 같이 재개합니다. `latest.pt`는 마지막 저장 시점의 상태이며 `best.pt`는 validation의 요인별 양성 이미지 Dice 평균으로 선택합니다. 최초 validation 전에는 `best.pt`가 없을 수 있습니다.

```bash
python /home/sms/workspace/EAFD/Training/train_eafd.py train "${eafd_train_args[@]}" --resume latest
```

계획된 일시 정지는 학습 명령 끝에 `--max-steps 20`처럼 **전체 optimizer step 상한**을 지정하고, 이어갈 때 같은 명령에 `--resume latest --max-steps 0`을 사용합니다. `--max-steps`는 이번 실행에서 추가할 step 수가 아닙니다. SIGINT/SIGTERM도 가능한 다음 안전한 경계에서 checkpoint를 저장하지만 강제 종료·전원 장애에서는 마지막 저장 이후 작업이 사라질 수 있습니다. 검증 직전에도 학습 완료 상태를 저장합니다. 검증 도중 중단한 경우 부분 점수를 best에 반영하지 않으며, 재개 시 완료된 학습 대신 해당 epoch의 검증을 다시 수행합니다. DDP에서는 다른 rank가 처리 중인 이미지가 끝날 때까지 중단 전파를 기다릴 수 있습니다.

재개에는 코드 파일·라이브러리 버전·데이터 fingerprint·장치 종류·rank 수·모델·학습/validation 정책의 일치가 필요합니다. `epochs`, batch, accumulation, tile, LR, threshold, validation 제한 등을 바꿔 놓고 단순히 `--resume`만 붙이지 마십시오. `--limit-val`이나 `--train-steps-per-epoch`로 축소한 smoke run은 본 학습과 별도 출력 경로를 사용합니다. 정확한 재개에는 원래 명령과 환경을 보관해야 합니다.

GPU 두 장을 쓰는 **별도 실행**의 예시는 다음과 같습니다. GPU ID 및 rank 수는 실제 장비에 맞춥니다. 단일 GPU checkpoint를 두 rank로 정확히 이어가는 명령은 아닙니다. MPS에는 DDP를 사용하지 않습니다.

```bash
torchrun --standalone --nproc_per_node=2 \
  /home/sms/workspace/EAFD/Training/train_eafd.py train \
  --index-dir /home/sms/workspace/data/Raw_data/training_indexes/frozen_100k_v1 \
  --output-dir /home/sms/workspace/data/Raw_data/training_runs/base_detail_c_ddp_v1 \
  --detail-branch --c-refinement --device cuda --gpu-ids 0,1 --precision fp16 \
  --epochs 50 --batch-size 2 --grad-accum 4 --tile-size 512 \
  --num-workers 4 --worker-threads 1 --cache-mode ram --ram-cache-mb 256
```

위 예시의 유효 배치는 보통 16타일이며 decode cache는 최대 `2 ranks × 4 workers × 256 MiB = 2 GiB`입니다. 이것은 전체 RAM/GPU 메모리 상한이 아닙니다. worker가 0이면 데이터 읽기와 RAM 캐시는 rank의 메인 프로세스에서 동작합니다.

## 학습과 재개 시 주의사항

배치 크기는 512 타일 기준입니다. gradient accumulation은 여러 micro-batch의 gradient를 모아 optimizer를 갱신합니다. DDP에서 유효 배치 크기는 일반적으로 `rank당 batch × accumulation × rank 수`이며 마지막 불완전 배치는 별도로 고려해야 합니다. worker 수와 CPU thread 수를 무조건 높이면 데이터 디코딩과 다른 프로세스가 경쟁할 수 있습니다.

encoder와 새 decoder/head는 다른 학습률을 사용합니다. encoder를 미세조정하면서 새 head에 더 큰 학습률을 주는 것이 출발 설정이지 정확도 향상을 보장하는 규칙은 아닙니다. 실사 성능에 대한 결론은 별도 검증 이후에 내려야 합니다.

재개 checkpoint는 모델 가중치뿐 아니라 optimizer, scaler, RNG, 샘플 진행 상태와 인덱스/설정 식별 정보까지 함께 다룹니다. 안전한 optimizer 갱신 경계 이후부터 재개하며, 저장되지 않은 마지막 연산은 다시 수행될 수 있습니다. 학습 중간의 `.tmp` 파일을 완성 checkpoint로 취급하지 마십시오. 분할·모델·seed 등 재개 계약이 맞지 않는 경우 새 실행으로 시작해야 합니다.

**직접 생성했거나 출처를 신뢰하는 checkpoint만 로드하십시오.** optimizer·RNG 상태를 포함하는 학습 checkpoint는 단순 tensor 파일과 다르며, 임의의 외부 파일을 로드하면 코드 실행 위험이 있을 수 있습니다. checkpoint 호환성은 데이터·코드·장치·프로세스 구성까지 함께 기록하여 판단합니다.

## 평가, 추론, 검증 누출

평가·추론은 전체 이미지를 중첩 타일로 나누어 처리한 뒤 공간적으로 결합합니다. 전체 이미지를 무조건 512×512로 축소해 C를 지우는 방법과 다릅니다. 요인별 probability map을 재조립하고 threshold를 적용한 다음 EAFD를 정확한 OR로 만듭니다. 지표는 가능한 한 전체 시편에서 보고, C가 큰 F/G/D 영역의 평균 지표에 가려지지 않도록 요인별로 확인합니다.

### 4. 합성 validation 전체 평가

```bash
python /home/sms/workspace/EAFD/Training/train_eafd.py evaluate \
  --index-dir /home/sms/workspace/data/Raw_data/training_indexes/frozen_100k_v1 \
  --checkpoint /home/sms/workspace/data/Raw_data/training_runs/base_detail_c_v1/best.pt \
  --split val --device cuda --gpu-ids 0 --precision fp16 \
  --tile-size 512 --tile-stride 256 --val-batch-size 2 \
  --thresholds 0.5 0.5 0.5 0.5 --num-workers 4 \
  --cache-mode ram --ram-cache-mb 256 \
  --output /home/sms/workspace/data/Raw_data/training_runs/base_detail_c_v1/validation_full.json
```

`evaluate`는 현재 준비된 `train` 또는 `val` split만 지원합니다. 실사 test의 정답 주석을 읽어 점수화하는 별도 모듈은 아직 없습니다. 실사 RGB의 예측 자체는 아래 `predict`로 가능합니다. 평가 JSON은 요인별 및 EAFD 지표와 사용한 threshold/타일 조건을 기록합니다. threshold를 validation에서 선택했다면 그 값을 별도 실사 test 전에 고정합니다.

### 5. 실제 RGB와 시편 ROI 추론

아래 `real_test_rgb`와 `real_test_roi`는 **사용자가 준비할 경로 예시**이며 자동 생성된 폴더가 아닙니다. RGB 전용 입력 폴더와 별도 ROI 폴더를 사용하십시오. 마스크 PNG가 섞인 폴더를 `--input`에 지정하면 마스크도 입력 이미지로 읽을 수 있습니다.

```bash
python /home/sms/workspace/EAFD/Training/train_eafd.py predict \
  --checkpoint /home/sms/workspace/data/Raw_data/training_runs/base_detail_c_v1/best.pt \
  --input /home/sms/workspace/data/Raw_data/real_test_rgb \
  --roi-dir /home/sms/workspace/data/Raw_data/real_test_roi \
  --output-dir /home/sms/workspace/data/Raw_data/training_predictions/real_test_v1 \
  --device cuda --gpu-ids 0 --precision fp16 \
  --tile-size 512 --tile-stride 256 --val-batch-size 2 \
  --thresholds 0.5 0.5 0.5 0.5 --save-probabilities
```

각 `example.jpg`에는 동일 해상도의 `example_ROI.png`가 필요합니다. ROI는 흰색 시편/검정 배경의 이진 이미지이며 빈 ROI는 허용하지 않습니다. 한 장만 예측할 때는 `--input /절대/경로/example.jpg --roi /절대/경로/example_ROI.png`를 사용할 수 있습니다. 출력 폴더는 비어 있어야 하며 입력끼리 같은 파일 stem이 중복되어서는 안 됩니다.

`raw_masks/`에 검정 양성/흰색 배경의 다섯 마스크를 저장합니다. raw segmentation 출력이므로 영 마스크도 저장하며, 기존 주석의 H/M/L 미출력 규칙을 적용한 결과가 아닙니다. JSON의 `score_status`에 등급 미계산 상태가 명시됩니다. optional `.npz`는 C/F/G/D 순서의 probability map이며 이 배열 자체는 시편 밖에서 0으로 잘라낸 값이 아닙니다. 최종 이진 마스크는 ROI 안으로 제한합니다.

입력 합성 데이터가 D⊆F 정책을 명시하면 준비/읽기 단계에서 검증합니다. 반면 모델의 raw 예측에서는 D를 F에 강제로 합치지 않습니다. 평가 및 예측 결과에 D가 F 밖으로 나온 양을 별도 보고하므로, EAFD의 정확한 합집합 일치와 D⊆F의 예측 타당성을 구분해 확인합니다.

### 검증 해석

합성 90,000장 train / 10,000장 validation은 **10만 개의 독립 실물 시편**을 뜻하지 않습니다. 같은 Frozen donor와 Normal 배경이 양쪽 분할에 들어갈 수 있는 image-level 합성 validation은 같은 출처·합성기 조건의 검증입니다. 미지의 실제 시편 일반화 성능과 구분해야 합니다. 같은 합성 이미지에서 나온 타일은 반드시 같은 split에 남겨야 합니다.

출처 독립 검증이 필요하면 원본 donor·background와 가능한 경우 실제 시편 단위로 그룹을 나누어야 합니다. 기존 100,000장을 그대로 유지하면서 정확한 90k/10k와 모든 원본 출처의 완전 분리를 동시에 만족할 수 있다고 가정하지 마십시오. 별도 실사 test는 합성 donor로 사용한 원본 및 같은 실물 시편의 시간·시점 변형과도 분리하고, 모델 선택이나 threshold 조정에 반복 사용하지 않습니다.

분할 결과가 정확하더라도 물리적 초기동해 확증을 대신하지 않습니다. 미출력·합집합·ROI 계약의 일치와 원본 주석 자체의 의미적 타당성은 다른 검증입니다.

## 첫 구현의 실행 검증

- 오프라인 unittest 37개 통과: 데이터 계약, 무손실 캐시, worker별 재현성, 모델/loss, 전체 영상 타일 재조립, 2-rank CPU 분산 학습·검증, 중간 재개 및 검증 중 SIGINT/SIGTERM 처리.
- 작은 fixture에서 연속 학습과 중단 후 재개의 최종 모델 tensor, scheduler 및 best score가 정확히 일치했습니다. 이는 검사한 CPU 환경의 결과이며 CUDA의 비트 동일성을 대신하지 않습니다.
- 기본 timm 사전학습 Base 가중치를 실제 로드하여 detail/C refinement 포함 512×512 입력에서 유한한 `1×4×512×512` 출력을 확인했습니다. Base의 128×128 CPU 역전파·optimizer 갱신과 gradient checkpointing도 확인했습니다.
- 서버의 실제 합성 데이터 12장(9/3 시험 분할)은 원본 hash와 background manifest/ROI를 포함한 `prepare` 검증을 통과했습니다. 이 시험용 인덱스는 본 학습용 90k/10k 인덱스가 아닙니다.
- 그 이후 서버 SSH 연결이 시간 초과되어 **CUDA 학습 실행은 확인하지 못했습니다.** 본 학습 전에 실제 GPU에서 별도 출력 폴더로 `--max-steps 2` 시험을 수행하십시오. 10만 장 전체 준비·본 학습·실사 정확도 평가는 실행하지 않았습니다.
