# EAFD segmentation training

학습·데이터 준비·평가·추론의 실행 코드는 **`train_eafd.py` 한 파일**에 있습니다. 기존 합성 이미지, 원본, 요인 마스크, RawSynthesis 코드는 수정하지 않습니다. 학습용 인덱스·캐시·checkpoint·예측은 별도 출력 디렉토리에 저장합니다.

## 구현 범위와 출력 의미

- 입력은 RGB이며, 기본 학습 단위는 512×512 타일입니다. 데이터셋의 기본 샘플은 manifest의 **이미지 한 장**이지 요인별 PNG 파일이 아닙니다.
- 출력은 순서가 고정된 **C, F, G, D 네 개의 독립적인 sigmoid 채널**입니다. 서로 중첩될 수 있으므로 상호배타적인 softmax 분류가 아닙니다.
- EAFD 이진 마스크는 최종 네 요인 이진 마스크의 **정확한 OR 합집합**입니다. 독립적인 다섯 번째 요인으로 학습하지 않습니다.
- ConvNeXt V2-Base의 사전학습 stem과 네 stage를 encoder로 사용합니다. 분류용 global average pooling과 classifier는 분할 경로에서 사용하지 않고 stage별 공간 특징을 skip decoder로 전달합니다. 선택적인 얕은 detail branch와 C refinement는 추가 학습되는 분할 구성 요소입니다.
- 이 버전은 **segmentation만 구현**합니다. C 이미지 등급 head, H/M/L 자동 판정 및 물리적으로 보정된 초기동해 확률은 구현하지 않았습니다. sigmoid 값은 분할 모델의 출력값이지 실험적으로 검증된 동해 확률이나 기존 주석 점수가 아닙니다.
- 추론 결과는 `*_C.png`, `*_F.png`, `*_G.png`, `*_D.png`, `*_EAFD.png`처럼 **H/M/L이 없는 raw mask**입니다. 학습용 예측 디렉토리에 별도로 저장하며 기존 `*_C_H.png` 등의 검증된 주석으로 가장하지 않습니다.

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

같은 Bash 세션에서 위 배열을 유지했거나 동일한 배열을 복원했다면 다음과 같이 재개합니다. `latest.pt`는 마지막 저장 시점의 상태이며, 위 기본 `joint` 학습의 `best.pt`는 validation의 요인별 양성 이미지 Dice 평균으로 선택합니다. 아래 C 전용 개선 모드의 자동 선택 기준은 별도로 설명합니다. 최초 validation 전에는 `best.pt`가 없을 수 있습니다.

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

## C 개선 워크플로: 기존 baseline을 보존하는 별도 실험

이 절의 `c-refine`은 기존 C logit에 작은 residual을 더하는 보정 실험입니다. 별도의 고해상도 C encoder/decoder를 새로 학습하려면 아래 **독립 고해상도 C 학습 (`c-highres`)** 절을 사용하십시오. 두 모드는 같은 실험을 이어가는 옵션이 아닙니다.

이 절은 **완성된 baseline의 F/G/D 기능을 유지하면서 C 분할만 개선하는 새 실험**입니다. 기존 합성 RGB·요인 마스크·manifest·시편 ROI·train/validation 인덱스를 그대로 사용합니다. `prepare` 재실행, C 마스크 확장·재생성, 합성 데이터 재생성은 필요하지 않습니다. 인덱스는 원본 이미지/마스크 경로를 기억할 뿐 원본을 대체하지 않으므로 해당 파일도 계속 있어야 합니다.

진행 중인 baseline 작업은 중단하거나 수정하지 않습니다. **그 작업이 사용하는 실행 코드·환경·checkpoint 폴더를 교체하지 말고**, C 개선 코드는 별도 checkout에서 사용하십시오. 아래 예시는 baseline이 끝나 `best.pt`가 더 이상 갱신되지 않는 상태를 전제로 합니다. 기존 baseline을 다시 재개할 때는 그때 사용한 원래 코드와 설정을 유지해야 하며, 새 코드로 바꾸어 `--resume`하면 코드 식별 계약이 달라질 수 있습니다.

### 1. 필요한 경로와 선택 사항

| 구분 | 경로/옵션 | 역할 |
|---|---|---|
| 필수 | `--index-dir /home/sms/workspace/data/Raw_data/training_indexes/frozen_100k_v1` | baseline과 동일한 데이터·고정 분할 인덱스 |
| 새 실험에 필수 | `--init-from /home/sms/workspace/data/Raw_data/training_runs/convnextv2_base_v1/best.pt` | encoder만이 아닌 완성된 EAFD 모델 가중치 |
| 필수 | `--output-dir /home/sms/workspace/data/Raw_data/training_runs/convnextv2_base_c_refine_v2` | 새 실험의 비어 있는 출력 폴더; baseline 폴더와 분리 |
| 구버전 checkpoint에 필수 | `convnextv2_base_v1/run.json` | `best.pt`와 같은 폴더에 있는 원래 실행 기록; signature와 데이터 fingerprint 확인 |
| 선택 | `--data-dir` | 원본 RGB/마스크 루트가 이동했을 때만 재지정 |
| 선택 | `--cache-mode disk --cache-dir ...` | 공간을 확보하고 disk 캐시를 사용할 때만 필요; 기본 RAM 캐시는 별도 경로 불필요 |

새 checkpoint에는 데이터 fingerprint를 저장합니다. 구버전 checkpoint에 그 값이 없으면 인접한 원래 `run.json`으로 확인하므로, `best.pt`만 다른 폴더로 복사하지 마십시오. 원래 기록과 fingerprint가 맞지 않으면 초기화를 거부합니다. 오류를 피하려고 `run.json`이나 인덱스를 편집하지 않습니다. `--encoder-checkpoint`는 encoder 전용 초기화이며 이 절의 `--init-from`을 대신할 수 없습니다.

아래는 Bash 예시입니다. `EAFD_c_refinement`는 **새 코드가 있는 별도 checkout의 경로 예시이지 자동 생성되는 폴더가 아닙니다.** 실제 새 checkout 위치에 맞게 첫 줄만 바꾸고, 같은 터미널에서 뒤의 배열·명령을 이어서 사용합니다.

```bash
eafd_c_script=/home/sms/workspace/EAFD_c_refinement/Training/train_eafd.py
```

`audit-c`에는 `scipy`, `scikit-image`가 추가로 필요하며 `Training/requirements.txt`에 명시되어 있습니다. 해당 명령에서만 지연 로드하므로 C 전용 학습의 soft skeleton loss는 이 두 라이브러리를 사용하지 않습니다. 새 checkout용 환경에 필요한 의존성을 준비하되, 진행 중인 baseline의 PyTorch/CUDA 환경을 교체하지 마십시오.

### 2. 먼저 원본 C 마스크와 baseline 예측 확인

`audit-c`는 기존 인덱스에서 C 크기 순위로 층화한 **최대 24개 C 양성**과 고정 seed로 선택한 **최대 8개 C 부재** 표본을 확인합니다. `--negative-samples 8`은 C가 없는 표본 수이며, F/G/D가 있는 표면 손상 표본도 포함할 수 있습니다. 전 요인이 없는 완전 음성만 8개 고르는 옵션이 아닙니다. 해당 split의 후보가 부족하면 실제 표본 수가 요청보다 적습니다.

```bash
eafd_c_audit_args=(
  --index-dir /home/sms/workspace/data/Raw_data/training_indexes/frozen_100k_v1
  --split val --samples 24 --negative-samples 8 --seed 42
  --tile-size 512 --tile-stride 256 --thresholds 0.5 0.5 0.5 0.5
)

# checkpoint 없이 실행: 기존 RGB와 정답 C 마스크의 기하·출처만 확인
python "$eafd_c_script" audit-c "${eafd_c_audit_args[@]}" \
  --output-dir /home/sms/workspace/data/Raw_data/analysis_reports/c_source_v2

# 동일 표본에서 baseline 예측도 확인
python "$eafd_c_script" audit-c "${eafd_c_audit_args[@]}" \
  --checkpoint /home/sms/workspace/data/Raw_data/training_runs/convnextv2_base_v1/best.pt \
  --device cuda --precision fp16 --val-batch-size 2 \
  --output-dir /home/sms/workspace/data/Raw_data/analysis_reports/c_baseline_v2
```

source-only의 필수 경로는 `--index-dir`와 `--output-dir` 두 개입니다. `--checkpoint`를 추가해야 모델을 로드하여 예측합니다. 기본 장치/정밀도는 CPU/fp32이며, 위 GPU 예시는 해당 장치가 준비된 경우 사용합니다. 모델끼리 비교할 때는 장치·정밀도·타일·threshold도 동일하게 맞추십시오. `audit-c`는 단일 프로세스와 `none`/`ram` 캐시만 지원합니다.

각 출력 폴더의 `index.html`을 열면 RGB·정답 C·선택적 예측 C를 원래 해상도로 비교할 수 있습니다. `report.json`과 `samples/*.json`에는 출처, C 픽셀 수·시편 면적률, 연결 요소, skeleton 길이·폭 근사, 선택적 예측 비교 지표가 기록됩니다. 원본·인덱스·ROI 및 지정한 checkpoint의 선택된 관련 파일 SHA256를 전후 비교합니다. 출력은 원본 데이터·인덱스 밖의 **새 폴더**에만 저장하며 기존 audit 결과도 덮어쓰지 않습니다.

이것은 **자동 라벨 수정 기능이 아닙니다.** 1~2픽셀 tolerance, skeleton/clDice, threshold sweep은 위치 오차·끊김을 조사하는 보조 진단입니다. 기존 strict IoU/Dice를 완화된 점수로 대체하지 않고, 얇거나 끊긴 마스크를 자동으로 오주석이라고 판정하지 않습니다. 폭·길이는 영상 픽셀 기반 근사이지 물리 균열 폭/길이가 아니며, 동해 확증·H/M/L·전체 데이터의 요인 발생 비율을 제공하지 않습니다. 정답 재검토가 필요한 표본은 사람의 별도 검토 목록으로 관리합니다.

### 3. C 전용 추가 학습 시작

`--train-mode c-refine`은 baseline의 stem·4 stages·공유 decoder·기존 detail branch·요인 출력층을 모두 동결하고 평가 모드로 유지합니다. **원해상도 RGB, decoder 특징, 초기 C logit을 받는 C residual refiner만 학습**합니다. baseline에 C refiner가 없으면 마지막 출력층을 0으로 초기화하여 baseline C 예측에서 시작하고, 이미 있으면 그 가중치도 상속합니다. F/G/D logit 계산은 바꾸지 않으며, EAFD는 바뀐 C와 유지된 F/G/D의 정확한 합집합으로 다시 만들어집니다. 동일 입력·추론 조건에서 F/G/D 보존도 확인하고, 장치·정밀도 변화에 의한 수치 차이를 학습 변경과 혼동하지 마십시오.

구조는 checkpoint에서 자동 상속합니다. 기존 모델에 없던 공유 `--detail-branch`를 이 단계에서 켜거나 decoder 채널을 바꾸면 완전한 baseline 상속이 아니므로 거부합니다. `--encoder`, `--pretrained`, `--detail-branch`, `--c-refinement` 등을 다시 지정할 필요가 없습니다. `c-refine`에서 C loss 가중치는 자동으로 `1 0 0 0`이 됩니다. C 부재 표본도 BCE로 학습하여 오검출을 억제하며, C 중심 crop은 C가 실제로 있는 표본에서만 선택합니다.

첫 비교 설정은 **C BCE+Dice에 soft-clDice 보조 loss 0.1**, skeleton 반복 10, C 중심 crop 확률 0.5, 10 epochs, warmup 1 epoch입니다. 개선을 보장하는 최적값이 아니라 baseline과 비교할 출발점입니다.

```bash
eafd_c_train_args=(
  --index-dir /home/sms/workspace/data/Raw_data/training_indexes/frozen_100k_v1
  --output-dir /home/sms/workspace/data/Raw_data/training_runs/convnextv2_base_c_refine_v2
  --train-mode c-refine --selection-metric auto
  --device cuda --precision fp16
  --epochs 10 --warmup-epochs 1 --batch-size 2 --grad-accum 4
  --tile-size 512 --tile-stride 256 --val-batch-size 2
  --c-topology-weight 0.1 --c-skeleton-iterations 10 --crop-c-probability 0.5
  --optimizer adamw --lr 1e-4 --seed 42
  --num-workers 4 --worker-threads 1 --cpu-threads 4
  --cache-mode ram --ram-cache-mb 256 --save-every-steps 250
)

python "$eafd_c_script" train "${eafd_c_train_args[@]}" \
  --init-from /home/sms/workspace/data/Raw_data/training_runs/convnextv2_base_v1/best.pt
```

`--init-from`은 모델 가중치와 구조·분할 출처를 상속할 뿐, **optimizer·scheduler·scaler·RNG·epoch/batch cursor는 새 실험으로 시작**합니다. baseline의 마지막 epoch를 이어 세지 않습니다. 이 모드에서 `--lr`는 C refiner에 적용되며 동결된 encoder는 갱신하지 않습니다. 메모리에 맞는 batch와 실행 시간은 작은 별도 시험 후 결정하고, 그 시험을 본 실험과 같은 출력 폴더에서 혼용하지 마십시오.

`--selection-metric auto`는 `c-refine`에서 **전체 validation의 strict C IoU**로 `best.pt`를 고릅니다. C 부재 영상의 C 오검출도 포함합니다. `joint`의 자동 기준은 기존 요인별 양성 이미지 Dice 평균이며, 기존 요인별 IoU/Dice 등 지표 자체는 유지됩니다. C 보조 loss나 audit의 tolerance/clDice 값으로 best를 고르는 방식이 아닙니다. C 양성이 없는 validation으로 C IoU 선택을 시도하면 오류가 납니다.

보조 loss 효과를 분리하려면 같은 baseline·index·seed·10 epochs·crop 조건을 유지하고 **새 출력 폴더** `convnextv2_base_c_refine_no_topology_v2`에서 `--c-topology-weight 0`으로 다시 초기화하여 비교합니다. 나머지 조건을 함께 바꾸면 topology loss의 효과를 분리하기 어렵습니다. 가중치 0은 보조 loss를 끄는 것이지 C refiner 학습을 끄는 옵션은 아닙니다. soft skeleton은 loss 계산용 연산이며 원본 정답을 넓히거나 저장된 마스크를 바꾸지 않습니다.

### 4. 같은 C 실험의 재개와 결과 확인

처음 사용한 배열을 그대로 유지하거나 동일하게 복원한 다음, **`--init-from` 대신** `--resume latest`를 사용합니다. 두 옵션은 동시에 사용할 수 없습니다.

```bash
python "$eafd_c_script" train "${eafd_c_train_args[@]}" --resume latest
```

이는 `convnextv2_base_c_refine_v2/latest.pt`의 optimizer·RNG·cursor까지 재개합니다. baseline의 `latest.pt`를 C 실험의 재개 대상으로 지정하지 마십시오. C 실험에서도 코드·라이브러리·분할·train-mode·loss·epoch·학습률·validation 선택 정책 등의 재개 계약이 일치해야 합니다. `--max-steps`로 멈춘 실행이면 기존 설명처럼 상한을 늘리거나 `--max-steps 0`으로 해제합니다.

학습 후 같은 표본을 확인하고, 전체 validation도 평가합니다.

```bash
python "$eafd_c_script" audit-c "${eafd_c_audit_args[@]}" \
  --checkpoint /home/sms/workspace/data/Raw_data/training_runs/convnextv2_base_c_refine_v2/best.pt \
  --device cuda --precision fp16 --val-batch-size 2 \
  --output-dir /home/sms/workspace/data/Raw_data/analysis_reports/c_refined_v2

python "$eafd_c_script" evaluate \
  --index-dir /home/sms/workspace/data/Raw_data/training_indexes/frozen_100k_v1 \
  --checkpoint /home/sms/workspace/data/Raw_data/training_runs/convnextv2_base_c_refine_v2/best.pt \
  --split val --device cuda --precision fp16 \
  --tile-size 512 --tile-stride 256 --val-batch-size 2 \
  --thresholds 0.5 0.5 0.5 0.5 \
  --output /home/sms/workspace/data/Raw_data/training_runs/convnextv2_base_c_refine_v2/validation_full.json
```

baseline과 보조 loss 0 실험도 checkpoint 및 평가 출력 경로만 각 실험에 맞춰 같은 조건으로 평가합니다. **전체 validation의 strict C IoU·Dice·precision/recall·C 부재 오검출**, F/G/D 보존, EAFD 합집합을 함께 확인하십시오. 24+8 audit 표본에서 좋아 보인다는 것만으로 전체 성능 향상을 결론내리지 않습니다. `evaluate`의 기본 요약 `selection_score`는 기존 macro positive Dice이므로, C 실험끼리 비교할 때는 `factors.C.iou`를 확인합니다. threshold sweep으로 후속 설정을 고르면 validation에서만 선택하고 독립 실사 test 전에는 고정합니다.

## 독립 고해상도 C 학습 (`c-highres`)

### 1. 무엇이 달라지고 무엇이 유지되는가

`c-highres`는 작은 residual 보정만으로 C 학습이 정체되는 경우 비교할 **별도의 C 분할 구조**입니다. 원본 RGB의 512×512 타일을 stride 1/2/4의 학습 가능한 C 전용 encoder에 넣고, 동결한 ConvNeXt V2-Base의 네 stage 특징을 문맥 정보로 결합하여 **독립 C decoder**에서 원해상도 C logit을 예측합니다. 기존 C logit에 보정값을 더하는 구조가 아닙니다.

| 항목 | 기존 `c-refine` | 새 `c-highres` |
|---|---|---|
| C 학습 경로 | RGB·공유 decoder 특징·초기 C logit을 받는 residual refiner | stride 1/2/4 C encoder + 네 Base stage 문맥 결합 + 독립 C decoder |
| 처음 경로를 추가할 때의 C 결과 | 새 residual이 0이면 baseline C와 같음 | C 경로를 새로 초기화하므로 baseline C와 같다는 보장 없음 |
| F/G/D | 공유 본체를 동결하고 기존 출력 유지 | 공유 본체를 동결하고 기존 출력 유지 |
| 기존 시험의 5,393개 파라미터 | 당시 `detail_channels=16` residual 설정의 수치 | 이 수치를 적용하면 안 됨; 새 구조의 실제 파라미터·메모리 확인 필요 |

기존 `--detail-branch`는 공유 decoder에 연결되는 보조 분기입니다. 새 C encoder/decoder와 다른 옵션이며, `c-highres`를 쓰기 위해 baseline에 없던 `--detail-branch`를 켜지 않습니다. baseline의 공유 구조는 그대로 상속합니다. 기본 새 C 채널은 `32 64 128`, 문맥 채널은 `32`, C head bias의 초기 prior 설정은 `0.01`입니다. 이 값은 초기화 설정이지 물리적으로 보정된 동해 확률·C 면적 비율·H/M/L 점수가 아닙니다. 초반 C 결과는 baseline보다 낮을 수도 있으며, 학습 후 고정 validation으로 비교해야 합니다.

공유 Base·decoder·F/G/D 경로는 동결하고 평가 모드로 유지하며 C 전용 경로만 학습합니다. **동일 입력·같은 실행 조건에서는 F/G/D 함수와 출력의 보존**이 목표입니다. 구현 검증에서는 공유 tensor와 F/G/D 출력의 비트 일치도 확인하고, 장치·정밀도·라이브러리를 바꾼 결과까지 비트 동일하다고 해석하지 않습니다. C는 새로 예측하므로 EAFD 합집합도 달라질 수 있습니다. EAFD는 여전히 최종 C/F/G/D의 정확한 OR입니다.

학습형 초해상도(SR), 원본 확대·보간으로 만든 가짜 세부 특징, C 정답 마스크 팽창을 추가하는 방식이 아닙니다. 기존 원해상도 RGB·C/F/G/D 마스크·manifest·ROI·고정 인덱스를 그대로 사용하므로 **다시 `prepare`할 필요가 없습니다.** 새 구조가 원래 C 주석의 의미적 정확성까지 보장하는 것은 아니므로 source C 라벨 품질의 불확실성과 별도 실사 검증 필요성은 남습니다.

### 2. 기존 baseline에서 새 C 경로 추가

처음 고해상도 C 경로를 추가할 때의 입력은 **C residual/highres가 없는 원래 baseline**의 완성된 EAFD `best.pt`입니다. `model_config.c_refinement=True`인 기존 `c-refine` checkpoint를 `--init-from`으로 넘기는 것은 지원하지 않으며 오류로 거부합니다. 이미 학습한 `c-refine` 결과를 일부 잘라 넣거나 checkpoint 설정을 편집하지 마십시오. 현재 C 실험을 진행 상태까지 정확히 이어갈 때는 그 실험의 `latest.pt`에 `--resume`을 사용합니다.

이미 `c-highres`로 학습한 checkpoint를 **동일한 highres 구조의 `--init-from`**으로 사용하는 것은 가능합니다. 이 경우 C 경로를 포함한 모델 가중치를 상속하고, optimizer·scheduler·RNG·cursor를 초기화하는 **또 다른 새 실험**입니다. 기존 highres 학습을 그대로 이어가는 `--resume`과 구분하고, 새 출력 폴더를 사용하십시오. 이 절의 첫 실행 예시는 기존 highres 결과를 재사용하는 경우가 아니라 원래 baseline에서 새 C 경로를 만드는 경우입니다.

| 구분 | 경로/옵션 |
|---|---|
| 필수 기존 인덱스 | `/home/sms/workspace/data/Raw_data/training_indexes/frozen_100k_v1` |
| 필수 baseline 초기 가중치 | `/home/sms/workspace/data/Raw_data/training_runs/convnextv2_base_v1/best.pt` |
| 구버전 출처 확인 기록 | 위 `best.pt` 옆의 원래 `run.json`; 데이터 fingerprint가 checkpoint에 없을 때 필요 |
| 필수 새 본 학습 출력 | `/home/sms/workspace/data/Raw_data/training_runs/convnextv2_c_highres_v3` |
| 선택 데이터 경로 | `--data-dir`: 원본 RGB/마스크 루트가 이동했을 때만 지정 |
| 선택 캐시 경로 | 기본 RAM 모드에는 불필요; disk를 선택할 때만 `--cache-dir` 필요 |

baseline 가중치와 구조·고정 split 출처는 상속하지만, **처음 추가하는 C 경로는 새로 초기화**합니다. `--init-from`의 optimizer·scheduler·scaler·RNG·cursor도 항상 새 실험으로 시작하며, 기존 highres checkpoint를 초기값으로 쓰는 경우에만 C 경로 가중치까지 상속합니다. `--encoder-checkpoint`로 대체하거나 `--init-from`과 `--resume`을 함께 지정하지 않습니다.

아래 실행 경로는 서버에 등록된 실제 EAFD 저장소 경로이며, **해당 서버 코드에 PR 변경 사항을 적용한 후** 사용합니다. PR 생성·머지는 서버 코드의 자동 배포가 아닙니다. 기존 학습이 진행 중이거나 구버전 checkpoint를 정확히 재개할 계획이면 **기존 checkout의 코드·환경·출력 폴더를 보존**하고, 새 코드는 별도 checkout에 설치한 뒤 첫 줄을 그 실제 설치 경로로 바꾸십시오. 이후 명령은 같은 Bash 세션에서 이어서 사용합니다.

```bash
eafd_chighres_script=/home/sms/workspace/EAFD/Training/train_eafd.py
eafd_chighres_args=(
  --index-dir /home/sms/workspace/data/Raw_data/training_indexes/frozen_100k_v1
  --train-mode c-highres --selection-metric auto
  --c-highres-channels 32 64 128 --c-context-channels 32 --c-initial-probability 0.01
  --device cuda --precision fp16 --gradient-checkpointing
  --tile-size 512 --tile-stride 256
  --optimizer adamw --lr 1e-4 --seed 42
  --c-topology-weight 0.1 --c-skeleton-iterations 10 --crop-c-probability 0.5
  --cache-mode ram --ram-cache-mb 256 --save-every-steps 250
)
```

이 예시는 **사용자가 서버 사양에 맞춰 설정한 배치·CPU·worker 값을 낮추거나 덮어쓰지 않도록 관련 옵션을 생략**합니다. 현재 코드의 기본값은 학습 batch 12, accumulation 4, CPU threads 16, DataLoader workers 16, validation tile batch 4이며 본 학습·평가에서 그대로 사용합니다. 단일 GPU의 일반적인 유효 배치는 `12×4=48`타일이고 마지막 불완전 구간은 다를 수 있습니다. 사용자가 별도 CLI 값을 선택했다면 해당 옵션을 추가하여 그대로 사용하고 재개 시에도 유지하십시오. 메모리와 처리량은 실행 환경에 따라 달라지며 worker별 캐시 한도는 전체 메모리 상한이 아닙니다. 새 C 경로를 처음 추가할 때는 baseline에서 꺼져 있던 `--gradient-checkpointing`을 켤 수 있지만, 이후 같은 C 실험을 재개할 때는 그 설정을 유지해야 합니다.

### 3. 짧은 기능 검증 후 별도 본 학습

먼저 **별도 smoke 출력 폴더**에서 1 epoch를 최대 2 microbatch로 제한하여 loss·역전파·저장과 작은 validation 실행이 되는지 확인합니다. 학습 batch·CPU threads·workers·validation batch는 본 학습과 같은 기존 값을 유지하고, 이 기능 시험에서만 accumulation을 1로 지정하므로 optimizer 갱신 조건은 본 학습과 다릅니다. `--limit-val 32`는 원래 고정 validation의 앞 32장만 사용하는 기능 검증으로, C IoU 선택에 필요한 C 양성이 들어 있어야 합니다. 양성이 없다는 오류가 나면 표본 수를 늘려야 하며 라벨이나 split을 수정해서는 안 됩니다.

```bash
python "$eafd_chighres_script" train "${eafd_chighres_args[@]}" \
  --init-from /home/sms/workspace/data/Raw_data/training_runs/convnextv2_base_v1/best.pt \
  --output-dir /home/sms/workspace/data/Raw_data/training_runs/convnextv2_c_highres_v3_smoke \
  --epochs 1 --warmup-epochs 0 --grad-accum 1 \
  --train-steps-per-epoch 2 --limit-val 32
```

smoke 성공은 실행 가능한지 확인한 것이지 C 개선이나 전체 10,000장 validation 성능 확인이 아닙니다. smoke의 `best.pt`/`latest.pt`를 본 학습에 재개하거나 최종 모델로 비교하지 않습니다. 기능 검증 후 기존 하드웨어 설정을 유지하고, **원래 baseline에서 다시 초기화**하여 새 본 학습 폴더에서 시작합니다.

```bash
python "$eafd_chighres_script" train "${eafd_chighres_args[@]}" \
  --init-from /home/sms/workspace/data/Raw_data/training_runs/convnextv2_base_v1/best.pt \
  --output-dir /home/sms/workspace/data/Raw_data/training_runs/convnextv2_c_highres_v3 \
  --epochs 30 --warmup-epochs 2
```

30 epochs/warmup 2는 비교·튜닝을 위한 시작 예시이지 수렴 기간이나 성능 향상 보장이 아닙니다. 현재 자동 early stopping/patience 옵션은 없습니다. 실행 중 임의로 epoch/LR을 바꾸어 같은 실험을 재개하기보다, checkpoint를 보존하고 필요하면 별도 조건의 새 실험으로 비교합니다. `--max-steps`는 optimizer step 상한으로 일시 정지하는 옵션이며 early stopping과 다릅니다.

`auto` 선택 기준은 C 전용 모드에서 **strict pooled C IoU**입니다. C 부재 이미지의 오검출도 포함하고, 전체 factor/EAFD 지표는 함께 남깁니다. 보조 topology loss의 soft-clDice나 1~2픽셀 tolerance 점수로 strict 평가를 대체하지 않습니다. 보조 loss의 영향을 분리하려면 같은 baseline·seed·데이터·구조·crop 조건으로 `--c-topology-weight 0`인 별도 실험을 비교하십시오.

### 4. 정확한 재개와 전체 평가

본 학습과 같은 코드·라이브러리·모드·인덱스·구조·학습/validation 설정을 유지하고 `--init-from`만 제외한 채 아래처럼 재개합니다. `c-refine`이나 baseline의 checkpoint를 이 명령에 혼용하지 마십시오.

```bash
python "$eafd_chighres_script" train "${eafd_chighres_args[@]}" \
  --output-dir /home/sms/workspace/data/Raw_data/training_runs/convnextv2_c_highres_v3 \
  --epochs 30 --warmup-epochs 2 --resume latest
```

작은 subset으로 학습·검증한 checkpoint를 설정만 바꾸어 전체 validation을 사용한 학습의 재개로 취급하지 않습니다. `--max-steps`로 멈췄다면 상한을 늘리거나 `--max-steps 0`으로 해제하고, checkpoint에 기록된 나머지 계약은 유지합니다.

```bash
python "$eafd_chighres_script" evaluate \
  --index-dir /home/sms/workspace/data/Raw_data/training_indexes/frozen_100k_v1 \
  --checkpoint /home/sms/workspace/data/Raw_data/training_runs/convnextv2_c_highres_v3/best.pt \
  --split val --device cuda --precision fp16 \
  --tile-size 512 --tile-stride 256 --thresholds 0.5 0.5 0.5 0.5 \
  --cache-mode ram --ram-cache-mb 256 \
  --output /home/sms/workspace/data/Raw_data/training_runs/convnextv2_c_highres_v3/validation_full.json
```

이 명령은 `--limit-val`을 지정하지 않아 해당 인덱스의 validation 전체를 평가합니다. 실제 split이 10,000장인지 인덱스 기록과 결과의 `images`로 확인하십시오. baseline 및 이전 `c-refine`도 같은 전체 split·타일·threshold·장치/정밀도로 평가하여 **`factors.C.iou`와 Dice·precision/recall·C 부재 오검출, F/G/D 보존, EAFD 합집합**을 비교합니다. 동일한 `audit-c` 표본을 추가로 관찰할 수 있지만 표본 검수를 전체 성능 평가로 대체하지 않습니다. C 라벨과 실제 균열의 일치 여부, 미지 실사 일반화와 물리적 동해 확증은 별도 검증 과제로 남습니다.

### 5. 독립 고해상도 C 구현의 실행 검증

- 전체 unittest 82개가 통과했습니다. 기존 69개와 신규 13개로, 단일 프로세스 및 2-rank 실행의 optimizer/scaler/state 재개 일치와 gradient checkpointing ON/OFF 동등성을 포함합니다.
- RTX 3090, PyTorch `2.5.1+cu121`에서 실제 epoch-48 Base `best.pt`를 초기값으로 사용해 **원해상도 512×512, batch 12, CPU threads 16, fp16, gradient checkpointing ON** 조건의 forward/backward 및 optimizer 2회 갱신을 확인했습니다. loss와 새 C 경로의 42개 학습 파라미터 tensor gradient가 모두 유한했습니다. 이 설정의 C 경로 학습 파라미터는 976,513개입니다.
- 검사 전후 공유 본체의 410개 tensor가 bitwise 동일했고, 동일 입력의 fp32 F/G/D logits도 bitwise 동일했습니다. 입력 tensor와 원래 checkpoint의 SHA256도 변하지 않았습니다. 이는 검사한 실행 조건에서의 보존 확인이지 모든 장치·정밀도 조합의 동일성 보장은 아닙니다.
- 위 별도 CUDA 검사에서 PyTorch allocator의 peak allocated는 5,804 MiB, peak reserved는 6,290 MiB였습니다. 전체 GPU 사용량이나 DataLoader·전체 validation을 포함한 본 학습 최대 메모리를 나타내지 않으며 OOM이 없다는 보장도 아닙니다.
- 별도 격리 CLI 기능 시험으로 `--init-from` → 1 step 일시 정지 → `--resume` → 2번째 step → 원해상도 overlapping tile validation 32장 → `best.pt`/`latest.pt` 및 완료 상태 저장까지 확인했습니다. 이 CLI 시험만 batch 2/CPU threads 2/workers 0의 개별 옵션을 사용했으며, 본 학습 권장 설정이나 기본값 변경이 아닙니다.
- **코드의 기존 기본값(batch 12, accumulation 4, CPU threads 16, workers 16, validation batch 4)은 변경하지 않았습니다.** 검증은 서버의 임시 격리 코드 복사본과 별도 출력에서 수행했으며 운영 EAFD 코드·원본/마스크·기존 인덱스·source 모델은 그대로 보존했습니다.
- 위 검사는 실행·재개·동결 계약의 기능 확인입니다. 새 C 경로를 2 step 갱신한 결과나 작은 validation subset으로 **C 성능 개선, 전체 10,000장 validation 성능, 미지 실사 일반화 또는 물리적 동해 진단 정확도를 확인한 것은 아닙니다.**

## 기존 C residual 보정 구현의 실행 검증

- 오프라인 테스트 69개: 기존 37개에 C 검수 7개, topology loss 14개, C 초기화/동결/계약 10개, C 전용 2-rank CPU Gloo 통합 1개를 추가했습니다. 보조 loss OFF일 때 기존 loss/gradient 유지, ON일 때 C만의 보조 gradient, 원본 정답 불변을 검사합니다.
- C 전용 실험을 중단·재개했을 때 연속 실행과 모델·optimizer·scheduler·검증 결과가 일치했습니다. 동일 입력에서 F/G/D 출력 및 공유 본체 tensor가 보존되고 C만 갱신되는 것을 검사했습니다. 이는 CPU 검사 결과이며 CUDA의 비트 동일성까지 보장하지 않습니다.
- 별도 서버 CPU 시험에서 실제 epoch-48 ConvNeXt V2-Base checkpoint와 실사 기반 합성 이미지의 원해상도 128×128 crop으로 loss·역전파·1회 optimizer 갱신을 확인했습니다. 새 C refiner의 학습 파라미터는 기존 `detail_channels=16` 설정에서 5,393개이며, 본체 4채널 초기 출력과 갱신 후 F/G/D 출력이 정확히 보존됐습니다. 작은 국소 보정 모듈이므로 전체 모델 재학습과 같지 않으며, 이것만으로 C 성능 향상을 보장하지 않습니다.
- 실제 고정 validation에서 크기별 C 양성 24장과 C 부재 8장의 source-only `audit-c`를 실행했습니다. 관련 RGB/마스크/ROI/인덱스 178개 파일의 전후 SHA256가 같았고 JSON·원해상도 비교 갤러리가 생성됐습니다. 표본의 전체 주석 정확도를 확정하거나 자동 수정한 것은 아닙니다.
- 이 변경으로 진행 중인 baseline 코드·GPU 학습·저장된 모델을 교체하지 않았습니다. 새 C 실험의 GPU 학습과 전체 validation 개선 검증은 별도 출력 폴더에서 수행해야 합니다.

## 첫 구현의 실행 검증

- 오프라인 unittest 37개 통과: 데이터 계약, 무손실 캐시, worker별 재현성, 모델/loss, 전체 영상 타일 재조립, 2-rank CPU 분산 학습·검증, 중간 재개 및 검증 중 SIGINT/SIGTERM 처리.
- 작은 fixture에서 연속 학습과 중단 후 재개의 최종 모델 tensor, scheduler 및 best score가 정확히 일치했습니다. 이는 검사한 CPU 환경의 결과이며 CUDA의 비트 동일성을 대신하지 않습니다.
- 기본 timm 사전학습 Base 가중치를 실제 로드하여 detail/C refinement 포함 512×512 입력에서 유한한 `1×4×512×512` 출력을 확인했습니다. Base의 128×128 CPU 역전파·optimizer 갱신과 gradient checkpointing도 확인했습니다.
- 서버의 실제 합성 데이터 12장(9/3 시험 분할)은 원본 hash와 background manifest/ROI를 포함한 `prepare` 검증을 통과했습니다. 이 시험용 인덱스는 본 학습용 90k/10k 인덱스가 아닙니다.
- 그 이후 서버 SSH 연결이 시간 초과되어 **CUDA 학습 실행은 확인하지 못했습니다.** 본 학습 전에 실제 GPU에서 별도 출력 폴더로 `--max-steps 2` 시험을 수행하십시오. 10만 장 전체 준비·본 학습·실사 정확도 평가는 실행하지 않았습니다.
