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

위 경로는 이 서버의 저장소 경로 예시입니다. 다른 checkout을 사용하면 그 checkout의 절대 경로로 바꿉니다. 테스트에만 필요한 pytest는 런타임 의존성에 포함하지 않았습니다.

```bash
python -m pip install 'pytest>=8,<9'
```

사전학습 가중치를 처음 사용할 때 다운로드가 필요할 수 있습니다. 기본 모델인 timm의 `convnextv2_base.fcmae_ft_in22k_in1k_384` 가중치에는 **CC-BY-NC-4.0** 라이선스가 명시되어 있습니다. 저장소 코드의 라이선스와 사전학습 가중치의 조건은 별도로 확인해야 하며, 상업적 이용에 제한 없는 가중치라고 가정하면 안 됩니다. [가중치 모델 카드](https://huggingface.co/timm/convnextv2_base.fcmae_ft_in22k_in1k_384), [원 프로젝트 라이선스](https://github.com/facebookresearch/ConvNeXt-V2/blob/main/LICENSE).

## 데이터 준비 원칙

`prepare`는 합성하거나 마스크를 재판정하는 구간이 아닙니다. manifest를 읽고 입력 계약을 검사하여 이미지 단위 train/validation 인덱스를 만듭니다. 원본 데이터셋은 그대로 둡니다.

- 분할된 `synthetic_manifest_1.jsonl`, `synthetic_manifest_2.jsonl` 같은 manifest도 스트리밍하여 읽습니다. 요인별 파일명 glob으로 학습 샘플을 추정하지 않습니다.
- 음성 이미지도 manifest의 정식 샘플입니다. 기준상 출력하지 않은 요인 마스크는 학습 시 해당 채널의 영 마스크로 취급합니다. 존재해야 하는 마스크 파일의 누락을 음성으로 조용히 바꾸어서는 안 됩니다.
- 시편 ROI는 prepared background manifest 또는 명시적 ROI 디렉토리에서 공급합니다. 이미지 사각형 전체를 시편 분모로 대체하지 않습니다.
- 원본 합성 PNG의 검정 전경은 학습 tensor에서 양성 `1`로 변환합니다. 요인 마스크·ROI·RGB의 공간 변환은 정렬을 유지해야 합니다.
- 인덱스와 캐시는 원본 파일을 수정하는 것이 아니라 학습용 파생 자료입니다. 다른 데이터셋·분할·경로의 인덱스나 캐시를 이름만 바꾸어 재사용하지 마십시오.

## 캐시: 성능과 메모리

캐시는 **증강하기 전**의 lossless RGB와 요인·ROI 정보를 저장합니다. 고정된 증강 타일을 캐시하는 방식이 아닙니다. 학습 epoch가 바뀌면 해당 epoch의 샘플링·증강이 다시 적용되고, 평가·추론은 무작위 학습 증강을 적용하지 않습니다.

| 모드 | 저장 위치 | 주의사항 |
|---|---|---|
| `none` | 영구 decode 캐시 없음 | 반복 PNG 디코딩 비용이 발생합니다. RAM 사용량이 0이라는 뜻은 아닙니다. |
| `ram` | DataLoader worker별 크기 제한 캐시 | 기본 한도는 worker당 256 MiB입니다. 전체 데이터셋을 RAM에 올리지 않습니다. |
| `disk` | lossless RGB와 packed mask/ROI `.npy`, mmap 읽기 | 저장 공간을 먼저 확인해야 합니다. mmap도 OS page cache와 페이지 fault 비용을 사용합니다. |

RAM 모드의 decode 캐시 상한은 대략 `worker 수 × worker별 cache MiB`이며 DDP에서는 프로세스/rank 수만큼 추가됩니다. 이 외에 prefetch queue, batch tensor, Python 인덱스, pinned memory, 모델 및 optimizer 메모리가 필요합니다. `persistent_workers`를 사용할 때 worker 캐시가 다음 epoch에도 유지된다는 것은 캐시 크기 제한이 사라진다는 뜻이 아닙니다.

1024×1024 이미지 100,000장을 RGB uint8 3 byte + 요인/ROI packed byte 1개로 저장하면 **약 390.6 GiB**의 배열 공간이 필요합니다. `.npy` 헤더·인덱스·파일시스템 여유 공간·checkpoint는 별도입니다. 압축 PNG 폴더보다 캐시가 훨씬 클 수 있습니다. 공간이 부족하면 RAM 또는 `none` 모드로 시작하십시오.

## 학습과 재개 시 주의사항

배치 크기는 512 타일 기준입니다. gradient accumulation은 여러 micro-batch의 gradient를 모아 optimizer를 갱신합니다. DDP에서 유효 배치 크기는 일반적으로 `rank당 batch × accumulation × rank 수`이며 마지막 불완전 배치는 별도로 고려해야 합니다. worker 수와 CPU thread 수를 무조건 높이면 데이터 디코딩과 다른 프로세스가 경쟁할 수 있습니다.

encoder와 새 decoder/head는 다른 학습률을 사용합니다. encoder를 미세조정하면서 새 head에 더 큰 학습률을 주는 것이 출발 설정이지 정확도 향상을 보장하는 규칙은 아닙니다. 실사 성능에 대한 결론은 별도 검증 이후에 내려야 합니다.

재개 checkpoint는 모델 가중치뿐 아니라 optimizer, scaler, RNG, 샘플 진행 상태와 인덱스/설정 식별 정보까지 함께 다룹니다. 안전한 optimizer 갱신 경계 이후부터 재개하며, 저장되지 않은 마지막 연산은 다시 수행될 수 있습니다. 학습 중간의 `.tmp` 파일을 완성 checkpoint로 취급하지 마십시오. 분할·모델·seed 등 재개 계약이 맞지 않는 경우 새 실행으로 시작해야 합니다.

**직접 생성했거나 출처를 신뢰하는 checkpoint만 로드하십시오.** optimizer·RNG 상태를 포함하는 학습 checkpoint는 단순 tensor 파일과 다르며, 임의의 외부 파일을 로드하면 코드 실행 위험이 있을 수 있습니다. checkpoint 호환성은 데이터·코드·장치·프로세스 구성까지 함께 기록하여 판단합니다.

## 평가, 추론, 검증 누출

평가·추론은 전체 이미지를 중첩 타일로 나누어 처리한 뒤 공간적으로 결합합니다. 전체 이미지를 무조건 512×512로 축소해 C를 지우는 방법과 다릅니다. 요인별 probability map을 재조립하고 threshold를 적용한 다음 EAFD를 정확한 OR로 만듭니다. 지표는 가능한 한 전체 시편에서 보고, C가 큰 F/G/D 영역의 평균 지표에 가려지지 않도록 요인별로 확인합니다.

합성 90,000장 train / 10,000장 validation은 **10만 개의 독립 실물 시편**을 뜻하지 않습니다. 같은 Frozen donor와 Normal 배경이 양쪽 분할에 들어갈 수 있는 image-level 합성 validation은 같은 출처·합성기 조건의 검증입니다. 미지의 실제 시편 일반화 성능과 구분해야 합니다. 같은 합성 이미지에서 나온 타일은 반드시 같은 split에 남겨야 합니다.

출처 독립 검증이 필요하면 원본 donor·background와 가능한 경우 실제 시편 단위로 그룹을 나누어야 합니다. 기존 100,000장을 그대로 유지하면서 정확한 90k/10k와 모든 원본 출처의 완전 분리를 동시에 만족할 수 있다고 가정하지 마십시오. 별도 실사 test는 합성 donor로 사용한 원본 및 같은 실물 시편의 시간·시점 변형과도 분리하고, 모델 선택이나 threshold 조정에 반복 사용하지 않습니다.

분할 결과가 정확하더라도 물리적 초기동해 확증을 대신하지 않습니다. 미출력·합집합·ROI 계약의 일치와 원본 주석 자체의 의미적 타당성은 다른 검증입니다.
