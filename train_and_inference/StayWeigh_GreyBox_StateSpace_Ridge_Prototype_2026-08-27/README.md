# StayWeigh Grey-box State-Space + Ridge 프로토타입

`s03 + s04 + s06` 통합 데이터에서 침대의 동특성을 먼저 식별하고, 그 물리 특징만 작은 Ridge 회귀에 넣어 무게를 예측하는 Python host 프로토타입입니다.

> 연구·대회 검증용 코드입니다. 현재 정확도로는 임상용으로 사용할 수 없습니다.

## 모델 구조

```text
drive_dac → A1~A4 경험적 주파수응답(FRF)
          → 4채널 공통 pole을 갖는 안정한 6차 State-Space 모델
          → pole 주파수·감쇠·센서별 modal gain·고정 주파수 FRF·적합 잔차
          → 빈 침대 기준 차감
          → 116-feature Ridge(alpha=1)
          → 무게 kg
```

각 센서 전달함수를 다음 공통 분모 형태로 맞춥니다.

```text
H_j(z) = B_j(z) / D(z),  j = A1...A4
```

`D(z)`의 근이 공통 pole이며, 단위원 밖 pole은 같은 각도를 유지한 채 안정 영역으로 반사합니다. Ridge에는 realization에 따라 값이 달라지는 원시 `A/B/C` 행렬을 넣지 않고 다음만 사용합니다.

- 안정 pole의 고유 주파수, damping ratio, pole radius
- pole 위치에서의 A1~A4 modal gain과 상대 gain
- 100/150/220/300/400/520/650 Hz의 fitted FRF
- spectral fit, residual NRMSE, 안정화된 pole 비율
- mode 존재 mask

## 데이터와 평가

- 입력: `stayweigh_s03_s04_s06_all_captures_20260827.csv`
- 대상: `accepted=1`인 357 captures
- Train: 314 captures
- Validation: 반복 측정이 있는 무게마다 고정 1개, 총 43 captures
- 25kg: 측정이 하나뿐이므로 Train에 유지
- 상태 차수와 Ridge alpha: 고정 Validation에서 4/6/8/10차와 alpha를 비교해 `6차, alpha=1` 선택
- Future Test: 아직 수집하지 않은 새 무작위 세션 `s07` 전체

같은 세션에서 연속으로 측정된 같은 무게는 하나의 placement batch group으로 기록합니다. 가능한 경우 크기가 1인 독립 batch에서 Validation을 선택했습니다. 다만 0/27.5/37.5/77.5/87.5/97.5/100/102.5/105/107.5kg는 단독 batch가 없어 정확한 `314/43` 구성을 유지하려면 같은 batch의 technical repeat가 Train과 Validation에 나뉩니다. 따라서 아래 결과는 독립 배치·새 세션 성능보다 낙관적일 수 있습니다.

현재 결과:

| 범위 | n | MAE | RMSE | 최대 절대오차 | 편향 |
|---|---:|---:|---:|---:|---:|
| Validation 비영점 전체 | 42 | 6.53 kg | 8.16 kg | 20.76 kg | -0.04 kg |
| Validation 40~90 kg | 21 | 7.05 kg | 8.87 kg | 20.00 kg | -1.91 kg |

이 Validation은 차수와 alpha 선택에도 사용했으며 Train과 같은 기존 세션에서 뽑았으므로 최종 블라인드 성능이 아닙니다. 다음 평가는 모델과 설정을 그대로 고정한 뒤 무게 순서를 무작위화한 새 `s07`에서 한 번만 수행해야 합니다.

## 가장 쉬운 학습 방법

Finder에서 `TRAIN_GREYBOX.command`를 더블클릭합니다.

터미널에서는 다음과 같습니다.

```bash
cd "/Users/arthurahn/Desktop/UNIST/2026-1.5/임베디드 SW 경진대회/train_and_inference/StayWeigh_GreyBox_StateSpace_Ridge_Prototype_2026-08-27"
python3 train_greybox.py
```

처음 실행하면 357 captures의 특징을 계산해 `cache/`에 저장하고, `results/split_manifest.json`에 Train 314개와 Validation 43개를 고정합니다. 이후 실행은 같은 split을 그대로 사용합니다. 원시 데이터가 변경되면 특징 캐시가 자동으로 무효화됩니다. 강제로 특징을 다시 계산하려면 `--force-features`를 붙입니다. `--regenerate-split`은 의도적으로 분할을 새로 만들 때만 사용합니다.

## 새 원시 측정 추론

대상 원시 CSV 하나와 같은 설치 상태에서 측정한 빈 침대 CSV가 필요합니다. 빈 침대 파일은 3개 이상을 권장합니다.

```bash
python3 predict_greybox.py \
  /path/to/target_capture.csv \
  --zero /path/to/empty_01.csv \
  --zero /path/to/empty_02.csv \
  --zero /path/to/empty_03.csv
```

출력에는 예측 무게와 함께 State-Space spectral fit, 검출된 mode 수가 표시됩니다. 센서·액추에이터·침대 지그 위치나 전원을 바꾸면 빈 침대 보정을 다시 측정해야 합니다.

## 파일 구성

- `greybox_model.py`: FRF 계산, 공통-pole State-Space 식별, 물리 특징 추출
- `train_greybox.py`: 고정 Train/Validation 분할, 차수/alpha 비교, 모델 저장
- `predict_greybox.py`: 원시 CSV + 빈 침대 CSV host 추론
- `model/`: Train 314개로 학습한 JSON/NPZ 모델
- `results/split_manifest.json`: 고정 Train/Validation capture와 배치 그룹
- `results/metrics.json`: 평가 방식과 전체 지표
- `results/order_alpha_search.csv`: 4/6/8/10차 및 Ridge alpha 비교
- `results/validation_predictions.csv`: Validation 43개의 개별 예측
- `results/feature_diagnostics.csv`: capture별 식별 품질
- `results/validation_predictions.png`: 예측 및 잔차 그래프

Arduino 펌웨어는 아직 변경하지 않았습니다. 이 Python 구조가 새로운 무작위 세션에서 유효하다고 확인된 뒤에 고정 pole bank 또는 축약된 FRF 연산으로 이식하는 것이 안전합니다.
