# StayWeigh State-Space 기반 학습 구조 변경 검토 요청서

- 작성일: 2026-08-27
- 수신: StayWeigh 소프트웨어/ML 엔지니어
- 대상: 현재 Arduino Ridge 무게 추론 모델의 차기 구조
- 상태: 구현 전 기술 검토 요청
- 현재 기준 패키지: `StayWeigh_Arduino_Inference_Package_2026-08-26`

## 전달용 요약

현재 모델은 1초 chirp 신호에서 312개의 구간 통계 특징을 만들고 Ridge 회귀로 무게를 직접 예측합니다. Arduino UNO R4 단독 추론까지 구현된 점은 유지하되, 다음 버전에서는 침대의 동특성을 먼저 저차 State-Space Model로 식별하고, 공진 주파수·감쇠·modal gain·모델 잔차처럼 물리적으로 해석 가능한 특징을 Ridge/PLS에 입력하는 **Grey-box 구조**를 우선 검토하고 싶습니다. 처음부터 펌웨어를 교체하지 말고 Python host에서 동일한 데이터 분할로 현재 Ridge와 비교해 성능 개선을 확인한 뒤, 개선이 검증될 때만 Arduino용 고정 State-Space Model Bank 또는 경량화 모델로 이식해 주세요.

---

## 1. 변경 요청의 핵심

현재 구조:

```text
4채널 원시 신호
  → PRE baseline 제거
  → chirp 24구간 통계 특징 312개
  → Ridge 회귀
  → 무게 kg
```

우선 검토할 차기 구조:

```text
drive_dac 및 4채널 원시 신호
  → PRE baseline 제거
  → chirp 구간의 저차 State-Space 식별
  → pole / 공진 주파수 / 감쇠 / modal gain / fit residual
  → 작은 Ridge 또는 PLS 회귀
  → 무게 kg + 모델 적합도
```

이 변경은 기존 Ridge 모델을 즉시 폐기하자는 요청이 아닙니다. 기존 모델을 고정 기준선으로 보존하고, 동일한 데이터와 평가 규칙으로 State-Space 기반 구조가 실제로 더 잘 일반화되는지 검증하는 것이 목적입니다.

## 2. 현재 기준선

현재 Arduino 모델:

- 모델: Ridge, `alpha=100`
- 입력 특징: 312개
- 특징 구성: chirp 24구간의 log-RMS 비, 0-lag 상관, ±4 sample 최대 상관, 4채널 log-RMS
- train: 124 captures (`legacy+s02+s03`)
- s04 영점 calibration: 2 captures
- s04 공식 test: 비영점 47 captures
- 모델 계수 크기: 약 1.25 KB
- 추론 장치: Arduino UNO R4 Minima

공식 기준 성능:

| 평가 범위 | n | MAE | RMSE | 최대 절대오차 | 평균 편향 |
|---|---:|---:|---:|---:|---:|
| 전체 비영점 | 47 | 6.07 kg | 7.32 kg | 17.50 kg | +5.06 kg |
| 40–90 kg | 28 | 7.06 kg | 8.23 kg | 17.50 kg | +6.90 kg |

현재 구현은 POC로 동작하지만, 세션 간 양의 편향과 동일 무게 반복 측정 불안정이 큽니다. CNN 용량을 키워도 개발 MAE가 명확히 개선되지 않았으므로, 단순 모델 대형화보다 신호의 구조동역학을 반영하는 모델을 우선 검토하려 합니다.

## 3. State-Space 접근을 검토하는 이유

StayWeigh는 능동 chirp를 입력하고 침대 구조의 진동 응답을 측정하는 시스템입니다. 따라서 기본 물리 구조는 다음과 같이 볼 수 있습니다.

```text
M(m) q¨ + C q˙ + K q = B u
y = G q + noise
```

- `m`: 추가 하중 또는 환자 무게
- `M(m)`: 하중에 따라 달라지는 유효 질량
- `C`: 감쇠
- `K`: 침대/지그의 강성
- `u`: 익사이터 입력
- `y`: A1–A4 센서 응답

이를 이산 State-Space로 표현하면:

```text
x[k+1] = A(m)x[k] + B(m)u[k] + w[k]
y[k]   = C(m)x[k] + D(m)u[k] + v[k]
```

무게 변화는 공진 주파수, pole 위치, 감쇠, 센서별 modal response에 반영될 것으로 기대합니다. 이 정보를 직접 특징으로 사용하면 현재의 구간 통계 특징보다 세션 간 일반화와 해석 가능성이 좋아질 수 있습니다.

다만 State-Space Model이 흔들리는 지그나 잘못된 하중 조건을 자동으로 해결해 주지는 않습니다. 하드웨어 경계조건이 매번 바뀌면 모델은 그 변화를 무게 변화로 해석할 수 있습니다.

## 4. 1차 구현안: State-Space 특징 + Ridge/PLS

### 4.1 입력과 출력 후보

두 구성을 비교해 주세요.

#### 구성 U1 — 기본 권장

```text
u[k] = drive_dac
y[k] = [A1, A2, A3, A4]
```

`drive_dac`는 외생 입력으로 명확하다는 장점이 있습니다. A1도 출력으로 포함하여 앰프·익사이터·침대·센서가 결합된 전체 동특성을 식별합니다.

#### 구성 U2 — 보조 비교

```text
u[k] = A1 reference
y[k] = [A2, A3, A4]
```

A1을 실제 전달 경로의 proxy input으로 사용하면 구동 진폭 변동을 줄일 가능성이 있습니다. 다만 A1도 잡음이 있는 측정값이므로 errors-in-variables 문제가 있습니다. U1을 기본으로 하고 U2를 비교 실험으로 다뤄 주세요.

초기 실험에서는 `drive_dac`와 A1을 동시에 독립 입력처럼 넣지 않는 것을 권장합니다.

### 4.2 전처리

현재 신호 조건을 유지합니다.

- sampling rate: 2,000 Hz
- PRE: 100 samples
- CHIRP: 1,800 samples
- POST: 100 samples
- chirp: 80–700 Hz

각 채널에서 PRE 100 samples의 median을 빼고 CHIRP 1,800 samples를 사용합니다. 입력 진폭과 센서 gain 자체가 무게 정보를 포함할 수 있으므로 capture별 z-score 정규화는 기본값으로 사용하지 않습니다. 전역 scaling이 필요하면 train split에서만 통계를 계산합니다.

### 4.3 모델 차수 탐색

우선 다음과 같은 작은 차수만 비교해 주세요.

```text
state order ∈ {4, 6, 8, 10}
```

목표는 대략 2–5개의 지배적인 진동 mode를 표현하는 것입니다. 차수를 높여 noise와 지그 rocking까지 외우는 것을 피해야 합니다. N4SID/MOESP 계열 subspace identification 또는 동등한 prediction-error/state-space 방법을 사용할 수 있으며, 구현체보다 재현 가능한 설정과 평가가 더 중요합니다.

### 4.4 모델에서 추출할 특징

각 capture에서 다음과 같은 **state-basis invariant 특징**을 우선 사용해 주세요.

- 안정한 복소 pole의 고유 주파수
- damping ratio 또는 pole magnitude
- frequency band별 modal gain
- 센서 A1–A4의 mode별 상대 응답
- Markov parameter 또는 전달응답의 고정 요약값
- singular value/observability 관련 요약값
- one-step prediction error
- innovation/residual RMS
- normalized fit score
- 식별 실패·불안정 pole 수를 나타내는 validity mask

중요: State-Space realization은 similarity transform에 따라 `A/B/C` 행렬 값이 달라질 수 있으므로, **원시 A/B/C 행렬을 그대로 펼쳐서 회귀 입력으로 사용하지 마십시오.** pole, 전달함수, Markov parameter, fit residual처럼 realization에 불변하거나 canonical하게 정렬 가능한 값을 사용해야 합니다.

복소 pole pair는 주파수 오름차순으로 정렬하고, 분석 대역 80–700 Hz 안의 고정 개수 mode만 선택합니다. mode가 부족하거나 식별이 실패한 capture는 mask와 fit score를 남기고, 임의의 순서로 0 padding만 하지 않도록 처리 규칙을 명시해 주세요.

### 4.5 무게 회귀

State-Space 특징을 다음 두 회귀기로 비교합니다.

1. Ridge Regression
2. PLS Regression

표본 수가 적으므로 대형 신경망은 이 단계의 우선순위가 아닙니다. 회귀기의 hyperparameter는 개발 데이터 내부의 grouped cross-validation으로만 선택합니다.

## 5. 비교 실험

최소한 다음 실험을 동일한 split과 metric으로 비교해 주세요.

| ID | 구조 | 역할 |
|---|---|---|
| B0 | 현재 312-feature Ridge | 고정 기준선 |
| S1 | U1 State-Space 특징 + Ridge | 1차 제안 |
| S2 | U1 State-Space 특징 + PLS | 소표본 대안 |
| S3 | U2 State-Space 특징 + Ridge/PLS | A1 reference 입력 비교 |
| S4 | State-Space Model Bank residual | Arduino 이식 후보, 2차 단계 |

각 실험은 다음을 보고해야 합니다.

- MAE
- median absolute error
- RMSE
- maximum absolute error
- 90/95 percentile absolute error
- mean signed error(편향)
- 실제값 ±10% 이내 비율(P10)
- 실제값 ±20% 이내 비율(P20)
- 40–90 kg 별도 결과
- session별 결과
- 동일 무게/동일 placement 반복성
- 식별 실패율 및 평균 fit score
- 추론 시간과 메모리 예상량

## 6. 데이터 분리와 누수 방지

현재 s04 공식 test의 정답은 이미 결과 분석 과정에서 확인됐으므로, 앞으로는 s04를 **기존 모델과의 재현용 benchmark**로 취급하고 최종 미지 test라고 표현하지 않는 것이 안전합니다.

권장 절차:

1. `legacy+s02+s03` 안에서 session/round/placement grouped CV로 State-Space 차수와 특징을 선택합니다.
2. 설계를 고정한 후 s04에서 기존 Ridge와 비교합니다.
3. 최종 성능 주장은 질량 순서를 무작위화한 새로운 세션에서 평가합니다.
4. 새 test 세션의 라벨은 모든 구조·차수·hyperparameter가 고정될 때까지 보지 않습니다.

절대 금지:

- 동일 `capture_uid`의 time sample을 train/test로 분할
- 동일 physical placement의 연속 capture를 서로 다른 split에 배치
- s04 또는 새 test 결과를 보고 pole 개수, 대역, Ridge alpha를 반복 조정
- `session_id`, 시간, 측정 순서, 원판 조합 ID를 예측 특징으로 사용

향후 metadata에는 다음을 추가하는 것이 좋습니다.

```text
fixture_version
placement_id
repeat_index
plate_combination_id
power_cycle_id
zero_calibration_id
```

## 7. 하드웨어/데이터 제약 반영

현재 시험용 원판은 2.5/5/10/20 kg 조합이며, 하중 전달용 테이블은 중앙 다리 하나로 흔들림이 있습니다. 이 조건은 State-Space pole과 damping을 무게보다 크게 바꿀 수 있는 잠재적 교란요인입니다.

모델 변경 전 다음 진단을 권장합니다.

1. 한 번 배치한 60 kg를 움직이지 않고 10회 측정합니다.
2. 60 kg를 완전히 제거·재배치하는 작업을 5회 수행합니다.
3. 각 placement에서 3회 연속 capture합니다.
4. 같은 placement 내부 변동과 placement 간 변동을 분리해 비교합니다.
5. State-Space pole/fit score와 기존 Ridge 예측 모두에서 분산을 확인합니다.

중앙 한 다리 지그를 흔들리지 않는 낮은 3점 지지 구조로 변경할 경우 `fixture_version`을 새로 부여해야 합니다. 구조를 바꾼 전후 데이터는 같은 분포로 간주하지 말고, 우선 별도 profile로 평가해 주세요.

원판 이동 부담을 줄이기 위해 physical placement 하나당 3회 연속 capture하고, 추론에서도 3회 예측의 median을 사용하는 방법을 함께 평가해 주세요. 단, 연속 3회는 독립 표본 세 개가 아니라 하나의 placement에 속한 technical repeats로 취급해야 합니다.

## 8. 1차 추론 구조: Python host

처음에는 Arduino 펌웨어의 모델을 바꾸지 않고 원시 신호를 host로 전달하여 검증합니다.

```text
Host가 D 또는 별도 raw-capture 명령 전송
  → Arduino가 2,000행 원시 데이터 출력
  → host가 품질 검사
  → State-Space 식별
  → invariant 특징 추출
  → Ridge/PLS 추론
  → raw prediction, clipped prediction, fit score 출력
```

권장 출력:

```text
predicted_weight_kg
model_fit_score
identification_status
repeat_prediction_spread_kg
quality_status
model_version
fixture_version
```

State-Space 식별 실패나 fit score 기준 미달 시 숫자를 강제로 출력하지 말고 `REMEASURE` 또는 `INVALID_MODEL_FIT` 상태를 반환하도록 해 주세요.

## 9. 2차 추론 구조: Arduino 이식 후보

Python 검증에서 의미 있는 개선이 확인된 뒤에만 Arduino 단독 추론을 진행합니다. UNO R4에서 매 capture마다 subspace identification과 행렬분해를 수행하는 방식은 우선 피합니다.

우선 검토할 embedded 방식은 **고정 State-Space Model Bank + innovation residual**입니다.

```text
미리 학습된 0/10/20/.../100 kg 저차 모델
  → 각 모델의 고정 Kalman/observer 실행
  → 모델별 innovation residual 누적
  → residual이 가장 작은 질량 모델 선택
  → 인접 질량 사이 보간
  → 최종 kg
```

후보 mass grid와 state order는 flash/SRAM/latency를 함께 측정해 결정합니다. 빈 침대 `C` calibration은 sensor offset, 기준 response 또는 residual baseline 보정에 계속 활용합니다.

다른 이식 대안은 host State-Space 특징으로 학습한 작은 회귀기를 현재와 유사한 고정 계산식으로 distillation하는 것입니다. 정확도, 구현 복잡도, Python-C++ 수치 일치 검증 가능성을 비교해 더 단순한 쪽을 선택해 주세요.

## 10. 채택 기준 제안

다음은 공식 규격이 아니라 개발 의사결정을 위한 제안 기준입니다.

### 최소 채택 조건

- s04 benchmark 전체 비영점 MAE가 현재 6.07 kg보다 명확히 개선
- 제안 목표: 전체 MAE `≤ 4.5 kg`
- 40–90 kg 평균 편향 절댓값 `≤ 2.0 kg`
- 최대오차와 P95 오차가 현재보다 악화되지 않음
- 식별 실패율이 실제 사용에 지장을 주지 않는 수준
- grouped CV와 session benchmark 모두에서 개선 방향이 일치
- 새 무작위 순서 세션에서도 개선 재현

### 강한 성공 조건

- 독립된 새 세션 MAE `≤ 3–4 kg`
- P10/P20이 기존 모델보다 명확히 증가
- 반복 측정 spread와 session bias 감소
- 3회 측정 median을 포함한 실제 사용 프로토콜에서 성능 재현

조건을 만족하지 못하면 기존 embedded Ridge를 유지하고 State-Space 분석은 하드웨어 진단 및 연구 도구로만 남깁니다.

## 11. 요청 산출물

### Phase 1 — host 검증

- 재현 가능한 State-Space 식별 코드
- 특징 추출 코드 및 feature schema
- grouped split manifest
- 모델 차수/입력 구성별 비교표
- capture별 pole, damping, fit score 결과
- 기존 Ridge와 동일 test에 대한 비교 report
- 학습 완료 Ridge/PLS artifact
- 단일 raw capture를 넣어 추론하는 CLI
- unit test와 고정 fixture(raw input → expected feature/prediction)

권장 산출물 예시:

```text
train/state_space/
├── identify.py
├── features.py
├── train_regressor.py
├── evaluate.py
└── configs/

model/state_space/
├── feature_schema.json
├── model_config.json
├── regressor.npz 또는 joblib
└── model_manifest.json

results/state_space/
├── benchmark_metrics.csv
├── predictions.csv
├── modal_features.csv
├── identification_failures.csv
└── report.md
```

저장소 구조가 다르면 이름은 바꿔도 되지만, raw data에서 최종 prediction까지 한 명령으로 재현 가능해야 합니다.

### Phase 2 — embedded 이식

- 생성된 model header 또는 binary artifact
- Arduino inference 구현
- Python과 Arduino의 feature/residual/prediction 일치 검증
- UNO R4 실제 compile 결과
- flash/SRAM/latency report
- 기존 `C/M/D/H` 명령 호환성 또는 migration 문서

## 12. 구현 시 보존해야 할 것

- 현재 Arduino Ridge 펌웨어와 `model_parameters.h`를 기준선으로 보존
- 기존 공식 결과와 split manifest 보존
- 원본 CSV 수정 금지
- 새 모델은 별도 version/profile로 저장
- feature 정의와 순서를 machine-readable schema로 기록
- 학습 시 사용한 capture UID와 calibration UID를 manifest에 고정
- test 결과를 보고 모델을 다시 조정한 경우 새로운 test 세션을 확보

## 13. 엔지니어에게 확인받고 싶은 결정사항

1. 현재 전체 학습 저장소에서 State-Space 실험을 별도 모듈로 추가할 수 있는가?
2. 1차 POC를 Python host 추론으로 허용할 수 있는가?
3. `drive_dac → A1–A4`와 `A1 → A2–A4` 중 식별 안정성이 더 좋은 구성은 무엇인가?
4. 1,800-sample chirp에서 4–10차 모델을 capture별로 안정적으로 식별할 수 있는가?
5. Arduino 최종 요구사항이 반드시 단독 추론인지, host-assisted 추론도 대회 시연에 허용되는가?
6. 개선이 확인될 경우 Model Bank와 distillation 중 어떤 방식이 UNO R4 자원에 더 적합한가?
7. 새 fixture와 새 무작위 순서 test 세션을 어떤 profile/version으로 관리할 것인가?

## 14. 요청하는 작업 순서

```text
1. 기존 Ridge benchmark 재현
2. 반복성/fixture 진단
3. U1/U2 저차 State-Space 식별 가능성 확인
4. invariant modal feature schema 확정
5. Ridge/PLS grouped CV
6. s04 benchmark 1회 비교
7. 새 무작위 순서 세션에서 최종 검증
8. 개선 확인 시 Arduino 이식 방식 선택
9. host-firmware agreement 및 자원 검증
```

핵심 의사결정은 단순합니다. **State-Space 기반 구조가 세션 간 MAE·편향·반복성을 실제로 개선할 때만 현재 Arduino Ridge를 교체합니다.** 그렇지 않으면 현재 모델을 유지하고 State-Space 결과는 흔들림 mode와 하드웨어 경계조건을 진단하는 도구로 활용합니다.
