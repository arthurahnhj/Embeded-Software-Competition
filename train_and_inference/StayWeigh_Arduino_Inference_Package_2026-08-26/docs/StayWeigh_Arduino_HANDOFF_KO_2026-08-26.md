# StayWeigh Arduino 무게 추론 인계서

- 인계 버전: 2026-08-26
- 대상 보드: Arduino UNO R4 Minima
- 현재 단계: 실제 보드에 올릴 수 있는 POC
- 핵심 파일: `firmware/stayweigh_weight_inference/stayweigh_weight_inference.ino`

## 1. 먼저 알아야 할 결론

이 폴더에는 기존 1초 chirp 데이터 수집 펌웨어에 무게 추론을 추가한 Arduino 스케치와 모델 계수가 들어 있다. Arduino에서 별도 Python, CNN, FFT 라이브러리 없이 동작한다.

사용 순서는 다음 세 단계다.

1. 스케치를 UNO R4 Minima에 업로드한다.
2. 추가 하중이 없는 침대에서 `C`를 보내 영점을 보정한다.
3. 측정 대상이 올라간 뒤 `M`을 보내 무게를 읽는다.

여기서 “빈 침대”는 침대 구조물을 제거한다는 뜻이 아니라, **사람이나 시험용 추를 올리지 않은 0 kg 상태**를 뜻한다.

현재 독립 test 성능은 비영점 47개에서 MAE 6.07 kg, 40–90 kg 28개에서 MAE 7.06 kg이다. 아직 제품 정확도를 보장하는 단계는 아니다.

## 2. 폴더별 역할

| 경로 | 용도 | 수정 여부 |
|---|---|---|
| `firmware/stayweigh_weight_inference/stayweigh_weight_inference.ino` | 측정, 영점 보정, 무게 추론, 원시 CSV 출력 | 기능 변경 시 수정 |
| `firmware/stayweigh_weight_inference/model_parameters.h` | Arduino가 사용하는 최종 회귀계수 312개와 bias | 직접 수정 금지 |
| `model/stayweigh_embedded_model.json` | 모델 구조, 전처리, 계수, 데이터 분리 정보 | 확인용 |
| `model/stayweigh_embedded_model.npz` | Python에서 읽는 동일 모델의 압축 파일 | Arduino에는 불필요 |
| `results/test_metrics.csv` | 공식 test 통계 | 최종 성능 확인용 |
| `results/test_predictions.csv` | test 47개의 정답·예측·오차 | 오차 분석용 |
| `results/split_manifest.json` | train/calibration/test에 들어간 capture 목록 | 데이터 누수 감사용 |
| `results/session_stratified_15pct_*` | 각 세션에서 15%씩 뽑은 보조 실험 | 공식 test와 구분 |
| `results/cnn_capacity_search.csv` | CNN 크기별 비교 | 모델 선택 근거 |
| `results/embedded_*`, `results/lagged_*` | Arduino 특징·회귀 탐색 기록 | 연구 기록 |
| `results/arduino_compile.txt` | 실제 UNO R4 컴파일 결과 | 환경 확인용 |
| `results/host_firmware_agreement.json` | Python과 펌웨어 수치 일치 결과 | 구현 검증용 |

공식 성능을 확인할 때는 `test_metrics.csv`를 우선 사용한다. `session_stratified_15pct_*`는 같은 세션의 일부가 train에도 포함되는 더 쉬운 보조 실험이므로 공식 test와 섞어 해석하면 안 된다.

## 3. 하드웨어와 신호 조건

| 항목 | 설정 |
|---|---|
| 보드 | Arduino UNO R4 Minima |
| A0 | DAC → amplifier → exciter |
| A1 | 기준 piezo |
| A2–A4 | 응답 piezo 3개 |
| ADC/DAC | 12 bit |
| sampling | 2,000 Hz/channel |
| PRE | 100 samples, 0.05초 |
| chirp | 1,800 samples, 0.90초, 80→700 Hz |
| POST | 100 samples, 0.05초 |
| 전체 측정 | 4채널 × 2,000 samples, 1초 |
| Serial | 115200 baud |

센서, 액추에이터, 앰프 위치나 이득이 달라지면 기존 성능과 달라질 수 있다. 전원을 다시 켰거나 구조물을 이동했다면 반드시 `C`를 다시 실행한다.

## 4. Arduino 실행 방법

1. Arduino IDE에서 `firmware/stayweigh_weight_inference/stayweigh_weight_inference.ino`를 연다.
2. Board를 `Arduino UNO R4 Minima`로 선택한다.
3. 스케치를 업로드하고 Serial Monitor를 115200 baud로 연다.
4. 침대 위의 사람·추를 모두 제거한다.
5. `C`를 전송하고 `#CALIBRATION_COMPLETE`가 출력될 때까지 기다린다.
6. 측정 대상을 올리고 진동이 안정된 뒤 `M`을 전송한다.
7. `#weight_kg=...` 값을 읽는다.

### Serial 명령

| 명령 | 동작 |
|---|---|
| `C` | 0 kg 상태를 3회 측정해 영점 특징 평균을 저장 |
| `M` | 1회 측정 후 무게 추론 |
| `D` | 기존 형식의 2,000행 원시 CSV 출력 |
| `H` | 도움말 출력 |

`C`를 실행하지 않고 `M`을 보내면 `#ERROR=EMPTY_BED_CALIBRATION_REQUIRED`가 출력된다. sampling overrun이나 ADC clipping이 검출되면 보정·추론을 중단하고 `#ERROR=...`를 출력한다.

정상 출력 예시는 다음과 같다.

```text
#START
#STAYWEIGH_WEIGHT_V1
#quality=PASS
#measurement_id=4
#raw_weight_kg=63.412
#weight_kg=63.412
#overrun_frames=0
#max_lateness_us=...
#END
```

`raw_weight_kg`는 선형식의 원래 출력이고, `weight_kg`는 0–100 kg로 제한한 값이다.

## 5. 모델이 계산하는 방식

1. 각 채널의 PRE 100 samples 중앙값을 빼 ADC offset을 제거한다.
2. 1,800-sample chirp를 24개 구간으로 나눈다.
3. 각 구간에서 다음 특징을 만든다.
   - A2–A4와 A1의 log-RMS 비
   - A2–A4와 A1의 0-sample-lag 정규화 상관
   - ±4 samples 범위에서 절댓값이 가장 큰 정규화 상관
   - A1–A4 각각의 log-RMS
4. 총 312개 특징에서 `C`로 저장한 0 kg 특징을 뺀다.
5. Ridge에서 생성한 단일 선형식으로 무게를 계산한다.
6. 결과를 0–100 kg 범위로 제한한다.

표준화 계수는 `model_parameters.h`의 weight와 bias에 이미 합쳐져 있다. Arduino에서 별도의 scaler 파일을 읽지 않는다.

## 6. 학습·평가 데이터

공식 Arduino 모델은 다음과 같이 분리했다.

| 구분 | 데이터 | 개수 |
|---|---|---:|
| train | legacy+s02+s03 | 124 |
| calibration | s04의 0 kg | 2 |
| test | s04의 비영점 | 47 |

s04의 비영점 신호와 정답은 모델 특징 선택, 표준화, Ridge 계수 학습에 사용하지 않았다. calibration 2개는 실제 장비의 `C` 절차처럼 0 kg 기준 특징을 만드는 데만 사용했다.

| test 범위 | n | MAE | RMSE | 최대 절대오차 | 평균 편향 |
|---|---:|---:|---:|---:|---:|
| 전체 비영점 | 47 | 6.07 kg | 7.32 kg | 17.50 kg | +5.06 kg |
| 40–90 kg | 28 | 7.06 kg | 8.23 kg | 17.50 kg | +6.90 kg |

양의 편향이 있으므로 새 세션에서는 실제 무게보다 높게 예측할 가능성을 특히 확인해야 한다.

보조 15% split에서는 각 세션의 비영점 데이터 일부를 test로 뽑고 나머지를 train에 넣었다. 이때 전체 MAE는 5.87 kg, 40–90 kg MAE는 4.67 kg이었다. 같은 세션 데이터가 train과 test 양쪽에 있으므로 공식 test보다 쉬운 조건이다.

## 7. CNN 대신 경량 Ridge를 탑재한 이유

개발 데이터 비교에서 가장 좋은 CNN은 12,529-parameter Tiny CNN이었고 MAE는 5.76 kg이었다. 더 큰 90,977/203,665/361,153-parameter CNN은 각각 6.77/5.97/6.31 kg으로 개선되지 않았다.

Arduino 모델은 정확도 차이에 비해 다음 장점이 커서 Ridge를 선택했다.

- 모델 계수 약 1.25 KB
- TensorFlow Lite Micro 불필요
- FFT 불필요
- 결과가 하나의 선형식이라 Python과 C++ 일치 검증이 쉬움
- 기존 16 KB ADC 버퍼와 함께 UNO R4 SRAM에 적재 가능

## 8. 현재 알려진 문제

### s03 반복 측정 불안정

s03에서는 동일한 표시 무게의 반복 캡처끼리 신호와 예측이 크게 달랐다.

| 표시 무게 | 같은 무게의 예측 두 개 |
|---:|---:|
| 22.5 kg | 24.3 / 40.4 kg |
| 32.5 kg | 32.2 / 51.4 kg |
| 77.5 kg | 75.3 / 58.5 kg |

확인된 사실은 동일 표시 무게의 신호 일관성이 낮다는 점이다. 원인이 센서 접촉, 실제 하중 위치, 구조물 안정화, 주변 진동, 라벨 오류 중 무엇인지는 현재 데이터만으로 구분할 수 없다. clipping과 sampling overrun은 없었다.

### 데이터 수집 순서

기존 데이터는 질량과 측정 순서가 결합돼 있다. 다음 데이터는 질량 순서를 무작위로 바꾸고, 같은 무게를 연속 측정한 경우와 완전히 내렸다 다시 올린 경우를 구분해서 기록해야 한다.

## 9. 모델을 교체하거나 재학습할 때

전체 StayWeigh 저장소가 있는 환경에서는 다음 명령을 사용한다.

```bash
python3 -m train.embedded.finalize_model
python3 -m train.embedded.verify_arduino
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q
```

첫 번째 명령은 train-only 모델을 다시 학습하고 `model_parameters.h`와 모델 파일을 갱신한다. 두 번째 명령은 실제 원시 ADC 입력에 대해 Python과 펌웨어 C++의 특징·예측이 같은지 확인한다.

특징 종류나 순서를 바꾸면 Python 코드뿐 아니라 `extractModelFeatures()`의 Arduino 구현도 함께 변경해야 한다. 펌웨어의 `static_assert`가 특징 개수 불일치를 컴파일 단계에서 막지만, 특징 순서가 잘못된 경우까지 자동으로 검출하지는 못한다.

## 10. 다음 데이터 수집 권장안

1. 기존 데이터와 물리적으로 분리된 새 세션을 만든다.
2. 0 kg를 시작·중간·끝에 각각 3회 이상 측정한다.
3. 40–90 kg를 우선하되 질량 순서는 무작위로 한다.
4. 각 질량을 최소 3회 측정한다.
5. `연속 측정`과 `하중을 내렸다 다시 올린 측정`을 별도 열로 기록한다.
6. 센서 mount ID, actuator mount ID, power cycle ID, 실제 하중 위치를 기록한다.
7. 새 세션은 모델을 다시 학습하기 전에 test 결과부터 고정·보고한다.

## 11. 인계 완료 체크리스트

- [ ] UNO R4 Minima로 컴파일된다.
- [ ] 업로드 후 도움말이 표시된다.
- [ ] 빈 침대에서 `C`가 3회 완료된다.
- [ ] `M` 결과에 `#quality=PASS`와 `#weight_kg`가 표시된다.
- [ ] 알려진 무게 3종 이상을 무작위 순서로 각 3회 측정한다.
- [ ] `overrun_frames=0`을 확인한다.
- [ ] ADC clipping 오류가 없는지 확인한다.
- [ ] 결과를 모델 재학습 전에 별도 test 파일로 보관한다.

이 체크리스트까지 통과하면 POC 펌웨어 인계는 완료된 것으로 본다.
