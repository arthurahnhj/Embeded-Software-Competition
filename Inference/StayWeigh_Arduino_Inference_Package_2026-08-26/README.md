# StayWeigh Arduino 무게 추론 패키지

친구가 전달한 UNO R4 Minima 데이터 수집 코드를 기반으로 실제 무게 추론을 추가한 공유용 폴더입니다. 별도 ML 라이브러리나 FFT 없이 동작합니다.

처음 받았다면 [한국어 상세 인계서](docs/StayWeigh_Arduino_HANDOFF_KO_2026-08-26.md)를 먼저 읽으세요.

## 바로 사용하기

1. Arduino IDE에서 `firmware/stayweigh_weight_inference/stayweigh_weight_inference.ino`를 엽니다.
2. 보드를 **Arduino UNO R4 Minima**로 선택하고 업로드합니다.
3. Serial Monitor를 115200 baud로 엽니다.
4. 침대를 완전히 비운 상태에서 `C`를 보냅니다. 3회 측정 평균으로 영점을 보정합니다.
5. 사람이 올라간 뒤 `M`을 보내면 `#weight_kg=...`가 출력됩니다.

전원을 다시 켰거나 센서·침대·앰프 위치가 바뀌었으면 `C`를 다시 실행해야 합니다. `D`는 기존처럼 원시 CSV를 출력하고, `H`는 도움말을 표시합니다.

sampling overrun이나 ADC clipping이 검출되면 보정·추론을 중단하고 `#ERROR=...`를 출력합니다.

## 모델

- 입력: A1–A4, 2 kHz, PRE 100 + chirp 1,800 + POST 100 samples
- 특징: chirp 24구간에서 A2–A4/A1 log-RMS 비, 0-lag 상관, ±4 sample 최대 상관, 4채널 log-RMS
- 데이터 분리: train 124개(legacy+s02+s03), s04 영점 calibration 2개, s04 test 47개
- 회귀: train 124개만 사용해 학습한 Ridge 선형식
- 모델 계수: 312개 float + bias, 1,252 bytes
- 현장 보정: 빈 침대 특징 3회 평균을 이후 측정 특징에서 차감

CNN 최적화에서는 12,529 파라미터 Tiny CNN의 조정 버전이 개발 MAE 5.76 kg으로 가장 좋았습니다. 90,977/203,665/361,153 파라미터 잔차 CNN은 6.77/5.97/6.31 kg으로 개선되지 않았습니다. Arduino 모델의 특징과 alpha는 s04를 제외한 개발 데이터 교차검증만으로 선택했습니다.

s04의 0 kg 2개는 영점 calibration에만 사용했고, 나머지 47개는 학습에 사용하지 않은 test입니다. test MAE는 전체 비영점 구간 6.07 kg, 40–90 kg 구간 7.06 kg입니다. 기존 데이터가 질량 순서대로 수집됐으므로 다음 검증은 무작위 질량 순서의 새 세션에서 해야 합니다.

## 검증 상태

- Arduino CLI 1.5.1 / `arduino:renesas_uno` 1.6.0 실제 컴파일 통과
- 플래시: 54,160 / 262,144 bytes (20%)
- 전역 SRAM: 22,980 / 32,768 bytes (70%), 9,788 bytes 여유
- Python과 펌웨어 C++의 특징 최대 차이: 0.000000238
- 동일 원시 ADC 입력의 예측 차이: 0.000017 kg

## 폴더

- `firmware/`: 업로드할 Arduino 스케치와 생성된 모델 계수
- `model/`: 사람이 읽을 수 있는 JSON 및 NumPy 모델 파일
- `results/`: 모델 크기 비교, 특징 탐색, 세션 검증 결과
- `docs/`: 상세 한국어 인계서

`model_parameters.h`는 학습 결과에서 자동 생성된 파일이므로 직접 수정하지 않는 것이 좋습니다.
