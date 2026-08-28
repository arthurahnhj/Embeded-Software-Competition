# StayWeigh Arduino 최종 모델

- train: 124개 (legacy+s02+s03), calibration: 2개 (s04 0 kg), test: 47개 (s04 nonzero)
- s04의 nonzero 신호·정답은 모델/스케일러/계수 학습에 사용하지 않음
- 특징: 24개 chirp 구간 × 응답/기준 log-RMS 비, 0-lag 상관, ±4 sample 최대 상관, 4채널 log-RMS (312개)
- 모델: Ridge (alpha=100), 표준화를 계수에 합친 단일 선형식
- s04 test 전체(nonzero) MAE: 6.07 kg (n=47)
- s04 test 40–90 kg MAE: 7.06 kg (n=28)
- 모델 계수: 1252 bytes(float32)

빈 침대에서 C 명령으로 먼저 보정한 뒤 M 명령으로 무게를 측정한다.
측정 순서가 질량과 결합된 데이터 한계 때문에, 이후 무작위 순서의 새 세션 검증은 여전히 필요하다.
