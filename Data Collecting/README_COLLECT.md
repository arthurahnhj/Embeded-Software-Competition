# StayWeigh 자동 데이터 수집

`collect_stayweigh.py`는 Arduino에 `M`을 보내고, Arduino가 출력한
`#START`부터 `#END`까지를 측정별 원본 파일로 자동 저장합니다.

## 현재 준비 상태

- Arduino 펌웨어: `stayweigh_data_collecting/stayweigh_data_collecting.ino`
- Python 실행 환경: 이 폴더의 `.venv`
- 수집 프로그램: `collect_stayweigh.py`
- 기본 시리얼 속도: 115200 baud

항상 Arduino IDE의 **Serial Monitor와 Serial Plotter를 닫은 뒤** 실행하세요.
한 시리얼 포트는 동시에 한 프로그램만 열 수 있습니다.

## 가장 쉬운 실행 방법

Finder에서 `START_COLLECT.command`를 더블클릭하거나 터미널에서 다음 한 줄만
실행합니다.

```bash
./START_COLLECT.command
```

그러면 숫자 메뉴가 표시됩니다.

```text
1. 무게를 직접 입력하며 계속 측정
2. 기본 자동 일정 (0~100 kg, 5라운드)
3. 무게 목록과 라운드 직접 설정
4. 기존 세션 이어하기
q. 종료
```

일반 수집은 `1`을 선택합니다. 하중을 올린 뒤 실제 무게를 입력하면 즉시 `M`을
전송하여 측정하고, 저장이 끝나면 다음 무게를 다시 묻습니다. `q`를 입력할 때까지
계속됩니다.

```text
측정할 무게(kg), q = 종료: 35
35 kg로 기록하고 바로 측정을 시작합니다.
Arduino에 M 전송, #START...#END 수신 중...
저장 완료. 다음 무게를 입력하세요.

측정할 무게(kg), q = 종료: 42.5
...
측정할 무게(kg), q = 종료: q
```

숫자 메뉴로 새 수집을 시작할 때 침대 ID는 `bed01`로 자동 지정됩니다.
CLI 옵션을 직접 입력하는 기존 실행 방식도 그대로 사용할 수 있습니다.

## 1. 포트 확인

터미널에서 이 폴더로 이동한 뒤 실행합니다.

```bash
./.venv/bin/python collect_stayweigh.py --list-ports
```

macOS에서는 보통 `/dev/cu.usbmodem...` 포트가 Arduino입니다. 포트가 하나면
실행 시 자동 선택하므로 `--port`를 생략할 수 있습니다.

## 2. 먼저 1회 테스트

0 kg 한 번만 측정하는 권장 확인 명령입니다.

```bash
./.venv/bin/python collect_stayweigh.py \
  --bed-id bed01 \
  --session-id smoke01 \
  --rounds 1 \
  --masses 0
```

화면에 질량이 표시되면 하중을 준비하고 Enter를 누릅니다. 프로그램이 `M`을
보내며, 정상 capture는 자동 채택됩니다. WARN/FAIL은 원본을 먼저 저장한 뒤
채택·재시도·종료를 묻습니다.

## 3. 본 수집

기본값은 `0, 10, ..., 100 kg`의 11개 질량을 라운드마다 무작위화합니다.

```bash
./.venv/bin/python collect_stayweigh.py \
  --bed-id bed01 \
  --session-id s01 \
  --rounds 5 \
  --position center \
  --sensor-mount-id sm01 \
  --actuator-mount-id am01 \
  --power-cycle-id pc01 \
  --bell
```

포트를 직접 지정하려면 다음 인자를 추가합니다.

```bash
--port /dev/cu.usbmodem1101
```

종료는 질량 준비 화면에서 `q`를 입력하거나 `Ctrl-C`를 누릅니다. 같은 명령을
다시 실행하면 `schedule.csv`에서 완료 항목을 건너뛰고 재개합니다. 세션 설정이
이전과 다르면 데이터 혼합을 막기 위해 중단합니다.

## 저장 구조

기본 저장 위치는 이 파일과 같은 폴더의 `stayweigh_data`입니다.

```text
stayweigh_data/
└── bed01/
    └── s01/
        ├── raw/                    # 완전한 #START...#END 원본
        ├── partial/                # 연결 중단 시 받은 부분 원본
        ├── metadata.csv            # 모든 attempt, 품질, 채택 여부
        ├── schedule.csv            # 입력/일정 순서와 완료 상태
        └── session_manifest.json   # 세션 및 펌웨어 설정 잠금
```

원본은 Arduino가 보낸 바이트를 그대로 저장합니다. WARN/FAIL 및 재시도 원본도
삭제하거나 덮어쓰지 않습니다.

## Arduino 없이 검증

handoff의 Markdown 예시처럼 `#START...#END` 블록이 있는 파일을 replay할 수
있습니다. 실제 실험 데이터와 섞이지 않도록 별도의 bed/session ID를 사용하세요.

```bash
./.venv/bin/python collect_stayweigh.py \
  --bed-id replay \
  --session-id check01 \
  --rounds 1 \
  --masses 0 \
  --replay-file capture_example.md \
  --non-interactive
```

자동 테스트:

```bash
./.venv/bin/python -m pytest -q
```

## 오류 해결

- `시리얼 포트를 찾지 못했습니다`: USB 케이블/보드 전원과 `--list-ports` 결과를 확인합니다.
- `Resource busy`, `Permission denied`: Serial Monitor/Plotter와 다른 시리얼 프로그램을 닫습니다.
- `#START를 받지 못했습니다`: V3 펌웨어가 올라가 있고 `M` 명령을 받는지 확인합니다.
- `#END ... 시간 초과`: USB 연결을 확인하고 필요하면 `--timeout 60`으로 한 번 진단합니다.
- 설정 불일치: 실수라면 원래 명령을 사용합니다. 의도한 변경을 같은 세션에 섞어야 할 때만 `--force-resume`를 사용합니다.
