#!/bin/zsh

SCRIPT_DIR="${0:A:h}"
PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
COLLECTOR="$SCRIPT_DIR/collect_stayweigh.py"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "실행 환경(.venv)이 없습니다. README_COLLECT.md의 설치 안내를 확인하세요."
  read "REPLY?Enter를 누르면 종료합니다."
  exit 1
fi

cd "$SCRIPT_DIR" || exit 1
exec "$PYTHON_BIN" "$COLLECTOR"
