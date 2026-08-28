#!/bin/zsh
set -e

SCRIPT_DIR="${0:A:h}"
cd "$SCRIPT_DIR"
python3 train_greybox.py

echo
echo "학습과 평가가 완료되었습니다. 창을 닫아도 됩니다."
read -k 1 "?아무 키나 누르면 종료합니다."
