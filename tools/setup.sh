#!/usr/bin/env bash
# Linux / macOS:bash tools/setup.sh  (macOS 沒有 pyrealsense2 輪子,只能用模擬)
set -e
cd "$(dirname "$0")/.."
if command -v conda >/dev/null; then
  conda env create -f environment.yml || conda env update -f environment.yml --prune
  conda run -n cubestitch python tools/check_env.py
  echo "完成:conda activate cubestitch && python -m cubestitch"
else
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt || .venv/bin/pip install numpy "opencv-contrib-python==4.10.0.84" "pymodbus==3.6.9" pytest
  .venv/bin/python tools/check_env.py
  echo "完成:source .venv/bin/activate && python -m cubestitch"
fi
