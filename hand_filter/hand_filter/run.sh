#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
if [ ! -d .venv ]; then
  echo "Membuat virtual environment..."
  python3 -m venv .venv || exit 1
  . .venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt || exit 1
else
  . .venv/bin/activate
fi
python main.py "$@"
