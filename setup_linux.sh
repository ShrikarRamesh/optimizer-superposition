#!/usr/bin/env bash
# Linux / WSL2 / EC2 setup (PyPI torch on Linux already includes CUDA; on CPU-only boxes it runs on CPU).
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip -q
.venv/bin/python -m pip install torch -q
.venv/bin/python -m pip install -r requirements.txt -q
.venv/bin/python -m pip freeze > requirements-lock.txt
.venv/bin/python check_env.py
echo "Done. Run: bash run_all.sh   (or: bash run_all.sh quick)"
