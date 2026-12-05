#!/bin/zsh
cd "$(dirname "$0")" || exit 1
if [[ ! -x .venv/bin/python ]]; then
  echo "Environment missing. Follow README.md to install dependencies first."
  exit 1
fi
exec .venv/bin/python tools/launch_demo.py
