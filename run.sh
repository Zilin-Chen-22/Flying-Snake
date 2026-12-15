#!/bin/bash
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/mjpython ]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
fi
for arg in "$@"; do
  if [ "$arg" = "--test" ] || [ "$arg" = "--headless" ]; then
    exec .venv/bin/python hover.py "$@"
  fi
done
exec .venv/bin/python .venv/bin/mjpython hover.py "$@"
