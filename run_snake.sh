#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    "${PYTHON:-python3}" -m venv .venv
fi
if [ ! -f .venv/flying-snake-requirements ] || ! cmp -s requirements.txt .venv/flying-snake-requirements; then
    .venv/bin/python -m pip install -r requirements.txt
    cp requirements.txt .venv/flying-snake-requirements
fi
for arg in "$@"; do
    case "$arg" in
        --test|--headless|--help) exec .venv/bin/python snake/run.py "$@" ;;
    esac
done
if [ "$(uname -s)" = Darwin ]; then
    # Invoke Python explicitly because the mjpython shebang can contain spaces.
    exec .venv/bin/python .venv/bin/mjpython snake/run.py "$@"
fi
exec .venv/bin/python snake/run.py "$@"
