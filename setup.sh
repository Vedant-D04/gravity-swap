#!/bin/sh
# One-time setup: finds Python 3.10+, makes .venv in this folder, installs everything.
#   ./setup.sh
# Then:  source .venv/bin/activate
cd "$(dirname "$0")" || exit 1
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Need Python 3.10 or newer. On a Mac: brew install python@3.12   (then run ./setup.sh again)"
  echo "Found: $(python3 --version 2>&1)"
  exit 1
fi
echo "Using $PY ($($PY --version))"
rm -rf .venv
"$PY" -m venv .venv || exit 1
.venv/bin/python -m pip install -q --upgrade pip || exit 1
.venv/bin/python -m pip install -r requirements.txt || exit 1
.venv/bin/python -c "import mujoco; print('mujoco', mujoco.__version__, 'installed')" || exit 1
VIEW=python; [ "$(uname)" = Darwin ] && VIEW=mjpython
echo
echo "Done. Now run:"
echo "  source .venv/bin/activate"
echo "  $VIEW mission.py --live --seeds 5     # arm repair, live 3D viewer"
echo "  $VIEW sweeper.py --live --seeds 5     # vacuum drone, live 3D viewer"
