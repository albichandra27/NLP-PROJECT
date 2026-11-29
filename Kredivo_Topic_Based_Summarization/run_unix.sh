#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${TMPDIR:-/tmp}/numba_cache}"

find_python() {
  if [ -n "${PYTHON_BIN:-}" ] && "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
    echo "$PYTHON_BIN"
    return 0
  fi
  for candidate in python3.15 python3.14 python3.13 python3.12 python3.11 python3.10 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then
      if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
        echo "$candidate"
        return 0
      fi
    fi
  done
  return 1
}

if [ -x ".venv/bin/python" ]; then
  if ! .venv/bin/python -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
    echo "Existing .venv uses Python < 3.10 or is invalid. Recreating..." >&2
    rm -rf .venv
  fi
fi

if [ ! -x ".venv/bin/python" ]; then
  PY_CMD="$(find_python)" || {
    echo "Python >= 3.10 is required (recommended: Python 3.11 - 3.14)." >&2
    exit 1
  }
  echo "Creating .venv with $($PY_CMD --version)..."
  "$PY_CMD" -m venv .venv
fi

source .venv/bin/activate
echo "Active environment: $(python --version)"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/run_pipeline.py
python -m streamlit run app.py
