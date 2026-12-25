#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

PYTHON_BIN=""
for candidate in "python3" "/usr/bin/python3" "python"; do
  if command -v "$candidate" >/dev/null 2>&1; then
    PYTHON_BIN="$candidate"
    break
  fi
done

if [ -z "$PYTHON_BIN" ]; then
  echo "[ERROR] No Python 3 interpreter found on PATH." >&2
  exit 1
fi

export PYTHONPATH="$DIR/src${PYTHONPATH:+:$PYTHONPATH}"

echo "==> 1. Compiling Python sources..."
"$PYTHON_BIN" -m py_compile \
  src/vecfield_lab/__init__.py \
  src/vecfield_lab/models.py \
  src/vecfield_lab/fields.py \
  src/vecfield_lab/geometry.py \
  src/vecfield_lab/engine/__init__.py \
  src/vecfield_lab/engine/integrators.py \
  src/vecfield_lab/validation/__init__.py \
  src/vecfield_lab/validation/theorems.py \
  src/vecfield_lab/web/__init__.py \
  src/vecfield_lab/web/server.py \
  tests/test_fields.py \
  tests/test_integrators.py \
  tests/test_server.py

echo "==> 2. Running offline unit and local HTTP tests..."
"$PYTHON_BIN" -m unittest discover -s tests -p "test_*.py" -v

echo "==> All vecfield-lab checks passed."
