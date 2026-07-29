#!/usr/bin/env bash
# Provision a Python virtual environment for the reproducibility scripts
# and install all required packages.
#
# Usage:
#   bash setup.sh              # creates ./.venv and installs requirements
#   source .venv/bin/activate  # afterwards, activate the venv
#
# The script is idempotent: re-running it upgrades the venv in place.
#
# Author:   Oleksandr Korotetskyi <korotetskyi@utia.cas.cz>
#           Michal Haindl <haindl@utia.cas.cz>
# License:  CC BY-NC 4.0 (see LICENSE at the package root).
# Paper:    "Volumetric Texture Analysis for Unsupervised Ink Detection
#            in Herculaneum Papyri" (submitted).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PY="${PYTHON:-python3}"
VENV="${VENV:-.venv}"

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "ERROR: $PY not found.  Set PYTHON=/path/to/python3 and re-run." >&2
  exit 1
fi

PYVER="$("$PY" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
case "$PYVER" in
  3.10|3.11|3.12) ;;
  *) echo "WARNING: untested Python $PYVER; expecting 3.10–3.12." >&2 ;;
esac

if [ ! -d "$VENV" ]; then
  echo "[setup] creating venv at $VENV using $PY"
  "$PY" -m venv "$VENV"
fi

# shellcheck disable=SC1091
. "$VENV/bin/activate"

echo "[setup] upgrading pip / wheel"
python -m pip install --quiet --upgrade pip wheel

echo "[setup] installing requirements"
python -m pip install --quiet -r requirements.txt

echo
echo "[setup] done.  Activate the venv with:"
echo "  source $VENV/bin/activate"
echo
echo "Next, populate ./data/ as described in data_layout.md before"
echo "running any script in ./scripts/."
