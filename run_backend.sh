#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="${ROOT_DIR}/backend"
VENV_DIR="${BACKEND_DIR}/.venv"

if [[ ! -d "${BACKEND_DIR}" ]]; then
  echo "backend/ directory not found."
  exit 1
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "Creating backend virtual environment..."
  python3 -m venv "${VENV_DIR}"
fi

source "${VENV_DIR}/bin/activate"
pip install -r "${BACKEND_DIR}/requirements.txt"

cd "${BACKEND_DIR}"
exec uvicorn app.main:app --reload
