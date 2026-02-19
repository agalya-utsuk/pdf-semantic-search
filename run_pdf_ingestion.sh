#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="${ROOT_DIR}/backend"
VENV_DIR="${BACKEND_DIR}/.venv"
INPUT_GLOB="${BACKEND_DIR}/input/*.pdf"
DISCIPLINE="ELECTRICAL"
AUTHORITY_LEVEL="1"
DRY_RUN="${DRY_RUN:-0}"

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

shopt -s nullglob
pdf_files=( "${BACKEND_DIR}"/input/*.pdf )
shopt -u nullglob

if [[ ${#pdf_files[@]} -eq 0 ]]; then
  echo "No PDF files found at ${INPUT_GLOB}"
  exit 1
fi

derive_document_type() {
  local filename="$1"
  local lower
  lower="$(printf '%s' "${filename}" | tr '[:upper:]' '[:lower:]')"
  if [[ "${lower}" == *"spec"* ]]; then
    echo "SPECIFICATION"
    return
  fi
  echo "DRAWING"
}

derive_document_name() {
  local filename="$1"
  local stem="${filename%.pdf}"
  echo "${stem}"
}

cd "${BACKEND_DIR}"

for pdf_path in "${pdf_files[@]}"; do
  filename="$(basename "${pdf_path}")"
  document_name="$(derive_document_name "${filename}")"
  document_type="$(derive_document_type "${filename}")"

  cmd=(
    python3 -m scripts.run_full_pipeline
    "${pdf_path}"
    "${document_name}"
    "${document_type}"
    "${DISCIPLINE}"
    "${AUTHORITY_LEVEL}"
  )

  echo ""
  echo "Full pipeline command:"
  printf '  %q ' "${cmd[@]}"
  echo ""

  if [[ "${DRY_RUN}" == "1" ]]; then
    continue
  fi

  "${cmd[@]}"
done

echo ""
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "Dry run complete. Printed commands for ${#pdf_files[@]} PDF file(s)."
else
  echo "Full pipeline finished for ${#pdf_files[@]} PDF file(s)."
fi
