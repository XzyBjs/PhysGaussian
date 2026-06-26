#!/usr/bin/env bash
set -euo pipefail

ROOT="${GSSEG_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
GS_ROOT="${GS_ROOT:-${ROOT}/gaussian-splatting}"
SOURCE_DIR="${SOURCE_DIR:-${ROOT}/data/mipnerf360/kitchen}"
MODEL_DIR="${MODEL_DIR:-${ROOT}/models/kitchen_plus_truck_stack_dozer_negy_s032}"
IMAGES_DIR="${IMAGES_DIR:-images_4}"
ITERATION="${ITERATION:-3000}"
PYTHON_BIN="${PYTHON_BIN:-python}"

export PYTHONPATH="${GS_ROOT}:${GS_ROOT}/submodules/diff-gaussian-rasterization:${GS_ROOT}/submodules/simple-knn:${PYTHONPATH:-}"

"${PYTHON_BIN}" "${GS_ROOT}/render.py" \
  -s "${SOURCE_DIR}" \
  -m "${MODEL_DIR}" \
  --images "${IMAGES_DIR}" \
  --iteration "${ITERATION}" \
  --skip_test \
  --data_device cpu \
  --quiet "$@"

echo
echo "Rendered images:"
echo "${MODEL_DIR}/train/ours_${ITERATION}/renders"
