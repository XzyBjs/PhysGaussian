#!/usr/bin/env bash
# Local environment for Gaussian object extraction experiments.
#
# This script only affects the shell that sources it. It intentionally points
# CUDA_HOME/PATH to the repo-local conda env and does not modify machine-wide
# CUDA under /usr/local/cuda or any system profile files.

set -euo pipefail

ROOT="${GSSEG_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONDA_ROOT="${CONDA_ROOT:-${HOME}/miniconda3}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-${ROOT}/.conda/gsseg_full}"

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_PREFIX}"

export CUDA_HOME="${CONDA_PREFIX}"
export PATH="${CONDA_PREFIX}/bin:${PATH}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${CONDA_PREFIX}/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH:-}"
export CPATH="${CONDA_PREFIX}/include:${CONDA_PREFIX}/lib/python3.10/site-packages/nvidia/cuda_runtime/include:${CONDA_PREFIX}/lib/python3.10/site-packages/nvidia/cuda_nvcc/include:${CPATH:-}"
export LIBRARY_PATH="${CONDA_PREFIX}/lib:${CONDA_PREFIX}/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:${LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${ROOT}/gaussian-splatting:${ROOT}/gaussian-splatting/submodules/diff-gaussian-rasterization:${ROOT}/gaussian-splatting/submodules/simple-knn:${PYTHONPATH:-}"

cd "${ROOT}"
