#!/usr/bin/env bash
set -euo pipefail

# --------- Updated paths ---------
PYSCRIPT="/home/patelo1/arcus/project/src/MedGemma2/retrain.py"

# Your new master CSV (MedGemma2)
CSV_DEFAULT="/home/patelo1/arcus/project/src/MedGemma2/combined_reports_random.with_split.csv"

# This stays your overall pipeline root (only needed for PYTHONPATH)
FULLPIPELINE_DIR="/mnt/arcus/lab/project/src/medgemma/Full_pipeline"

CONDA_ENV="medgemma39"

# Use the MedGemma2 master CSV unless MEDGEMMA_ANNOT is already set
export MEDGEMMA_ANNOT="${MEDGEMMA_ANNOT:-$CSV_DEFAULT}"
export PYTHONPATH="${FULLPIPELINE_DIR}${PYTHONPATH+:$PYTHONPATH}"

# Stability defaults
export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export PYTHONUNBUFFERED=1

# --------- Diagnostics ---------
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
else
  echo "nvidia-smi: not found"
fi

echo "PYSCRIPT: $PYSCRIPT"
echo "MEDGEMMA_ANNOT: $MEDGEMMA_ANNOT"
echo "PYTHONPATH: $PYTHONPATH"

# Count GPUs
NGPUS="$(conda run --no-capture-output -n "$CONDA_ENV" python - <<'PY'
import torch, sys
sys.stdout.write(str(torch.cuda.device_count()))
PY
)"
echo "Visible GPUs (torch): $NGPUS"

# Quick python test
conda run --no-capture-output -n "$CONDA_ENV" python - <<'PY' || true
import os, torch
print("python ok"); print("torch", torch.__version__)
print("cuda.is_available", torch.cuda.is_available())
print("cuda.device_count", torch.cuda.device_count())
print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
PY

# --------- Launch training ---------
if [ "${NGPUS}" -ge 1 ]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
  exec conda run --no-capture-output -n "$CONDA_ENV" python "$PYSCRIPT"
else
  exec conda run --no-capture-output -n "$CONDA_ENV" python "$PYSCRIPT"
fi
