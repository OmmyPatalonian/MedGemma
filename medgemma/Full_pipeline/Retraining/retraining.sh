#!/usr/bin/env bash
set -euo pipefail

PYSCRIPT="/mnt/arcus/lab/project/src/medgemma/Full_pipeline/Retraining/Retraining.py"
CSV_DEFAULT="/mnt/arcus/project/src/medgemma/Full_pipeline/combined_reports_random.with_split.csv"
FULLPIPELINE_DIR="/mnt/arcus/lab/project/src/medgemma/Full_pipeline"
CONDA_ENV="medgemma39"

export MEDGEMMA_ANNOT="${MEDGEMMA_ANNOT:-$CSV_DEFAULT}"
export PYTHONPATH="${FULLPIPELINE_DIR}${PYTHONPATH+:$PYTHONPATH}"
export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export PYTHONUNBUFFERED=1

if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi || true; else echo "nvidia-smi: not found"; fi
echo "PYSCRIPT: $PYSCRIPT"
echo "MEDGEMMA_ANNOT: $MEDGEMMA_ANNOT"
echo "PYTHONPATH: $PYTHONPATH"

NGPUS="$(conda run --no-capture-output -n "$CONDA_ENV" python - <<'PY'
import torch,sys; sys.stdout.write(str(torch.cuda.device_count()))
PY
)"
echo "Visible GPUs (torch): $NGPUS"

conda run --no-capture-output -n "$CONDA_ENV" python - <<'PY' || true
import os, torch
print("python ok"); print("torch", torch.__version__)
print("cuda.is_available", torch.cuda.is_available())
print("cuda.device_count", torch.cuda.device_count())
print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
PY

if [ "${NGPUS}" -ge 1 ]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
  exec conda run --no-capture-output -n "$CONDA_ENV" python "$PYSCRIPT"
else
  exec conda run --no-capture-output -n "$CONDA_ENV" python "$PYSCRIPT"
fi
