!/usr/bin/env bash
set -euo pipefail

PYSCRIPT="/mnt/arcus/lab/project/src/medgemma/Full_pipeline/Retraining/Retraining.py"
CSV_DEFAULT="/mnt/arcus/lab/project/src/medgemma/Full_pipeline/combined_reports_random.csv"
FULLPIPELINE_DIR="/mnt/arcus/lab/project/src/medgemma/Full_pipeline"
CONDA_ENV="medgemmajoey"

export MEDGEMMA_ANNOT="${MEDGEMMA_ANNOT:-$CSV_DEFAULT}"
export PYTHONPATH="${FULLPIPELINE_DIR}${PYTHONPATH+:$PYTHONPATH}"

export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export PYTHONUNBUFFERED=1

echo "=== [Diag] GPU visibility & paths ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
else
  echo "nvidia-smi: not found (ok on some workers)"
fi
echo "PYSCRIPT: $PYSCRIPT"
echo "MEDGEMMA_ANNOT: $MEDGEMMA_ANNOT"
echo "PYTHONPATH: $PYTHONPATH"

# Ask PyTorch (inside the same conda env) how many GPUs it actually sees.
NGPUS="$(conda run --no-capture-output -n "$CONDA_ENV" python - <<'PY'
import sys, torch
sys.stdout.write(str(torch.cuda.device_count()))
PY
)"
echo "Visible GPUs (torch): $NGPUS"

echo "=== [Diag] Python & CUDA check (inside conda) ==="
conda run --no-capture-output -n "$CONDA_ENV" python - <<'PY' || true
import os, torch
print("Python ok.")
print("torch:", torch.__version__)
print("cuda.is_available:", torch.cuda.is_available())
print("cuda.device_count:", torch.cuda.device_count())
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
PY

# Single-GPU/CPU path only (avoid DDP/NCCL issues)
if [ "${NGPUS}" -ge 1 ]; then
  echo "=== Launching single-GPU training ==="
  # If the scheduler set CUDA_VISIBLE_DEVICES, keep it; else default to the first GPU.
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
  exec conda run --no-capture-output -n "$CONDA_ENV" python "$PYSCRIPT"
else
  echo "=== No GPU visible from within the task. Running on CPU (slow). ==="
  exec conda run --no-capture-output -n "$CONDA_ENV" python "$PYSCRIPT"
fi
