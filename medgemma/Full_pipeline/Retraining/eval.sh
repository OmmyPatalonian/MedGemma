#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="medgemma39"
EVAL_PYSCRIPT="/home/patelo1/arcus/project/src/medgemma/Full_pipeline/Retraining/eval.py"

# Defaults (overridable with env when submitting)
export MODEL_DIR="${MODEL_DIR:-/mnt/arcus/lab/project/src/medgemma/medgemma-4b-it-local}"
export LORA_DIR="${LORA_DIR:-/mnt/arcus/lab/project/src/medgemma/Full_pipeline/medgemma_lora_ckpts/lora}"
export OUTPUT_DIR="${OUTPUT_DIR:-/mnt/arcus/lab/project/src/medgemma/Full_pipeline/medgemma_lora_ckpts}"
CSV_DEFAULT="/mnt/arcus/lab/project/src/medgemma/Full_pipeline/combined_reports_random.csv"
export MEDGEMMA_ANNOT="${MEDGEMMA_ANNOT:-$CSV_DEFAULT}"
export FULLPIPELINE_DIR="/mnt/arcus/lab/project/src/medgemma/Full_pipeline"
export PYTHONPATH="${FULLPIPELINE_DIR}${PYTHONPATH+:$PYTHONPATH}"

# Optional knobs:
export EVAL_EXAMPLES="${EVAL_EXAMPLES:-20}"

# Runtime hygiene
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export PYTHONUNBUFFERED=1

echo "=== [Diag] GPU visibility & paths ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
else
  echo "nvidia-smi: not found (ok on some workers)"
fi
echo "MODEL_DIR:   $MODEL_DIR"
echo "LORA_DIR:    $LORA_DIR"
echo "OUTPUT_DIR:  $OUTPUT_DIR"
echo "MEDGEMMA_ANNOT: $MEDGEMMA_ANNOT"
echo "PYTHONPATH:  $PYTHONPATH"

NGPUS="$(conda run --no-capture-output -n "$CONDA_ENV" python - <<'PY'
import torch, sys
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

if [ "${NGPUS}" -ge 1 ]; then
  echo "=== Launching single-GPU evaluation ==="
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
  exec conda run --no-capture-output -n "$CONDA_ENV" python "$EVAL_PYSCRIPT"
else
  echo "=== No GPU visible. Running eval on CPU (slow). ==="
  exec conda run --no-capture-output -n "$CONDA_ENV" python "$EVAL_PYSCRIPT"
fi
