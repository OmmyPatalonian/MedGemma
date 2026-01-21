#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="medgemma39"
PY_SCRIPT="/home/patelo1/arcus/project/src/medgemma/Full_pipeline/Base.py"  # make sure this is the baseline predictor

# ---- paths expected by the baseline script ----
export MEDGEMMA_MODEL_DIR="/mnt/arcus/lab/project/src/medgemma/medgemma-4b-it-local"
export MEDGEMMA_IMAGE_DIR="/mnt/arcus/lab/project/src/updatedsept/medgemma"
export MEDGEMMA_ANNOT="/home/patelo1/arcus/project/src/medgemma/Full_pipeline/combined_reports_random.with_split.csv"
export MEDGEMMA_BASELINE_OUT="/home/patelo1/arcus/project/src/medgemma/Full_pipeline/base_eval"

# ---- runtime niceties ----
export PYTHONUNBUFFERED=1
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
mkdir -p "$MEDGEMMA_BASELINE_OUT"

# (optional) if you need to pin a GPU:
# export CUDA_VISIBLE_DEVICES=0

conda run --no-capture-output -n "$CONDA_ENV" python "$PY_SCRIPT"

#chmod +x /home/patelo1/arcus/project/src/medgemma/Full_pipeline/Base_run.sh

#lab-tasks submit-script \--name kidney-base-eval \--path /home/patelo1/arcus/project/src/medgemma/Full_pipeline/Base_run.sh \--gpu-count 1 \-ett 2

