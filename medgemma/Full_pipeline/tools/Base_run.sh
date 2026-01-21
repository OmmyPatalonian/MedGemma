#!/usr/bin/env bash
set -euo pipefail

############################################################
# Base_run.sh — MedGemma LoRA interpretability launcher
# - Activates conda env
# - Verifies paths
# - Sets PYTHONPATH so Retraining.Retraining is importable
# - Runs interpret_medgemma.py with target-aware saliency
# - Streams logs to ~/.arcus_tasks and tools/logs
############################################################

############################
# User-tunable settings
############################

# Conda env
CONDA_ENV="medgemma39"

# Model + adapter
BASE_MODEL="/mnt/arcus/lab/project/src/medgemma/medgemma-4b-it-local"
ADAPTER_DIR="/home/patelo1/arcus/project/src/medgemma/Full_pipeline/medgemma_lora_ckpts/checkpoint-132"

# Script & repo layout
TOOLS_DIR="/home/patelo1/arcus/project/src/medgemma/Full_pipeline/tools"
SCRIPT_NAME="interpret_medgemma.py"   # keep in sync if you rename it
SCRIPT_PATH="${TOOLS_DIR}/${SCRIPT_NAME}"

# CSV/image selection (choose one path)
CSV_PATH="/home/patelo1/arcus/project/src/medgemma/Full_pipeline/combined_reports_random.with_split.csv"
SPLIT_NAME="test"                 # train|val|test (optional)
STUDY_ID="Medgemma15285130"       # e.g., Medgemma15285130
# OR: direct image path (uncomment and set, and comment STUDY_ID above)
# IMAGE_PATH="/path/to/your_ct_slice.png"

# Batch (optional; overrides STUDY_ID/IMAGE_PATH if enabled)
BATCH_ALL=0                       # 1 to iterate CSV rows
BATCH_LIMIT=0                     # 0 = all rows; else first N rows

# Output labeling (folder will be tools/viz_out/<label>_<timestamp>)
OUTDIR_LABEL="kidney_eval"

# Generation
MAX_NEW_TOKENS=80
DTYPE="float16"                   # float32|float16|bfloat16

# Saliency
SALIENCY_MODE="vanilla"           # none|vanilla|ig|both
CPU_SALIENCY=1                    # 1 = move model to CPU for saliency/IG
IG_STEPS=16                       # ↑ = smoother IG, slower
DOWNSAMPLE_SALIENCY=448           # long-side resize before saliency; 0 = off
TARGET_KIND="stone"               # stone|hydro|left_right|size

# Maintenance helpers
PURGE_VIZ_OUT=0                   # 1 = clean empty folders before run
SMOKE_TEST="${SMOKE_TEST:-0}"     # 1 = generation only, no saliency

# Optional GPU selection (comment to use defaults)
# export CUDA_VISIBLE_DEVICES=0

############################
# Environment setup
############################

echo "[$(date)] Starting Base_run.sh"

# Conda
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate "${CONDA_ENV}"
else
  echo "ERROR: Conda not found in PATH." >&2
  exit 1
fi

# Validate paths
[[ -d "${BASE_MODEL}" ]]  || { echo "ERROR: BASE_MODEL not found: ${BASE_MODEL}" >&2; exit 1; }
[[ -d "${ADAPTER_DIR}" ]] || { echo "ERROR: ADAPTER_DIR not found: ${ADAPTER_DIR}" >&2; exit 1; }
[[ -d "${TOOLS_DIR}"   ]] || { echo "ERROR: TOOLS_DIR not found: ${TOOLS_DIR}" >&2; exit 1; }
[[ -f "${SCRIPT_PATH}" ]] || { echo "ERROR: Script not found: ${SCRIPT_PATH}" >&2; exit 1; }

# Build repo roots for PYTHONPATH (so Retraining.Retraining imports cleanly)
PIPELINE_DIR="$(dirname "${TOOLS_DIR}")"
if [[ ! -d "${PIPELINE_DIR}" ]]; then
  echo "ERROR: PIPELINE_DIR missing: ${PIPELINE_DIR}" >&2
  exit 1
fi

# Logging (both global task log and local tools log)
export PYTHONUNBUFFERED=1
TASK_ROOT="${HOME}/.arcus_tasks/${TASK_ID:-local}/1"
LOG_DIR="${TASK_ROOT}"
mkdir -p "${LOG_DIR}"
COMBINED_LOG="${LOG_DIR}/combined.log"

LOCAL_LOG_DIR="${TOOLS_DIR}/logs"
mkdir -p "${LOCAL_LOG_DIR}"
LOCAL_LOG="${LOCAL_LOG_DIR}/$(date +%Y%m%d_%H%M%S)_Base_run.log"

# Tee all output to both logs
exec > >(tee -a "${COMBINED_LOG}" | tee -a "${LOCAL_LOG}") 2>&1
set -x

# Runtime env
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="${HOME}/.cache/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TRANSFORMERS_VERBOSITY=info
export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Critical: ensure training pipeline (Retraining.Retraining) is importable
export PYTHONPATH="${PIPELINE_DIR}:${PYTHONPATH:-}"

# Quick diag
python - <<'PY'
import torch, os, importlib
print("python ok")
print("torch", torch.__version__)
print("cuda.is_available", torch.cuda.is_available())
print("cuda.device_count", torch.cuda.device_count())
print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
for name in ["transformers","peft","accelerate","bitsandbytes"]:
    try:
        m = importlib.import_module(name)
        v = getattr(m, "__version__", "unknown")
    except Exception as e:
        v = f"not importable ({e})"
    print(f"{name}: {v}")
PY

############################
# Build command
############################

CMD=( python "${SCRIPT_PATH}"
  --base "${BASE_MODEL}"
  --adapter "${ADAPTER_DIR}"
  --max-new-tokens "${MAX_NEW_TOKENS}"
  --outdir "${OUTDIR_LABEL}"
  --dtype "${DTYPE}"
  --target "${TARGET_KIND}"
)

# Purge empty viz folders if requested
if [[ "${PURGE_VIZ_OUT}" == "1" ]]; then
  CMD+=( --purge-viz-out )
fi

# Saliency toggles
if [[ "${SMOKE_TEST}" == "1" ]]; then
  CMD+=( --saliency none )
else
  CMD+=( --saliency "${SALIENCY_MODE}" )
  if [[ "${CPU_SALIENCY}" == "1" ]]; then
    CMD+=( --cpu-saliency )
  fi
  CMD+=( --ig-steps "${IG_STEPS}" )
  if [[ "${DOWNSAMPLE_SALIENCY}" != "0" ]]; then
    CMD+=( --downsample-saliency "${DOWNSAMPLE_SALIENCY}" )
  fi
fi

# Selection logic: batch > CSV+study > image
if [[ "${BATCH_ALL}" == "1" ]]; then
  [[ -f "${CSV_PATH}" ]] || { echo "ERROR: BATCH_ALL=1 requires CSV_PATH" >&2; exit 1; }
  CMD+=( --batch-all --csv "${CSV_PATH}" )
  if [[ "${BATCH_LIMIT}" -gt 0 ]]; then
    CMD+=( --batch-limit "${BATCH_LIMIT}" )
  fi
  if [[ -n "${SPLIT_NAME:-}" ]]; then
    CMD+=( --split "${SPLIT_NAME}" )
  fi
else
  if [[ -n "${CSV_PATH:-}" && -f "${CSV_PATH}" && -n "${STUDY_ID:-}" ]]; then
    CMD+=( --csv "${CSV_PATH}" --study-id "${STUDY_ID}" )
    if [[ -n "${SPLIT_NAME:-}" ]]; then
      CMD+=( --split "${SPLIT_NAME}" )
    fi
  elif [[ -n "${IMAGE_PATH:-}" && -f "${IMAGE_PATH}" ]]; then
    CMD+=( --image "${IMAGE_PATH}" )
  else
    echo "ERROR: Provide one of: (BATCH_ALL=1 with CSV_PATH) OR (CSV_PATH+STUDY_ID) OR (IMAGE_PATH)." >&2
    exit 1
  fi
fi

# Helpful trap: on error, show last 200 lines of logs
trap 'code=$?; if [[ $code -ne 0 ]]; then echo "Run failed with code $code"; tail -n 200 "${COMBINED_LOG}" || true; fi' EXIT

echo "Running command:"
printf ' %q' "${CMD[@]}"; echo
"${CMD[@]}"

echo "[$(date)] Finished Base_run.sh"
