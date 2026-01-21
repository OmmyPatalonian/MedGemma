#!/usr/bin/env bash
set -euo pipefail

# === User knobs ===
CONDA_ENV="medgemma39"

# Paths (tailored to your tree)
ROOT="/home/patelo1/arcus/project/src/medgemma/Full_pipeline"
TOOLS_DIR="${ROOT}/tools"

BASE_MODEL="/mnt/arcus/lab/project/src/medgemma/medgemma-4b-it-local"
ADAPTER_DIR="${ROOT}/medgemma_lora_ckpts/checkpoint-132"

GT_CSV="${ROOT}/combined_reports_random.with_split.test.csv"
PRED_DIR="${ROOT}/medgemma_lora_ckpts"
PRED_CSV="${PRED_DIR}/predictions.test.csv"     # evaluator will write here
VIZ_ROOT="${TOOLS_DIR}/viz_out"
POSTER_DIR="${TOOLS_DIR}/poster_figs"

# Interpretability batch settings (kept light for speed)
SALIENCY_MODE="vanilla"        # none|vanilla|ig|both
CPU_SALIENCY=1
IG_STEPS=16
DOWNSAMPLE=448
TARGET="stone"
BATCH_LIMIT=12

# === Env ===
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate "${CONDA_ENV}"
else
  echo "ERROR: conda not found" >&2; exit 1
fi

# Prefer python, fallback to python3
if command -v python >/dev/null 2>&1; then
  PY=python
elif command -v python3 >/dev/null 2>&1; then
  PY=python3
else
  echo "ERROR: No python found on PATH" >&2; exit 1
fi

export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1
export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1
export TRANSFORMERS_VERBOSITY=error
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

mkdir -p "${POSTER_DIR}"

echo "[1/3] Ensure predictions CSV exists: ${PRED_CSV}"
if [[ ! -f "${PRED_CSV}" ]]; then
  echo "  -> Running evaluator to create predictions..."
  "${PY}" "${ROOT}/Retraining/eval.py" \
    --aggregate-by-study \
    --pred-out "${PRED_CSV}"
else
  echo "  -> Found existing predictions."
fi

echo "[1b] Normalize key column to 'study_id' in both CSVs..."
TMP_GT="${ROOT}/tmp.gt.study_id.csv"
TMP_PR="${PRED_DIR}/tmp.pred.study_id.csv"

# IMPORTANT: args go BEFORE the heredoc, not after it
"${PY}" - "${GT_CSV}" "${PRED_CSV}" "${TMP_GT}" "${TMP_PR}" <<'PY'
import pandas as pd, sys, os

gt_path, pr_path, out_gt, out_pr = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]

def normalize_key(fp, outfp):
    df = pd.read_csv(fp)
    candidates = ["study_id","study_id_prefix","study_uid","sid","id"]
    for c in candidates:
        if c in df.columns:
            if c != "study_id":
                df = df.rename(columns={c:"study_id"})
            df.to_csv(outfp, index=False)
            return
    print(f"[ERROR] No study-id-like column found in {fp}. Headers: {list(df.columns)}", file=sys.stderr)
    sys.exit(2)

os.makedirs(os.path.dirname(out_gt), exist_ok=True)
os.makedirs(os.path.dirname(out_pr), exist_ok=True)

normalize_key(gt_path, out_gt)
normalize_key(pr_path, out_pr)
print("[ok] Wrote:", out_gt, "and", out_pr)
PY

echo "[2/3] Run interpretability on a small batch for case grid overlays..."
# Note: errors per case are written to viz_out/*/error.txt; allow batch to continue.
"${PY}" "${TOOLS_DIR}/interpret_medgemma.py" \
  --base "${BASE_MODEL}" \
  --adapter "${ADAPTER_DIR}" \
  --csv "${GT_CSV}" \
  --split test \
  --batch-all \
  --batch-limit "${BATCH_LIMIT}" \
  --outdir "poster_examples" \
  --dtype float16 \
  --saliency "${SALIENCY_MODE}" \
  $( [[ "${CPU_SALIENCY}" == "1" ]] && echo --cpu-saliency ) \
  --ig-steps "${IG_STEPS}" \
  --downsample-saliency "${DOWNSAMPLE}" \
  --target "${TARGET}" || true

# Optional: summarize failures
FAILS=$(find "${VIZ_ROOT}" -maxdepth 1 -type d -name "poster_examples_*" -exec test -f "{}/error.txt" \; -print | wc -l | tr -d ' ')
TOTAL=$(find "${VIZ_ROOT}" -maxdepth 1 -type d -name "poster_examples_*" | wc -l | tr -d ' ')
echo "   -> Interpretability folders: ${TOTAL} (errors: ${FAILS})"

echo "[3/3] Build poster figures into ${POSTER_DIR}..."
"${PY}" "${TOOLS_DIR}/make_poster_figs.py" \
  --gt-csv "${TMP_GT}" \
  --pred-csv "${TMP_PR}" \
  --viz-root "${VIZ_ROOT}" \
  --outdir "${POSTER_DIR}" \
  --study-id-col study_id \
  --subgroup-cols scanner,phase,stone_size_bin

echo "Done. Figures:"
ls -1 "${POSTER_DIR}"
