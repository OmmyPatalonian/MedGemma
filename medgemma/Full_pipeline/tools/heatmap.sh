#!/usr/bin/env bash
# heatmap.sh — Run saliency/IG heatmaps for a *specific CSV line* (1-based, header not counted)
#
# Examples:
#   ./heatmap.sh --line 22                       # Base vs LoRA, saliency
#   ./heatmap.sh --line 22 -m ig -k 64           # Base vs LoRA, IG(64)
#   ./heatmap.sh --line 22 --target hydro        # focus attribution on Hydronephrosis line
#   ./heatmap.sh --line 22 --no-lora             # Base only
#
# Flags:
#   --line N                Required. 1-based data row index in the test CSV (header not counted)
#   -o, --out DIR           Output root (default: ./finalviz)
#   -m, --method {saliency|ig}  (default: saliency)
#   -k, --ig-steps N        (default: 32)
#   --target {stone|hydro}  (default: stone)
#   --no-lora               Skip LoRA (Base only)
#   --env NAME              Conda env (default: medgemma39)
#   --conda PATH            Conda root (default: auto-detect)
#   -n, --dry-run           Print command and exit

set -euo pipefail

ENV_NAME="medgemma39"
CONDA_ROOT=""
DRYRUN="0"

# ---- Your paths ----
MODEL_DIR="/mnt/arcus/lab/project/src/medgemma/medgemma-4b-it-local"
ADAPTER="/home/patelo1/arcus/project/src/medgemma/Full_pipeline/medgemma_lora_ckpts/checkpoint-132"
CSV="/home/patelo1/arcus/project/src/medgemma/Full_pipeline/combined_reports_random.with_split.test.csv"
IMAGES="/mnt/arcus/lab/project/src/updatedsept/medgemma"

OUT="./finalviz"
METHOD="saliency"
IG_STEPS="32"
TARGET="stone"
LINE=""

USE_LORA="1"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
CAND=(
  "${SCRIPT_DIR}/heatmap.py"
  "${SCRIPT_DIR}/tools/heatmap.py"
  "/home/patelo1/arcus/project/src/medgemma/Full_pipeline/tools/heatmap.py"
  "/mnt/arcus/project/src/medgemma/Full_pipeline/tools/heatmap.py"
  "/mnt/arcus/lab/project/src/medgemma/Full_pipeline/tools/heatmap.py"
)
SCRIPT=""
for c in "${CAND[@]}"; do
  [[ -f "$c" ]] && SCRIPT="$c" && break
done
if [[ -z "$SCRIPT" ]]; then
  echo "ERROR: heatmap.py not found. Tried:" >&2
  printf '  - %s\n' "${CAND[@]}" >&2
  exit 1
fi

usage() {
  grep '^#' "$0" | sed -e 's/^# \{0,1\}//'
  exit 0
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage ;;
    --line) LINE="${2:-}"; shift 2 ;;
    -o|--out) OUT="${2:-}"; shift 2 ;;
    -m|--method) METHOD="${2:-}"; shift 2 ;;
    -k|--ig-steps) IG_STEPS="${2:-}"; shift 2 ;;
    --target) TARGET="${2:-}"; shift 2 ;;
    --no-lora) USE_LORA="0"; shift 1 ;;
    --env) ENV_NAME="${2:-}"; shift 2 ;;
    --conda) CONDA_ROOT="${2:-}"; shift 2 ;;
    -n|--dry-run) DRYRUN="1"; shift 1 ;;
    --) shift; break ;;
    -*) echo "Unknown option: $1" >&2; usage ;;
    *) break ;;
  esac
done

if [[ -z "$LINE" ]]; then
  echo "ERROR: --line is required (1-based data row; header not counted)." >&2
  exit 1
fi
if [[ "$METHOD" != "saliency" && "$METHOD" != "ig" ]]; then
  echo "ERROR: --method must be saliency or ig" >&2
  exit 1
fi

activate_conda_env() {
  local env_name="$1"; local conda_root="$2"
  if [[ -n "${CONDA_PREFIX:-}" ]]; then
    local cur_env; cur_env="$(basename "${CONDA_PREFIX}")"
    if [[ "$cur_env" == "$env_name" ]]; then
      echo "[heatmap.sh] Using active env: ${cur_env}"; return 0
    else
      echo "[heatmap.sh] Switching env ${cur_env} → ${env_name}"
    fi
  fi
  local roots=()
  [[ -n "$conda_root" ]] && roots+=("$conda_root")
  roots+=("$HOME/miniconda3" "$HOME/anaconda3" "/opt/conda")
  local conda_sh=""
  for r in "${roots[@]}"; do
    [[ -f "${r}/etc/profile.d/conda.sh" ]] && conda_sh="${r}/etc/profile.d/conda.sh" && break
  done
  if [[ -z "$conda_sh" ]]; then
    if command -v micromamba >/dev/null 2>&1; then
      eval "$(micromamba shell hook -s bash)"
      micromamba activate "$env_name" || { echo "micromamba activate failed"; exit 1; }
      return 0
    fi
    echo "ERROR: conda.sh not found; pass --conda /path/to/miniconda3" >&2
    exit 1
  fi
  # shellcheck disable=SC1090
  source "$conda_sh"
  conda activate "$env_name" || { echo "conda activate failed"; exit 1; }
}
activate_conda_env "$ENV_NAME" "$CONDA_ROOT"

if command -v python >/dev/null 2>&1; then
  PYBIN="$(command -v python)"
else
  PYBIN="$(command -v python3)"
fi

mkdir -p "$OUT"

CMD=( "$PYBIN" "$SCRIPT"
  --base "$MODEL_DIR"
  --csv "$CSV"
  --images "$IMAGES"
  --line "$LINE"
  --out "$OUT"
  --method "$METHOD"
  --ig-steps "$IG_STEPS"
  --target "$TARGET"
)
if [[ "$USE_LORA" == "1" ]]; then
  CMD+=( --adapter "$ADAPTER" )
fi

echo "[heatmap.sh] Python: $PYBIN"
echo "[heatmap.sh] Script : $SCRIPT"
echo "[heatmap.sh] Running:"
printf '  %q' "${CMD[@]}"; echo

if [[ "$DRYRUN" == "1" ]]; then
  echo "[heatmap.sh] Dry run; not executing."
  exit 0
fi

"${CMD[@]}"
echo "[heatmap.sh] Done."
