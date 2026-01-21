#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate MedGemma predictions vs ground truth.

Features
- Slice-level pairing via --used-rows (pairs the Nth prediction per study to the Nth used_rows row for that study,
  then to the GT row with that positional row_index where 0 = first data row after header).
- Study-level fallback (original behavior) when --used-rows is not provided.
- Robust parsing of ground-truth stone presence to avoid NaNs/dtype warnings.
- Ignores any accidental gt_* columns shipped inside the predictions CSV.

Usage (slice-level; recommended if you have used_rows):
python eval.py \
  /path/to/predictions.test.csv \
  /path/to/combined_reports_random.with_split.test.csv \
  --used-rows /path/to/used_rows.test.csv \
  --out-json eval_summary.slice.json \
  --save-details eval_details.slice.csv \
  --save-confmat confmat_stone.slice.csv

Usage (study-level aggregation; legacy behavior):
python eval.py \
  /path/to/predictions.test.csv \
  /path/to/combined_reports_random.with_split.test.csv \
  --aggregate-by-study \
  --out-json eval_summary.study.json
"""

import argparse
import json
import math
import re
from typing import Any, Dict, Optional, List, Tuple

import numpy as np
import pandas as pd


# -------------------------
# Helpers
# -------------------------

def _to_bool_or_nan(x: Any) -> Optional[bool]:
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower()
    if s in ("true", "t", "1", "yes", "y"):
        return True
    if s in ("false", "f", "0", "no", "n"):
        return False
    # also catch phrases like "Stone detected: Yes"
    if "yes" in s:
        return True
    if re.search(r"\bno\b", s):
        return False
    return np.nan


def _side_from_text(s: Any) -> str:
    if pd.isna(s):
        return ""
    t = str(s).strip().lower()
    if "left" in t:
        return "left"
    if "right" in t:
        return "right"
    if "none" in t:
        return "none"
    return ""


def _parse_hydro(x: Any) -> Optional[bool]:
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower()
    if "unknown" in s:
        return np.nan
    if "yes" in s:
        return True
    if re.search(r"\bno\b", s):
        return False
    return np.nan


def _safe_mode(series: pd.Series) -> Any:
    vals = series.dropna()
    if len(vals) == 0:
        return np.nan
    return vals.mode().iloc[0]


def _scalar_to_str(x: Any):
    """Normalize weird cells (e.g., lists) to strings before parsing."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, (list, dict, tuple, set, np.ndarray)):
        return str(x)
    return str(x)


# (Optional) centroid helpers (not required for used_rows; harmless if present)
_CENTROID_COL_CANDIDATES_GT = ["centroid"]

def _parse_centroid_field(v: Any) -> Optional[Tuple[float, float, float]]:
    if pd.isna(v):
        return None
    s = str(v).strip().strip(" ()[]")
    parts = [p for p in re.split(r"[,\s]+", s) if p != ""]
    if len(parts) < 3:
        return None
    try:
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    except Exception:
        return None

def _extract_centroid_cols(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


# -------------------------
# Loaders
# -------------------------

def load_predictions(p_path: str) -> pd.DataFrame:
    """
    Expected columns (case-insensitive):
      - id (study id) [REQUIRED]
      - pred_stone (bool-ish) or derivable from pred_text
      - pred_size_y (float-ish) or derivable from pred_text
      - pred_loc (free text: 'left kidney', 'right kidney', 'none')
      - pred_hydro (bool-ish)
      - pred_text (optional blob)
    """
    df = pd.read_csv(p_path)
    df.columns = [c.lower() for c in df.columns]

    if "id" not in df.columns:
        raise ValueError("Predictions CSV must include an 'id' column.")

    # NEW: ensure we don’t accidentally use GT fields that leaked into predictions
    df.drop(columns=[c for c in df.columns if c.startswith("gt_")], errors="ignore", inplace=True)

    # pred_stone
    if "pred_stone" in df.columns:
        df["pred_stone"] = df["pred_stone"].apply(_to_bool_or_nan)
    else:
        if "pred_text" in df.columns:
            df["pred_stone"] = df["pred_text"].astype(str).str.contains(r"Stone detected:\s*Yes", case=False, regex=True)
        else:
            df["pred_stone"] = np.nan

    # pred_hydro
    if "pred_hydro" in df.columns:
        df["pred_hydro"] = df["pred_hydro"].apply(_to_bool_or_nan)
    else:
        df["pred_hydro"] = np.nan

    # pred_loc / side
    if "pred_loc" not in df.columns:
        df["pred_loc"] = ""
    df["pred_side"] = df["pred_loc"].apply(_side_from_text)

    # pred_size_y
    if "pred_size_y" in df.columns:
        df["pred_size_y"] = pd.to_numeric(df["pred_size_y"], errors="coerce")
    else:
        if "pred_text" in df.columns:
            y = df["pred_text"].astype(str).str.extract(r"SizeY\s*\(mm\)\s*:\s*([0-9]+(?:\.[0-9]+)?)", expand=False)
            df["pred_size_y"] = pd.to_numeric(y, errors="coerce")
        else:
            df["pred_size_y"] = np.nan

    return df


def load_ground_truth(gt_path: str) -> pd.DataFrame:
    """
    Expected GT columns (case-insensitive):
      - study_id [REQUIRED]
      - stone_detected_field and/or groundtruth (text blobs with Yes/No)
      - measure.1 (Y dimension)
      - laterality (left/right)
      - associated_conditions (hydronephrosis/hydroureteronephrosis: yes/no/unknown)
      - centroid (optional)
    """
    gt = pd.read_csv(gt_path)
    gt.columns = [c.lower() for c in gt.columns]
    if "study_id" not in gt.columns:
        raise ValueError("Ground-truth CSV must include 'study_id'.")

    # Normalize text before boolean parsing
    for col in ("stone_detected_field", "groundtruth"):
        if col in gt.columns:
            gt[col] = gt[col].apply(_scalar_to_str)

    # Build gt_stone in object dtype (safe for NaN/True/False assignments)
    gt["gt_stone"] = pd.Series([np.nan] * len(gt), dtype="object")

    if "stone_detected_field" in gt.columns:
        v = gt["stone_detected_field"].apply(_to_bool_or_nan)
        mask = v.notna()
        gt.loc[mask, "gt_stone"] = v[mask]

    if "groundtruth" in gt.columns:
        v = gt["groundtruth"].apply(_to_bool_or_nan)
        mask = gt["gt_stone"].isna() & v.notna()
        gt.loc[mask, "gt_stone"] = v[mask]

    # Size Y
    gt["gt_size_y"] = pd.to_numeric(gt.get("measure.1", np.nan), errors="coerce")

    # Side
    if "laterality" in gt.columns:
        gt["gt_side"] = gt["laterality"].apply(_side_from_text)
    else:
        gt["gt_side"] = ""

    # Hydro
    if "associated_conditions" in gt.columns:
        gt["gt_hydro"] = gt["associated_conditions"].apply(_parse_hydro)
    else:
        gt["gt_hydro"] = np.nan

    # Optional centroid tuple (unused in used_rows flow; harmless)
    cen_col = _extract_centroid_cols(gt, _CENTROID_COL_CANDIDATES_GT)
    if cen_col:
        gt["_gt_centroid_tuple"] = gt[cen_col].apply(_parse_centroid_field)
    else:
        gt["_gt_centroid_tuple"] = None

    # Positional row index to align with used_rows.row_index (first data row = 0)
    gt = gt.reset_index(drop=False).rename(columns={"index": "_gt_row_index"})
    return gt


def load_used_rows(path: str) -> pd.DataFrame:
    """
    Expects columns: row_index, id
    row_index corresponds to the *positional* data row in the GT CSV
    (first non-header row = 0).
    """
    ur = pd.read_csv(path)
    ur.columns = [c.lower() for c in ur.columns]
    if "row_index" not in ur.columns or "id" not in ur.columns:
        raise ValueError("used_rows CSV must have columns: row_index,id")
    ur["row_index"] = pd.to_numeric(ur["row_index"], errors="coerce").astype("Int64")
    return ur


# -------------------------
# Metrics
# -------------------------

def confusion_matrix_binary(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, int]:
    tp = int(((y_true == True) & (y_pred == True)).sum())
    tn = int(((y_true == False) & (y_pred == False)).sum())
    fp = int(((y_true == False) & (y_pred == True)).sum())
    fn = int(((y_true == True) & (y_pred == False)).sum())
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def classification_report_from_confmat(cm: Dict[str, int]) -> Dict[str, float]:
    tp, tn, fp, fn = cm["tp"], cm["tn"], cm["fp"], cm["fn"]
    total = tp + tn + fp + fn
    acc = (tp + tn) / total if total else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (not math.isnan(prec) and not math.isnan(rec) and (prec + rec) > 0) else float("nan")
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "total": total}


def size_metrics(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
    err = y_pred - y_true
    mse = float(np.mean(np.square(err))) if len(err) else float("nan")
    rmse = float(np.sqrt(mse)) if not math.isnan(mse) else float("nan")
    mae = float(np.mean(np.abs(err))) if len(err) else float("nan")
    bias = float(np.mean(err)) if len(err) else float("nan")
    return {"mse": mse, "rmse": rmse, "mae": mae, "bias": bias, "n": int(len(err))}


def lenient_location_match(pred_side: str, gt_sides_joined: str) -> Optional[bool]:
    if not isinstance(pred_side, str) or not isinstance(gt_sides_joined, str):
        return np.nan
    ps = pred_side.strip().lower()
    if ps in ("", "none"):
        return np.nan
    gt_set = set([s for s in gt_sides_joined.split(";") if s])
    if not gt_set:
        return np.nan
    return ps in gt_set


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser(description="Evaluate MedGemma predictions vs ground truth (supports used_rows pairing).")
    ap.add_argument("predictions_csv", type=str)
    ap.add_argument("groundtruth_csv", type=str)
    ap.add_argument("--used-rows", type=str, default=None,
                    help="CSV with columns row_index,id giving the GT row chosen for each generated prediction, in per-study order.")
    ap.add_argument("--aggregate-by-study", action="store_true",
                    help="Study-level aggregation (ignored if --used-rows is provided).")
    ap.add_argument("--out-json", type=str, default=None)
    ap.add_argument("--save-details", type=str, default=None)
    ap.add_argument("--save-confmat", type=str, default=None)
    args = ap.parse_args()

    preds_raw = load_predictions(args.predictions_csv)
    gt_raw = load_ground_truth(args.groundtruth_csv)

    if args.used_rows:
        # ---------- Slice-level pairing via per-study order ----------
        ur = load_used_rows(args.used_rows)

        # Sequence within each study (file order)
        preds_ordered = preds_raw.copy()
        preds_ordered["_seq"] = preds_ordered.groupby("id").cumcount()

        ur_ordered = ur.copy()
        ur_ordered["_seq"] = ur_ordered.groupby("id").cumcount()

        # Map prediction (id,_seq) -> GT row_index
        map_df = pd.merge(
            preds_ordered,
            ur_ordered[["id", "_seq", "row_index"]],
            on=["id", "_seq"],
            how="left",
            validate="one_to_one"
        )

        missing_map = int(map_df["row_index"].isna().sum())
        if missing_map:
            print(f"[WARN] {missing_map} prediction rows lacked a mapping in used_rows (id+seq); they will be dropped.")
        map_df = map_df.dropna(subset=["row_index"]).copy()
        map_df["row_index"] = map_df["row_index"].astype(int)

        # Join to exact GT row by positional index
        merged = pd.merge(
            map_df,
            gt_raw,
            left_on="row_index",
            right_on="_gt_row_index",
            how="inner",
            suffixes=("", "_gt")
        )
        match_mode = "used_rows(id+seq → gt.row_index)"

        # Ensure we use the **ground-truth** fields for scoring (avoid collisions/suffix issues)
        for col in ["gt_stone", "gt_size_y", "gt_side", "gt_hydro"]:
            rcol = col + "_gt"
            if rcol in merged.columns:
                merged[col] = merged[rcol]

    else:
        # ---------- Study-level fallback ----------
        def majority_bool(s: pd.Series):
            s = s.dropna()
            if s.empty:
                return np.nan
            return True if (s == True).sum() >= (s == False).sum() else False

        preds = preds_raw.groupby("id", as_index=False).agg({
            "pred_stone": majority_bool,
            "pred_size_y": "median",
            "pred_hydro": lambda s: True if (s == True).any() else False if (s == False).any() else np.nan,
            "pred_side": _safe_mode,
        })

        def agg_stone(s: pd.Series):
            s = s.dropna()
            if s.empty:
                return np.nan
            if (s == True).any():
                return True
            if (s == False).all():
                return False
            return np.nan

        def agg_size_y(s: pd.Series):
            s = s.dropna()
            if s.empty:
                return np.nan
            return float(s.max())

        def agg_side(s: pd.Series):
            vals = sorted(set(v for v in s.dropna() if v))
            return ";".join(vals)

        def agg_hydro(s: pd.Series):
            s = s.dropna()
            if s.empty:
                return np.nan
            if (s == True).any():
                return True
            if (s == False).any():
                return False
            return np.nan

        gt = gt_raw.groupby("study_id", as_index=False).agg({
            "gt_stone": agg_stone,
            "gt_size_y": agg_size_y,
            "gt_side": agg_side,
            "gt_hydro": agg_hydro,
        })

        merged = pd.merge(preds, gt, left_on="id", right_on="study_id", how="inner")
        match_mode = "study"

    # --- Metrics ---
    stone_mask = merged["gt_stone"].notna() & merged["pred_stone"].notna()
    stone_cm = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    stone_report = {"accuracy": float("nan"), "precision": float("nan"), "recall": float("nan"), "f1": float("nan"), "total": 0}
    if stone_mask.any():
        stone_cm = confusion_matrix_binary(merged.loc[stone_mask, "gt_stone"], merged.loc[stone_mask, "pred_stone"])
        stone_report = classification_report_from_confmat(stone_cm)

    hydro_mask = merged["gt_hydro"].notna() & merged["pred_hydro"].notna()
    hydro_acc, hydro_total = (float("nan"), 0)
    if hydro_mask.any():
        hydro_acc = float((merged.loc[hydro_mask, "gt_hydro"] == merged.loc[hydro_mask, "pred_hydro"]).mean())
        hydro_total = int(hydro_mask.sum())

    loc_series = merged.apply(lambda r: lenient_location_match(r.get("pred_side", ""), r.get("gt_side", "")), axis=1)
    loc_valid = loc_series.notna()
    loc_acc = float(loc_series[loc_valid].mean()) if loc_valid.any() else float("nan")
    loc_total = int(loc_valid.sum())

    size_mask = merged["gt_size_y"].notna() & merged["pred_size_y"].notna()
    size_report = {"mse": float("nan"), "rmse": float("nan"), "mae": float("nan"), "bias": float("nan"), "n": 0}
    if size_mask.any():
        size_report = size_metrics(merged.loc[size_mask, "gt_size_y"], merged.loc[size_mask, "pred_size_y"])

    # Save artifacts
    if args.save_details:
        out_df = merged.copy()
        out_df["size_err"] = np.where(size_mask, merged["pred_size_y"] - merged["gt_size_y"], np.nan)
        out_df.to_csv(args.save_details, index=False)

    if args.save_confmat:
        pd.DataFrame([stone_cm]).to_csv(args.save_confmat, index=False)

    summary = {
        "match_mode": match_mode,
        "rows_joined": int(len(merged)),
        "stone": {"confusion_matrix": stone_cm,
                  **{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in stone_report.items()}},
        "sizeY": {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in size_report.items()},
        "hydro": {"accuracy": None if isinstance(hydro_acc, float) and math.isnan(hydro_acc) else hydro_acc,
                  "n_scored": hydro_total},
        "location_lenient_side": {"accuracy": None if isinstance(loc_acc, float) and math.isnan(loc_acc) else loc_acc,
                                  "n_scored": loc_total},
    }

    print(f"=== EVAL SUMMARY (joined via {match_mode}) ===")
    print(f"Rows (joined): {summary['rows_joined']}")
    print("\nStone:"); print(summary["stone"])
    print("\nSizeY:"); print(summary["sizeY"])
    print("\nHydronephrosis:"); print(summary["hydro"])
    print("\nLocation (lenient side):"); print(summary["location_lenient_side"])

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
