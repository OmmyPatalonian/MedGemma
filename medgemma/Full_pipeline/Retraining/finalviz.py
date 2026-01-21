#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
finalviz.py — Poster-ready comparisons for LoRA-specialized vs Base

What you get (no probabilities needed):
  1) Paired improvement SLOPEGRAPH of slice correctness (base→lora)
  2) Reclassification SANKEY (True P / True N panels)
  3) Subgroup FOREST plot of ΔF1 (LoRA−Base) by stone size bins, laterality, hydro
  4) Bland–Altman (SizeY) per model + |error| CDF overlay
  5) Confusion transition HEATMAPS (True P / True N)

Optional:
  - If your GT CSV has a 'centroid' column AND your preds include attention peak
    columns ['attn_peak_x','attn_peak_y'] (per slice), we'll compute a
    centroid-distance violin (base vs lora). If not present, it’s skipped.

Usage (slice-level pairing with used_rows for *each* model; recommended):
  python finalviz.py \
    --base-pred /home/patelo1/arcus/project/src/medgemma/Full_pipeline/base_eval/predictions.test.csv \
    --lora-pred /home/patelo1/arcus/project/src/medgemma/Full_pipeline/medgemma_lora_ckpts/predictions.test.csv \
    --gt       /home/patelo1/arcus/project/src/medgemma/Full_pipeline/combined_reports_random.with_split.test.csv \
    --used-base /home/patelo1/arcus/project/src/medgemma/Full_pipeline/base_eval/used_rows.test.csv \
    --used-lora /home/patelo1/arcus/project/src/medgemma/Full_pipeline/medgemma_lora_ckpts/used_rows.test.csv \
    --out      /home/patelo1/arcus/project/src/medgemma/Full_pipeline/final_poster_viz

Notes
- We align each model’s predictions to ground truth via its own used_rows mapping
  (row_index,id). Then we INNER-JOIN base↔lora by GT row_index, so each row is
  the *same* slice.
- Matplotlib only (no seaborn). PNGs go in {out}/figs and we drop a merged CSV at
  {out}/paired_eval.csv for inspection.
"""

import argparse
import os
import re
import math
from typing import Any, Dict, Optional, Tuple, List

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.sankey import Sankey


# --------------------- parsing helpers ---------------------

def _to_bool_or_nan(x: Any) -> Optional[bool]:
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower()
    if s in ("true","t","1","yes","y"):
        return True
    if s in ("false","f","0","no","n"):
        return False
    if "yes" in s:
        return True
    if re.search(r"\bno\b", s):
        return False
    return np.nan

def _side_from_text(s: Any) -> str:
    if pd.isna(s): return ""
    t = str(s).strip().lower()
    if "left" in t: return "left"
    if "right" in t: return "right"
    if "none" in t: return "none"
    return ""

def _parse_hydro(x: Any) -> Optional[bool]:
    if pd.isna(x): return np.nan
    s = str(x).strip().lower()
    if "unknown" in s: return np.nan
    if "yes" in s: return True
    if re.search(r"\bno\b", s): return False
    return np.nan

def _scalar_to_str(x: Any):
    if pd.isna(x): return np.nan
    if isinstance(x, (list, tuple, dict, np.ndarray, set)): return str(x)
    return str(x)

def _parse_centroid_field(v: Any) -> Optional[Tuple[float,float,float]]:
    if pd.isna(v): return None
    s = str(v).strip().strip(" ()[]")
    parts = [p for p in re.split(r"[,\s]+", s) if p]
    if len(parts) < 3: return None
    try:
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    except Exception:
        return None


# --------------------- loading & alignment ---------------------

def load_predictions(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    if "id" not in df.columns:
        raise ValueError(f"Predictions CSV missing 'id': {path}")

    # sanitize leaked GT
    df.drop(columns=[c for c in df.columns if c.startswith("gt_")], errors="ignore", inplace=True)

    # stone
    if "pred_stone" in df.columns:
        df["pred_stone"] = df["pred_stone"].apply(_to_bool_or_nan)
    elif "pred_text" in df.columns:
        df["pred_stone"] = df["pred_text"].astype(str).str.contains(r"Stone detected\s*:\s*Yes", case=False, regex=True)
    else:
        df["pred_stone"] = np.nan

    # hydro
    if "pred_hydro" in df.columns:
        df["pred_hydro"] = df["pred_hydro"].apply(_to_bool_or_nan)
    else:
        df["pred_hydro"] = np.nan

    # side
    if "pred_loc" not in df.columns:
        df["pred_loc"] = ""
    df["pred_side"] = df["pred_loc"].apply(_side_from_text)

    # sizeY
    if "pred_size_y" in df.columns:
        df["pred_size_y"] = pd.to_numeric(df["pred_size_y"], errors="coerce")
    elif "pred_text" in df.columns:
        y = df["pred_text"].astype(str).str.extract(r"SizeY\s*\(mm\)\s*:\s*([0-9]+(?:\.[0-9]+)?)", expand=False)
        df["pred_size_y"] = pd.to_numeric(y, errors="coerce")
    else:
        df["pred_size_y"] = np.nan

    return df


def load_ground_truth(path: str) -> pd.DataFrame:
    gt = pd.read_csv(path)
    gt.columns = [c.lower() for c in gt.columns]
    if "study_id" not in gt.columns:
        raise ValueError("GT CSV must include 'study_id'")

    for col in ("stone_detected_field","groundtruth"):
        if col in gt.columns:
            gt[col] = gt[col].apply(_scalar_to_str)

    gt["gt_stone"] = pd.Series([np.nan]*len(gt), dtype="object")
    if "stone_detected_field" in gt.columns:
        v = gt["stone_detected_field"].apply(_to_bool_or_nan)
        m = v.notna()
        gt.loc[m,"gt_stone"] = v[m]
    if "groundtruth" in gt.columns:
        v = gt["groundtruth"].apply(_to_bool_or_nan)
        m = gt["gt_stone"].isna() & v.notna()
        gt.loc[m,"gt_stone"] = v[m]

    gt["gt_size_y"] = pd.to_numeric(gt.get("measure.1", np.nan), errors="coerce")
    gt["gt_side"]   = gt.get("laterality","").apply(_side_from_text) if "laterality" in gt.columns else ""
    gt["gt_hydro"]  = gt.get("associated_conditions", np.nan).apply(_parse_hydro) if "associated_conditions" in gt.columns else np.nan
    gt["_gt_row_index"] = np.arange(len(gt))

    # optional centroid
    if "centroid" in gt.columns:
        gt["_gt_centroid_tuple"] = gt["centroid"].apply(_parse_centroid_field)
    else:
        gt["_gt_centroid_tuple"] = None

    return gt


def load_used_rows(path: str) -> pd.DataFrame:
    ur = pd.read_csv(path)
    ur.columns = [c.lower() for c in ur.columns]
    if not {"row_index","id"}.issubset(ur.columns):
        raise ValueError("used_rows CSV must have columns: row_index,id")
    # row_index already refers to positional data rows (header not counted)
    ur["row_index"] = pd.to_numeric(ur["row_index"], errors="coerce").astype("Int64")
    return ur


def pair_model_with_gt(preds: pd.DataFrame, used_rows: pd.DataFrame, gt: pd.DataFrame, model_prefix: str) -> pd.DataFrame:
    """Return DF with GT row_index + model predictions, sequenced per-study."""
    preds = preds.copy()
    preds["_seq"] = preds.groupby("id").cumcount()
    ur = used_rows.copy()
    ur["_seq"] = ur.groupby("id").cumcount()
    m = pd.merge(preds, ur[["id","_seq","row_index"]], on=["id","_seq"], how="left", validate="one_to_one")
    m = m.dropna(subset=["row_index"]).copy()
    m["row_index"] = m["row_index"].astype(int)

    j = pd.merge(m, gt, left_on="row_index", right_on="_gt_row_index", how="inner", suffixes=("","_gt"))
    # keep only one GT copy, and rename model columns with prefix
    keep_cols = ["row_index","id","gt_stone","gt_size_y","gt_side","gt_hydro","_gt_centroid_tuple",
                 "pred_stone","pred_size_y","pred_hydro","pred_side"]
    for c in list(j.columns):
        if c not in keep_cols:
            pass
    out = j[keep_cols].copy()
    out = out.rename(columns={
        "pred_stone": f"{model_prefix}_pred_stone",
        "pred_size_y": f"{model_prefix}_pred_size_y",
        "pred_hydro": f"{model_prefix}_pred_hydro",
        "pred_side":  f"{model_prefix}_pred_side",
        "id": f"{model_prefix}_id",
    })
    return out


def make_paired(base_preds, lora_preds, gt, used_base, used_lora) -> pd.DataFrame:
    b = pair_model_with_gt(base_preds, used_base, gt, "base")
    l = pair_model_with_gt(lora_preds, used_lora, gt, "lora")
    # inner join on GT row_index to ensure same slice on both
    paired = pd.merge(b, l, on=["row_index","gt_stone","gt_size_y","gt_side","gt_hydro","_gt_centroid_tuple"], how="inner")
    # correctness
    paired["base_correct"] = (paired["base_pred_stone"] == paired["gt_stone"])
    paired["lora_correct"] = (paired["lora_pred_stone"] == paired["gt_stone"])
    # confusion labels per model
    def label_row(pred, gt):
        if pd.isna(pred) or pd.isna(gt): return "UNK"
        return ("TP" if (gt and pred) else
                "TN" if ((not gt) and (not pred)) else
                "FP" if ((not gt) and pred) else
                "FN")
    paired["base_conf"] = [label_row(p, g) for p, g in zip(paired["base_pred_stone"], paired["gt_stone"])]
    paired["lora_conf"] = [label_row(p, g) for p, g in zip(paired["lora_pred_stone"], paired["gt_stone"])]
    return paired


# --------------------- metrics ---------------------

def f1_from_bools(y_true: pd.Series, y_pred: pd.Series) -> float:
    mask = y_true.notna() & y_pred.notna()
    if not mask.any(): return float("nan")
    yt = y_true[mask]; yp = y_pred[mask]
    tp = int(((yt==True) & (yp==True)).sum())
    fp = int(((yt==False) & (yp==True)).sum())
    fn = int(((yt==True) & (yp==False)).sum())
    if tp==0 and (fp+fn)==0: return 1.0
    if (2*tp + fp + fn) == 0: return float("nan")
    return (2*tp) / (2*tp + fp + fn)

def specificity_from_bools(y_true, y_pred) -> float:
    mask = y_true.notna() & y_pred.notna()
    if not mask.any(): return float("nan")
    yt = y_true[mask]; yp = y_pred[mask]
    tn = int(((yt==False) & (yp==False)).sum())
    fp = int(((yt==False) & (yp==True)).sum())
    if (tn+fp)==0: return float("nan")
    return tn/(tn+fp)

def accuracy_from_bools(y_true, y_pred) -> float:
    mask = y_true.notna() & y_pred.notna()
    if not mask.any(): return float("nan")
    yt = y_true[mask]; yp = y_pred[mask]
    return float((yt==yp).mean())

def recall_from_bools(y_true, y_pred) -> float:
    mask = y_true.notna() & y_pred.notna()
    if not mask.any(): return float("nan")
    yt = y_true[mask]; yp = y_pred[mask]
    tp = int(((yt==True) & (yp==True)).sum())
    fn = int(((yt==True) & (yp==False)).sum())
    if (tp+fn)==0: return float("nan")
    return tp/(tp+fn)

def precision_from_bools(y_true, y_pred) -> float:
    mask = y_true.notna() & y_pred.notna()
    if not mask.any(): return float("nan")
    yt = y_true[mask]; yp = y_pred[mask]
    tp = int(((yt==True) & (yp==True)).sum())
    fp = int(((yt==False) & (yp==True)).sum())
    if (tp+fp)==0: return float("nan")
    return tp/(tp+fp)


# --------------------- plotting ---------------------

def ensure_dirs(out_dir: str):
    figs = os.path.join(out_dir, "figs")
    os.makedirs(figs, exist_ok=True)
    return figs

def plot_slopegraph(paired: pd.DataFrame, figs_dir: str):
    y0 = paired["base_correct"].astype(float)
    y1 = paired["lora_correct"].astype(float)

    colors = []
    for b,l in zip(y0, y1):
        if np.isnan(b) or np.isnan(l): colors.append("#bbbbbb")
        elif (b==0.0 and l==1.0): colors.append("#1a9850") # win
        elif (b==1.0 and l==0.0): colors.append("#d73027") # loss
        else: colors.append("#666666")

    plt.figure(figsize=(8,6), dpi=200)
    for i,(a,b,c) in enumerate(zip(y0,y1,colors)):
        if np.isnan(a) or np.isnan(b): continue
        plt.plot([0,1],[a,b], color=c, alpha=0.7, linewidth=1.2)
    plt.xticks([0,1], ["Base correct","LoRA correct"])
    plt.yticks([0,1], ["Wrong","Right"])
    plt.title("Slice correctness: Base → LoRA")
    plt.grid(axis="y", alpha=0.2)
    plt.savefig(os.path.join(figs_dir, "slope_correctness.png"), bbox_inches="tight")
    plt.close()

def _sankey_counts(paired: pd.DataFrame, true_positive: bool) -> Dict[Tuple[str,str], int]:
    sub = paired[ paired["gt_stone"]== (True if true_positive else False) ]
    flows = {}
    for b,l in zip(sub["base_conf"], sub["lora_conf"]):
        flows[(b,l)] = flows.get((b,l),0)+1
    return flows

def plot_sankey_panels(paired: pd.DataFrame, figs_dir: str):
    # True P
    flows_tp = _sankey_counts(paired, True)
    # True N
    flows_tn = _sankey_counts(paired, False)

    def draw(flows: Dict[Tuple[str,str],int], title: str, fname: str):
        if sum(flows.values())==0:
            # empty figure
            plt.figure(figsize=(6,4), dpi=200); plt.title(title + " (no data)"); plt.axis("off")
            plt.savefig(os.path.join(figs_dir, fname), bbox_inches="tight"); plt.close(); return

        # Build Sankey manually (matplotlib.sankey wants in/out flows balancing to 0).
        # We'll do two vertical stacks: Base on left, LoRA on right, with arrows between.
        cats = ["TP","FP","TN","FN"]
        left_y = {c:i for i,c in enumerate(cats)}
        right_y= {c:i for i,c in enumerate(cats)}

        plt.figure(figsize=(6,5), dpi=200)
        ax = plt.gca()
        # draw nodes
        for c in cats:
            ax.text(0.1, left_y[c], f"Base {c}", va="center")
            ax.text(0.9, right_y[c], f"LoRA {c}", va="center", ha="right")
        # draw flows
        maxv = max(flows.values()) if flows else 1
        for (b,l),v in flows.items():
            if b not in left_y or l not in right_y: continue
            ax.annotate("",
                xy=(0.85, right_y[l]), xytext=(0.15, left_y[b]),
                arrowprops=dict(arrowstyle="-|>", lw=0.8 + 3.0*(v/maxv), alpha=0.6))
            # label midpoint
            mx = 0.5; my = (left_y[b]+right_y[l])/2
            ax.text(mx, my, str(v), ha="center", va="center", fontsize=8)

        ax.set_xlim(0,1); ax.set_ylim(-0.5, len(cats)-0.5)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title)
        plt.savefig(os.path.join(figs_dir, fname), bbox_inches="tight")
        plt.close()

    draw(flows_tp, "Reclassification Sankey (True P)", "sankey_trueP.png")
    draw(flows_tn, "Reclassification Sankey (True N)", "sankey_trueN.png")

def plot_conf_transition_heatmaps(paired: pd.DataFrame, figs_dir: str):
    # For True P and True N separately, 2x2 of Base vs LoRA confusion states.
    def draw(true_pos: bool, fname: str, title: str):
        sub = paired[ paired["gt_stone"]==(True if true_pos else False) ].copy()
        order = ["TP","FP","TN","FN"]
        mat = np.zeros((4,4), dtype=int)
        for _,r in sub.iterrows():
            if r["base_conf"] in order and r["lora_conf"] in order:
                i = order.index(r["base_conf"])
                j = order.index(r["lora_conf"])
                mat[i,j]+=1
        plt.figure(figsize=(5.2,4.8), dpi=200)
        im = plt.imshow(mat, cmap="viridis")
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.xticks(range(4), order); plt.yticks(range(4), order)
        for i in range(4):
            for j in range(4):
                plt.text(j, i, str(mat[i,j]), ha="center", va="center", color="w" if mat[i,j]>0 else "gray", fontsize=9)
        plt.xlabel("LoRA"); plt.ylabel("Base"); plt.title(title)
        plt.savefig(os.path.join(figs_dir, fname), bbox_inches="tight")
        plt.close()

    draw(True,  "reclass_trueP_heatmap.png", "Reclassification (True P)")
    draw(False, "reclass_trueN_heatmap.png", "Reclassification (True N)")

def plot_forest_subgroups(paired: pd.DataFrame, figs_dir: str):
    rows = []

    # Helper to compute F1 in a subset and append delta
    def add_row(label: str, sub: pd.DataFrame):
        f1_b = f1_from_bools(sub["gt_stone"], sub["base_pred_stone"])
        f1_l = f1_from_bools(sub["gt_stone"], sub["lora_pred_stone"])
        n = int(len(sub))
        rows.append((label, f1_l - f1_b, f1_b, f1_l, n))

    # Size bins
    sizes = paired["gt_size_y"]
    bins = [0,3,5,10,1e9]
    labels = ["0–3 mm","3–5 mm","5–10 mm",">10 mm"]
    if sizes.notna().any():
        cats = pd.cut(sizes, bins=bins, labels=labels, include_lowest=True)
        for lab in labels:
            sub = paired[cats==lab]
            if len(sub)>0: add_row(f"Size: {lab}", sub)

    # Laterality
    for side in ["left","right"]:
        sub = paired[ paired["gt_side"].astype(str).str.lower()==side ]
        if len(sub)>0: add_row(f"Side: {side}", sub)

    # Hydro
    for val, name in [(True,"hydro=Yes"), (False,"hydro=No")]:
        sub = paired[ paired["gt_hydro"]==val ]
        if len(sub)>0: add_row(f"{name}", sub)

    if not rows:
        # make empty fig placeholder
        plt.figure(figsize=(6,4), dpi=200); plt.title("Subgroup ΔF1 (no eligible data)"); plt.axis("off")
        plt.savefig(os.path.join(figs_dir, "forest_subgroups.png"), bbox_inches="tight")
        plt.close(); return

    rows.sort(key=lambda x: x[1])  # sort by delta
    labels = [r[0] for r in rows]
    deltas = [r[1] for r in rows]
    ns     = [r[4] for r in rows]

    y = np.arange(len(labels))
    plt.figure(figsize=(7.2, max(3.2, 0.45*len(labels)+1.5)), dpi=200)
    plt.axvline(0.0, color="#888", linestyle="--", linewidth=1)
    plt.hlines(y, [0], deltas, color="#2c7fb8", linewidth=3)
    plt.plot(deltas, y, "o", color="#2c7fb8")
    for i,(d,n) in enumerate(zip(deltas, ns)):
        plt.text(d + (0.01 if d>=0 else -0.01), y[i], f"  n={n}" if d>=0 else f"n={n}  ", va="center",
                 ha="left" if d>=0 else "right", fontsize=8)
    plt.yticks(y, labels)
    plt.xlabel("ΔF1 (LoRA − Base)")
    plt.title("Subgroup effects")
    plt.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "forest_subgroups.png"), bbox_inches="tight")
    plt.close()

def plot_bland_altman_and_cdf(paired: pd.DataFrame, figs_dir: str):
    # collect per model where both GT and pred exist
    def get_err(df, col):
        mask = df["gt_size_y"].notna() & df[col].notna()
        pred = df.loc[mask, col]
        gt = df.loc[mask, "gt_size_y"]
        return gt, pred, (pred-gt).astype(float).values

    gt_b, pred_b, err_b = get_err(paired, "base_pred_size_y")
    gt_l, pred_l, err_l = get_err(paired, "lora_pred_size_y")

    # Bland–Altman
    plt.figure(figsize=(10,4.5), dpi=200)

    # Base
    plt.subplot(1,2,1)
    if len(err_b)>0:
        mean_b = (gt_b.values + pred_b.values)/2
        bias_b = np.mean(err_b); sd_b = np.std(err_b, ddof=1)
        loa_lo = bias_b - 1.96*sd_b; loa_hi = bias_b + 1.96*sd_b
        plt.scatter(mean_b, err_b, s=16, alpha=0.6)
        plt.axhline(bias_b, color="#2c7fb8", lw=1.2, label=f"bias={bias_b:.2f}")
        plt.axhline(loa_lo, color="#888", ls="--", lw=1)
        plt.axhline(loa_hi, color="#888", ls="--", lw=1)
        plt.title(f"Bland–Altman (Base)  n={len(err_b)}")
        plt.xlabel("Mean of GT & Pred (mm)"); plt.ylabel("Error (Pred−GT) (mm)")
        plt.legend()
    else:
        plt.title("Bland–Altman (Base) — no SizeY")

    # LoRA
    plt.subplot(1,2,2)
    if len(err_l)>0:
        mean_l = (gt_l.values + pred_l.values)/2
        bias_l = np.mean(err_l); sd_l = np.std(err_l, ddof=1)
        loa_lo = bias_l - 1.96*sd_l; loa_hi = bias_l + 1.96*sd_l
        plt.scatter(mean_l, err_l, s=16, alpha=0.6)
        plt.axhline(bias_l, color="#1a9850", lw=1.2, label=f"bias={bias_l:.2f}")
        plt.axhline(loa_lo, color="#888", ls="--", lw=1)
        plt.axhline(loa_hi, color="#888", ls="--", lw=1)
        plt.title(f"Bland–Altman (LoRA)  n={len(err_l)}")
        plt.xlabel("Mean of GT & Pred (mm)"); plt.ylabel("Error (Pred−GT) (mm)")
        plt.legend()
    else:
        plt.title("Bland–Altman (LoRA) — no SizeY")

    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "bland_altman_sizeY.png"), bbox_inches="tight")
    plt.close()

    # |error| CDF
    plt.figure(figsize=(6.4,4.6), dpi=200)
    if len(err_b)>0:
        ab = np.sort(np.abs(err_b))
        yb = np.linspace(0,1,len(ab),endpoint=True)
        plt.plot(ab, yb, label=f"Base (n={len(ab)})")
    if len(err_l)>0:
        al = np.sort(np.abs(err_l))
        yl = np.linspace(0,1,len(al),endpoint=True)
        plt.plot(al, yl, label=f"LoRA (n={len(al)})")
    plt.xlabel("|SizeY error| (mm)"); plt.ylabel("CDF")
    plt.title("|SizeY| error distributions")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "sizeY_abs_error_cdf.png"), bbox_inches="tight")
    plt.close()

def plot_centroid_distance_if_available(paired: pd.DataFrame, figs_dir: str):
    # Requires _gt_centroid_tuple AND per-model attention peak columns.
    need_cols = ["_gt_centroid_tuple","attn_peak_x","attn_peak_y"]
    has_base = all([(f"base_{c}" if c.startswith("attn") else c) in paired.columns for c in need_cols])
    has_lora = all([(f"lora_{c}" if c.startswith("attn") else c) in paired.columns for c in need_cols])
    if not (has_base and has_lora):
        # Skip silently
        return

    def dist(px, py, cent):
        if pd.isna(px) or pd.isna(py) or cent is None: return np.nan
        # Use XZ distance (ignore Y) since your coronal slice fixes Y
        cx, _, cz = cent
        # if your peaks are in pixel space but centroid is index space, this is approximate;
        # adjust here if you have mapping.
        return math.sqrt((float(px)-cx)**2 + (float(py)-cz)**2)

    d_base = []
    d_lora = []
    for _,r in paired.iterrows():
        cent = r["_gt_centroid_tuple"]
        d_base.append(dist(r["base_attn_peak_x"], r["base_attn_peak_y"], cent))
        d_lora.append(dist(r["lora_attn_peak_x"], r["lora_attn_peak_y"], cent))

    d_base = pd.Series(d_base, dtype=float).dropna()
    d_lora = pd.Series(d_lora, dtype=float).dropna()
    if len(d_base)==0 and len(d_lora)==0: return

    plt.figure(figsize=(6.4,4.2), dpi=200)
    data = [d_base.values, d_lora.values]
    plt.violinplot(data, showmeans=True, showextrema=True)
    plt.xticks([1,2], ["Base","LoRA"])
    plt.ylabel("Distance to GT centroid (px/index units)")
    plt.title("Saliency/peak focus vs GT centroid")
    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "centroid_distance_violin.png"), bbox_inches="tight")
    plt.close()


# --------------------- main ---------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-pred", required=True, help="Base predictions CSV")
    ap.add_argument("--lora-pred", required=True, help="LoRA predictions CSV")
    ap.add_argument("--gt", required=True, help="Ground truth CSV (combined_reports_random.with_split.test.csv)")
    ap.add_argument("--used-base", required=True, help="used_rows CSV for BASE (row_index,id)")
    ap.add_argument("--used-lora", required=True, help="used_rows CSV for LORA (row_index,id)")
    ap.add_argument("--out", required=True, help="Output directory (will create figs/ inside)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    figs = ensure_dirs(args.out)

    base_preds = load_predictions(args.base_pred)
    lora_preds = load_predictions(args.lora_pred)
    gt = load_ground_truth(args.gt)
    used_base = load_used_rows(args.used_base)
    used_lora = load_used_rows(args.used_lora)

    paired = make_paired(base_preds, lora_preds, gt, used_base, used_lora)
    paired_out_csv = os.path.join(args.out, "paired_eval.csv")
    paired.to_csv(paired_out_csv, index=False)

    # ---- summary (print) ----
    acc_b  = accuracy_from_bools(paired["gt_stone"], paired["base_pred_stone"])
    acc_l  = accuracy_from_bools(paired["gt_stone"], paired["lora_pred_stone"])
    rec_b  = recall_from_bools(paired["gt_stone"], paired["base_pred_stone"])
    rec_l  = recall_from_bools(paired["gt_stone"], paired["lora_pred_stone"])
    pre_b  = precision_from_bools(paired["gt_stone"], paired["base_pred_stone"])
    pre_l  = precision_from_bools(paired["gt_stone"], paired["lora_pred_stone"])
    f1_b   = f1_from_bools(paired["gt_stone"], paired["base_pred_stone"])
    f1_l   = f1_from_bools(paired["gt_stone"], paired["lora_pred_stone"])
    spc_b  = specificity_from_bools(paired["gt_stone"], paired["base_pred_stone"])
    spc_l  = specificity_from_bools(paired["gt_stone"], paired["lora_pred_stone"])

    print("=== finalviz summary (paired slices) ===")
    print(f"n paired: {len(paired)}")
    print(f"accuracy  Base {acc_b:.3f}  LoRA {acc_l:.3f}  Δ {acc_l-acc_b:+.3f}")
    print(f"recall    Base {rec_b:.3f}  LoRA {rec_l:.3f}  Δ {rec_l-rec_b:+.3f}")
    print(f"precision Base {pre_b:.3f}  LoRA {pre_l:.3f}  Δ {pre_l-pre_b:+.3f}")
    print(f"F1        Base {f1_b:.3f}  LoRA {f1_l:.3f}  Δ {f1_l-f1_b:+.3f}")
    print(f"specific. Base {spc_b:.3f}  LoRA {spc_l:.3f}  Δ {spc_l-spc_b:+.3f}")
    print(f"paired CSV: {paired_out_csv}")

    # ---- figures ----
    plot_slopegraph(paired, figs)
    plot_sankey_panels(paired, figs)
    plot_conf_transition_heatmaps(paired, figs)
    plot_forest_subgroups(paired, figs)
    plot_bland_altman_and_cdf(paired, figs)
    plot_centroid_distance_if_available(paired, figs)

    print(f"Wrote figures to: {figs}")
    print("Done.")


if __name__ == "__main__":
    main()
