#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_poster_figs.py — Poster figure generator for Med-Gemma stone detection

What it makes (auto-skips gracefully when inputs are missing):
1) study_confusion_matrix.png          (Stone present Yes/No, study-level)
2) roc_pr_curves.png                   (if pred_stone_prob or prob_yes column exists)
3) calibration_curve.png               (same requirement as #2)
4) sizey_error_scatter.png             (pred vs GT SizeY with ±2mm band)
5) laterality_hydro_bars.png           (lenient/strict laterality; hydro accuracy)
6) subgroup_performance.png            (for any categorical subgroup columns you pass)
7) case_grid.png                       (TP/TN/FP/FN examples using viz_out/*/summary.json)

CLI lets you remap column names. Script is NA/NaN-safe and will skip plots that
lack enough data rather than crashing.
"""

import argparse
import json
import math
import os
from glob import glob
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score
)

# ---------- CLI ----------

def parse_args():
    ap = argparse.ArgumentParser(description="Generate poster figures for Med-Gemma stone detection")
    ap.add_argument("--gt-csv", required=True, type=str)
    ap.add_argument("--pred-csv", required=True, type=str)
    ap.add_argument("--outdir", required=True, type=str)

    # Keys / columns (defaults assume your evaluator naming)
    ap.add_argument("--study-id-col", type=str, default="study_id")
    ap.add_argument("--gt-stone-col", type=str, default="gt_stone")
    ap.add_argument("--gt-sizey-col", type=str, default="gt_size_y")
    ap.add_argument("--gt-hydro-col", type=str, default="gt_hydro")
    ap.add_argument("--gt-side-col", type=str, default="gt_side")
    ap.add_argument("--pred-stone-col", type=str, default="pred_stone")
    ap.add_argument("--pred-prob-cols", type=str, default="pred_stone_prob,prob_yes",
                    help="Comma list; first present column used for ROC/PR/Calibration")
    ap.add_argument("--pred-sizey-col", type=str, default="pred_size_y")
    ap.add_argument("--pred-hydro-col", type=str, default="pred_hydro")
    ap.add_argument("--pred-loc-col", type=str, default="pred_loc")

    ap.add_argument("--subgroup-cols", type=str, default="",
                    help="Comma-separated categorical columns to subgroup by (must exist in merged frame)")
    ap.add_argument("--viz-root", type=str, default="",
                    help="Root folder containing viz_out/*/summary.json for case grid")

    # Misc
    ap.add_argument("--bootstrap-n", type=int, default=1000)
    ap.add_argument("--random-seed", type=int, default=1337)
    ap.add_argument("--sizey_tol_mm", type=float, default=2.0)
    return ap.parse_args()

# ---------- Utilities ----------

def _ensure_outdir(d):
    os.makedirs(d, exist_ok=True)

def _coerce_bool01(series: pd.Series) -> pd.Series:
    """
    Map various encodings to {0,1} with NaN for unknown.
    Returns pandas Float64 (nullable) with values in {0.0,1.0,NaN}.
    """
    if series is None:
        return pd.Series([], dtype="Float64")
    s = series.copy()

    # Already boolean?
    if s.dtype == bool or str(s.dtype) == "boolean":
        return s.astype("Float64")

    # Normalize strings/numbers
    s = s.astype(str).str.strip().str.lower()
    true_vals = {"1", "true", "yes", "y", "t"}
    false_vals = {"0", "false", "no", "n", "f"}
    out = pd.Series(np.nan, index=s.index, dtype="Float64")
    out[s.isin(true_vals)] = 1
    out[s.isin(false_vals)] = 0

    # Also accept numeric strings
    numeric = pd.to_numeric(s, errors="coerce")
    out = out.fillna(numeric.where(numeric.isin([0, 1])))
    return out.astype("Float64")

def _dropna_pair(a: pd.Series, b: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    m = a.notna() & b.notna()
    return a[m].to_numpy(), b[m].to_numpy()

def _parse_laterality(s: str) -> Tuple[bool, bool]:
    """Return (left,right) flags parsed from free text."""
    if not isinstance(s, str):
        return (False, False)
    t = s.lower()
    return ("left" in t, "right" in t)

def _gt_sides_to_set(s: str) -> set:
    if not isinstance(s, str) or s.strip() == "":
        return set()
    return {p.strip().lower() for p in s.split(";") if p.strip()}

def _pick_first_existing(df: pd.DataFrame, cols: List[str]) -> Optional[str]:
    for c in cols:
        if c in df.columns:
            return c
    return None

def _bootstrap_acc(y_true: np.ndarray, y_pred: np.ndarray, n=1000, rng=None):
    rng = rng or np.random.default_rng(1337)
    if len(y_true) == 0:
        return float("nan"), float("nan"), float("nan")
    idx = np.arange(len(y_true))
    vals = []
    for _ in range(n):
        b = rng.choice(idx, size=len(idx), replace=True)
        vals.append((y_true[b] == y_pred[b]).mean())
    vals = np.array(vals)
    return float(vals.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def _maybe_rename_key(df: pd.DataFrame, desired: str) -> pd.DataFrame:
    """
    If `desired` not in df, try common aliases and rename to `desired`.
    """
    if desired in df.columns:
        return df
    aliases = ["study_id", "study_id_prefix", "study_uid", "sid", "id"]
    for a in aliases:
        if a in df.columns:
            return df.rename(columns={a: desired})
    return df  # leave as-is; caller will check

# ---------- Loading & merging ----------

def load_and_merge(args) -> pd.DataFrame:
    gt = pd.read_csv(args.gt_csv)
    pr = pd.read_csv(args.pred_csv)

    # Be forgiving about study key naming
    gt = _maybe_rename_key(gt, args.study_id_col)
    pr = _maybe_rename_key(pr, args.study_id_col)

    key = args.study_id_col
    if key not in gt.columns or key not in pr.columns:
        raise ValueError(f"study_id column '{key}' must exist in both CSVs. "
                         f"GT headers={list(gt.columns)}  PRED headers={list(pr.columns)}")

    df = pd.merge(gt, pr, on=key, suffixes=("_gtcsv","_predcsv"), how="inner")
    if len(df) == 0:
        raise ValueError("No overlapping studies after merge.")
    return df

# ---------- Figure 1: Confusion Matrix ----------

def fig_confusion(df: pd.DataFrame, args, outpath: str):
    if args.gt_stone_col not in df.columns or args.pred_stone_col not in df.columns:
        print("[confmat] Missing stone columns; skipping.")
        return

    y_true_f = _coerce_bool01(df[args.gt_stone_col])
    y_pred_f = _coerce_bool01(df[args.pred_stone_col])

    yt, yp = _dropna_pair(y_true_f, y_pred_f)
    if len(yt) == 0:
        print("[confmat] No overlapping known labels; skipping.")
        return

    yt_i = yt.astype(int)
    yp_i = np.rint(yp).astype(int)
    cm = confusion_matrix(yt_i, yp_i, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    total = cm.sum()
    acc = (tp + tn) / total if total > 0 else np.nan
    prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    rec = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else np.nan

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap=plt.cm.Blues, vmin=0, vmax=max(cm.max(), 1))
    ax.set_title("Study-level Stone Detection — Confusion Matrix")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: No", "Pred: Yes"])
    ax.set_yticklabels(["GT: No", "GT: Yes"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha='center', va='center')
    ax.set_xlabel(f"Acc={acc:.3f}  Prec={prec:.3f}  Rec={rec:.3f}  F1={f1:.3f}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Count")
    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)

# ---------- Figure 2: ROC + PR (if probabilities) ----------

def fig_roc_pr(df: pd.DataFrame, prob_col: str, args, outpath: str):
    if prob_col not in df.columns or args.gt_stone_col not in df.columns:
        print("[roc/pr] Missing columns; skipping.")
        return

    y_true_f = _coerce_bool01(df[args.gt_stone_col])
    p = pd.to_numeric(df[prob_col], errors="coerce")
    yt, pp = _dropna_pair(y_true_f, p)
    if len(yt) == 0:
        print("[roc/pr] No usable pairs; skipping.")
        return

    yt_i = yt.astype(int)
    fpr, tpr, _ = roc_curve(yt_i, pp)
    roc_auc = auc(fpr, tpr)
    prec, rec, _ = precision_recall_curve(yt_i, pp)
    ap = average_precision_score(yt_i, pp)

    fig = plt.figure(figsize=(10, 4))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    ax1.plot([0, 1], [0, 1], linestyle="--")
    ax1.set_xlabel("FPR"); ax1.set_ylabel("TPR"); ax1.set_title("ROC"); ax1.legend()

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(rec, prec, label=f"AP={ap:.3f}")
    ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision"); ax2.set_title("Precision–Recall"); ax2.legend()

    fig.suptitle("Study-level Stone Detection — ROC & PR")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(outpath, dpi=300)
    plt.close(fig)

# ---------- Figure 3: Calibration curve (if probabilities) ----------

def fig_calibration(df: pd.DataFrame, prob_col: str, args, outpath: str, n_bins=12):
    if prob_col not in df.columns or args.gt_stone_col not in df.columns:
        print("[calibration] Missing columns; skipping.")
        return

    y_true_f = _coerce_bool01(df[args.gt_stone_col])
    p = pd.to_numeric(df[prob_col], errors="coerce")
    yt, pp = _dropna_pair(y_true_f, p)
    if len(yt) == 0:
        print("[calibration] No usable pairs; skipping.")
        return

    yt_i = yt.astype(int)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(pp, bins) - 1
    mean_p, frac_pos = [], []
    for k in range(n_bins):
        mask = idx == k
        if mask.sum() == 0:
            continue
        mean_p.append(pp[mask].mean())
        frac_pos.append(yt_i[mask].mean())

    if not mean_p:
        print("[calibration] No bins with data; skipping.")
        return

    # ECE
    ece = 0.0
    for k in range(n_bins):
        mask = idx == k
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / len(pp)) * abs(yt_i[mask].mean() - pp[mask].mean())

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.plot(mean_p, frac_pos, marker="o")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(f"Calibration (ECE={ece:.3f})")
    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)

# ---------- Figure 4: SizeY error scatter ----------

def fig_sizey(df: pd.DataFrame, args, outpath: str, tol=2.0):
    if args.gt_sizey_col not in df.columns or args.pred_sizey_col not in df.columns:
        print("[sizey] Missing columns; skipping.")
        return

    y = pd.to_numeric(df[args.gt_sizey_col], errors="coerce")
    yhat = pd.to_numeric(df[args.pred_sizey_col], errors="coerce")
    yy, yyh = _dropna_pair(y, yhat)
    if len(yy) == 0:
        print("[sizey] No numeric pairs; skipping.")
        return

    rmse = math.sqrt(np.mean((yyh - yy) ** 2))
    mae = np.mean(np.abs(yyh - yy))
    bias = float(np.mean(yyh - yy))

    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.scatter(yy, yyh, s=12, alpha=0.8)
    lo = min(yy.min(), yyh.min()) - 1
    hi = max(yy.max(), yyh.max()) + 1
    ax.plot([lo, hi], [lo, hi], label="Ideal")
    ax.plot([lo, hi], [lo + tol, hi + tol], linestyle="--", label=f"+{tol} mm")
    ax.plot([lo, hi], [lo - tol, hi - tol], linestyle="--", label=f"-{tol} mm")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("GT SizeY (mm)"); ax.set_ylabel("Pred SizeY (mm)")
    ax.set_title(f"SizeY: RMSE={rmse:.2f}  MAE={mae:.2f}  Bias={bias:.2f}  (±{tol:.0f} mm band)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)

# ---------- Figure 5: Laterality & Hydro bars ----------

def fig_laterality_hydro(df: pd.DataFrame, args, outpath: str):
    # Laterality fields
    if args.gt_side_col not in df.columns or args.pred_loc_col not in df.columns:
        print("[laterality/hydro] Missing laterality columns; skipping laterality portion.")
        lenient_acc = strict_acc = np.nan
    else:
        gt_sets = df[args.gt_side_col].apply(_gt_sides_to_set)
        pred_lr = df[args.pred_loc_col].apply(_parse_laterality)
        pred_sets = pred_lr.apply(lambda t: {s for s, flag in zip(["left","right"], t) if flag})

        lenient_ok, strict_ok = [], []
        for gs, ps in zip(gt_sets, pred_sets):
            if len(gs) == 0 and len(ps) == 0:
                lenient_ok.append(True); strict_ok.append(True)
            else:
                lenient_ok.append(len(gs.intersection(ps)) > 0)
                strict_ok.append(gs == ps)
        lenient_acc = np.mean(lenient_ok) if len(lenient_ok) > 0 else np.nan
        strict_acc  = np.mean(strict_ok)  if len(strict_ok)  > 0 else np.nan

    # Hydro fields
    if args.gt_hydro_col not in df.columns or args.pred_hydro_col not in df.columns:
        print("[laterality/hydro] Missing hydro columns; hydro skipped.")
        hydro_acc = np.nan
    else:
        gh = _coerce_bool01(df[args.gt_hydro_col])
        ph = _coerce_bool01(df[args.pred_hydro_col])
        g, p = _dropna_pair(gh, ph)
        hydro_acc = float((np.rint(p).astype(int) == g.astype(int)).mean()) if len(g) > 0 else np.nan

    cats = ["Laterality (lenient)","Laterality (strict)","Hydronephrosis"]
    vals = [lenient_acc, strict_acc, hydro_acc]
    if all(np.isnan(vals)):
        print("[laterality/hydro] No usable data; skipping.")
        return

    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    xs = np.arange(len(cats))
    ax.bar(xs, [0 if np.isnan(v) else v for v in vals])
    ax.set_xticks(xs); ax.set_xticklabels(cats, rotation=15, ha="right")
    for i, v in enumerate(vals):
        if not np.isnan(v):
            ax.text(i, v + 0.015, f"{v:.2f}", ha="center", va="bottom")
        else:
            ax.text(i, 0.02, "n/a", ha="center", va="bottom")
    ax.set_ylim(0, 1.05)
    ax.set_title("Laterality & Hydro Accuracy")
    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)

# ---------- Figure 6: Subgroup performance ----------

def fig_subgroups(df: pd.DataFrame, args, outpath: str, subgroup_cols: List[str], n_boot=1000, seed=1337):
    if not subgroup_cols:
        print("[subgroups] No subgroup columns provided; skipping.")
        return
    if args.gt_stone_col not in df.columns or args.pred_stone_col not in df.columns:
        print("[subgroups] Missing stone columns; skipping.")
        return

    y_true_f = _coerce_bool01(df[args.gt_stone_col])
    y_pred_f = _coerce_bool01(df[args.pred_stone_col])
    rows = []
    rng = np.random.default_rng(seed)

    for col in subgroup_cols:
        if col not in df.columns:
            print(f"[subgroups] Missing column '{col}'; skipping.")
            continue
        for level, g in df.groupby(col):
            yt, yp = _dropna_pair(y_true_f.loc[g.index], y_pred_f.loc[g.index])
            if len(yt) < 3:
                continue
            m, lo, hi = _bootstrap_acc(yt.astype(int), np.rint(yp).astype(int), n=n_boot, rng=rng)
            rows.append((col, str(level), len(yt), m, lo, hi))

    if not rows:
        print("[subgroups] No subgroup data; skipping.")
        return

    sub = pd.DataFrame(rows, columns=["feature","level","N","acc","lo","hi"])
    features = list(sub["feature"].unique())
    fig_h = max(4, 2 + 2 * len(features))
    fig, axes = plt.subplots(len(features), 1, figsize=(6.4, fig_h), squeeze=False)
    for ax, f in zip(axes[:, 0], features):
        ss = sub[sub.feature == f].sort_values("acc", ascending=False)
        x = np.arange(len(ss))
        ax.bar(x, ss["acc"], color="#2F80ED", edgecolor="#1b1f24", linewidth=0.6)
        ax.errorbar(x, ss["acc"],
                    yerr=[ss["acc"] - ss["lo"], ss["hi"] - ss["acc"]],
                    fmt="none", ecolor="#1b1f24", capsize=3, linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lvl} (N={n})" for lvl, n in zip(ss["level"], ss["N"])],
                           rotation=25, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Accuracy by {f}")
    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)

# ---------- Figure 7: Case grid from viz_out ----------

def _collect_viz_cases(viz_root: str) -> Dict[str, Dict[str, str]]:
    """Return mapping study_id -> dict(with overlay paths + generated text)."""
    mapping: Dict[str, Dict[str, str]] = {}
    if not viz_root or not os.path.isdir(viz_root):
        return mapping
    for summ in glob(os.path.join(viz_root, "*", "summary.json")):
        try:
            with open(summ, "r") as f:
                meta = json.load(f)
            files = meta.get("files", {})
            folder = os.path.dirname(summ)
            leaf = os.path.basename(folder)

            # infer Medgemma* token from folder name; fallback to leaf
            sid = None
            for chunk in leaf.split("_"):
                if chunk.lower().startswith("medgemma"):
                    sid = chunk
            if sid is None:
                sid = leaf

            mapping[sid] = {
                "overlay": files.get("overlay_integrated_gradients", files.get("overlay_saliency")),
                "input": files.get("input_model_space"),
                "gen": meta.get("generated", "").strip()
            }
        except Exception:
            continue
    return mapping

def fig_case_grid(df: pd.DataFrame, args, outpath: str, viz_root: str, per_class: int = 2):
    if not viz_root or not os.path.isdir(viz_root):
        print("[case_grid] No viz_root provided or not a dir; skipping.")
        return
    vis = _collect_viz_cases(viz_root)
    if not vis:
        print("[case_grid] No summary.json found under viz_root; skipping.")
        return
    if args.gt_stone_col not in df.columns or args.pred_stone_col not in df.columns:
        print("[case_grid] Missing stone columns; skipping.")
        return

    y_true_f = _coerce_bool01(df[args.gt_stone_col])
    y_pred_f = _coerce_bool01(df[args.pred_stone_col])

    # Only consider rows with known GT+Pred
    mask = y_true_f.notna() & y_pred_f.notna()
    key = args.study_id_col
    sub = df.loc[mask, [key]].copy()
    sub["y_true"] = y_true_f[mask].astype(int).values
    sub["y_pred"] = np.rint(y_pred_f[mask]).astype(int).values

    def cls_row(row):
        if row.y_true == 1 and row.y_pred == 1: return "TP"
        if row.y_true == 0 and row.y_pred == 0: return "TN"
        if row.y_true == 0 and row.y_pred == 1: return "FP"
        if row.y_true == 1 and row.y_pred == 0: return "FN"
        return "NA"

    sub["case"] = sub.apply(cls_row, axis=1)

    panels = []
    for c in ["TP", "TN", "FP", "FN"]:
        grp = sub[sub.case == c]
        picks = []
        for _, r in grp.iterrows():
            sid = str(r[key])
            if sid in vis:
                picks.append(sid)
            else:
                # fuzzy: find any viz id that contains the key
                matches = [k for k in vis.keys() if sid in k]
                if matches:
                    picks.append(matches[0])
            if len(picks) >= per_class:
                break
        panels.extend([(c, sid) for sid in picks])

    if not panels:
        print("[case_grid] No matching studies with viz overlays; skipping.")
        return

    n = len(panels)
    cols = min(4, max(2, per_class * 2))
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows))
    axes = np.array(axes).reshape(rows, cols)

    import matplotlib.image as mpimg
    i = 0
    for r in range(rows):
        for c in range(cols):
            ax = axes[r, c]
            if i >= n:
                ax.axis("off"); continue
            tag, sid = panels[i]
            rec = vis.get(sid, {})
            img_path = rec.get("overlay") or rec.get("input")
            title = f"{tag}: {sid}"
            if img_path and os.path.isfile(img_path):
                try:
                    img = mpimg.imread(img_path)
                    ax.imshow(img); ax.set_title(title, fontsize=9); ax.axis("off")
                except Exception:
                    ax.text(0.5, 0.5, title, ha="center", va="center"); ax.axis("off")
            else:
                ax.text(0.5, 0.5, title + "\n(no overlay)", ha="center", va="center"); ax.axis("off")
            i += 1

    fig.suptitle("Qualitative Examples — TP/TN/FP/FN (overlays from viz_out)", y=0.98)
    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)

# ---------- Main ----------

def main():
    args = parse_args()
    _ensure_outdir(args.outdir)
    df = load_and_merge(args)

    # Choose probability column (optional)
    prob_col = _pick_first_existing(df, [c.strip() for c in args.pred_prob_cols.split(",") if c.strip()])

    # 1) Confusion matrix
    fig_confusion(df, args, os.path.join(args.outdir, "study_confusion_matrix.png"))

    # 2–3) ROC/PR & Calibration (optional)
    if prob_col is not None:
        fig_roc_pr(df, prob_col, args, os.path.join(args.outdir, "roc_pr_curves.png"))
        fig_calibration(df, prob_col, args, os.path.join(args.outdir, "calibration_curve.png"))
    else:
        print("[info] No probability column found; skipping ROC/PR/Calibration.")

    # 4) SizeY scatter
    fig_sizey(df, args, os.path.join(args.outdir, "sizey_error_scatter.png"), tol=args.sizey_tol_mm)

    # 5) Laterality & Hydro bars
    fig_laterality_hydro(df, args, os.path.join(args.outdir, "laterality_hydro_bars.png"))

    # 6) Subgroups (if provided)
    subgroup_cols = [s.strip() for s in args.subgroup_cols.split(",") if s.strip()]
    fig_subgroups(df, args, os.path.join(args.outdir, "subgroup_performance.png"),
                  subgroup_cols=subgroup_cols, n_boot=args.bootstrap_n, seed=args.random_seed)

    # 7) Case grid (if viz_root exists)
    if args.viz_root:
        fig_case_grid(df, args, os.path.join(args.outdir, "case_grid.png"), viz_root=args.viz_root, per_class=2)
    else:
        print("[info] No --viz-root given; skipping case grid.")

    print(f"Done. Figures saved to: {args.outdir}")

if __name__ == "__main__":
    main()
