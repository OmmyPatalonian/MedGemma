#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
eval_poster_viz.py — Poster-ready evaluation for Base vs LoRA
Generates:
  1) ROC + PR curves with DeLong p-value (if probabilities present)
  2) Operating-point comparison at target sensitivity (specificity/PPV/NPV/F1) + McNemar test
  3) Calibration: Reliability diagram + ECE + Brier
  4) Decision Curve Analysis (net benefit vs threshold)
Outputs PNGs + a summary JSON.

Assumes study-level predictions. Tries to auto-detect columns:
  - ID: ['study_id', 'study_id_prefix', 'id']
  - Ground truth: ['gt_stone', 'stone_gt', 'groundtruth', 'y_true']
  - Binary pred:  ['pred_stone', 'stone_pred', 'y_pred']
  - Probability:  ['pred_stone_prob','stone_prob','p_stone','prob','proba','score','pred_prob']
If GT isn't in the prediction CSVs, provide --gt pointing to the test GT CSV.

Author: you + your AI pair
"""

import argparse, json, os, sys, math
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, average_precision_score,
    confusion_matrix, precision_score, recall_score, f1_score, brier_score_loss
)

# Optional: for McNemar
try:
    from statsmodels.stats.contingency_tables import mcnemar
    HAS_STATSMODELS = True
except Exception:
    HAS_STATSMODELS = False


# ---------------------- Utilities ----------------------

ID_CANDIDATES = ["study_id", "study_id_prefix", "id"]
GT_CANDIDATES = ["gt_stone", "stone_gt", "groundtruth", "y_true"]
BIN_CANDIDATES = ["pred_stone", "stone_pred", "y_pred"]
PROB_CANDIDATES = ["pred_stone_prob", "stone_prob", "p_stone", "prob", "proba", "score", "pred_prob"]

def pick_col(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
        # tolerate case variants
        for col in df.columns:
            if col.lower() == c.lower():
                return col
    return None

def coalesce_id(df: pd.DataFrame) -> pd.DataFrame:
    for c in ID_CANDIDATES:
        if c in df.columns:
            df["__id__"] = df[c].astype(str)
            return df
    # last resort: index
    df["__id__"] = df.index.astype(str)
    return df

def require(cond: bool, msg: str):
    if not cond:
        raise ValueError(msg)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def bootstrap_ci(arr, fn=np.mean, B=1000, alpha=0.05, rng=None):
    if rng is None:
        rng = np.random.default_rng(42)
    n = len(arr)
    if n == 0:
        return (np.nan, np.nan, np.nan)
    stats = []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        stats.append(fn(arr[idx]))
    lo = np.percentile(stats, 100*alpha/2)
    hi = np.percentile(stats, 100*(1 - alpha/2))
    return float(fn(arr)), float(lo), float(hi)


# ---------------------- DeLong AUC test ----------------------
# Minimal, self-contained DeLong implementation for two correlated ROC AUCs
# Based on standard formulations (Sun & Xu 2014) frequently used in open-source snippets.

def _compute_midrank(x):
    order = np.argsort(x)
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(len(x)) + 1
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    avg = sums[counts.cumsum() - counts] / counts
    return avg[inv]

def _delong_covariance(ground_truth, predictions):
    # ground_truth: 1 for positive, 0 for negative
    y = np.array(ground_truth)
    x = np.array(predictions)
    pos = x[y == 1]
    neg = x[y == 0]
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        raise ValueError("DeLong requires both positive and negative samples.")
    tx = _compute_midrank(np.concatenate([pos, neg]))
    tx_pos = tx[:m]
    tx_neg = tx[m:]
    auc = (tx_pos.mean() - (m + 1)/2) / n
    v01 = (tx_pos - (m + 1)/2) / n
    v10 = 1 - (tx_neg - (n + 1)/2) / m
    s01 = np.var(v01, ddof=1)
    s10 = np.var(v10, ddof=1)
    return auc, s01/m + s10/n

def delong_roc_test(y_true, score1, score2):
    # Returns z-statistic and p-value (two-sided)
    auc1, var1 = _delong_covariance(y_true, score1)
    auc2, var2 = _delong_covariance(y_true, score2)
    # covariance between AUCs ~ 0 if computed on same set with independent scores
    # conservative approach: use var1 + var2
    se = math.sqrt(var1 + var2)
    if se == 0:
        return 0.0, 1.0, auc1, auc2
    z = (auc1 - auc2) / se
    # two-sided p from normal
    from math import erf, sqrt
    p = 2 * (1 - 0.5 * (1 + erf(abs(z)/sqrt(2))))
    return z, p, auc1, auc2


# ---------------------- Calibration ----------------------

def expected_calibration_error(probs, y_true, n_bins=10):
    probs = np.asarray(probs)
    y = np.asarray(y_true).astype(int)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(probs, bins) - 1
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        conf = probs[m].mean()
        acc = y[m].mean()
        ece += (m.sum() / len(y)) * abs(acc - conf)
    return float(ece)


# ---------------------- Decision Curve ----------------------

def net_benefit(y_true, probs, thr):
    y = np.asarray(y_true).astype(int)
    p = np.asarray(probs)
    N = len(y)
    pred = (p >= thr).astype(int)
    tp = ((pred == 1) & (y == 1)).sum()
    fp = ((pred == 1) & (y == 0)).sum()
    odds = thr / (1 - thr)
    return tp / N - fp / N * odds

def decision_curve(y_true, probs, thresholds):
    return np.array([net_benefit(y_true, probs, t) for t in thresholds])


# ---------------------- Plotting helpers ----------------------

def style():
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 140,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False
    })

def plot_roc_pr(y, p_base, p_lora, outdir):
    fpr_b, tpr_b, _ = roc_curve(y, p_base)
    fpr_l, tpr_l, _ = roc_curve(y, p_lora)
    auc_b = roc_auc_score(y, p_base)
    auc_l = roc_auc_score(y, p_lora)

    prec_b, rec_b, _ = precision_recall_curve(y, p_base)
    prec_l, rec_l, _ = precision_recall_curve(y, p_lora)
    ap_b = average_precision_score(y, p_base)
    ap_l = average_precision_score(y, p_lora)

    # DeLong test (LoRA vs Base)
    z, p, auc1, auc2 = delong_roc_test(y, p_lora, p_base)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    # ROC
    ax[0].plot(fpr_b, tpr_b, label=f"Base (AUC={auc_b:.3f})")
    ax[0].plot(fpr_l, tpr_l, label=f"LoRA (AUC={auc_l:.3f})")
    ax[0].plot([0,1],[0,1],'--', lw=1, color='gray')
    ax[0].set_xlabel("False Positive Rate"); ax[0].set_ylabel("True Positive Rate")
    ax[0].set_title(f"ROC (DeLong z={z:.2f}, p={p:.3g})")
    ax[0].legend()

    # PR
    ax[1].plot(rec_b, prec_b, label=f"Base (AP={ap_b:.3f})")
    ax[1].plot(rec_l, prec_l, label=f"LoRA (AP={ap_l:.3f})")
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
    ax[1].set_title("Precision–Recall")
    ax[1].legend()

    fig.tight_layout()
    path = os.path.join(outdir, "roc_pr.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return {"roc_auc_base": auc_b, "roc_auc_lora": auc_l, "ap_base": ap_b, "ap_lora": ap_l, "delong_p": p, "delong_z": z}

def find_threshold_for_target_sens(y, probs, target_sens=0.95):
    fpr, tpr, th = roc_curve(y, probs)
    # closest tpr >= target
    ok = np.where(tpr >= target_sens)[0]
    if len(ok) == 0:
        # fallback to max sensitivity
        idx = np.argmax(tpr)
    else:
        idx = ok[0]
    return float(th[idx])

def operating_point_metrics(y, probs, thr):
    pred = (probs >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv  = tp / (tp + fp) if (tp + fp) else np.nan
    npv  = tn / (tn + fn) if (tn + fn) else np.nan
    f1   = f1_score(y, pred, zero_division=0)
    return {"thr": float(thr), "sens": sens, "spec": spec, "ppv": ppv, "npv": npv, "f1": f1, "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)}, pred

def plot_operating_point_bars(op_base, op_lora, outdir, target_sens):
    metrics = ["spec","ppv","npv","f1"]
    labels  = ["Specificity","PPV","NPV","F1"]
    bvals = [op_base[m] for m in metrics]
    lvals = [op_lora[m] for m in metrics]

    x = np.arange(len(metrics))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.6,4.2))
    ax.bar(x - w/2, bvals, width=w, label="Base")
    ax.bar(x + w/2, lvals, width=w, label="LoRA")
    ax.set_xticks(x, labels)
    ax.set_ylim(0,1.05)
    ax.axhline(1.0, color="gray", lw=0.5)
    ax.set_ylabel("Score")
    ax.set_title(f"Operating point @ sensitivity ≈ {target_sens:.2f}\n(thr_base={op_base['thr']:.3f}, thr_lora={op_lora['thr']:.3f})")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(outdir, "operating_point.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

def mcnemar_test(y, pred_a, pred_b):
    if not HAS_STATSMODELS:
        return {"available": False, "message": "statsmodels not installed"}
    # table:
    # a=both correct, b=base wrong lora right, c=base right lora wrong, d=both wrong (not actually used)
    correct_a = (pred_a == y)
    correct_b = (pred_b == y)
    b = int((~correct_a &  correct_b).sum())
    c = int(( correct_a & ~correct_b).sum())
    a = int(( correct_a &  correct_b).sum())
    d = int((~correct_a & ~correct_b).sum())
    table = [[a, b],[c, d]]
    res = mcnemar(table, exact=False, correction=True)
    return {"available": True, "b": b, "c": c, "a": a, "d": d, "chi2": float(res.statistic), "p": float(res.pvalue)}

def plot_calibration(y, p_base, p_lora, outdir, n_bins=10):
    def bin_xy(p, y):
        bins = np.linspace(0,1,n_bins+1)
        idx = np.digitize(p, bins)-1
        xs, ys, ns = [], [], []
        for b in range(n_bins):
            m = idx==b
            if m.sum()==0: continue
            xs.append(p[m].mean()); ys.append(y[m].mean()); ns.append(m.sum())
        return np.array(xs), np.array(ys), np.array(ns)

    ece_b = expected_calibration_error(p_base, y, n_bins)
    ece_l = expected_calibration_error(p_lora, y, n_bins)
    brier_b = brier_score_loss(y, p_base)
    brier_l = brier_score_loss(y, p_lora)

    xb, yb, nb = bin_xy(p_base, y)
    xl, yl, nl = bin_xy(p_lora, y)

    fig, ax = plt.subplots(figsize=(5.6,5.6))
    ax.plot([0,1],[0,1],'--',color='gray',lw=1,label="Perfect")
    ax.plot(xb, yb, marker='o', label=f"Base (ECE={ece_b:.3f}, Brier={brier_b:.3f})")
    ax.plot(xl, yl, marker='o', label=f"LoRA (ECE={ece_l:.3f}, Brier={brier_l:.3f})")
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    ax.set_xlabel("Mean predicted probability (bin)")
    ax.set_ylabel("Empirical accuracy (bin)")
    ax.set_title("Reliability diagram")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(outdir, "calibration.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return {"ece_base": ece_b, "ece_lora": ece_l, "brier_base": brier_b, "brier_lora": brier_l}

def plot_decision_curve(y, p_base, p_lora, outdir):
    thresholds = np.linspace(0.05, 0.95, 19)
    nb_b = decision_curve(y, p_base, thresholds)
    nb_l = decision_curve(y, p_lora, thresholds)
    # treat-all and treat-none
    # treat-all net benefit equals prevalence - (1-prevalence)*odds
    prev = np.mean(y)
    odds = thresholds/(1-thresholds)
    nb_all = prev - (1 - prev) * odds
    nb_none = np.zeros_like(thresholds)

    fig, ax = plt.subplots(figsize=(7.6,4.2))
    ax.plot(thresholds, nb_b, label="Base")
    ax.plot(thresholds, nb_l, label="LoRA")
    ax.plot(thresholds, nb_all, '--', color='gray', label="Treat all")
    ax.plot(thresholds, nb_none, '--', color='black', label="Treat none")
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision Curve Analysis")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(outdir, "decision_curve.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return {
        "thresholds": thresholds.tolist(),
        "net_benefit_base": nb_b.tolist(),
        "net_benefit_lora": nb_l.tolist()
    }


# ---------------------- Loading & merging ----------------------

def load_and_merge(base_csv, lora_csv, gt_csv=None):
    b = pd.read_csv(base_csv)
    l = pd.read_csv(lora_csv)
    b = coalesce_id(b)
    l = coalesce_id(l)
    # pick cols
    gt_col_b = pick_col(b, GT_CANDIDATES)
    gt_col_l = pick_col(l, GT_CANDIDATES)
    prob_b = pick_col(b, PROB_CANDIDATES)
    prob_l = pick_col(l, PROB_CANDIDATES)
    bin_b = pick_col(b, BIN_CANDIDATES)
    bin_l = pick_col(l, BIN_CANDIDATES)

    # Merge
    cols_b = ["__id__"]
    cols_l = ["__id__"]
    if gt_col_b: cols_b += [gt_col_b]
    if gt_col_l and gt_col_l not in cols_l: cols_l += [gt_col_l]
    if prob_b: cols_b += [prob_b]
    if prob_l: cols_l += [prob_l]
    if bin_b: cols_b += [bin_b]
    if bin_l: cols_l += [bin_l]
    b = b[cols_b].rename(columns={gt_col_b:"gt", prob_b:"p_base", bin_b:"yhat_base"})
    l = l[cols_l].rename(columns={gt_col_l:"gt", prob_l:"p_lora", bin_l:"yhat_lora"})

    df = pd.merge(b, l, on="__id__", how="inner", suffixes=("_b","_l"))
    # consolidate GT
    if "gt_b" in df.columns and "gt_l" in df.columns:
        df["gt"] = np.where(df["gt_b"].notna(), df["gt_b"], df["gt_l"])
    elif "gt" in df.columns:
        pass
    else:
        # use external GT
        require(gt_csv is not None, "Ground truth not found in prediction CSVs; please provide --gt.")
        g = pd.read_csv(gt_csv)
        g = coalesce_id(g)[["__id__"] + [pick_col(g, GT_CANDIDATES)]]
        g = g.rename(columns={pick_col(g, GT_CANDIDATES): "gt"})
        df = pd.merge(df, g, on="__id__", how="inner")

    # cast types
    df["gt"] = df["gt"].astype(int)
    if "yhat_base" in df: df["yhat_base"] = df["yhat_base"].astype(int)
    if "yhat_lora" in df: df["yhat_lora"] = df["yhat_lora"].astype(int)

    return df


# ---------------------- Main ----------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="Base predictions CSV")
    parser.add_argument("--lora", required=True, help="LoRA predictions CSV")
    parser.add_argument("--gt", default=None, help="Optional GT CSV if not contained in preds")
    parser.add_argument("--out", default="./poster_viz", help="Output directory")
    parser.add_argument("--target-sens", type=float, default=0.95, help="Target sensitivity for operating point")
    parser.add_argument("--bins", type=int, default=10, help="Bins for calibration ECE")
    args = parser.parse_args()

    ensure_dir(args.out)
    style()

    df = load_and_merge(args.base, args.lora, args.gt)
    y = df["gt"].values

    # presence flags
    has_prob = ("p_base" in df.columns) and ("p_lora" in df.columns) and df["p_base"].notna().any() and df["p_lora"].notna().any()
    has_bin  = ("yhat_base" in df.columns) and ("yhat_lora" in df.columns)

    summary = {
        "n": int(len(df)),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "paths": {"base": args.base, "lora": args.lora, "gt": args.gt},
        "target_sensitivity": args.target_sens
    }

    # 1) ROC/PR + DeLong
    if has_prob:
        rocpr = plot_roc_pr(y, df["p_base"].values, df["p_lora"].values, args.out)
        summary.update(rocpr)
    else:
        summary["roc_pr"] = "skipped (no probabilities found)"

    # 2) Operating point at target sensitivity + McNemar
    if has_prob:
        thr_b = find_threshold_for_target_sens(y, df["p_base"].values, args.target_sens)
        thr_l = find_threshold_for_target_sens(y, df["p_lora"].values, args.target_sens)
        op_b, pred_b = operating_point_metrics(y, df["p_base"].values, thr_b)
        op_l, pred_l = operating_point_metrics(y, df["p_lora"].values, thr_l)
        plot_operating_point_bars(op_b, op_l, args.out, args.target_sens)
        summary["operating_point_base"] = op_b
        summary["operating_point_lora"] = op_l
        # McNemar on paired predictions at their respective thresholds
        mres = mcnemar_test(y, pred_b, pred_l)
        summary["mcnemar"] = mres
    elif has_bin:
        # fallback: if only binary predictions exist, still do McNemar
        mres = mcnemar_test(y, df["yhat_base"].values, df["yhat_lora"].values)
        summary["mcnemar"] = mres

    # 3) Calibration (ECE/Brier) + reliability diagram
    if has_prob:
        cal = plot_calibration(y, df["p_base"].values, df["p_lora"].values, args.out, n_bins=args.bins)
        summary.update(cal)

    # 4) Decision Curve Analysis
    if has_prob:
        dca = plot_decision_curve(y, df["p_base"].values, df["p_lora"].values, args.out)
        summary["decision_curve"] = {"range": [0.05,0.95], **dca}
    else:
        summary["decision_curve"] = "skipped (no probabilities found)"

    # Save merged table (handy) and summary JSON
    df_out = os.path.join(args.out, "merged_eval_table.csv")
    df.to_csv(df_out, index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Console recap
    print("\n=== Poster Viz Summary ===")
    for k,v in summary.items():
        if isinstance(v, (float,int,str)):
            print(f"{k}: {v}")
    print(f"\nWrote outputs to: {os.path.abspath(args.out)}")
    print(" - roc_pr.png (if probs)")
    print(" - operating_point.png (if probs; else McNemar only)")
    print(" - calibration.png (if probs)")
    print(" - decision_curve.png (if probs)")
    print(" - merged_eval_table.csv")
    print(" - summary.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR:", e, file=sys.stderr)
        sys.exit(1)
