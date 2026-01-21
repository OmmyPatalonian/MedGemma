#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_eval_visuals_compare.py

Comparison-first visuals for MedGemma (LoRA vs Baseline) with:
- robust key-matching across JSON variants (Stone/stone, SizeY/sizeY, hydro/Hydronephrosis, location_lenient_side/Location (lenient side))
- blue-forward, high-contrast theme (easy to read on poster)
- centered layout + no clipped text (constrained_layout + bbox_inches='tight')
- n=0 / NaN-safe plotting (hatches/placeholders instead of broken axes)
- PDF packet assembly

Inputs:
  --lora-json       Path to eval_summary.slice.json for LoRA (required)
  --baseline-json   Path to eval_summary.slice.json for Baseline (optional)
  --outdir          Output folder (default: <lora-json-dir>/figs_compare)
  --title-lora      Label for LoRA (default: "LoRA")
  --title-base      Label for Baseline (default: "Baseline")

Outputs in outdir:
  - stone_confmats_side_by_side.png
  - stone_metrics_bars_with_CIs.png
  - hydro_laterality_accuracy_compare.png
  - size_metrics_compare.png
  - medgemma_eval_compare_packet.pdf
"""

import argparse, json, math, os
from dataclasses import dataclass
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cycler
from matplotlib.backends.backend_pdf import PdfPages

# ============================= THEME =============================
# High-contrast blue scheme (poster-friendly)
# Baseline = deeper blue, LoRA = brighter mid-blue,
# Outlines / error bars = near-black for maximum contrast
BASELINE_BLUE = "#0B3D91"   # deep, clean blue
LORA_BLUE     = "#2F80ED"   # vivid mid-blue
EDGE_DARK     = "#1b1f24"   # outlines, text, errorbars
HATCH_LIGHT   = "#D7E6FF"   # placeholder bars for n=0
GRID_LIGHT    = "#e5eefc"

plt.rcParams.update({
    "figure.constrained_layout.use": True,  # robust layout
    "axes.prop_cycle": cycler(color=[BASELINE_BLUE, LORA_BLUE, "#73A9F6", "#4C7CD6"]),
    "axes.edgecolor": EDGE_DARK,
    "xtick.color": EDGE_DARK,
    "ytick.color": EDGE_DARK,
    "text.color":  EDGE_DARK,
    "legend.edgecolor": EDGE_DARK,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "savefig.facecolor": "white",
})

def savefig_tight(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# ============================= UTILS =============================

@dataclass
class ProportionCI:
    p: float
    n: int
    lower: float
    upper: float
    k: int

def wilson_ci(k: int, n: int, z: float = 1.96) -> ProportionCI:
    if n is None or n <= 0:
        return ProportionCI(float("nan"), 0, float("nan"), float("nan"), 0)
    p_hat = k / n
    denom = 1 + (z**2)/n
    centre = p_hat + (z**2)/(2*n)
    rad = z*math.sqrt((p_hat*(1-p_hat) + (z**2)/(4*n))/n)
    lower = (centre - rad) / denom
    upper = (centre + rad) / denom
    return ProportionCI(p_hat, n, max(0.0, lower), min(1.0, upper), k)

def load_json(fp: str) -> Dict[str, Any]:
    with open(fp, "r") as f:
        return json.load(f)

def ensure_outdir(outdir: Optional[str], ref_path: str, suffix: str="figs_compare") -> str:
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        return outdir
    base = os.path.dirname(os.path.abspath(ref_path))
    d = os.path.join(base, suffix)
    os.makedirs(d, exist_ok=True)
    return d

# -------- robust key-matching across JSON variants --------
# Support both old and new keys (case-insensitive + nested)
STONE_ALIASES = [
    "Stone", "stone", "stone_metrics", "Stone detected", "classification_stone"
]
HYDRO_ALIASES = [
    "Hydronephrosis", "hydro", "Hydro", "hydro_metrics"
]
SIDE_ALIASES  = [
    "Location (lenient side)", "Laterality (lenient)", "Laterality",
    "side", "lenient_side", "lenient laterality", "location_lenient_side"
]
SIZE_ALIASES  = [
    "SizeY", "sizeY", "size", "size_y", "SizeY (mm)", "Size (Y)"
]

def _iter_dicts(d):
    from collections import deque
    q = deque([d])
    while q:
        cur = q.popleft()
        if isinstance(cur, dict):
            yield cur
            for v in cur.values():
                if isinstance(v, dict):
                    q.append(v)
                elif isinstance(v, list):
                    for x in v:
                        if isinstance(x, dict):
                            q.append(x)

def _lower_key_map(node: dict):
    return {str(k).lower(): k for k in node.keys()}

def _find_section(js: Dict[str, Any], aliases: List[str]) -> Optional[Dict[str, Any]]:
    if not isinstance(js, dict):
        return None
    alias_lc = [a.lower() for a in aliases]

    # top-level case-insensitive
    kmap = _lower_key_map(js)
    for a in alias_lc:
        if a in kmap and isinstance(js[kmap[a]], dict):
            return js[kmap[a]]

    # nested dicts
    for node in _iter_dicts(js):
        if not isinstance(node, dict): continue
        kmap = _lower_key_map(node)
        for a in alias_lc:
            if a in kmap and isinstance(node[kmap[a]], dict):
                return node[kmap[a]]

    # heuristic fallback
    for node in _iter_dicts(js):
        if not isinstance(node, dict): continue
        cm = node.get("confusion_matrix")
        if isinstance(cm, dict) and all(k in cm for k in ("tp","tn","fp","fn")):
            return node
        if "accuracy" in node and ("n" in node or "n_scored" in node):
            return node
        if any(k in node for k in ("rmse","mae","bias","mse")):
            return node
    return None

def get_stone(js: Dict[str, Any]) -> Tuple[int,int,int,int,float,float,float,float,int]:
    sec = _find_section(js, STONE_ALIASES) or {}
    cm = sec.get("confusion_matrix", {})
    tp = int(cm.get("tp", sec.get("tp", 0)))
    tn = int(cm.get("tn", sec.get("tn", 0)))
    fp = int(cm.get("fp", sec.get("fp", 0)))
    fn = int(cm.get("fn", sec.get("fn", 0)))
    total = int(sec.get("total", tp+tn+fp+fn))
    acc  = float(sec.get("accuracy", (tp+tn)/max(1, total)))
    prec = float(sec.get("precision", tp/max(1,tp+fp))) if (tp+fp)>0 else 0.0
    rec  = float(sec.get("recall", tp/max(1,tp+fn)))    if (tp+fn)>0 else 0.0
    f1   = float(sec.get("f1", (2*prec*rec)/max(1e-12,prec+rec))) if (prec+rec)>0 else 0.0
    return tp, tn, fp, fn, acc, prec, rec, f1, total

def get_size(js: Dict[str, Any]) -> Tuple[float,float,float,float,int]:
    sec = _find_section(js, SIZE_ALIASES) or {}
    mse  = float(sec.get("mse", float("nan")))
    rmse = float(sec.get("rmse", float("nan")))
    mae  = float(sec.get("mae", float("nan")))
    bias = float(sec.get("bias", float("nan")))
    n    = int(sec.get("n", sec.get("n_scored", 0)))
    return mse, rmse, mae, bias, n

def get_acc(js: Dict[str, Any], aliases: List[str]) -> Tuple[float,int]:
    sec = _find_section(js, aliases) or {}
    n = int(sec.get("n_scored", sec.get("n", 0)))
    acc = sec.get("accuracy", None)
    acc = float(acc) if acc is not None else float("nan")
    return acc, n

# =========================== PLOTTING ============================

def _draw_grid(ax):
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.6, color=GRID_LIGHT)

def confmat_panel(cm: np.ndarray, title: str, vmax_ref: int):
    ax = plt.gca()
    im = ax.imshow(cm, vmin=0, vmax=vmax_ref, cmap=plt.cm.Blues, interpolation="nearest")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(['Pred: Stone','Pred: No Stone'])
    ax.set_yticklabels(['GT: Stone','GT: No Stone'])
    row_sums = cm.sum(axis=1, keepdims=True).clip(min=1)
    pct = cm / row_sums

    # dynamic text color for legibility on dark cells
    thresh = 0.6 * vmax_ref if vmax_ref > 0 else 0
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            txt_color = "white" if val >= thresh else EDGE_DARK
            ax.text(j, i, f"{val}\n({pct[i,j]*100:.0f}%)",
                    ha='center', va='center', fontsize=11, color=txt_color)
    for spine in ax.spines.values():
        spine.set_color(EDGE_DARK)
    ax.set_title(title, fontsize=12)

def plot_confmats_side_by_side(stone_base, stone_lora, title_base, title_lora, out_png):
    tp_l, tn_l, fp_l, fn_l, *_ = stone_lora
    cm_l = np.array([[tp_l, fp_l], [fn_l, tn_l]], dtype=int)

    if stone_base:
        tp_b, tn_b, fp_b, fn_b, *_ = stone_base
        cm_b = np.array([[tp_b, fp_b], [fn_b, tn_b]], dtype=int)
        vmax_ref = max(cm_b.max(), cm_l.max(), 1)

        fig = plt.figure(figsize=(9.8, 4.9))
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.06])
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        cax = fig.add_subplot(gs[0, 2])

        fig.suptitle("Stone Detection — Confusion Matrices (counts & row %)", fontsize=13)
        plt.sca(ax1); confmat_panel(cm_b, f"{title_base}", vmax_ref)
        plt.sca(ax2); confmat_panel(cm_l, f"{title_lora}", vmax_ref)

        sm = plt.cm.ScalarMappable(cmap=plt.cm.Blues, norm=plt.Normalize(vmin=0, vmax=vmax_ref))
        fig.colorbar(sm, cax=cax, label='Count')

        savefig_tight(fig, out_png)
    else:
        vmax = cm_l.max() if cm_l.size else 1
        fig = plt.figure(figsize=(5.2, 4.7))
        confmat_panel(cm_l, f"{title_lora}", vmax)
        fig.suptitle("Stone Detection — Confusion Matrix (counts & row %)", fontsize=13)
        savefig_tight(fig, out_png)

def plot_stone_metrics_with_cis(base_vals, lora_vals, title_base, title_lora, out_png):
    """base_vals/lora_vals: (tp, tn, fp, fn, acc, prec, rec, f1, total)"""
    def cis(tp, tn, fp, fn, total):
        return {
            "Accuracy": wilson_ci(tp + tn, total),
            "Precision": wilson_ci(tp, tp + fp),
            "Recall":    wilson_ci(tp, tp + fn),
        }
    metrics = ["Accuracy","Precision","Recall"]

    base_ci = cis(*base_vals[:4], base_vals[8]) if base_vals else None
    lora_ci = cis(*lora_vals[:4], lora_vals[8])

    fig = plt.figure(figsize=(9.0,5.2))
    ax = plt.gca()
    x = np.arange(len(metrics))
    w = 0.38
    _draw_grid(ax)

    def unpack(ci_map):
        ys, los, his = [], [], []
        for m in metrics:
            c = ci_map[m]
            ys.append(c.p); los.append(c.lower); his.append(c.upper)
        return np.array(ys), np.array(los), np.array(his)

    if base_ci:
        yb, lob, hib = unpack(base_ci)
        yerr_b = np.array([yb - lob, hib - yb])
        ax.bar(x - w/2, yb, width=w, label=title_base,
               yerr=yerr_b, ecolor=EDGE_DARK, capsize=4, linewidth=0.8,
               color=BASELINE_BLUE, edgecolor=EDGE_DARK)

    yl, lol, hil = unpack(lora_ci)
    yerr_l = np.array([yl - lol, hil - yl])
    ax.bar(x + (0 if not base_ci else w/2), yl, width=w, label=title_lora,
           yerr=yerr_l, ecolor=EDGE_DARK, capsize=4, linewidth=0.8,
           color=LORA_BLUE, edgecolor=EDGE_DARK)

    ax.set_xticks(x); ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Stone — Metrics with 95% CIs (Wilson)")
    note = f"n={lora_vals[8]}" if not base_ci else f"n_base={base_vals[8]}, n_lora={lora_vals[8]}"
    ax.text(0.01, -0.14, note, transform=ax.transAxes, fontsize=9)
    ax.legend()
    savefig_tight(fig, out_png)

def plot_hydro_side_compare(base_acc_n, lora_acc_n, title_base, title_lora, out_png):
    labels = ["Hydronephrosis", "Laterality (lenient)"]
    fig = plt.figure(figsize=(9.0,5.0))
    ax = plt.gca()
    x = np.arange(len(labels))
    w = 0.38
    _draw_grid(ax)

    def mk_ci(acc, n):
        if n is None or n <= 0 or (isinstance(acc, float) and math.isnan(acc)):
            return None
        k = int(round(acc*n))
        return wilson_ci(k, n)

    base_vals = [mk_ci(*base_acc_n[0]), mk_ci(*base_acc_n[1])] if base_acc_n else [None, None]
    lora_vals = [mk_ci(*lora_acc_n[0]), mk_ci(*lora_acc_n[1])]

    def draw(ci_list, offs, lab_is_base):
        for i, c in enumerate(ci_list):
            xpos = x[i] + offs
            if c is None:
                ax.bar(xpos, 0, width=w, hatch="///", alpha=0.35,
                       color=HATCH_LIGHT, edgecolor=EDGE_DARK, label=None)
                continue
            yerr = np.array([[c.p - c.lower], [c.upper - c.p]])
            ax.bar(xpos, c.p, width=w,
                   yerr=yerr, ecolor=EDGE_DARK, capsize=4, linewidth=0.8,
                   color=(BASELINE_BLUE if lab_is_base else LORA_BLUE),
                   edgecolor=EDGE_DARK,
                   label=("Baseline" if lab_is_base else "LoRA") if i==0 else None)

    if base_acc_n:
        draw(base_vals, -w/2, True)
    draw(lora_vals, w/2 if base_acc_n else 0, False)

    # annotate n under ticks
    ticklabs = []
    for i, lab in enumerate(labels):
        n_b = base_acc_n[i][1] if base_acc_n else None
        n_l = lora_acc_n[i][1]
        ticklabs.append(f"{lab}\n(n_base={n_b}, n_lora={n_l})" if base_acc_n else f"{lab}\n(n={n_l})")

    ax.set_xticks(x); ax.set_xticklabels(ticklabs)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Hydronephrosis & Laterality — Accuracy with 95% CIs")
    ax.text(0.01, -0.18, "Note: small denominators inflate CI widths.", transform=ax.transAxes, fontsize=9)
    ax.legend()
    savefig_tight(fig, out_png)

def plot_size_compare(base_sz, lora_sz, title_base, title_lora, out_png):
    labels = ["RMSE (mm)", "MAE (mm)", "Bias (mm)"]
    fig = plt.figure(figsize=(9.0,5.0))
    ax = plt.gca()
    x = np.arange(len(labels))
    w = 0.38
    _draw_grid(ax)

    def vals(t):
        _, rmse, mae, bias, n = t
        return np.array([rmse, mae, bias], dtype=float), n

    def no_data():
        fig2 = plt.figure(figsize=(8.8, 4.0))
        ax2 = plt.gca(); ax2.axis("off")
        ax2.text(0.5, 0.5, "No size metrics (n=0)", ha="center", va="center", fontsize=12)
        savefig_tight(fig2, out_png)

    if not lora_sz and not base_sz:
        return no_data()

    yb = None; n_b = None
    if base_sz:
        yb, n_b = vals(base_sz)
    yl, n_l = vals(lora_sz)

    if (yb is None or not np.isfinite(yb).any()) and not np.isfinite(yl).any():
        return no_data()

    if base_sz and np.isfinite(yb).any():
        ax.bar(x - w/2, yb, width=w, label=title_base,
               color=BASELINE_BLUE, edgecolor=EDGE_DARK, linewidth=0.8)
    ax.bar(x + (0 if not base_sz else w/2), yl, width=w, label=title_lora,
           color=LORA_BLUE, edgecolor=EDGE_DARK, linewidth=0.8)

    # axis range from finite values only
    vals_all = []
    if base_sz and yb is not None:
        vals_all.append(yb[np.isfinite(yb)])
    vals_all.append(yl[np.isfinite(yl)])
    finite = np.concatenate(vals_all) if len(vals_all) else np.array([0.0])
    vmin, vmax = finite.min(), finite.max()
    pad_lo = 0.1 * (abs(vmin) if vmin != 0 else 1.0)
    pad_hi = 0.2 * (abs(vmax) if vmax != 0 else 1.0)
    ax.axhline(0, color=EDGE_DARK, linewidth=0.8)
    ax.set_ylim(vmin - pad_lo, vmax + pad_hi)

    # n annotation
    sub = f"n_base={n_b}, n_lora={n_l}" if base_sz else f"n={n_l}"
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Error / Bias (mm)")
    ax.set_title("SizeY — Error Metrics")
    ax.text(0.01, -0.14, sub, transform=ax.transAxes, fontsize=9)
    ax.legend()
    savefig_tight(fig, out_png)

# ============================== MAIN =============================

def main():
    ap = argparse.ArgumentParser(description="Compare MedGemma evals (LoRA vs Baseline)")
    ap.add_argument("--lora-json", required=True, help="LoRA eval_summary.slice.json")
    ap.add_argument("--baseline-json", default=None, help="Baseline eval_summary.slice.json (optional)")
    ap.add_argument("--outdir", default=None, help="Output dir (default: <lora-json>/figs_compare)")
    ap.add_argument("--title-lora", default="LoRA", help="Label for LoRA")
    ap.add_argument("--title-base", default="Baseline", help="Label for Baseline")
    args = ap.parse_args()

    js_lora = load_json(args.lora_json)
    js_base = load_json(args.baseline_json) if args.baseline_json else None
    outdir = ensure_outdir(args.outdir, args.lora_json)

    # Stone
    stone_lora = get_stone(js_lora)
    stone_base = get_stone(js_base) if js_base else None

    # Hydro & Side (use robust aliases)
    hydro_lora = get_acc(js_lora, HYDRO_ALIASES)
    side_lora  = get_acc(js_lora, SIDE_ALIASES)
    hydro_base = get_acc(js_base, HYDRO_ALIASES) if js_base else None
    side_base  = get_acc(js_base, SIDE_ALIASES)  if js_base else None

    # Size
    size_lora = get_size(js_lora)
    size_base = get_size(js_base) if js_base else None

    # ---- Plots ----
    paths = {}
    paths["confmats"] = os.path.join(outdir, "stone_confmats_side_by_side.png")
    plot_confmats_side_by_side(stone_base, stone_lora, args.title_base, args.title_lora, paths["confmats"])

    paths["stone_bars"] = os.path.join(outdir, "stone_metrics_bars_with_CIs.png")
    plot_stone_metrics_with_cis(stone_base, stone_lora, args.title_base, args.title_lora, paths["stone_bars"])

    paths["hl"] = os.path.join(outdir, "hydro_laterality_accuracy_compare.png")
    base_pair = (hydro_base, side_base) if js_base else None
    plot_hydro_side_compare(base_pair, (hydro_lora, side_lora), args.title_base, args.title_lora, paths["hl"])

    paths["size"] = os.path.join(outdir, "size_metrics_compare.png")
    plot_size_compare(size_base, size_lora, args.title_base, args.title_lora, paths["size"])

    # Packet
    paths["pdf"] = os.path.join(outdir, "medgemma_eval_compare_packet.pdf")
    with PdfPages(paths["pdf"]) as pdf:
        for key in ["confmats","stone_bars","hl","size"]:
            img = plt.imread(paths[key])
            fig = plt.figure(figsize=(8.7, 6.4))
            ax = plt.gca()
            ax.imshow(img); ax.axis('off')
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

    print("\nSaved:")
    for k,v in paths.items():
        print(f"  {k:12s}: {v}")

if __name__ == "__main__":
    main()
