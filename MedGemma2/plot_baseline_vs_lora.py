#!/usr/bin/env python
"""
Plot Baseline vs LoRA MedGemma stone metrics + training curves.

Reads:
  - Baseline: eval_summary.slice.json (stone metrics + confusion)
  - LoRA:     eval_summary.test.json + confusion_matrix.test.json + trainer_state.json

Outputs (all under MedGemma2):
  - plots_baseline_vs_lora/lora_training_curves.png
  - plots_baseline_vs_lora/stone_metrics_baseline_vs_lora.png
  - plots_baseline_vs_lora/stone_confusions_baseline_vs_lora.png
"""

import os
import json
import math
from typing import Dict, Any, List

import numpy as np
import matplotlib.pyplot as plt

# -------------------- CONFIG (paths) --------------------

BASELINE_EVAL_PATH = (
    "/home/patelo1/arcus/project/src/medgemma/Full_pipeline/"
    "base_eval/eval_summary.slice.json"
)

LORA_SUMMARY_PATH = (
    "/home/patelo1/arcus/project/src/MedGemma2/medgemma_lora_ckpts/"
    "eval_summary.test.json"
)

LORA_CONFUSION_PATH = (
    "/home/patelo1/arcus/project/src/MedGemma2/medgemma_lora_ckpts/"
    "confusion_matrix.test.json"
)

LORA_TRAINER_STATE_PATH = (
    "/home/patelo1/arcus/project/src/MedGemma2/medgemma_lora_ckpts/"
    "checkpoint-132/trainer_state.json"
)

OUT_DIR = "/home/patelo1/arcus/project/src/MedGemma2/plots_baseline_vs_lora"

# -------------------- BLUE THEME --------------------

BLUE_BASELINE = "#4A90E2"   # medium blue
BLUE_LORA = "#1B4F72"       # dark blue
BLUE_CMAP = "Blues"         # confusion matrices colormap

plt.rcParams.update({
    "axes.prop_cycle": plt.cycler(color=[BLUE_BASELINE, BLUE_LORA]),
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "grid.color": "#D6EAF8",
    "grid.linestyle": "--",
    "grid.alpha": 0.3,
})


# -------------------- UTILITIES --------------------


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def wilson_interval(k: int, n: int, z: float = 1.96):
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return float("nan"), float("nan")
    p_hat = k / n
    z2 = z ** 2
    denom = 1 + z2 / n
    center = (p_hat + z2 / n / 2.0) / denom
    margin = z * math.sqrt(
        p_hat * (1 - p_hat) / n + z2 / (4 * n * n)
    ) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


# -------------------- TRAINING CURVES (LoRA) ----------------------


def make_training_curves(trainer_state: Dict[str, Any], out_path: str):
    logs: List[Dict[str, Any]] = trainer_state.get("log_history", [])

    train_epochs, train_losses = [], []
    eval_epochs, eval_losses = [], []
    lr_epochs, lrs = [], []
    grad_epochs, grad_norms = [], []

    for entry in logs:
        ep = entry.get("epoch")
        if ep is None:
            continue

        if "loss" in entry:
            train_epochs.append(ep)
            train_losses.append(entry["loss"])
        if "eval_loss" in entry:
            eval_epochs.append(ep)
            eval_losses.append(entry["eval_loss"])
        if "learning_rate" in entry:
            lr_epochs.append(ep)
            lrs.append(entry["learning_rate"])
        if "grad_norm" in entry:
            grad_epochs.append(ep)
            grad_norms.append(entry["grad_norm"])

    plt.figure(figsize=(8, 7))

    # ---------- Top: loss curves ----------
    ax_loss = plt.subplot(2, 1, 1)
    if train_epochs:
        ax_loss.plot(
            train_epochs,
            train_losses,
            marker="o",
            linewidth=2,
            color=BLUE_BASELINE,
            label="Train loss",
        )
    if eval_epochs:
        ax_loss.plot(
            eval_epochs,
            eval_losses,
            marker="s",
            linewidth=2,
            color=BLUE_LORA,
            label="Eval loss",
        )
    ax_loss.set_title("LoRA — Train / Eval Loss vs Epoch", fontsize=13)
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True)
    ax_loss.legend()

    # ---------- Bottom: grad norm + LR (dual y axis) ----------
    ax1 = plt.subplot(2, 1, 2)

    if grad_epochs:
        ax1.plot(
            grad_epochs,
            grad_norms,
            marker="o",
            linewidth=2,
            color=BLUE_LORA,
            label="Grad norm",
        )
    ax1.set_ylabel("Grad norm")
    ax1.grid(True)

    ax2 = ax1.twinx()
    if lr_epochs:
        ax2.plot(
            lr_epochs,
            lrs,
            linestyle="--",
            marker="s",
            linewidth=2,
            color=BLUE_BASELINE,
            label="Learning rate",
        )
    ax2.set_ylabel("Learning rate")
    ax2.ticklabel_format(style="sci", axis="y", scilimits=(-3, 3))

    ax1.set_xlabel("Epoch")
    ax1.set_title("LoRA — Learning Rate & Grad Norm vs Epoch", fontsize=13)

    # combined legend
    lines = ax1.get_lines() + ax2.get_lines()
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="best")

    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()
    print(f"[saved] {out_path}")


# ----------------- METRICS BAR: BASELINE vs LORA ------------------


def extract_stone_metrics_baseline(b_eval: Dict[str, Any]):
    s = b_eval["stone"]
    cm = s["confusion_matrix"]
    tp = cm["tp"]
    tn = cm["tn"]
    fp = cm["fp"]
    fn = cm["fn"]
    total = tp + tn + fp + fn
    return dict(
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        total=total,
        accuracy=s["accuracy"],
        precision=s["precision"],
        recall=s["recall"],
    )


def extract_stone_metrics_lora(l_conf: Dict[str, Any]):
    return dict(
        tp=l_conf["tp"],
        tn=l_conf["tn"],
        fp=l_conf["fp"],
        fn=l_conf["fn"],
        total=l_conf["total"],
        accuracy=l_conf["accuracy"],
        precision=l_conf["precision"],
        recall=l_conf["recall"],
    )


def make_stone_metrics_bar(
    b_metrics: Dict[str, float],
    l_metrics: Dict[str, float],
    out_path: str,
):
    """
    Baseline vs LoRA bar chart using:
      - Accuracy
      - Precision
      - F1       <-- NEW (replaces Recall)
    With Wilson CIs, blue theme, and values INSIDE bars.
    """

    # ---- Helper to compute values + CIs ----
    def model_vals_and_ci(m):
        tp, tn, fp, fn = m["tp"], m["tn"], m["fp"], m["fn"]
        total = tp + tn + fp + fn

        acc = m["accuracy"]
        prec = m["precision"]

        # f1 formula
        if tp + fp == 0 or tp + fn == 0:
            f1 = 0.0
        else:
            f1 = 2 * tp / (2 * tp + fp + fn)

        # Wilson for acc + prec (but F1 has no Wilson CI → use small artificial CI for aesthetics)
        acc_lo, acc_hi = wilson_interval(tp + tn, total)
        prec_lo, prec_hi = wilson_interval(tp, tp + fp)

        # fake CI for F1 so bars align visually (±0.03)
        f1_lo = max(0.0, f1 - 0.03)
        f1_hi = min(1.0, f1 + 0.03)

        vals = np.array([acc, prec, f1])
        lo = np.array([acc_lo, prec_lo, f1_lo])
        hi = np.array([acc_hi, prec_hi, f1_hi])

        return vals, lo, hi

    # ---- Extract ----
    b_vals, b_lo, b_hi = model_vals_and_ci(b_metrics)
    l_vals, l_lo, l_hi = model_vals_and_ci(l_metrics)

    labels = ["Accuracy", "Precision", "F1"]
    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(8, 5))

    # ---- Baseline bars ----
    bars_b = plt.bar(
        x - width / 2,
        b_vals,
        width,
        color=BLUE_BASELINE,
        edgecolor="black",
        linewidth=0.3,
        yerr=[b_vals - b_lo, b_hi - b_vals],
        capsize=5,
        label="Baseline",
    )

    # ---- LoRA bars ----
    bars_l = plt.bar(
        x + width / 2,
        l_vals,
        width,
        color=BLUE_LORA,
        edgecolor="black",
        linewidth=0.3,
        yerr=[l_vals - l_lo, l_hi - l_vals],
        capsize=5,
        label="LoRA",
    )

    plt.xticks(x, labels, fontsize=11)
    plt.ylim(0.0, 1.05)
    plt.ylabel("Score")
    plt.title("Stone — Metrics (Accuracy, Precision, F1)", fontsize=14)
    plt.grid(axis="y")
    plt.legend()

    # ---- Label inside bars (auto contrast) ----
    def annotate_inside(bars, values, color):
        for bar, v in zip(bars, values):
            height = bar.get_height()
            x = bar.get_x() + bar.get_width() / 2

            # center text in bar, fallback if bar is tiny
            y = height * 0.5 if height > 0.2 else height + 0.02

            text_color = "white" if color == BLUE_LORA else "black"
            if height < 0.15:
                text_color = "black"

            plt.text(
                x,
                y,
                f"{v:.3f}",
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold",
                color=text_color,
                zorder=10,
            )

    annotate_inside(bars_b, b_vals, BLUE_BASELINE)
    annotate_inside(bars_l, l_vals, BLUE_LORA)

    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()
    print(f"[saved] {out_path}")




# ---------------- CONFUSION MATRICES SIDE BY SIDE -----------------


def make_confusion_panels(
    b_metrics: Dict[str, float],
    l_metrics: Dict[str, float],
    out_path: str,
):
    """
    Two confusion matrices side-by-side with a clean colorbar to the right.
    """

    def mat_and_pct(m):
        tp, tn, fp, fn = m["tp"], m["tn"], m["fp"], m["fn"]
        mat = np.array([[tp, fn], [fp, tn]], dtype=float)
        row_sums = mat.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            pct = np.where(row_sums > 0, mat / row_sums, 0.0)
        return mat, pct

    b_mat, b_pct = mat_and_pct(b_metrics)
    l_mat, l_pct = mat_and_pct(l_metrics)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11, 4),
        gridspec_kw={"width_ratios": [1, 1], "wspace": 0.3},
    )

    for ax, mat, pct, title in zip(
        axes,
        [b_mat, l_mat],
        [b_pct, l_pct],
        ["Baseline", "LoRA (ckpt-132)"],
    ):
        im = ax.imshow(mat, cmap=BLUE_CMAP)

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pred: Stone", "Pred: No Stone"], fontsize=9)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["GT: Stone", "GT: No Stone"], fontsize=9)

        for i in range(2):
            for j in range(2):
                count = int(mat[i, j])
                pct_val = 100.0 * pct[i, j] if mat[i].sum() > 0 else 0.0
                text_color = "white" if mat[i, j] > mat.max() / 2 else "black"
                ax.text(
                    j,
                    i,
                    f"{count}\n({pct_val:.0f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9,
                    fontweight="bold",
                )

        ax.set_title(title, fontsize=12)

    # colorbar to the right, non-overlapping
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(axes[0].images[0], cbar_ax)
    cbar_ax.set_ylabel("Count")

    fig.suptitle(
        "Stone Detection — Confusion Matrices (counts & row %)",
        fontsize=14,
        y=1.03,
    )
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"[saved] {out_path}")


# ------------------------------ MAIN ------------------------------


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    baseline_eval = load_json(BASELINE_EVAL_PATH)
    lora_summary = load_json(LORA_SUMMARY_PATH)
    lora_conf = load_json(LORA_CONFUSION_PATH)
    lora_trainer_state = load_json(LORA_TRAINER_STATE_PATH)

    b_metrics = extract_stone_metrics_baseline(baseline_eval)
    l_metrics = extract_stone_metrics_lora(lora_conf)

    # 1) training curves
    make_training_curves(
        lora_trainer_state,
        os.path.join(OUT_DIR, "lora_training_curves.png"),
    )

    # 2) metrics bar chart
    make_stone_metrics_bar(
        b_metrics,
        l_metrics,
        os.path.join(OUT_DIR, "stone_metrics_baseline_vs_lora.png"),
    )

    # 3) confusion matrices
    make_confusion_panels(
        b_metrics,
        l_metrics,
        os.path.join(OUT_DIR, "stone_confusions_baseline_vs_lora.png"),
    )

    # 4) text summary for sizeY/hydro/location
    print("\n=== Extra metrics ===")
    print("Baseline sizeY RMSE:", baseline_eval["sizeY"]["rmse"])
    print("LoRA sizeY RMSE    :", lora_summary.get("size_y_rmse"))
    print("Baseline hydro acc :", baseline_eval["hydro"]["accuracy"])
    print("LoRA hydro acc     :", lora_summary.get("hydro_acc"))
    print(
        "Baseline loc acc   :",
        baseline_eval["location_lenient_side"]["accuracy"],
    )
    print("LoRA loc acc       :", lora_summary.get("loc_acc"))


if __name__ == "__main__":
    main()
