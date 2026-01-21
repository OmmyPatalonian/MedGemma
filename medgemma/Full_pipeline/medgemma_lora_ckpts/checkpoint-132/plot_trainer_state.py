#!/usr/bin/env python

import argparse
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt


def load_trainer_state(path):
    with open(path, "r") as f:
        return json.load(f)


def extract_metric_series(log_history, x_key="epoch"):
    """
    Build a dict:
        metric_name -> {"x": [...], "y": [...]}
    using `x_key` as the x-axis (epoch or step).
    """
    series = defaultdict(lambda: {"x": [], "y": []})

    for entry in log_history:
        if x_key not in entry:
            # skip records that don't have this x-axis key
            continue

        x_val = entry[x_key]

        for k, v in entry.items():
            # skip non-metric keys
            if k in (x_key, "step"):
                continue

            # only keep numeric metrics
            if isinstance(v, (int, float)):
                series[k]["x"].append(x_val)
                series[k]["y"].append(v)

    return series


def plot_series(series_dict, x_label="Epoch", out_prefix="metric"):
    """
    For each metric, make a separate PNG: <out_prefix>_<metric>.png
    """
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)

    for metric_name, data in series_dict.items():
        if not data["x"]:
            continue  # nothing to plot

        plt.figure()
        plt.plot(data["x"], data["y"], marker="o")
        plt.xlabel(x_label)
        plt.ylabel(metric_name)
        plt.title(f"{metric_name} vs {x_label}")
        plt.grid(True)
        plt.tight_layout()

        # Clean metric name for filename
        safe_name = metric_name.replace("/", "_").replace(" ", "_")
        out_path = f"{out_prefix}_{safe_name}.png"
        plt.savefig(out_path)
        plt.close()

        print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot metrics from HuggingFace trainer_state.json."
    )
    parser.add_argument(
        "--state-path",
        type=str,
        required=True,
        help="Path to trainer_state.json",
    )
    parser.add_argument(
        "--x-key",
        type=str,
        default="epoch",
        choices=["epoch", "step"],
        help="Use 'epoch' or 'step' for x-axis (default: epoch).",
    )
    parser.add_argument(
        "--out-prefix",
        type=str,
        default="plots/medgemma_lora",
        help="Prefix for output PNG files (can include a directory).",
    )

    args = parser.parse_args()

    state = load_trainer_state(args.state_path)
    log_history = state.get("log_history", [])

    if not log_history:
        print("No log_history found in trainer_state.json")
        return

    series = extract_metric_series(log_history, x_key=args.x_key)
    x_label = "Epoch" if args.x_key == "epoch" else "Step"
    plot_series(series, x_label=x_label, out_prefix=args.out_prefix)


if __name__ == "__main__":
    main()
