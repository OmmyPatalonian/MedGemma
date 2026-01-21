#!/usr/bin/env python3
import csv
import os
import random
import time

# ---- inputs ----
LEFT  = "/home/patelo1/arcus/project/src/medgemma/Full_pipeline/no_stone_reorganized.csv"
RIGHT = "/home/patelo1/arcus/project/src/medgemma/Full_pipeline/MedGemma Data_cleaned.csv"

# ---- output ----
OUT_DIR  = "/home/patelo1/arcus/project/src/medgemma/Full_pipeline"
OUT_PATH = os.path.join(OUT_DIR, "combined_reports_random.csv")

# Optional: set a seed for reproducibility; leave as None for different order each run
SEED = None  # e.g., 42 for repeatable shuffles

def read_csv(path):
    with open(path, "r", newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        rows = list(r)
        header = r.fieldnames or []
    return header, rows

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    h1, rows1 = read_csv(LEFT)
    h2, rows2 = read_csv(RIGHT)

    # Union of columns; preserve order from LEFT, then append new from RIGHT
    fieldnames = list(h1)
    for col in h2:
        if col not in fieldnames:
            fieldnames.append(col)

    # Combine without altering values; fill missing with empty string
    combined = [{k: row.get(k, "") for k in fieldnames} for row in (rows1 + rows2)]

    # Randomize final order
    if SEED is None:
        # different order each run
        random.seed(time.time_ns())
    else:
        random.seed(SEED)
    random.shuffle(combined)

    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(combined)

    print(f"Merged {len(rows1)} + {len(rows2)} = {len(combined)} rows.")
    print(f"Wrote randomized output to:\n{OUT_PATH}")

if __name__ == "__main__":
    main()


