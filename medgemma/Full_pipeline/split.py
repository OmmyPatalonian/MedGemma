#!/usr/bin/env python3
"""
Split combined_reports_random.csv into train/val/test at the STUDY level,
preserving all columns and adding a 'split' column.

Goals:
- No group leakage (split by study).
- Only groups with known stone ground truth (True/False) go to val/test.
- Try to hit target fractions and positive/negative balance in val/test.
- Unlabeled studies are assigned to train.

Usage:
  python split.py
"""

import os
import re
import json
import math
import random
from typing import Dict, List, Tuple, Optional, Set

import numpy as np
import pandas as pd


# -------------------- CONFIG --------------------
SEED               = 42
TEST_FRAC          = 0.15          # of ALL groups (labeled+unlabeled), but val/test will be labeled-only
VAL_FRAC           = 0.15
GROUP_COL_CANDIDATES = ["study_id", "study_id_prefix"]  # first existing column will be used as group id

# File I/O
INPUT_CSV  = "/home/patelo1/arcus/project/src/medgemma/Full_pipeline/combined_reports_random.csv"
OUTPUT_CSV = "/home/patelo1/arcus/project/src/medgemma/Full_pipeline/combined_reports_random.with_split.csv"
EXPORT_SEPARATE = True  # also write .train.csv / .val.csv / .test.csv

# Balancing constraints for val/test (best-effort)
TARGET_POS_FRAC_TEST = 0.50   # aim for ~50% positives in test
TARGET_POS_FRAC_VAL  = 0.50   # aim for ~50% positives in val
MIN_POS_FRAC_TEST    = 0.25   # minimum acceptable positive fraction in test
MIN_POS_FRAC_VAL     = 0.25   # minimum acceptable positive fraction in val

# Column name normalization (optional)
COL_RENAMES = {
    "(x) report exists": "report_exists",
    "equivalent_ellipsoid_diameter_mm": "equiv_ellipsoid_mm",
    "stone detet": "stone_detected_field",
    "hydroureteronephrosis or hydronephrosis": "associated_conditions",
    "Location": "location",
    "Groundtruth": "groundtruth",
    "centroid": "centroid",
    "study_id": "study_id",
    "study_id_prefix": "study_id_prefix",
    "laterality": "laterality",
}


# -------------------- UTILITIES --------------------
def _rng(seed: int) -> random.Random:
    r = random.Random()
    r.seed(seed)
    return r


def _clean_headers(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    for c in df.columns:
        new = c.strip().strip(",")
        rename_map[c] = new
    df = df.rename(columns=rename_map)
    # Friendly renames
    for old, new in COL_RENAMES.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})
    return df


def _pick_group_col(df: pd.DataFrame) -> str:
    for c in GROUP_COL_CANDIDATES:
        if c in df.columns:
            if df[c].isna().any():
                raise ValueError(f"Grouping column '{c}' has missing values—fix before splitting.")
            return c
    raise ValueError(f"None of the candidate group columns exist: {GROUP_COL_CANDIDATES}")


# -------------------- LABEL PARSING --------------------
YES_RE = re.compile(r"\byes\b", re.I)
NO_RE  = re.compile(r"\bno\b", re.I)

def _norm(s: Optional[str]) -> str:
    if s is None:
        return ""
    if isinstance(s, float) and math.isnan(s):
        return ""
    s = str(s).strip().strip('"').strip("'")
    s = re.sub(r"\s+", " ", s)
    return s

def _parse_stone_from_groundtruth(gt: str) -> Optional[bool]:
    """
    Examples seen:
      "Stone detected: Yes ? Location: ... ? Size: ... ? Associated Conditions: no"
      "Stone detected: no"
    """
    if not gt:
        return None
    t = gt.lower()
    # search for 'stone detected: yes/no'
    m = re.search(r"stone\s+detected\s*:\s*(yes|no)", t)
    if m:
        return (m.group(1) == "yes")
    # fallbacks: whole string contains a clear yes/no (rare but try)
    if YES_RE.search(t):
        return True
    if NO_RE.search(t):
        return False
    return None

def _parse_stone_from_column(v: str) -> Optional[bool]:
    """
    The 'stone_detected_field' column often has things like:
      - 'No'
      - '"Stone detected: Yes, "'  (messy)
    We'll interpret presence of 'yes'/'no' in a forgiving way.
    """
    t = _norm(v).lower()
    if not t:
        return None
    if "stone detected" in t:
        m = re.search(r"stone\s+detected\s*:\s*(yes|no)", t)
        if m:
            return (m.group(1) == "yes")
    # otherwise guess by yes/no tokens
    if YES_RE.search(t):
        return True
    if NO_RE.search(t):
        return False
    return None

def _extract_row_label(row: pd.Series) -> Optional[bool]:
    """
    Determine stone presence ground-truth for a *row*, returning:
      True  -> stone present
      False -> stone absent
      None  -> unknown
    Sources (priority):
      1) 'groundtruth' field with "Stone detected: yes/no"
      2) 'stone_detected_field' with yes/no
      3) rows where groundtruth is simply 'Stone detected: no'
    """
    gt = _norm(row.get("groundtruth", ""))
    s1 = _parse_stone_from_groundtruth(gt)
    if s1 is not None:
        return s1

    sdet = _norm(row.get("stone_detected_field", ""))
    s2 = _parse_stone_from_column(sdet)
    if s2 is not None:
        return s2

    # Ultra-simple fallback if 'groundtruth' only says 'Stone detected: no'
    if gt.lower().strip() == "stone detected: no":
        return False

    return None

def _group_labels(df: pd.DataFrame, group_col: str) -> Dict[str, Optional[bool]]:
    """
    Aggregate per-group (study) label:
      - If any row has a *definitive* label True/False and none contradict, use that.
      - If conflicting labels exist within a group, prefer True (rare; be conservative).
      - If no row has a label, label = None (unlabeled group).
    """
    labels: Dict[str, Optional[bool]] = {}
    for g, gdf in df.groupby(group_col):
        row_labels = [ _extract_row_label(r) for _, r in gdf.iterrows() ]
        known = [x for x in row_labels if x is not None]
        if len(known) == 0:
            labels[g] = None
        else:
            # If all agree, use it. If conflict, prefer True (positive).
            if all(k == known[0] for k in known):
                labels[g] = known[0]
            else:
                labels[g] = True
    return labels


# -------------------- SPLITTING --------------------
def _greedy_pick(groups_pos: List[str], groups_neg: List[str], n_total: int, target_pos_frac: float,
                 rnd: random.Random) -> Set[str]:
    """
    Greedy selection of n_total groups to approximate target_pos_frac.
    """
    n_pos_target = int(round(target_pos_frac * n_total))
    pos = groups_pos.copy()
    neg = groups_neg.copy()
    rnd.shuffle(pos)
    rnd.shuffle(neg)
    chosen: List[str] = []
    # fill positives
    while len(chosen) < n_total and n_pos_target > 0 and pos:
        chosen.append(pos.pop())
        n_pos_target -= 1
    # fill remainder with negatives preferably
    while len(chosen) < n_total and (pos or neg):
        if neg:
            chosen.append(neg.pop())
        elif pos:
            chosen.append(pos.pop())
        else:
            break
    return set(chosen[:n_total])


def _assign_balanced_val_test(
    labeled_pos: List[str],
    labeled_neg: List[str],
    total_groups: int,
    test_frac: float,
    val_frac: float,
    target_pos_frac_test: float,
    target_pos_frac_val: float,
    min_pos_frac_test: float,
    min_pos_frac_val: float,
    rnd: random.Random,
) -> Tuple[Set[str], Set[str]]:
    """
    Choose disjoint TEST and VAL sets from labeled groups to match sizes and balance.
    Fallbacks if constraints are impossible.
    """
    n_test = max(1, int(round(test_frac * total_groups)))
    n_val  = max(1, int(round(val_frac  * total_groups)))

    # Cap sizes by available labeled groups
    labeled_total = len(labeled_pos) + len(labeled_neg)
    if labeled_total == 0:
        return set(), set()
    n_test = min(n_test, labeled_total)
    n_val  = min(n_val,  labeled_total - n_test)

    # Greedy for TEST
    test_groups = _greedy_pick(labeled_pos, labeled_neg, n_test, target_pos_frac_test, rnd)

    # Remaining pool for VAL
    remaining_pos = [g for g in labeled_pos if g not in test_groups]
    remaining_neg = [g for g in labeled_neg if g not in test_groups]
    if n_val > 0 and (remaining_pos or remaining_neg):
        val_groups = _greedy_pick(remaining_pos, remaining_neg, n_val, target_pos_frac_val, rnd)
    else:
        val_groups = set()

    # Validate min positive fractions; relax if needed
    def _ok(chosen: Set[str]) -> bool:
        if not chosen:
            return True
        p = sum(1 for g in chosen if g in labeled_pos)
        frac = p / len(chosen)
        return frac >= (min_pos_frac_test if chosen is test_groups else min_pos_frac_val)

    # If fraction constraint not met, try simple swaps
    def _try_rebalance(chosen: Set[str], pool_pos: List[str], pool_neg: List[str],
                       min_pos_frac: float):
        if not chosen:
            return
        need = math.ceil(min_pos_frac * len(chosen))
        cur_pos = [g for g in chosen if g in labeled_pos]
        cur_neg = [g for g in chosen if g in labeled_neg]
        rnd.shuffle(pool_pos)
        rnd.shuffle(pool_neg)

        while len(cur_pos) < need and pool_pos and cur_neg:
            add = pool_pos.pop()
            rem = cur_neg.pop()
            chosen.remove(rem)
            chosen.add(add)
            cur_pos.append(add)

    # Try to rebalance TEST then VAL if they miss minimums
    if test_groups:
        ptot = sum(1 for g in test_groups if g in labeled_pos)
        if ptot / max(len(test_groups), 1) < min_pos_frac_test:
            pool_pos = [g for g in labeled_pos if g not in test_groups and g not in val_groups]
            pool_neg = [g for g in labeled_neg if g not in test_groups and g not in val_groups]
            _try_rebalance(test_groups, pool_pos, pool_neg, min_pos_frac_test)

    if val_groups:
        ptot = sum(1 for g in val_groups if g in labeled_pos)
        if ptot / max(len(val_groups), 1) < min_pos_frac_val:
            pool_pos = [g for g in labeled_pos if g not in test_groups and g not in val_groups]
            pool_neg = [g for g in labeled_neg if g not in test_groups and g not in val_groups]
            _try_rebalance(val_groups, pool_pos, pool_neg, min_pos_frac_val)

    return test_groups, val_groups


def _assign_splits(df: pd.DataFrame, group_col: str) -> pd.Series:
    rnd = _rng(SEED)

    # Derive per-group labels
    labels = _group_labels(df, group_col)
    groups_all = sorted(labels.keys())
    labeled_pos = [g for g, v in labels.items() if v is True]
    labeled_neg = [g for g, v in labels.items() if v is False]
    unlabeled   = [g for g, v in labels.items() if v is None]

    total_groups = len(groups_all)

    # Choose val/test from labeled only
    test_groups, val_groups = _assign_balanced_val_test(
        labeled_pos, labeled_neg, total_groups,
        TEST_FRAC, VAL_FRAC,
        TARGET_POS_FRAC_TEST, TARGET_POS_FRAC_VAL,
        MIN_POS_FRAC_TEST, MIN_POS_FRAC_VAL,
        rnd
    )

    # Everything else -> train
    used = test_groups | val_groups
    train_groups = set(g for g in groups_all if g not in used)

    # Build split series
    split = pd.Series(index=df.index, data="train", dtype=object)
    split[df[group_col].isin(val_groups)]  = "val"
    split[df[group_col].isin(test_groups)] = "test"

    # Safety: no leakage
    leaks = split.groupby(df[group_col]).nunique()
    bad = leaks[leaks > 1]
    if len(bad) > 0:
        raise RuntimeError(f"Group leakage detected: {list(bad.index[:5])}")

    # Report
    def _pp(chosen: Set[str]) -> Tuple[int, int, float]:
        if not chosen:
            return (0, 0, float("nan"))
        p = sum(1 for g in chosen if g in labeled_pos)
        n = sum(1 for g in chosen if g in labeled_neg)
        frac = p / max((p + n), 1)
        return (p, n, frac)

    tP, tN, tF = _pp(test_groups)
    vP, vN, vF = _pp(val_groups)
    trP, trN, trF = _pp(train_groups & set(labeled_pos + labeled_neg))

    print("\n=== Split (group-level) ===")
    print(f"Total groups: {total_groups} | labeled={len(labeled_pos)+len(labeled_neg)} "
          f"(pos={len(labeled_pos)}, neg={len(labeled_neg)}), unlabeled={len(unlabeled)}")
    print(f"  TEST groups: {len(test_groups)}  (pos={tP}, neg={tN}, pos_frac={tF:.3f})")
    print(f"  VAL  groups: {len(val_groups)}  (pos={vP}, neg={vN}, pos_frac={vF:.3f})")
    print(f"  TRAIN groups: {len(train_groups)} (labeled pos={trP}, labeled neg={trN})")

    return split


# -------------------- MAIN --------------------
def _describe_rows(df: pd.DataFrame, group_col: str):
    total = len(df)
    print("\n=== Row-level summary ===")
    print("Rows by split:", df["split"].value_counts().to_dict(), f"(total={total})")
    print("Unique", group_col, ":", df[group_col].nunique())
    for part in ["train", "val", "test"]:
        sdf = df[df["split"] == part]
        print(f"  {part:>5}: rows={len(sdf):5d} | {group_col}s={sdf[group_col].nunique():5d}")

def main():
    os.makedirs(os.path.dirname(OUTPUT_CSV) or ".", exist_ok=True)

    # Robust read; keep strings intact
    df = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False, na_values=[""], on_bad_lines="skip")
    df = _clean_headers(df)

    # Ensure group column
    group_col = _pick_group_col(df)

    # Drop exact duplicates (optional)
    df = df.drop_duplicates()

    # Assign splits (returns pd.Series of "train/val/test")
    split = _assign_splits(df, group_col=group_col)
    df["split"] = split

    # Write master
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nWrote master with split: {OUTPUT_CSV}")

    # Human-readable row summary
    _describe_rows(df, group_col)

    # Optional exports
    if EXPORT_SEPARATE:
        base, _ = os.path.splitext(OUTPUT_CSV)
        paths = {
            "train": f"{base}.train.csv",
            "val":   f"{base}.val.csv",
            "test":  f"{base}.test.csv",
        }
        for name, p in paths.items():
            df[df["split"] == name].to_csv(p, index=False)
            print(f"Wrote: {p}")

if __name__ == "__main__":
    main()
