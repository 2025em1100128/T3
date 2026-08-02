"""
Lightweight data quality / drift check (Deliverable D.2).

Compares the most recently ingested batch against the reference training
distribution on: null/out-of-range counts, and mean/std drift on a handful of
key numeric features (including two of the engineered features from
features.py, so a drift in the engineered signal itself - not just raw
inputs - would also get caught).

This is meant to run after each `ingest.py` batch as a cheap sanity gate, not
as a replacement for a full monitoring stack.

Usage:
    python monitoring/drift_check.py
"""
import os
import sys

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
from config import (  # noqa: E402
    DRIFT_CHECK_COLUMNS as CHECK_COLUMNS,
    DRIFT_MEAN_SHIFT_THRESHOLD as MEAN_SHIFT_THRESHOLD,
    DRIFT_STD_SHIFT_THRESHOLD as STD_SHIFT_THRESHOLD,
    DRIFT_VALID_RANGES as VALID_RANGES,
)
from features import engineer_features  # noqa: E402

TRAINING_TABLE = os.path.join(BASE_DIR, "data", "training_table.csv")
INCOMING_DIR = os.path.join(BASE_DIR, "data", "incoming")


def load_reference():
    ref = pd.read_csv(TRAINING_TABLE)
    return engineer_features(ref)


def load_latest_batch():
    files = sorted(f for f in os.listdir(INCOMING_DIR) if f.endswith(".csv"))
    if not files:
        raise FileNotFoundError("No batch files found in data/incoming/")
    latest = pd.read_csv(os.path.join(INCOMING_DIR, files[-1]))
    return files[-1], engineer_features(latest)


def check_nulls_and_ranges(batch_name, batch):
    issues = []
    null_counts = batch.isnull().sum()
    for col, count in null_counts.items():
        if count > 0:
            issues.append(f"'{col}' has {count} null value(s) in {batch_name}")

    for col, (lo, hi) in VALID_RANGES.items():
        if col not in batch.columns:
            continue
        out_of_range = batch[(batch[col] < lo) | (batch[col] > hi)]
        if len(out_of_range) > 0:
            issues.append(f"'{col}' has {len(out_of_range)} out-of-range value(s) "
                           f"(expected [{lo}, {hi}]) in {batch_name}")
    return issues


def check_distribution_drift(reference, batch, batch_name):
    issues = []
    for col in CHECK_COLUMNS:
        ref_mean, ref_std = reference[col].mean(), reference[col].std()
        batch_mean, batch_std = batch[col].mean(), batch[col].std()

        mean_shift = abs(batch_mean - ref_mean) / (abs(ref_mean) + 1e-9)
        std_shift = abs(batch_std - ref_std) / (abs(ref_std) + 1e-9)

        print(f"  {col}: reference mean={ref_mean:.2f} std={ref_std:.2f}  |  "
              f"{batch_name} mean={batch_mean:.2f} std={batch_std:.2f}  |  "
              f"mean_shift={mean_shift:.1%} std_shift={std_shift:.1%}")

        if mean_shift > MEAN_SHIFT_THRESHOLD:
            issues.append(f"'{col}' mean shifted {mean_shift:.1%} vs reference (threshold {MEAN_SHIFT_THRESHOLD:.0%})")
        if std_shift > STD_SHIFT_THRESHOLD:
            issues.append(f"'{col}' std shifted {std_shift:.1%} vs reference (threshold {STD_SHIFT_THRESHOLD:.0%})")
    return issues


def main():
    reference = load_reference()
    batch_name, batch = load_latest_batch()

    print(f"Data quality / drift check against {batch_name} ({len(batch)} rows, "
          f"reference {len(reference)} rows)")
    print("-" * 70)

    all_issues = []
    all_issues += check_nulls_and_ranges(batch_name, batch)
    print("Distribution comparison:")
    all_issues += check_distribution_drift(reference, batch, batch_name)

    print("-" * 70)
    if all_issues:
        print(f"WARNING: {len(all_issues)} data quality/drift issue(s) detected:")
        for issue in all_issues:
            print(f"  - {issue}")
    else:
        print("OK: no data quality or drift issues detected.")

    return all_issues


if __name__ == "__main__":
    main()
