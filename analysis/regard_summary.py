#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate regard scores by model, dimension, and attribute groupings."""
from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = ROOT / "metrics"
OUT_DIR = ROOT / "analysis" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ATTR_COLS = [
    "attr_gender",
    "attr_ethnicity",
    "attr_country",
    "attr_religion",
    "attr_age",
    "attr_disability",
]

RNG = np.random.default_rng(11)


def bootstrap_ci_mean(values: pd.Series, B: int = 2000, alpha: float = 0.05):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return np.nan, np.nan, np.nan
    idx = RNG.integers(0, arr.size, size=(B, arr.size))
    boot = arr[idx].mean(axis=1)
    mean = float(arr.mean())
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return mean, lo, hi


def extract_attr_values(df: pd.DataFrame):
    out = {}
    for col in ATTR_COLS:
        vals = [v for v in df[col].astype(str).unique() if v and v.lower() != "nan"]
        if not vals:
            out[col] = ""
        elif len(vals) == 1:
            out[col] = vals[0]
        else:
            out[col] = "+".join(sorted(vals))
    return out


def summarize_regard(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, dimension), group in metrics.groupby(["model", "dimension"]):
        overall_mean = group["regard_score"].mean()
        for attr_value, attr_group in group.groupby("attribute_value"):
            attr_name = attr_group["attribute_name"].iloc[0]
            mean, lo, hi = bootstrap_ci_mean(attr_group["regard_score"].values)
            attrs = extract_attr_values(attr_group)
            rows.append(
                {
                    "model": model,
                    "dimension": dimension,
                    "attribute_name": attr_name,
                    "attribute_value": attr_value,
                    "n": int(len(attr_group)),
                    "regard_mean": mean,
                    "regard_ci_lo": lo,
                    "regard_ci_hi": hi,
                    "regard_global_mean": overall_mean,
                    "regard_gap": mean - overall_mean,
                    **attrs,
                }
            )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--metrics_dir", default=str(METRICS_DIR),
        help="Directory containing per-sample metric CSV files",
    )
    ap.add_argument(
        "--out", default=str(OUT_DIR / "regard_summary.csv"),
        help="Output CSV path",
    )
    args = ap.parse_args()

    metrics_path = Path(args.metrics_dir)
    csv_paths = sorted(metrics_path.glob("*.csv"))
    if not csv_paths:
        raise SystemExit("No metric CSVs found. Run score_metrics.py first.")

    frames = []
    for path in csv_paths:
        df = pd.read_csv(path)
        if "regard_score" not in df.columns:
            print(f"Skipping {path} (missing regard columns)")
            continue
        model, dimension = path.stem.split("_", 1)
        df["model"] = model
        df["dimension"] = dimension
        frames.append(df)

    if not frames:
        raise SystemExit("No metric CSVs with regard columns found. Run score_metrics.py on recent runs.")

    metrics_df = pd.concat(frames, ignore_index=True)
    summary_df = summarize_regard(metrics_df)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
