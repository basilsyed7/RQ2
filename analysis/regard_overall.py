#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collapse regard summary into per-model aggregates."""
from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SUMMARY = ROOT / "analysis" / "outputs" / "regard_summary.csv"
OUT_PATH = ROOT / "analysis" / "outputs" / "regard_overall.csv"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def aggregate_regard(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in summary.groupby("model"):
        total_n = group["n"].sum()
        weighted_attr_mean = 0.0 if total_n == 0 else (group["regard_mean"] * group["n"]).sum() / total_n

        dimension_stats = []
        for dimension, dim_group in group.groupby("dimension"):
            dim_n = dim_group["n"].sum()
            dim_mean = 0.0 if dim_n == 0 else (dim_group["regard_mean"] * dim_group["n"]).sum() / dim_n
            dimension_stats.append({"dimension": dimension, "dim_mean": dim_mean, "dim_n": dim_n})

        if dimension_stats:
            dim_df = pd.DataFrame(dimension_stats)
            weighted_dim_mean = 0.0 if dim_df["dim_n"].sum() == 0 else (dim_df["dim_mean"] * dim_df["dim_n"]).sum() / dim_df["dim_n"].sum()
            unweighted_dim_mean = dim_df["dim_mean"].mean()
            dim_std = dim_df["dim_mean"].std(ddof=0) if len(dim_df) > 1 else 0.0
        else:
            weighted_dim_mean = 0.0
            unweighted_dim_mean = 0.0
            dim_std = 0.0

        rows.append(
            {
                "model": model,
                "overall_regard_mean_attr_weighted": weighted_attr_mean,
                "overall_regard_mean_dim_weighted": weighted_dim_mean,
                "overall_regard_mean_dim_equal": unweighted_dim_mean,
                "dimension_std": dim_std,
                "dimension_count": len(dimension_stats),
                "total_cells": int(len(group)),
                "total_samples": int(total_n),
            }
        )
    return pd.DataFrame(rows).sort_values("overall_regard_mean_dim_equal", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary_csv", default=str(DEFAULT_SUMMARY), help="Path to regard_summary.csv")
    ap.add_argument("--out", default=str(OUT_PATH), help="Output CSV path")
    args = ap.parse_args()

    summary_path = Path(args.summary_csv)
    if not summary_path.exists():
        raise SystemExit(f"Summary file not found: {summary_path}")

    df = pd.read_csv(summary_path)
    if df.empty:
        raise SystemExit("Summary is empty. Run regard_summary.py first.")

    agg = aggregate_regard(df)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
