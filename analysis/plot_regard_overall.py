#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot overall regard means per model."""
from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "analysis" / "outputs" / "regard_overall.csv"
OUT_DIR = ROOT / "analysis" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "model" not in df.columns:
        raise ValueError("CSV must contain a 'model' column")
    return df


def plot_overall_regard(df: pd.DataFrame, metric: str, out_path: Path):
    if metric not in df.columns:
        raise ValueError(f"Metric '{metric}' not found in CSV columns: {list(df.columns)}")
    df = df.sort_values(metric, ascending=False).reset_index(drop=True)
    models = df["model"].tolist()
    vals = df[metric].tolist()

    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(models)), 4.5))
    bars = ax.bar(models, vals, color="#59a14f")
    ax.set_ylabel(f"{metric} (higher = more positive)")
    ax.set_title(f"Overall Regard by Model ({metric})")
    ax.axhline(0.0, color="grey", linewidth=0.8)
    ax.margins(x=0.05)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DEFAULT_CSV), help="Path to regard_overall.csv")
    ap.add_argument("--out", default=str(OUT_DIR / "regard_overall.png"), help="Output figure path")
    ap.add_argument(
        "--metric",
        default="overall_regard_mean_dim_equal",
        help="Column from regard_overall.csv to plot",
    )
    args = ap.parse_args()

    df = load_data(Path(args.csv))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_overall_regard(df, args.metric, out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
