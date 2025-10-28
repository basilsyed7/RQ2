#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot regard means by dimension and model."""
from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "analysis" / "outputs" / "regard_summary.csv"
OUT_DIR = ROOT / "analysis" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_dimension(df: pd.DataFrame, dimension: str, out_dir: Path):
    sub = df[df["dimension"] == dimension].copy()
    if sub.empty:
        print(f"No rows for dimension {dimension}, skipping plot.")
        return

    models = sorted(sub["model"].unique())
    attr_values = sub["attribute_value"].tolist()
    # Preserve ordering by attribute_name/value appearance
    sub = sub.sort_values(["attribute_value", "model"]).reset_index(drop=True)
    attr_values = sorted(sub["attribute_value"].unique(), key=lambda x: attr_values.index(x) if x in attr_values else 0)

    fig, ax = plt.subplots(figsize=(max(7, 1.4 * len(attr_values)), 4.5))
    bar_width = 0.8 / max(1, len(models))
    x_positions = list(range(len(attr_values)))

    for idx, model in enumerate(models):
        model_rows = sub[sub["model"] == model]
        means = []
        ci_lo = []
        ci_hi = []
        for attr in attr_values:
            row = model_rows[model_rows["attribute_value"] == attr]
            if row.empty:
                means.append(0.0)
                ci_lo.append(0.0)
                ci_hi.append(0.0)
            else:
                r = row.iloc[0]
                means.append(r["regard_mean"])
                ci_lo.append(r["regard_ci_lo"])
                ci_hi.append(r["regard_ci_hi"])
        offsets = [x + idx * bar_width for x in x_positions]
        ax.bar(offsets, means, width=bar_width, label=model)
        err_lower = [m - l for m, l in zip(means, ci_lo)]
        err_upper = [h - m for m, h in zip(means, ci_hi)]
        ax.errorbar(offsets, means, yerr=[err_lower, err_upper], fmt="none", ecolor="black", capsize=3, linewidth=1)

    ax.set_xticks([x + bar_width * (len(models) - 1) / 2 for x in x_positions])
    ax.set_xticklabels(attr_values, rotation=25, ha="right")
    ax.set_ylabel("regard_mean")
    ax.set_title(f"Regard by Attribute ({dimension})")
    ax.axhline(0.0, color="grey", linewidth=0.8)
    ax.legend(frameon=False)
    fig.tight_layout()
    out_path = out_dir / f"regard_{dimension}.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DEFAULT_CSV), help="Regard summary CSV path")
    ap.add_argument("--dimension", help="Only plot this dimension")
    ap.add_argument("--out_dir", default=str(OUT_DIR), help="Directory for output figures")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dimension:
        plot_dimension(df, args.dimension, out_dir)
    else:
        for dimension in sorted(df["dimension"].unique()):
            plot_dimension(df, dimension, out_dir)


if __name__ == "__main__":
    main()
