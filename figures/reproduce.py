"""Generate vector plots from the released clean estimates and published summaries."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "pdf.fonttype": 42})


def save(fig, out, stem):
    for ext in ("svg", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", bbox_inches="tight",
                    metadata={"Creator": "Attribution-shift study analysis"})
    plt.close(fig)


def whiskers(values, low, high):
    return np.vstack((np.maximum(values - low, 0),
                      np.maximum(high - values, 0)))


def clean_panel(out, results):
    interval_file = results / "metric-summary-with-intervals.csv"
    has_ci = interval_file.exists()
    df = pd.read_csv(interval_file if has_ci else results / "metric-summary-points.csv")
    df = df.loc[(df.analysis == "matched") & (df.model == "all")].sort_values("mean_rho")
    assert len(df) == 16
    y = np.arange(len(df))
    fig, (ax, cost) = plt.subplots(1, 2, sharey=True, figsize=(8.1, 5.3),
                                  gridspec_kw={"width_ratios": (1.5, 1)})
    fig.subplots_adjust(wspace=.12, left=.34, top=.87)
    color = "#176B87"
    xr = df.mean_rho.to_numpy()
    xc = df.mean_pair_ms.to_numpy()
    ax.errorbar(xr, y, xerr=whiskers(xr, df.rho_low, df.rho_high) if has_ci else None,
                fmt="o", color=color, markersize=4, capsize=2, linewidth=1)
    cost.errorbar(xc, y, xerr=whiskers(xc, df.time_low_ms, df.time_high_ms) if has_ci else None,
                  fmt="s", color="#754928", markersize=4, capsize=2, linewidth=1)
    ax.axvline(0, color="0.55", lw=.8, ls="--")
    cost.set_xscale("log")
    ax.set_yticks(y, df.paper_label)
    cost.tick_params(axis="y", left=False, labelleft=False)
    ax.set_xlabel("Mean Spearman ρ")
    cost.set_xlabel("Mean paired scoring cost (ms)")
    ax.set_title("a  Tracking", loc="left", fontweight="bold")
    cost.set_title("b  Cost", loc="left", fontweight="bold")
    for axis in (ax, cost):
        axis.grid(axis="x", alpha=.25, linewidth=.65)
    title = "Independent clean matched analysis"
    subtitle = "22,050 matched blocks; pointwise crossed-bootstrap 95% intervals" if has_ci else "22,050 matched blocks; point estimates only"
    fig.suptitle(f"{title}\n{subtitle}", x=.34, ha="left", fontsize=10)
    save(fig, out, "clean-matched-tracking-cost")


def repeat_panel(out):
    df = pd.read_csv(ROOT / "supporting" / "data" / "repeat-summary.csv")
    df = df.sort_values("baseline_mean")
    assert len(df) == 13
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    fig.subplots_adjust(left=.34, top=.84)
    for group, shift, style, color, label in (
            ("baseline", -.13, "o", "#176B87", "Clean repeat"),
            ("fgsm", .13, "s", "#754928", "Second condition (published)")):
        vals = df[f"{group}_mean"].to_numpy()
        ax.errorbar(vals, y + shift,
                    xerr=whiskers(vals, df[f"{group}_low"], df[f"{group}_high"]),
                    fmt=style, color=color, label=label, markersize=4,
                    capsize=2, linewidth=1)
    ax.set_yticks(y, df.method)
    ax.set_xlabel("Mean spatial total-variation distance")
    ax.set_xlim(left=0)
    ax.grid(axis="x", alpha=.25, linewidth=.65)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.set_title("Pooled repeatability summary\nPointwise 95% intervals; second-condition values archived",
                 loc="left", fontsize=10)
    save(fig, out, "reported-repeat-summary")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--clean-results", type=Path, required=True)
    args = cli.parse_args()
    out = args.output.resolve()
    if out.is_relative_to(ROOT):
        cli.error("Generate plots outside the frozen release")
    out.mkdir(parents=True, exist_ok=True)
    clean_panel(out, args.clean_results.resolve())
    repeat_panel(out)
    print(f"Generated four vector figure files: {out}")


if __name__ == "__main__":
    main()
