"""Regenerate numerical counterparts to manuscript Figures 2 and 3.

Inputs consist only of the public numerical evidence and freshly emitted CPU results.
No expected-*.csv files, image data, maps, model weights, or paired observations
are consumed. The paired quantities use supplied publication-level figure summaries.
"""
from pathlib import Path
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, LogLocator
from matplotlib.patches import Rectangle
import numpy as np

BLUE = "#146481"
COPPER = "#965120"
GRAY = "#D6DCE0"
INK = "#263139"
PALE = "#E8F1F3"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#83919A", "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
    "svg.fonttype": "none", "svg.hashsalt": "attribution-shift-reproducibility",
    "axes.unicode_minus": True,
    "axes.unicode_minus": True,
})


def read_csv(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def write_figure(fig, output, stem):
    for suffix in ("pdf", "svg", "png"):
        metadata = {"Creator": "Clean-room numerical reconstruction"}
        if suffix == "pdf":
            metadata.update({"CreationDate": None, "ModDate": None})
        elif suffix == "svg":
            metadata["Date"] = None
        fig.savefig(output / (stem + "." + suffix), dpi=180,
                    facecolor="white", metadata=metadata)
    plt.close(fig)


def label_metric(metric, roster):
    # The paper names these native metric IDs by their mathematical meaning.
    return {"Complexity": "Entropy", "EffectiveComplexity": "Thresholded support",
            "AUC": "AUC", "RelativeRepresentationStability": "Relative Representation Stability",
            }.get(metric, roster[metric])


def axes_row(ax, xmin, xmax, xlabel, rows):
    ax.set(xlim=(xmin, xmax), ylim=(-.65, rows-.35), xlabel=xlabel)
    ax.invert_yaxis()
    ax.grid(axis="x", linewidth=.65, color=GRAY, alpha=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=3)
    ax.spines["left"].set_visible(False)


def crossed_box(ax, y, values, color, filled=False):
    """Draw only five released percentile values, never imputed observations."""
    lo, q1, median, q3, hi = map(float, values)
    assert lo <= q1 <= median <= q3 <= hi
    ax.plot([lo, hi], [y, y], color=color, lw=1.08, zorder=3)
    for x in (lo, hi):
        ax.plot([x, x], [y-.13, y+.13], color=color, lw=.95, zorder=3)
    if q1 != q3:
        patch = Rectangle((q1, y-.225), q3-q1, .45, zorder=4,
                          facecolor=color if filled else "white", alpha=.26 if filled else 1,
                          edgecolor=color, lw=1.1)
        ax.add_patch(patch)
    ax.plot([median, median], [y-.225, y+.225], color=color, lw=1.5, zorder=5)


def tracking_figure(repo, results, output):
    roster = {r["metric"]: r["paper_label"] for r in read_csv(repo / "clean/metric-roster.csv")}
    intervals = results / "clean/metric-summary-with-intervals.csv"
    has_intervals = intervals.is_file()
    summary = intervals if has_intervals else results / "clean/metric-summary-points.csv"
    clean = [r for r in read_csv(summary)
             if r["analysis"] == "matched" and r["model"] == "all"]
    clean.sort(key=lambda r: float(r["mean_rho"]), reverse=True)
    paired = read_csv(repo / "paired/paired-panel.csv")
    paired.sort(key=lambda r: float(r["median"]), reverse=True)
    assert len(clean) == 16 and len(paired) == 30
    assert all(int(r["n_pair_blocks"]) == 22050 for r in clean)
    if has_intervals:
        assert all(float(r["valid_bootstrap"]) == 1000 for r in clean)
    assert {r["metric"] for r in clean if r["nondominated"] == "True"} == {"Complexity", "EffectiveComplexity"}

    fig = plt.figure(figsize=(13, 8.5))
    # Four aligned axes: clean tracking, clean cost; published paired tracking, pair counts.
    rho = fig.add_axes([.201, .305, .134, .505])
    cost = fig.add_axes([.377, .305, .125, .505], sharey=rho)
    dist = fig.add_axes([.719, .15, .185, .660])
    counts = fig.add_axes([.925, .15, .067, .660], sharey=dist)
    fig.text(.035, .965, "Attribution tracking and scoring cost", fontsize=17, fontweight="bold", color=INK)
    fig.text(.035, .928, "Numerical reconstruction of manuscript Figure 2  •  50 images, 42 measurement seeds", fontsize=11, color=INK)

    fig.text(.035, .887, "A   CLEAN MATCHED COMPARISON", fontsize=11, weight="bold", color=BLUE)
    fig.text(.035, .863, "Recomputed from released measurements" if has_intervals else "Recomputed point estimates (fast preview)", fontsize=8.8, color=INK)
    fig.text(.549, .887, "B   PAIRED CLEAN–FGSM COMPARISON", fontsize=11, weight="bold", color=COPPER)
    fig.text(.549, .863, "Provided bootstrap quantiles", fontsize=8.8, color=INK)

    axes_row(rho, -.23, .425, "Mean Spearman ρ", len(clean))
    axes_row(cost, .07, 1400, "Mean pair cost (ms)", len(clean))
    # Shared y axes have a common direction; keep the inverted row order.
    rho.set_ylim(len(clean)-.35, -.65)
    cost.set_xscale("log")
    cost.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
    y = list(range(len(clean)))
    rho.set_yticks(y, [label_metric(r["metric"], roster) for r in clean])
    cost.tick_params(axis="y", labelleft=False)
    rho.axvline(0, color="#89959B", lw=.85, linestyle="--")
    for n, r in enumerate(clean):
        front = r["nondominated"] == "True"
        for a, center, low, high in (
            (rho, "mean_rho", "rho_low", "rho_high"),
            (cost, "mean_pair_ms", "time_low_ms", "time_high_ms"),
        ):
            x = float(r[center])
            if has_intervals:
                lo, hi = float(r[low]), float(r[high])
                a.plot([lo, hi], [n, n], color=BLUE, lw=1.15, zorder=3)
            a.plot([x], [n], "D" if front else "o", markersize=5.5 if front else 4,
                   color=BLUE, markeredgecolor=BLUE, zorder=4)
            if front:
                a.axhspan(n-.43, n+.43, color=PALE, linewidth=0, zorder=0)
    for tick, r in zip(rho.get_yticklabels(), clean):
        if r["nondominated"] == "True":
            tick.set_fontweight("bold"); tick.set_color(BLUE)
    rho.set_title("Tracking", size=9.8, pad=9, loc="left")
    cost.set_title("Cost (log scale)", size=9.8, pad=9, loc="left")
    fig.text(.200, .240, "◆  Observed tracking–cost frontier", color=BLUE, fontsize=9, weight="bold")
    fig.text(.200, .212, "●  Other eligible metric", color=BLUE, fontsize=9)
    fig.text(.035, .156, "22,050 common blocks; 1,000 crossed bootstrap replicates." if has_intervals else "22,050 common blocks; clean point estimates only.", fontsize=9, color=INK)
    fig.text(.035, .130, "Points = observed estimates; bars = pointwise 95% intervals." if has_intervals else "Bootstrap intervals omitted for this fast preview.", fontsize=9, color=INK)

    axes_row(dist, -.075, .398, "Spearman ρ", len(paired))
    dist.set_ylim(len(paired)-.35, -.65)
    dist.axvline(0, color="#89959B", lw=.8, linestyle="--")
    labels = [label_metric(r["metric"], roster) + (" †" if r["reference"] == "reviewed visible object" else "") for r in paired]
    dist.set_yticks(list(range(len(paired))), labels)
    dist.set_title("10,000 crossed bootstrap estimates", fontsize=9, pad=7, loc="left")
    counts.set(xlim=(0, 1))
    counts.set_axis_off()
    fig.text(.972, .822, "Pairs", ha="right", color=INK, weight="bold", fontsize=9)
    for n, r in enumerate(paired):
        crossed_box(dist, n, [r[k] for k in ("q025", "q25", "median", "q75", "q975")],
                    COPPER, filled=r["reference"] == "reviewed visible object")
        counts.text(.98, n, f'{int(r["paired_observations"]):,}', ha="right", va="center", fontsize=7.8, color=INK)
    for tick, r in zip(dist.get_yticklabels(), paired):
        if r["reference"] == "reviewed visible object":
            tick.set_color(COPPER)
    fig.text(.549, .066, "† reviewed visible-object localization; pair counts include only eligible blocks.", fontsize=8, color=INK)
    fig.text(.549, .040, "Boxes: middle 50%; line: median; whiskers: 2.5th and 97.5th percentiles.", fontsize=8, color=INK)
    write_figure(fig, output, "figure-2-numerical-reconstruction")


def pretty_method(method):
    return {"DeepLift": "DeepLIFT", "GradientShap": "GradientSHAP",
            "IntegratedGradients": "Integrated Gradients", "InputXGradient": "Input × Gradient",
            "SmoothGradInputXGradient": "SmoothGrad × Input Gradient",
            "Lime":"LIME (14 × 14)", "Lime4x4":"LIME (4 × 4)",
            "KernelShap":"KernelSHAP (14 × 14)", "KernelShap4x4":"KernelSHAP (4 × 4)",
            "GradCAM":"Grad-CAM", "FeatureAblation4x4":"Feature Ablation (4 × 4)"}.get(method, method)


def repeat_figure(repo, results, output):
    repeat = json.loads((results / "supporting/supporting-checks.json").read_text(encoding="utf8"))["repeat"]
    paired_summary = {r["method"]: r for r in read_csv(repo / "supporting/data/repeat-summary.csv")}
    paired_quantiles = {(r["condition"], r["key"]): [float(r[k]) for k in ("p025", "q1", "median", "q3", "p975")]
                  for r in read_csv(repo / "supporting/data/repeat-quantiles.csv")}
    data = repeat["methods"]
    assert set(data) == set(paired_summary) and len(data) == 13
    assert repeat["clean_repeat_pairs_per_method"] == 301350
    assert repeat["paired_pairs_per_method"] == 14700
    order = sorted(data, key=lambda method: (-data[method]["clean_repeat_mean"], pretty_method(method)))
    fig = plt.figure(figsize=(10, 5.5))
    clean = fig.add_axes([.235, .16, .285, .66])
    paired = fig.add_axes([.612, .16, .285, .66], sharey=clean)
    clean_counts = fig.add_axes([.524, .16, .070, .66], sharey=clean)
    paired_counts = fig.add_axes([.900, .16, .081, .66], sharey=clean)
    fig.text(.035, .95, "Attribution mass redistributed by explainer", fontsize=17, fontweight="bold", color=INK)
    fig.text(.035, .904, "Numerical reconstruction of manuscript Figure 3  •  50 images, 42 seeds", fontsize=10.5, color=INK)
    for ax, title, color in ((clean, "Clean repeat", BLUE),
                             (paired, "Paired clean–FGSM", COPPER)):
        axes_row(ax, -.025, 1.025, "Attribution mass redistributed (%)", 13)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.tick_params(axis="x", labelsize=9)
        ax.set_title(title, fontsize=10.5, weight="bold", color=color, loc="left", pad=9)
    clean.set_ylim(12.65, -.65)
    clean.set_yticks(range(13), list(map(pretty_method, order)))
    paired.tick_params(axis="y", labelleft=False)
    for ax in (clean_counts, paired_counts):
        ax.set_xlim(0, 1)
        ax.set_axis_off()
    fig.text(.590, .835, "Mean", ha="right", color=INK, weight="bold", fontsize=8.5)
    fig.text(.979, .835, "Mean", ha="right", color=INK, weight="bold", fontsize=8.5)
    for n, m in enumerate(order):
        d = data[m]
        crossed_box(clean, n, d["clean_repeat_quantiles"], BLUE, filled=True)
        crossed_box(paired, n, paired_quantiles[("fgsm", m)], COPPER)
        clean_counts.text(.94, n, f'{100 * d["clean_repeat_mean"]:.2f}%', va="center", ha="right", fontsize=8.5, color=INK)
        paired_counts.text(.94, n, f'{100 * float(paired_summary[m]["fgsm_mean"]):.2f}%', va="center", ha="right", fontsize=8.5, color=INK)
    fig.text(.035, .047, "301,350 clean-repeat and 14,700 paired-input comparisons per explainer. Boxes = middle 50%;", fontsize=9, color=INK)
    fig.text(.035, .021, "line = median; whiskers = 2.5th and 97.5th percentiles of 10,000 crossed bootstrap estimates.", fontsize=9, color=INK)
    write_figure(fig, output, "figure-3-numerical-reconstruction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo, results, output = (p.resolve() for p in (args.repository, args.results, args.output))
    if output.is_relative_to(repo) or (output.is_relative_to(results) and output != results / "figures"):
        parser.error("Write plots outside the frozen repository, in the results/figures directory or a separate output directory.")
    output.mkdir(exist_ok=True, parents=True)
    tracking_figure(repo, results, output)
    repeat_figure(repo, results, output)
    print("Rendered Figures 2 and 3 numeric reconstructions (PDF, SVG, PNG).")


if __name__ == "__main__":
    main()
