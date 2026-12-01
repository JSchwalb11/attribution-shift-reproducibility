"""Render Figure 2 with the original manuscript plotting source.

The original renderer is kept verbatim. This adapter supplies the freshly
recomputed clean summary, exact pooled publication-figure input, and checked
published Focus mosaic count without requiring the manuscript's other inputs.
"""
from pathlib import Path
import csv
import json
import os
import tempfile


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _check_pooled_panel(repo, paired):
    """Verify the full-precision figure input against released rounded values."""
    published = {r["metric"]: r for r in _read_csv(repo / "paired/paired-panel.csv")}
    by_metric = {r["metric"]: r for r in paired if r["metric"] != "Focus"}
    assert len(published) == len(by_metric) == 30
    assert len(paired) == 31 and set(published) == set(by_metric)
    for metric, prior in published.items():
        row = by_metric[metric]
        assert row["reference"] == prior["reference"]
        assert int(row["pairs"]) == int(prior["paired_observations"])
        for field in ("q025", "q25", "median", "q75", "q975"):
            assert round(float(row[field]), 3) == float(prior[field])
        if prior["reported_mean_spearman_rho"]:
            assert round(float(row["rho"]), 3) == float(prior["reported_mean_spearman_rho"])


def render_paper_tracking(repo, results, output, stem="figure-2-numerical-reconstruction"):
    """Render original Figure 2 from full CPU results; return False in points-only mode."""
    repo, results, output = map(Path, (repo, results, output))
    clean_source = results / "clean/metric-summary-with-intervals.csv"
    if not clean_source.is_file():
        if not (results / "clean/metric-summary-points.csv").is_file():
            raise FileNotFoundError("Missing the freshly computed clean tracking summary")
        return False
    clean = [r for r in _read_csv(clean_source)
             if r["analysis"] == "matched" and r["model"] == "all"]
    assert len(clean) == 16 and all(float(r["valid_bootstrap"]) == 1000 for r in clean)
    paired = _read_csv(repo / "figures/data/fgsm-tracking-31.csv")
    _check_pooled_panel(repo, paired)
    support = json.loads((results / "supporting/supporting-checks.json").read_text(encoding="utf-8"))
    mosaic_pairs = support["focus"]["archived_examples"]["matched_finite_pairs"]
    assert mosaic_pairs == 191033

    # Avoid a Matplotlib cache directory inside the frozen input repository.
    with tempfile.TemporaryDirectory(prefix="paper-tracking-mpl-") as cache:
        original_config = os.environ.get("MPLCONFIGDIR")
        os.environ.setdefault("MPLCONFIGDIR", cache)
        try:
            import manuscript_tracking as tracking
            from matplotlib import pyplot as plt
            import matplotlib

            # The surrounding public figure runner sets rcParams for Figure 3.
            # Reset those settings locally so the original Figure 2 receives the
            # exact render context in manuscript_tracking.render().
            defaults = {k: v for k, v in matplotlib.rcParamsDefault.items() if k != "backend"}
            with plt.rc_context(defaults), plt.rc_context({
                "font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 8.,
                "text.color": tracking.INK, "axes.labelcolor": tracking.INK,
                "xtick.color": tracking.INK, "ytick.color": tracking.INK,
                "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .55,
                "axes.edgecolor": tracking.QUIET, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                "xtick.major.width": .55, "ytick.major.width": .55, "axes.labelsize": 8.1,
            }):
                fig = plt.figure(figsize=(tracking.WIDTH, tracking.HEIGHT), facecolor="white")
                try:
                    tracking.clean_panel(fig, clean)
                    tracking.paired_panel(fig, paired, mosaic_pairs)
                    output.mkdir(parents=True, exist_ok=True)
                    fig.savefig(output / f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
                    fig.savefig(output / f"{stem}.png", dpi=600)
                    # SVG is an additional vector export of the same figure.
                    with plt.rc_context({"svg.hashsalt": "manuscript-figure-2"}):
                        fig.savefig(output / f"{stem}.svg", metadata={"Date": None})
                finally:
                    plt.close(fig)
        finally:
            if original_config is None:
                del os.environ["MPLCONFIGDIR"]
    return True
