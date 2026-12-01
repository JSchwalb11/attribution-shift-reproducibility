"""Rebuild the four public aggregate pages from the original supplement plot code."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def render(output):
    # Never create a Matplotlib cache within the frozen input repository.
    with TemporaryDirectory(prefix="supplement-mpl-") as cache:
        previous = os.environ.get("MPLCONFIGDIR")
        os.environ.setdefault("MPLCONFIGDIR", cache)
        try:
            from matplotlib import pyplot as plt
            import pandas as pd
            import coverage
            import architecture
            import peer_histograms

            data = Path(__file__).resolve().parent / "data"
            output = Path(output)
            output.mkdir(parents=True, exist_ok=True)
            plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "#192d38",
                                 "axes.labelcolor": "#192d38", "pdf.fonttype": 42,
                                 "ps.fonttype": 42, "figure.facecolor": "white"})
            availability = pd.read_csv(data / "availability-by-condition-model-metric.csv")
            focus = pd.read_csv(data / "focus-summary.csv")

            def emit(stem, title, fig):
                base = output / stem
                fig.savefig(base.with_suffix(".pdf"), dpi=300, facecolor="white",
                            metadata={"Title": title, "Creator": "Attribution-shift study",
                                      "CreationDate": None, "ModDate": None})
                fig.savefig(base.with_suffix(".png"), dpi=300, facecolor="white")
                plt.close(fig)

            # Preserve original plotting functions, geometry, order, and the
            # original supplement's sequence of visual state changes.
            emit("02-score-availability", "Metric availability",
                 coverage.coverage_figure(availability, focus, output))
            emit("03-checkpoint-tracking-and-time", "Clean tracking and scoring time by model",
                 architecture.heatmap(data))
            emit("04-clean-peer-distances", "Distances between explainers on clean images",
                 peer_histograms.histograms(data))
            emit("13-mosaic-focus", "Focus across the mosaic benchmark",
                 coverage.focus_figure(focus, output))
        finally:
            if previous is None:
                del os.environ["MPLCONFIGDIR"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="Directory for the regenerated PDF and 300 dpi PNG files")
    render(parser.parse_args().output)
