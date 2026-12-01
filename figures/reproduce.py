"""Render manuscript Figures 2 and 3 using their original plotting code."""

import argparse
from pathlib import Path

from paper_tracking import render_paper_tracking
from paper_shift import render_paper_shift


def tracking_figure(repo, results, output):
    return render_paper_tracking(repo, results, output)


def repeat_figure(repo, results, output):
    return render_paper_shift(repo, results, output)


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
    tracking_rendered = tracking_figure(repo, results, output)
    repeat_figure(repo, results, output)
    if tracking_rendered:
        print("Rendered manuscript Figures 2 and 3 (PDF, SVG, PNG).")
    else:
        print("Rendered manuscript Figure 3; Figure 2 requires the full clean tracking intervals.")


if __name__ == "__main__":
    main()
