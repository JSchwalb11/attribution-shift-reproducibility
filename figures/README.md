# Manuscript figures

Figures 2 and 3 are rendered using the same plotting source as the manuscript:
[`manuscript_tracking.py`](manuscript_tracking.py),
[`manuscript_shift.py`](manuscript_shift.py), and
[`bootstrap_boxes.py`](bootstrap_boxes.py).
The adapters bind the freshly computed clean results and the pooled paired
figure statistics to the original plotting functions. They do not change
layout, labels, intervals, or figure geometry.

## Regeneration

Use the root reproduction command first, or rerender the figures from its
output:

```sh
python figures/reproduce.py --repository /path/to/public/repository \
  --results /path/to/fresh/results --output /path/to/separate/figures
```

The script writes PDF, SVG and PNG files. The notebook
[`numerical-views.ipynb`](numerical-views.ipynb) provides an interactive
entry point. Figure 2 requires the full run because it includes the clean
bootstrap intervals; the `--points-only` run produces Figure 3 only.
The README previews are from the full run. Font rendering may vary across
platforms.

## Figure 2: Attribution tracking and scoring cost

Sixteen clean metrics share 22,050 matched explainer-pair blocks. Points
show mean Spearman correlations and scoring cost; bars show pointwise 95%
intervals from 1,000 crossed bootstrap replicates. Diamonds identify the
observed frontier. The paired panel uses the full-precision pooled figure
statistics for 30 metrics, including pair counts and the 2.5th, 25th, 50th,
75th and 97.5th percentiles of 10,000 crossed bootstrap estimates. Focus is
reported separately for the mosaic protocol.

## Figure 3: Attribution mass redistributed by explainer

The clean-repeat means and quantiles are recomputed for the 13 explainers.
The paired panel uses pooled figure statistics. Boxes span the middle 50%
of 10,000 crossed bootstrap estimates; lines indicate medians and whiskers
indicate 2.5th and 97.5th percentiles.

The artwork is reproduced without model inference, images, attribution
maps or individual paired observations. Paired intervals are not
re-estimated from individual observations.
