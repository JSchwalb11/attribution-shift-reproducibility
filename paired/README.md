# Paired results: published aggregate evidence

This folder contains **only manuscript-level aggregate evidence** and arithmetic
consistency checks. It is not an independent statistical or measurement
reproduction of the experiment; the underlying per-case measurements, image or
map arrays, checkpoint-level records, group-specific cutoffs and executable
measurement or evaluation workflows are intentionally not included. Quantiles,
intervals and reported means are transcribed from the manuscript or its
publication figure input, and are **not independently re-estimated** here.

## Contents

| File | What it documents | Manuscript location |
| --- | --- | --- |
| `paired-panel.csv` | Thirty pooled panel rows. Pair counts and box-and-whisker quantiles are taken from the current Figure 2B publication figure input; numerical quantiles are rounded to three decimals. Means appear only when explicitly printed in the text. | Figure 2B and Results, “Which scores tracked redistribution after input perturbation?” |
| `alerts.csv` | Pooled event and alert counts, printed precision/recall/false-alert rates, and reported alternative-partition miss-rate ranges. | Table of review yield and missed shifts and the associated Results subsection |
| `fixed-review.csv` | Reported fixed-review slot totals and rounded expected yield and recall. | Results, “Score-based alerts enriched the review queue and missed most large shifts” |
| `reported-contrasts.csv` | Printed point contrasts and interval bounds. | Results and Appendix B |
| `sensitivity.csv` | Pooled rates and denominators as printed for the reported subgroup and sensitivity summaries. Blank numerators mean the article did not report the corresponding exact count. | Results and Appendix B |
| `matched-comparison.csv` | Seven explicitly printed means from the common-eight comparison and five printed box-tracking intervals; unprinted coefficient and intervals are not supplied. | Results and the localization-tracking table |
| `signed-irof.csv` | Paired-condition and clean pooled signed IROF incidence. | Results and Appendix B |
| `irof-tracking.csv` | Printed signed and nonnegative IROF tracking means and intervals. | Results |
| `reported-totals.csv` | Printed total counts and reported partitions. | Results |

“Primary score” and “reviewed visible object” are the two published reference
labels for the corresponding pooled Figure 2B rows; mosaic-only Focus does not
belong in this single-image panel. A blank coefficient or count means the
associated quantity is not present in the published numerical summary. The
reported fixed-review rates are expectations averaged over ties, and their
unrounded numerator is unavailable here; the script checks whether the
rounded rates are mutually consistent with the published denominators.

## Run the checks

Python 3 standard library only; no additional dependencies, network access,
machine-specific paths, or inference are required:

```sh
python reproduce.py
```

Optionally write the check report to a separate output directory:

```sh
python reproduce.py --output ./check-results
```

The script checks denominators, count partitions, percentages and compatibility
of rounded values and reported contrasts. It checks the order of printed
quantiles and intervals. It does not recalculate rank correlations, bootstrap
intervals, calibrated cutoffs, alert selection, or any measurement. In
particular, the program performs no case-level analysis and supplies no way to
reproduce the original acquisition or input-condition construction. A successful
run is evidence of **aggregate arithmetic consistency only**.
