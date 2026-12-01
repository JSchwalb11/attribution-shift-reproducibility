# Clean between-explainer tracking

This section reproduces the manuscript's clean matched tracking/cost analysis
from the original measured endpoint scores and stored clean-map
total-variation (TV) distances. The numbers are from the complete crossed
cohort: 50 photographs, 42 shared draws, 7 fixed checkpoints, 13 explainers and
31 registered criteria. This section performs statistical analysis of
previously measured values only; no photographs, attribution arrays, weights,
model acquisition, or inference code are included or needed.

## Run

From the archive root, using a Python environment with the listed dependencies:

```sh
python clean/reproduce.py --out generated/clean --points-only
python clean/reproduce.py --out generated/clean
```

The first command recalculates all matched and native available-case point
estimates and exact support counts. The second also recalculates the
1,000-crossed-resample intervals for the sixteen matched metrics. To also
recalculate the secondary native available-case and localization-minimum-eight
intervals represented in the original clean analysis, add `--all-intervals`.
These are the original acquisition-only localization results, not the
[revised final target-class localization analysis](../clean-localization/).

Python 3.14.8, NumPy 2.4.6, SciPy 1.17.1 and pandas 3.0.5 are the versions
used for local verification. The pinned dependencies require Python 3.11+
and the code uses current
NumPy/SciPy/pandas APIs. The clean statistical calculation can use a locally
installed C++17 compiler with OpenMP for acceleration; no compiler is
required if using `--numpy-only`. The accelerated code is compiled only in a
temporary directory and deleted on exit. No compiled binary is distributed.
The default uses at most four CPU workers. All variants are offline.
In the verified four-worker local test (GCC 15.3), the full matched run
finished in 20.5 seconds; the run including all native secondary intervals
finished in 37.2 seconds with a peak process size of about 4.2 GB. Other
machines and the pure NumPy path may be slower.

Small weighted-midrank and pair-reconstruction tests:

```sh
cd clean
python -m unittest -v
```

## Evidence files and schema

- `manifest.csv`: 294 original completed clean shard records, draw and seed
  labels, checkpoint identifiers, original measured/scheduled counts, SHA-256
  hashes for the compact release files and original scalar ledger/derived
  comparison files. Source host paths and unrelated provenance are omitted.
- `photos.csv`, `metric-roster.csv`, `method-pairs.csv`: ordered, explicit axes.
  There are five photo identifiers per class and 78 unordered explainer pairs.
- `design-analysis.json`: frozen structural metric selector and cohort counts.
- `data/*.npz`: each of 294 files has five arrays; pickle is disabled.
  `raw`, `elapsed_seconds`, `status` and `reason` are shaped
  (13 explainers, 50 photos, 31 metrics) and `tv` is (78 explainer pairs,
  50 photos). `raw` is the original numerical metric value in its registered
  scale. `elapsed_seconds` stores the original endpoint metric time, not a
  new runtime benchmark. `status` and `reason` retain exact original
  availability annotations, including unavailable or undefined cells. `tv`
  stores only the scalar observed spatial total-variation distance.
- `expected-*.csv`, `expected-counts.json`: frozen reference values solely
  for verification. The analysis calculates new statistics from the evidence
  above before comparing those expected values.

The compact representation avoids storing the same endpoint information for
every explainer pair. The projection was verified against all 294 original
clean comparison files: reconstructed score differences and paired costs
match every finite floating-point value byte for byte, the NaN masks match,
and the status/reason arrays and the TV evidence match exactly. The numerical
input files occupy 76,840,135 bytes. No post-acquisition score corrections
were substituted for the registered original clean measures in this analysis.

## Statistical calculation

For an eligible photo and unordered explainer pair, compute the absolute
difference of the two measured raw metric values, with paired cost equal to
1000 times the sum of their elapsed seconds. Unmeasured endpoints remain
missing; their numeric values are not interpreted as zero. Within a
checkpoint/draw/explainer-pair block the analysis computes signed Spearman
correlation between absolute differences and the observed TV, using average
ranks for ties. Available-case blocks require at least 20 eligible photos and
variation in both quantities. The structurally supported metrics that meet 95%
coverage determine the 16-metric matched panel. Its blocks require at least
20 common eligible photos and all sixteen metrics and TV to have variable
ranks on that identical support.

Mean correlations and median paired costs are averaged first over eligible
explainer pair blocks within a checkpoint/shared draw, then equally over the
eligible checkpoint/draw means. The frontier keeps metrics not dominated by
another metric on both correlation and scoring cost.

Crossed uncertainty resamples five photos with replacement within each of
the ten classes and independently resamples the shared draws, retaining the
fixed checkpoint and explainer roster. Weighted average ranks and medians
are equivalent to explicit photo replication. A resample holds the original
eligible block roster fixed; undefined ranks are omitted jointly across the
matched metrics. A replicate is accepted if it preserves at least 95% of
the originally eligible blocks. Pointwise percentile intervals require at
least 950 accepted out of 1,000 attempts; the resampling seed is 20261122.

The generated `clean-results.json` checks all 22,050 matched blocks of 22,932
scheduled blocks, each on 40–50 common photos; 1,146,600 finite observed TV
comparisons; and the original 5,924,100 scheduled / 4,853,114 measured clean
endpoint cells. The point summaries verify the two frontier metrics and their
checkpoint-specific results. Floating-point comparisons use a tolerance of
2×10⁻⁶ for intervals of rho, and 10⁻³ ms for intervals of recorded costs.
The verified all-interval run agreed with all 416 frozen interval rows;
the maximum discrepancy in rho, its interval limits, valid-resample counts
or retained-support fractions was zero. The largest cost discrepancy was
2.84×10⁻¹⁴ ms, at CSV floating-point precision.

## Outputs

- `metric-summary-points.csv`: 416 point estimate rows, including matched and
  original available-case or native localization summaries.
- `metric-by-method-points.csv`: 1,456 conditional checkpoint/explainer rows.
- `tv-by-checkpoint-explainer.csv`: 91 observed TV summary rows.
- `metric-summary-with-intervals.csv` (unless points-only): the newly
  recomputed pointwise matched intervals, with other rows left blank unless
  requested via `--all-intervals`.
- `clean-results.json`: coverage/support and, when requested, the crossed
  bootstrap setup and entropy-minus-consistency contrast.

The numerical release starts with observed clean scores and TV; it explicitly
does not reproduce the original expensive computation that generated each
attribution or metric observation. It contains no transformed or alternative
condition images, model checkpoint files, or operational acquisition code.
