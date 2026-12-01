# Supporting publication summaries and clean-repeat verification

This section independently recomputes the clean-repeat TV means and crossed bootstrap. For the other supporting results, it checks arithmetic and consistency of publication-level summaries only. It does **not** reproduce the acquisition of metric scores, timing samples, paired-perturbation observations, or individual-image records.

Browse the [aggregate supporting figures](aggregate-figures/README.md) or the separate [supplementary attribution strip gallery](../supplementary-figures/README.md).

Run with Python 3 and NumPy:

```sh
python supporting/reproduce.py
python supporting/reproduce.py --output results
```

The second form writes `results/supporting-checks.json`; both print the checked summaries and explicit limitations. A mismatch with the archived/printed values causes a nonzero exit status. No network, model inference, image files, or GPU are used.

## Data dictionary

| File | Fields and units | Evidence retained |
|---|---|---|
| `data/availability-by-criterion.csv` | Condition, criterion, scheduled evaluations, finite normalized, finite primary raw, additional finite companion, any finite. All counts. | 31-criterion appendix table pooled across fixed checkpoints. Focus single-image entries are inapplicable, and companion counts exclude already-finite primary raw scores. |
| `data/companion-counts.csv` | Condition, additional finite keys. | Independent archived pooled aggregate count of distinct completed companion keys; no individual keys retained. |
| `data/localization-aggregate.csv` | Metric, each condition's count and sum of native 0–1 scores, and printed change interval in percentage points. | Mean scores and differences in the localization table can be obtained by division and subtraction. The interval endpoints are the printed values. |
| `data/localization-coverage.json` | Pooled target-class/visible-object counts, additional-coverage breakdown, boolean archived conclusion for excluding full-frame boxes. | Appendix reviewed-region coverage and sensitivity summary. No bounding regions, source objects or per-case records. |
| `data/focus-coverage.csv` | Condition, scheduled and finite mosaic scores, finite zero target mass, and undefined zero total positive mass. | Revised 13-method mosaic roster with the signed SmoothGrad companion; the original magnitude-only SmoothGrad rows are excluded. |
| `data/focus-published-examples.json` | Pooled joint finite count, undefined counts, number of checkpoints led by the two reported methods, and only the two model/explainer aggregate examples printed in the manuscript. Means and extrema are native fractions, not percents. | Published Focus summary and sensitivity extrema; no individual quartets, sources, masks or per-condition observation arrays. |
| `data/timing-pooled-summary.csv` | Operation or paired operation contrast, mean and pointwise 95% interval in milliseconds. | Pooled three-operation CPU benchmark and paired timing contrasts. |
| `data/repeat-summary.csv` | Explainer, means and pointwise 95% intervals in native TV units, design counts. | Figure 3 pooled figure data. `baseline` is the clean repeat; `fgsm` is the frozen pooled second-condition plot summary. |
| `data/repeat-quantiles.csv` | Figure condition, explainer, number of resamples, and five quantiles at 2.5%, 25%, 50%, 75%, 97.5%, native TV units. | Figure 3 boxplot values. |
| `data/published-lime-interval-widths.csv` | Fine-grid LIME's published comparison interval endpoints in native TV units. | Aggregate seed-only and crossed widths referenced in the Results. |
| `data/clean-repeat-cohort-averaged.npz` | `observed_distance` (13 × 50 × 861, float64), `anonymous_class_group` (50 coded group ordinals), `method` (13 explainer labels), `seed_pair_i` and `seed_pair_j` (861 ordinal seed-pair positions). | **Clean-only** repeat pairs averaged across the seven fixed checkpoints. Original checkpoint, photo, class, seed and source identifiers are not included. This is the minimum observation-level data in this section needed to independently reproduce the clean-repeat crossed interval. It contains no perturbed or paired-condition observations. |

## Provenance and interpretation

The availability and Focus archives were generated from the final full 50-image × 42-draw publication analysis; the localization score sums are pooled from the final reviewed-visible-object scores. The timing table is the pooled summary of the final matched CPU measurement session. The repeat table, quantile summary and clean-only repeat projection derive from the final figure reproduction bundle. Values were projected to publication-level summaries before inclusion; no measurement or visualization archive is copied wholesale.

The clean-repeat bootstrap preserves the paper's ordering of the 50 within-class image positions and 42 seed positions but does not retain their original identities. Because checkpoints are fixed and equally weighted, the observed repeat distances can be averaged over checkpoints first. Resampling images within anonymous class groups and weighting each distinct seed pair by the product of the two whole-seed resample counts reproduces the original mean and all five reported quantiles for all 13 explainers, with absolute floating-point tolerance `1e-12`. The aggregate second-condition plot values are retained solely for figure verification.

## Limits of reproducibility

- Availability and companion pooled counts, Focus joint coverage/leader/sensitivity summaries and timing intervals cannot be independently inferred from this section's aggregate records. Reproduce verifies arithmetic and printed agreement, not the underlying observation-level eligibility, pairing, or resampling.
- The localization means and differences are recomputed from pooled sums and counts, but its confidence intervals cannot be resampled from such aggregates. The full-frame exclusion conclusion remains an archived descriptive boolean.
- The clean-repeat means and bootstrap quantiles are independently recomputed; the second-condition Figure 3 means and quantiles are published pooled summaries. A full observational recomputation of those values would require data outside the release scope.
- The supporting analysis inputs exclude photographs, original attribution arrays, transformed images, checkpoint artifacts, individual stress-condition outcomes, experiment code, complete logs, and host-local identities. Original measurement generation is out of scope.
