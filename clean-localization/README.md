# Final clean target-class localization

Recomputes the five revised localization rows in manuscript Table B.2 from
frozen, measured clean localization scores and the observed clean total-variation
(TV) distances. It is a statistical reproduction, not a rerun of model inference
or attribution measurement.

From the repository root (CPU; use its `requirements.txt`):

```sh
python clean-localization/reproduce.py --repo . --output /path/to/new-localization-results
```

Use a new output directory outside this repository. The optional C++17/OpenMP
rank kernel is compiled temporarily from the public clean analysis (four CPU
workers by default; `--numpy-only` provides a fallback). No GPU or original
experiment files are required.

## Evidence

- `clean-target-class-scores.npz`: float64 scores and boolean availability on
  the (294 checkpoint–draw combinations × 13 explainer configurations × 50
  photographs × five localization criteria) grid, with labeled axes. Each
  criterion has 164,892 measured endpoints and 26,208 unavailable targets
  (NaN, not zero). No timing observations are included.
- `source-provenance.json`: SHA-256 digests of the frozen clean score ledger,
  archived table, public clean manifest and scalar projection. All original
  281,165 measured scores are retained (maximum absolute difference
  1.11e-16); the revision recovered 543,295 formerly unavailable observations.
  The reproducer repeats this check against the released original clean shards.
  See [measurement versions](../design/measurement-versions.md).
- `expected.csv`: the five final archived Table B.2 rows, loaded only after
  recomputation for verification.

Each eligible block correlates the absolute difference of explainer scores
with observed TV across at least 20 jointly eligible images (Spearman's signed
rho, averaged ties). Eligible pair blocks are averaged within each
checkpoint/draw and those means are weighted equally. For pointwise 95%
intervals, 1,000 crossed resamples independently resample images within class
and the 42 shared draws while retaining the checkpoint/explainer roster.
Replicates must retain at least 95% of originally eligible blocks; intervals
require at least 950 valid replicates. Seed: 20261122.

## Reference coverage and interpretation

The reference is available for **302 of 350 distinct image–checkpoint units**
(86.3%). Availability is constant across the 42 draws, 13 explainers and
five criteria within each unit; the reproducer verifies this property
before counting units, rather than treating repeated scores as independent
annotations. Class coverage ranges from 24/35 (68.6%) to 35/35 (100%);
checkpoint coverage ranges from 39/50 (78%) to 46/50 (92%).
The reported correlations are conditional on target-annotation availability
and eligible pair blocks, not estimates over all 50 images with hypothetical
annotations. No missing reference is imputed.

Outputs: `revised-clean-localization.csv`, `coverage-by-class.csv`,
`coverage-by-checkpoint.csv`, and `verification.json`. The five
estimates and interval endpoints must match the archived values within
absolute tolerance 2e-6; support and valid-resample counts must match exactly.
These final revised rows supersede the original-acquisition localization rows
in `clean/` for Table B.2. This does not reproduce paired or visible-object
localization, individual maps, or simultaneous confidence intervals.
