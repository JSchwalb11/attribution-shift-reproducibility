# Clean frontier sensitivity

Two supplementary diagnostics use the released clean scalar measurements only.
From the repository root:

```sh
python sensitivity/reproduce.py --repository . --output ../sensitivity-results
```

Choose a fresh output directory outside the repository. Optional C++17/OpenMP
acceleration is reused from the clean analysis; `--numpy-only` selects the
slower NumPy implementation and `--workers N` controls the compiler backend.

## Outputs

- `class-omission.csv`: the full baseline and all ten leave-one-class-out
  analyses, with eligible blocks, mean tracking correlation, mean paired
  scoring cost and nondominance for each metric and checkpoint (also pooled).
- `bootstrap-frontier-counts.csv`: membership counts and fractions across
  1,000 crossed bootstrap resamples, with accepted counts, baseline estimates
  and percentile intervals.
- `sensitivity-summary.json`: concise verification and membership summary.

## Findings and interpretation

Each omission removes the five photographs of one class; the structural
coverage threshold and shared block eligibility are recalculated rather than
holding eligible observations fixed. All ten omissions retained the same
16-metric panel and pooled two-metric frontier. Entropy remained on 65 of 70
checkpoint-specific omission frontiers; thresholded support remained on all
70. Both methods also appeared on every pooled bootstrap frontier (1,000 of
1,000); checkpoint-specific entropy membership was lower, including 461 of
1,000 MobileNetV2 resamples.

The bootstrap uses the original clean seed, within-class photo multiplicities
and whole shared-draw sampling while holding checkpoints, explainer pairs and
baseline matched support fixed. All metrics must be defined on the shared
blocks; a resample must retain at least 95% of those blocks. Both bootstrap
and class-omission calculations independently compare their original-sample
estimates to the frozen clean reference; the bootstrap also checks the
original marginal correlation/time intervals and accepted counts. Membership
frequencies are descriptive, conditional on the fixed design and support
selection, not simultaneous confidence guarantees or independent experiments.

`Complexity` and `EffectiveComplexity` are the stored metric identifiers for
entropy and thresholded support, respectively.
