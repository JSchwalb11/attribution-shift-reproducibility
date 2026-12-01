# Dedicated CPU scoring benchmark

Recompute the reported pooled mean times, paired differences and pointwise 95% percentile intervals from the measured clean benchmark:

```sh
python timing/reproduce.py --output /path/to/empty-timing-results
```

The command recomputes the five rows and checks all 15 numeric values against the published summary in `supporting/data/timing-pooled-summary.csv`. It does not rerun wall-clock timing.

## Input and aggregation

`data/pooled-draw-means.npz` contains only two anonymous arrays:

- `draw_means_ms` (3 × 1,001 × 42): operation means in milliseconds for direct TV, thresholded support and entropy, the point estimate and 1,000 photo-bootstrap resamples, and 42 anonymous shared draws. Each mean was formed by taking medians over matched eligible observations within a block, averaging blocks within each checkpoint/draw and pooling the seven checkpoint means with equal weights.
- `draw_counts` (1,001 × 42): multiplicities for each shared-draw resample. The point has unit weights. The same draws are used for all three operations in a replicate.

The script independently aggregates across the draws, subtracts the direct-TV estimate from each scalar-scoring estimate within every replicate, and calculates the empirical 2.5th and 97.5th percentiles. Point and interval reproduction therefore requires no per-image, per-model, per-method, or per-comparison source data. This is a compact projection of the original crossed bootstrap's photo-resample stage, not a recalculation of its within-draw medians from individual timings. The intervals describe cohort variation conditional on a single timing session, not variability across hardware or independently repeated sessions.

## Provenance and scope

The extraction verified all 294 source timing shard checksums against the matched-session receipt and independently reconstructed every matched-eligibility mask from the release's clean numerical evidence. Exactly 22,050 matched blocks and 1,038,722 eligible clean photo-pair observations agree with the original benchmark. The source hashes and projection digest are in `data/provenance.json`. No source identities, images, attribution arrays, metric values, or per-comparison timing records are included.

The original benchmark used CPU timings of scoring resident maps, excluding map acquisition, loading and model execution. These are distinct from the full acquisition-timed criterion costs. The timing environment was an AMD Ryzen 9 9950X3D CPU, Python 3.10.12, NumPy 2.1.3 and PyTorch 2.9.1+cu128 with two CPU threads, using a monotonic wall clock. A new hardware run would measure new wall-clock observations.
