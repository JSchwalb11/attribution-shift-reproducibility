# Clean duplicate-explainer sensitivity

Independent CPU-only recomputation of the clean matched-panel sensitivity
from the compact scalar evidence in `clean/`.

```sh
python dedup/check_clean_dedup.py --repository . --output /path/to/new-dedup-results
```

The script checks all 294 input shard hashes and recomputes criterion
eligibility, common-block support, Spearman correlations, recorded scoring
cost medians and the pooled/checkpoint frontiers. The baseline is validated
against all 128 archived matched-panel point estimates.

At the five checkpoints reporting near-equivalence between DeepLIFT and
Input×Gradient, it removes one representative, then repeats with the
other; both explainers remain at the two ResNet checkpoints. It recalculates
the ≥95% structural coverage rule for each roster. Both choices retain the
same matched metrics and observed entropy/thresholded-support frontier.

Outputs: `dedup-summary.json` (verification, counts and frontier) and
`dedup-points.csv` (384 point estimates). This sensitivity check does not
re-estimate bootstrap intervals, infer signed-map identity from scalar TV,
or evaluate paired-condition sensitivity. No GPU or original experiment files
are required.
