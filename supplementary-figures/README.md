# Aggregate supplementary figures

Four figures from the manuscript's original 13-page supplement, preserved here
as separate, high-resolution plots. They use the original plotting routines and
figure-ready numerical aggregates; this is not a new analysis or a rerun of
experimental measurements. The page numbers below retain the original
supplement's ordering for provenance.

## 2. Criterion availability

[PDF](plots/02-score-availability.pdf) · [Aggregate input](data/availability-by-condition-model-metric.csv) ·
[Released per-criterion totals](../supporting/data/availability-by-criterion.csv) ·
[Focus coverage](../supporting/data/focus-coverage.csv)

![Availability of the 30 individual-image metrics and separate mosaic Focus benchmark](plots/02-score-availability.png)

## 3. Checkpoint tracking and scoring time

[PDF](plots/03-checkpoint-tracking-and-time.pdf) · [Tracking and time input](data/native-metric-summary.csv) ·
[Localization corrections](data/corrected-localization.csv) ·
[Max Sensitivity correction](data/corrected-maxsensitivity.csv) ·
[Metric roster](data/metric-roster.csv)

![Heatmaps of clean rank correlation and recorded scoring time across the seven fixed checkpoints](plots/03-checkpoint-tracking-and-time.png)

## 4. Clean between-explainer distances

[PDF](plots/04-clean-peer-distances.pdf) · [Pooled histogram counts and bins](data/tv-peer-histograms.json) ·
[Pooled means and counts](data/tv-peer-summaries.csv)

![Pooled distributions of the total variation of clean attribution maps between each explainer and its peers](plots/04-clean-peer-distances.png)

Each of the 1,146,600 unordered map pairs contributes to both endpoint
explainers. The histogram data contain pooled bin counts, not individual map
pairs.

## 13. Aggregate mosaic Focus

[PDF](plots/13-mosaic-focus.pdf) · [Aggregate Focus summary](data/focus-summary.csv) ·
[Released Focus coverage](../supporting/data/focus-coverage.csv)

![Focus heatmaps of means for the two mosaic input conditions and the paired change](plots/13-mosaic-focus.png)

## Rebuild and scope

Install [repository requirements](../requirements.txt), then run from the
repository root:

```sh
python supplementary-figures/render.py --output /path/to/supplementary-plots
```

This reconstructs the same four original aggregate plot designs as PDF and
300-dpi PNG. The PDF retains vector text and drawing elements, with the
heatmap rasters embedded at 300 dpi. The copied and subsetted figure inputs are
documented in [source provenance](source-provenance.json). The separate
[supporting analysis](../supporting/README.md) describes which numerical
results can be independently recomputed and which are supplied pooled
summaries.

Former supplement page 1 was a contents page and is replaced by this index.
Pages 5–11 (individual attribution-map galleries) and page 12 (example
photographs, reference regions and individual mosaic case) are intentionally
omitted. This repository does not redistribute upstream images or individual
attribution maps, nor does it distribute those example-case visualizations.
The aggregate Focus and availability evidence is retained above.

See the repository's [data license](../LICENSE-DATA.md) and [code license](../LICENSE).
