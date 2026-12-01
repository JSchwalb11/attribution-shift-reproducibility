# Clean-room numerical figure reconstructions

These are regenerated numerical views of Figures 2 and 3 in the current
manuscript, not copies of the submitted artwork. Blue panels use the
fresh clean-room post-hoc statistics; copper panels use published pooled
aggregates preserved in the public release. The copper intervals have not
been re-estimated from individual observations. No source photographs,
attribution maps, per-case paired observations, or model inference are used.

## Regeneration

Use the public repository's root reproduction command to create its analysis
results before running the plotting script:

```sh
python figures/reproduce.py --repository /path/to/public/repository \
  --results /path/to/fresh/results --output /path/to/separate/figures
```

The script writes a PDF, SVG and PNG per figure. It needs Python and matplotlib.
The README previews were rendered from a full reproduction; a separate
notebook (`numerical-views.ipynb`) provides an interactive entry point. For
the root runner's `--points-only` mode Figure 2 omits clean intervals.
All three export formats are deterministic across repeated renders in the
same tested locked environment; font rendering may vary across platforms.
The plot code reads the computed clean interval CSV and supporting bootstrap JSON,
and the supplied paired summary CSVs; it does not read the expected
clean validation CSVs.

## Figure 2: Attribution tracking and scoring cost

Fifty images, 42 seeds, seven fixed checkpoints. (A) The 16 matched clean
criteria use the same 22,050 common blocks. Points are observed mean Spearman
correlations or mean paired scoring costs and bars are pointwise 95% percentile
intervals from 1,000 crossed bootstrap replicates. Diamonds designate the
observed nondominated metrics, entropy and thresholded support. Timing uses a
logarithmic scale, and the released acquisition times are not rerun wall-clock
measurements. (B) For the 30 single-image criteria, boxes, median lines and
whiskers show the supplied percentiles (25th/75th, 50th, and 2.5th/97.5th) of
10,000 crossed bootstrap estimates from the paired clean–FGSM panel; values
are rounded to the precision available in the released summary. Reported pair
counts correspond to eligible blocks; daggers denote criteria using a reviewed
visible-object localization reference. Focus is excluded because it applies
to separate mosaics. No pair-level observations are released or inferred.

## Figure 3: Attribution mass redistributed by explainer

The 13 explainers each contribute 301,350 clean-repeat comparisons (861 seed
pairs per image and fixed checkpoint) and 14,700 paired clean–FGSM
comparisons. Numbers give observed means as percentages. Boxes span the middle
50% of 10,000 crossed bootstrap estimates; lines indicate medians and whiskers
indicate 2.5th and 97.5th percentiles. Clean-repeat means and all five quantiles
come from the fresh clean-room supporting analysis. The paired input means
and quantiles are retained public aggregates, not independently re-estimated.

## Visual quality and interpretation

Both figures use vector marks and fonts, explicit axis scales and interval
definitions, and panel titles that distinguish the comparison types.
Frontier position is encoded by marker shape and label weight, and reference
type by a dagger as well as color. There are no significance stars or
implied multiple-test-adjusted intervals. The plotted quantities match the
Figure 2 and 3 manuscript captions; the actual original spatial-map artwork
in Figure 1 cannot be reconstructed from these data.
