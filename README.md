# Which metrics track attribution shift, and at what cost?

Numerical evidence, statistical reproduction and figures accompanying the study of attribution-metric tracking and scoring cost across 50 images, seven fixed classifier checkpoints, 13 explainers and 42 shared draws.

## Reproduce the results

Python 3.14.8 and the pinned dependencies were verified. A C++17 compiler with OpenMP accelerates the clean bootstrap; the analysis runs on a CPU, without model inference or network access.

```sh
python -m pip install -r requirements.txt
python reproduce.py --output ../reproduction-results
```

The command verifies file checksums, recomputes the clean statistics, tests the reported aggregates, and exports the figures as PDF, SVG and PNG. Use `--points-only` for a faster preview without the clean tracking intervals or revised localization bootstrap.

## Results

[![Figure 2: clean metric tracking and scoring cost, with archived paired comparison quantiles](figures/previews/figure-2-numerical-reconstruction.png)](figures/previews/figure-2-numerical-reconstruction.pdf)

**Figure 2.** Entropy and thresholded support define the observed clean tracking–cost frontier. Clean estimates and intervals are recomputed from measured scores; the paired panel visualizes archived publication aggregates.

[![Figure 3: attribution mass redistribution by explainer, comparing recomputed clean repeatability and archived paired results](figures/previews/figure-3-numerical-reconstruction.png)](figures/previews/figure-3-numerical-reconstruction.pdf)

**Figure 3.** Clean-repeat estimates and bootstrap quantiles are recomputed from numerical evidence; paired values are archived aggregates. [Figure source and captions](figures/README.md).

## Evidence and scope

| Independently recomputed | Archived and checked |
| --- | --- |
| [Clean tracking and cost](clean/), [revised target-class localization](clean-localization/), [clean explainer-deduplication sensitivity](dedup/), and [clean repeatability](supporting/) | [Paired](paired/) and remaining [supporting](supporting/) publication summaries; arithmetic and consistency checks, not re-estimation from individual runs |

[Design and source provenance](design/) identifies the fixed cohort, configuration roster, source checksums and original study-created visible-region annotations. Third-party photos, upstream annotations, attribution maps and model weights are not redistributed. The numerical reconstruction does not recreate the individual-image illustration or repeat the original measurement acquisition.

## Citation and license

See [citation metadata](CITATION.cff). Original numerical data and descriptive annotations: [CC BY 4.0](LICENSE-DATA.md). Original analysis code: [MIT](LICENSE).
