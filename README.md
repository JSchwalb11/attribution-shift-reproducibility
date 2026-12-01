# Which metrics track attribution shift, and at what cost?

Numerical evidence, analysis code, and reproducible figures for the study of attribution-metric tracking and scoring cost.

## Reproduce the results

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --output ../reproduction-results
```

The analysis runs on a CPU and exports the results and figures. See the [reproduction documentation](REPRODUCTION.md) for Windows setup, the tested environment, and the data and analyses.

![Successful v1.0.0 reproduction terminal output](figures/previews/reproduction-success.png)

*Successful v1.0.0 run (selected output).*

## Results

Both figures use the manuscript's original plotting code.

[![Figure 2: attribution tracking and scoring cost](figures/previews/figure-2-numerical-reconstruction.png)](figures/previews/figure-2-numerical-reconstruction.pdf)

**Figure 2.** Tracking and scoring cost across evaluation metrics. Entropy and thresholded support define the observed clean tracking–cost frontier.

[![Figure 3: attribution mass redistribution by explainer](figures/previews/figure-3-numerical-reconstruction.png)](figures/previews/figure-3-numerical-reconstruction.pdf)

**Figure 3.** Attribution mass redistribution across explainers. [Figure code and captions](figures/README.md).

[Supplementary attribution strip gallery](supplementary-figures/README.md) shows the paired attribution maps for all seven checkpoints. [Aggregate supporting figures](supporting/aggregate-figures/README.md) are indexed separately.

Version 1.0.4 aligns Figure 2's Focus pointer with Appendix B and clarifies
that the marks at zero in Figure 3 denote zero clean-repeat total variation,
not raw-map identity. The numerical results are unchanged. The seven
supplementary strips show the attribution heatmaps without input photographs.

## Citation and license

See [citation metadata](CITATION.cff). Data: [CC BY 4.0](LICENSE-DATA.md). Code: [MIT](LICENSE).
