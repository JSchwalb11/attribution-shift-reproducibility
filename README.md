# Which metrics track attribution shift, and at what cost?

Numerical evidence, analysis code, and reproducible figures for the study of attribution-metric tracking and scoring cost.

## Reproduce the results

```sh
python -m pip install -r requirements.txt
python reproduce.py --output ../reproduction-results
```

The analysis runs on a CPU and exports the results and figures. See the [reproduction documentation](REPRODUCTION.md) for the tested environment, data inputs, and verification scope.

## Results

[![Figure 2: attribution tracking and scoring cost](figures/previews/figure-2-numerical-reconstruction.png)](figures/previews/figure-2-numerical-reconstruction.pdf)

**Figure 2.** Tracking and scoring cost across evaluation metrics. Entropy and thresholded support define the observed clean tracking–cost frontier.

[![Figure 3: attribution mass redistribution by explainer](figures/previews/figure-3-numerical-reconstruction.png)](figures/previews/figure-3-numerical-reconstruction.pdf)

**Figure 3.** Attribution mass redistribution across explainers. [Figure code and captions](figures/README.md).

## Citation and license

See [citation metadata](CITATION.cff). Data: [CC BY 4.0](LICENSE-DATA.md). Code: [MIT](LICENSE).
