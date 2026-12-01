# Reproduction documentation

The study uses a fixed cohort of 50 images, seven classifier checkpoints,
13 explainer configurations, 42 shared measurement draws and 31 criteria.

## Run the analysis

The verified environment is Python 3.14.8 and the pinned dependencies in
`requirements.txt`. A C++17 compiler with OpenMP accelerates the clean
bootstrap. The analysis runs on the CPU without model inference or network
access. From the repository root:

```sh
python -m pip install -r requirements.txt
python reproduce.py --output ../reproduction-results
```

Outputs are written to a separate directory. The runner verifies frozen file
checksums, recalculates clean estimates and bootstrap intervals, checks the
reported pooled numerical results, and renders figures as PDF, SVG and PNG.
Use `--points-only` for a faster preview without the clean tracking
intervals or revised localization bootstrap.

## Evidence and verification scope

| Analysis | Reproduction input and check |
| --- | --- |
| [Clean tracking and cost](clean/) | Measured scalar scores, recorded scoring times and clean TV distances; estimates and pointwise intervals are independently recomputed. |
| [Revised target-class localization](clean-localization/) | Corrected measured clean localization scores; all five final estimates and intervals are independently recomputed. |
| [Clean explainer deduplication](dedup/) | The original clean numerical evidence; the tracking–cost frontier is independently recalculated under both representative choices. |
| [Repeatability and supporting evidence](supporting/) | Clean-repeat means and quantiles are independently recomputed; other reported supporting values are checked from supplied pooled summaries. |
| [Paired results](paired/) | Publication-level numerical summaries support arithmetic and consistency checks, not re-estimation of effects or intervals from individual observations. |
| [Numerical figures](figures/) | Recomputed clean results and the supplied publication-level paired summaries support regeneration of the plotted statistics. |

The reproduction does not repeat original measurement acquisition or
recreate the individual-image illustration. [Design and source provenance](design/)
identifies the fixed cohort, configuration roster, source hashes and original
study-created visible-region annotations. Third-party photographs, upstream
annotations, attribution maps and model weights are not redistributed.
