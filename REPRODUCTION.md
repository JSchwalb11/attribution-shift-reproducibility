# Reproduction documentation

The study uses a fixed cohort of 50 images, seven classifier checkpoints,
13 explainer configurations, 42 shared measurement draws and 31 criteria.

## Run the analysis

The verified environment is Linux x86-64, Python 3.14.8, and the pinned
dependencies in `requirements.txt`. A fresh virtual environment installed
the complete dependency set from public wheels and passed `pip check`.
For that exact environment, use [`requirements-lock.txt`](requirements-lock.txt)
instead. The top-level pins require Python 3.11 or newer;
3.14.8 is the tested version. A C++17 compiler with OpenMP accelerates the
clean bootstrap; a NumPy fallback is available. Allow about 5 GB of RAM for
the full run. The analysis itself runs on the CPU without model inference
or network access.

From the repository root, on Linux or macOS:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --output ../reproduction-results
```

For Windows PowerShell, use the virtual environment directly (no activation
or system-wide package installation):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe reproduce.py --output ../reproduction-results
```

The repository fixes line endings for checksum verification on Git
checkouts. Native execution on every operating system is not claimed.

Outputs are written to a separate directory. The runner verifies frozen file
checksums, recalculates clean estimates and bootstrap intervals, checks the
reported pooled numerical results, and renders figures as PDF, SVG and PNG.
Use `--points-only` for a faster preview without clean tracking intervals,
the revised localization bootstrap, or the frontier sensitivity analyses.
This mode renders Figure 3; the full run is required for Figure 2 with its
clean bootstrap intervals.

## Evidence and verification scope

| Analysis | Reproduction input and check |
| --- | --- |
| [Clean tracking and cost](clean/) | Figure 2A; measured scalar scores, recorded scoring times and clean TV distances; estimates and pointwise intervals are independently recomputed. |
| [Revised target-class localization](clean-localization/) | Clean column of Table B.2; corrected measured clean localization scores, with all five final estimates and intervals independently recomputed. Coverage by class and checkpoint defines the available-reference population. |
| [Clean explainer deduplication](dedup/) | The original clean numerical evidence; the tracking–cost frontier is independently recalculated under both representative choices. |
| [Clean frontier sensitivity](sensitivity/) | Both leave-one-class-out and joint bootstrap frontier membership are recomputed. They support the pooled frontier and quantify checkpoint-specific uncertainty. |
| [Dedicated CPU timing](timing/) | Pooled operation means, paired contrasts and percentile intervals are recomputed from the supplied photo-resample draw means and draw multiplicities. The within-draw medians and wall-clock measurements are not rerun. |
| [Repeatability and supporting evidence](supporting/) | Clean portion of Figure 3: means and quantiles are independently recomputed. Table B.1 availability, Focus, and other supporting values are checked from supplied pooled summaries; visible-object means and changes are recalculated from supplied counts and sums. |
| [Paired results](paired/) | Figure 2B, paired portion of Figure 3, paired localization tracking, and held-out review statistics: publication-level numerical summaries support arithmetic and consistency checks, not re-estimation of effects or intervals from individual observations. |
| [Manuscript figures](figures/) | The manuscript's plotting scripts render Figures 2 and 3 from recomputed clean results and supplied full-precision pooled figure statistics. |

The [measurement-version record](design/measurement-versions.md) distinguishes
the original scoring-cost analysis from the later score-only corrections
reflected in the final availability and localization summaries.

The reproduction does not repeat original measurement acquisition. The
[attribution strip gallery](supplementary-figures/README.md) contains static
publication illustrations, not inputs to the reproduction.
[Design and source provenance](design/) identifies the fixed cohort,
configuration roster, source hashes and original study-created visible-region
annotations. The gallery displays input photographs only within the publication
illustrations; standalone source photographs, upstream annotations, original
attribution arrays and model weights are not redistributed.
