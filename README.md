# Attribution-shift study: numerical evidence and analysis

**Manuscript:** *Which metrics track attribution shift, and at what cost?*

This repository contains numerical evidence and analysis accompanying the manuscript. It separates reproducible clean-image analysis from publication-level aggregate evidence for the other reported comparisons. It is not a distribution of the original I² research workstation or a rerun of model inference.

## What is included

- `design/` — the fixed image, checkpoint and measurement-draw rosters, method–metric contracts, the registered experiment's source identity, and the 30 original study-created visible-object reference regions. The image roster contains identifiers and checksums, not image data.
- `clean/` — measured numerical clean comparison evidence and independently executable statistical analysis. The compact endpoint representation preserves the original score, timing and missingness information rather than repeating the same values for every pair.
- `paired/` — paper-level pooled numerical aggregates for reported paired analyses, with arithmetic checks and a scope statement.
- `supporting/` — paper-level availability, localization, Focus, timing and repeatability summaries, with arithmetic checks.
- `figures/` — reproducible vector visualizations of the clean results and selected pooled publication summaries.

## Running the checks

Install the dependencies in `requirements.txt` using Python 3.14.8 (the verified environment). Compatible versions on Python 3.10 or later may also work but have not been verified. A C++17 compiler with OpenMP can accelerate the clean bootstrap; see the clean analysis documentation. The analysis does not use a GPU or make network requests.

```text
python -m pip install -r requirements.txt
```

From the release directory, run:

```text
python reproduce.py --output /path/to/results
```

For a quicker clean-analysis check without rebuilding bootstrap draws:

```text
python reproduce.py --output /path/to/quick-results --points-only
```

The root runner calls each independent analysis section and generates the vector visualizations. Read that section's README for its input definitions, assertions and interpretation. Outputs are generated outside the input data; do not overwrite the frozen evidence.

## Scope and limits

The detailed clean evidence supports direct recomputation of the clean inter-explainer results. Other comparisons are represented here by the published pooled aggregate statistics; the corresponding checks verify arithmetic and data consistency, not independent estimation of every effect or interval from individual observations. The source experiment's full individual records and intermediate artifacts are not contained in this release.

The underlying photographs are third-party ImageNet material. Their identifiers and relevant source hashes are recorded for provenance. The release includes a clearly separated subset of original study-created bounding regions; no upstream annotation geometry, original or transformed image pixels, reference masks, native attribution arrays, model weights or acquisition/replay software are redistributed. The I² engine's frozen source identity is recorded in `design/provenance.json`. The broader I² software is maintained separately and is not released by this archive.

This distinction between computation from recorded observations and rerunning experimental acquisition should be retained in any availability statement.

## Version and rights

Version: 1.0.0 candidate. The GitHub repository is public, but the Zenodo DOI will only be minted when the approved release is archived. Cite the archived version once the DOI is available.

Original numerical research data are licensed under [CC BY 4.0](LICENSE-DATA.md); the author-owned analysis code is licensed under the [MIT License](LICENSE). These licenses do not grant redistribution rights for third-party source photographs, annotations, model weights, or other upstream material not owned by the authors. See each section's README for the limits of the evidence supplied.
