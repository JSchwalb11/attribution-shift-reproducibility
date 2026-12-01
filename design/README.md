# Study provenance

The roster describes the final 50-image, 42-draw registered study.

See [measurement versions](measurement-versions.md) for verified differences
between the original timed acquisition and final corrected score ledger.

| File | Purpose |
|---|---|
| `photo-roster.csv` | Stable historical image identifier, class, historical split label, and archived JPEG/input checksums. The internal file-location column is omitted. |
| `source-provenance.csv` | Source ImageNet filename, original ImageNet split, synset and source/local JPEG checksum crosswalk. The original ImageNet split is distinct from any within-study held-out calibration designation. |
| `checkpoints.csv` | The seven named checkpoint identifiers and recorded SHA-256 values; no weights are bundled. |
| `measurement-draws.csv` | The 42 registered measurement-draw identifiers and seeds. These are not an image-selection sampling seed. |
| `metric-contracts.csv` | The 403 registered explainer–criterion contracts, with pre-case structural eligibility. |
| `provenance.json` | Frozen registered design and measurement-engine source signatures, and counts accounted for by the acquisition receipt. |
| `annotations/` | Thirty original study-created visible-region geometry records and coordinate/provenance documentation; distinct from third-party upstream annotations and the complete reference catalog. |

The 50-image cohort contains five images from each of the ten classes represented in Imagenette. Source identities trace 48 to ImageNet training and two to validation. The exact original selection method is not documented; the roster is a fixed class-balanced cohort rather than a claim of random sampling or independent classifier-validation performance.

The clean measurement input was obtained by RGB decoding, conversion to floating-point intensities and direct antialiased bilinear resizing to the common 224 × 224 grid. The checkpoint applies its prescribed channel-wise input normalization internally. The release does not reproduce these images or run model inference.

The private original-source evidence is retained by the authors. All file paths in this release are relative; provenance hashes identify the original records, not an instruction to retrieve or recreate them.
