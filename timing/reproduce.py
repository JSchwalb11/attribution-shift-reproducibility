"""Recompute the pooled CPU timing point estimates and paired percentile intervals.

The input is a projection of the measured benchmark's per-draw operation means
after photo-resampled matched-block medians; no timing acquisition occurs here.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ARMS = ("direct_tv", "thresholded_support", "entropy")
FIELDS = ("comparison", "mean_pair_ms", "low_ms", "high_ms")


def summarize(draw_means_ms, draw_counts):
    """Apply shared draw multiplicities, then quantify paired differences."""
    means = np.asarray(draw_means_ms, dtype=np.float64)
    counts = np.asarray(draw_counts)
    if means.ndim != 3 or means.shape[0] != len(ARMS) or counts.shape != means.shape[1:]:
        raise ValueError("Expected three operation means for each resample and anonymous draw")
    if (means.shape[1] < 2 or means.shape[2] < 1 or not np.isfinite(means).all()
            or (means <= 0).any() or counts.dtype.kind not in "iu" or (counts < 0).any()
            or not np.all(counts[0] == 1) or not np.all(counts.sum(axis=1) == means.shape[2])):
        raise ValueError("Invalid durations or draw-bootstrap multiplicities")

    # Re-aggregate each photo resample using its paired, whole-draw selections.
    estimates = np.einsum("ard,rd->ar", means, counts) / counts.sum(axis=1)
    comparisons = list(zip(ARMS, estimates)) + [
        (ARMS[i] + "_minus_direct_tv", estimates[i] - estimates[0]) for i in (1, 2)
    ]
    result = []
    for name, sample in comparisons:
        lo, hi = np.quantile(sample[1:], [0.025, 0.975])
        result.append(dict(comparison=name, mean_pair_ms=float(sample[0]),
                           low_ms=float(lo), high_ms=float(hi)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory outside the repository")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(HERE.parent) or (output.exists() and any(output.iterdir())):
        parser.error("Choose an empty output directory outside the repository")

    projection = HERE / "data/pooled-draw-means.npz"
    provenance = json.loads((HERE / "data/provenance.json").read_text())
    if hashlib.sha256(projection.read_bytes()).hexdigest() != provenance["projection_sha256"]:
        raise ValueError("Timing projection checksum mismatch")
    with np.load(projection, allow_pickle=False) as data:
        if set(data.files) != {"draw_means_ms", "draw_counts"}:
            raise ValueError("Unexpected timing projection contents")
        means, counts = data["draw_means_ms"], data["draw_counts"]
    if means.shape != (3, 1001, 42) or counts.shape != (1001, 42):
        raise ValueError("Unexpected benchmark design")
    result = summarize(means, counts)
    with (HERE.parent / "supporting/data/timing-pooled-summary.csv").open(newline="") as f:
        expected = list(csv.DictReader(f))
    if [r["comparison"] for r in result] != [r["comparison"] for r in expected]:
        raise ValueError("Unexpected published benchmark comparisons")
    actual_values = np.asarray([[r[k] for k in FIELDS[1:]] for r in result])
    expected_values = np.asarray([[float(r[k]) for k in FIELDS[1:]] for r in expected])
    np.testing.assert_allclose(actual_values, expected_values, rtol=0, atol=1e-12)

    output.mkdir(parents=True, exist_ok=True)
    with (output / "timing-summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(result)
    report = {
        "result": "pass", "operation_arms": 3, "draws": 42, "bootstrap_replicates": 1000,
        "max_absolute_difference_ms": float(np.max(np.abs(actual_values - expected_values))),
        "scope": "Pooled draw aggregation, point estimates, paired contrasts and percentile intervals from provided photo-resample draw means; timing acquisition and within-draw medians not repeated.",
    }
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
