"""Recompute revised clean target-class localization tracking from saved scalars."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


HERE = Path(__file__).resolve().parent
DATA_FILE = "clean-target-class-scores.npz"
METRICS = ["AUC", "PointingGame", "RelevanceMassAccuracy", "RelevanceRankAccuracy", "TopKIntersection"]
N_BOOT = 1000
BOOT_SEED = 20261122
SCORE_ROUNDOFF_TOLERANCE = 1e-15


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def public_axes(repo):
    source = Path(repo) / "clean"
    manifest = pd.read_csv(source / "manifest.csv").sort_values(["draw", "model"]).reset_index(drop=True)
    photos = pd.read_csv(source / "photos.csv")
    pair_table = pd.read_csv(source / "method-pairs.csv")
    methods = [pair_table.method_a.iloc[0], *pair_table.loc[
        pair_table.method_a.eq(pair_table.method_a.iloc[0]), "method_b"].tolist()]
    pairs = [(methods.index(a), methods.index(b)) for a, b in
             pair_table[["method_a", "method_b"]].itertuples(index=False, name=None)]
    if len(manifest) != 294 or manifest.duplicated(["draw", "model"]).any() or not manifest.groupby("draw").size().eq(7).all():
        raise ValueError("Unexpected checkpoint/draw roster")
    if photos.image.nunique() != 50 or len(photos) != 50 or not photos.groupby("class_name").size().eq(5).all():
        raise ValueError("Unexpected class-balanced photo roster")
    if len(set(methods)) != 13 or len(set(pairs)) != 78 or not all(a < b for a, b in pairs):
        raise ValueError("Unexpected unordered explainer-pair roster")
    return manifest, photos, methods, np.asarray(pairs, dtype=int)


def reference_coverage(manifest, photos, measured):
    """Count distinct image/checkpoint references, not repeated score cells."""
    if (measured.ndim != 4 or measured.dtype != bool
            or measured.shape[0] != len(manifest) or measured.shape[2] != len(photos)
            or not all(measured.shape)):
        raise ValueError("Unexpected reference coverage array")
    # Target annotation availability is a property of the image/checkpoint.
    # Verify the assumption instead of treating an arbitrary endpoint as its proxy.
    mask = measured[:, 0, :, 0]
    if not np.array_equal(measured, np.broadcast_to(
            mask[:, None, :, None], measured.shape)):
        raise ValueError("Target-reference availability differs by explainer or metric")
    checkpoints = manifest.groupby("model", sort=True).indices
    checkpoint_names = []
    checkpoint_masks = []
    for checkpoint, indices in checkpoints.items():
        rows = mask[indices]
        if not (rows == rows[0]).all():
            raise ValueError("Target-reference availability differs across draws")
        checkpoint_names.append(checkpoint)
        checkpoint_masks.append(rows[0])
    available = np.stack(checkpoint_masks)

    def summarize(group):
        covered, total = int(group.sum()), int(group.size)
        return {"available_references": covered, "scheduled_references": total,
                "unavailable_references": total - covered,
                "coverage_fraction": covered / total}

    by_class = pd.DataFrame([
        {"class_name": name, **summarize(available[:, indices])}
        for name, indices in photos.groupby("class_name", sort=True).indices.items()
    ])
    by_checkpoint = pd.DataFrame([
        {"checkpoint": name, **summarize(row)}
        for name, row in zip(checkpoint_names, available)
    ])
    return by_class, by_checkpoint, summarize(available)


def projection_retention(old_raw, old_measured, new_raw, new_measured):
    """Verify that the revised scores add previously unavailable observations."""
    if not (old_raw.shape == old_measured.shape == new_raw.shape == new_measured.shape):
        raise ValueError("Inconsistent score projection shapes")
    if (old_measured & ~new_measured).any():
        raise ValueError("A previously measured localization value was removed")
    if not (np.isfinite(old_raw[old_measured]).all()
            and np.isfinite(new_raw[new_measured]).all()):
        raise ValueError("Non-finite measured localization score")
    max_difference = float(np.abs(old_raw[old_measured] -
                                  new_raw[old_measured]).max(initial=0.))
    if max_difference > SCORE_ROUNDOFF_TOLERANCE:
        raise ValueError("A previously measured localization value was changed")
    return {"retained_measured_rows": int(old_measured.sum()),
            "newly_recovered_rows": int((new_measured & ~old_measured).sum()),
            "max_abs_score_difference": max_difference}


def load_observations(repo, data):
    manifest, photos, methods, pairs = public_axes(repo)
    provenance = json.loads((data / "source-provenance.json").read_text())
    if digest(data / DATA_FILE) != provenance["projection_sha256"]:
        raise ValueError("Localization scalar projection checksum mismatch")
    if digest(repo / "clean" / "manifest.csv") != provenance["public_clean_roster_sha256"]:
        raise ValueError("Unexpected public clean manifest")
    with np.load(data / DATA_FILE, allow_pickle=False) as a:
        if set(a.files) != {"raw", "measured", "draw", "seed", "checkpoint", "method", "image", "metric"}:
            raise ValueError("Unexpected scalar evidence entries")
        raw, measured = a["raw"], a["measured"]
        for k, reference in (("draw", manifest.draw), ("seed", manifest.seed),
                             ("checkpoint", manifest.model), ("method", methods),
                             ("image", photos.image), ("metric", METRICS)):
            np.testing.assert_array_equal(a[k], reference)
    if raw.shape != (294, 13, 50, 5) or measured.shape != raw.shape or raw.dtype != np.float64 or measured.dtype != bool:
        raise ValueError("Unexpected scalar evidence shape or dtype")
    np.testing.assert_array_equal(measured, np.isfinite(raw))
    np.testing.assert_array_equal(measured.sum(axis=(0, 1, 2)), [164892] * 5)
    if not ((raw[measured] >= 0) & (raw[measured] <= 1 + 1e-12)).all():
        raise ValueError("Localization scores outside their native [0,1] range")
    roster = pd.read_csv(repo / "clean" / "metric-roster.csv")
    metric_indices = [roster.metric.tolist().index(k) for k in METRICS]
    retained = {"retained_measured_rows": 0, "newly_recovered_rows": 0,
                "max_abs_score_difference": 0.}
    tv = []
    for k, row in enumerate(manifest.itertuples()):
        p = (repo / "clean" / row.file).resolve()
        if not p.is_relative_to(repo / "clean") or digest(p) != row.compact_sha256:
            raise ValueError("Public clean observed-TV shard failed checksum")
        with np.load(p, allow_pickle=False) as a:
            tv.append(a["tv"])
            stats = projection_retention(a["raw"][:, :, metric_indices],
                                         a["status"][:, :, metric_indices] == "measured",
                                         raw[k], measured[k])
            for c in ("retained_measured_rows", "newly_recovered_rows"):
                retained[c] += stats[c]
            retained["max_abs_score_difference"] = max(
                retained["max_abs_score_difference"], stats["max_abs_score_difference"])
    tv = np.stack(tv)
    if tv.shape != (294,78,50) or not np.isfinite(tv).all() or not ((tv >= 0) & (tv <= 1 + 1e-10)).all():
        raise ValueError("Unexpected clean observed TV")
    if (retained["retained_measured_rows"] != provenance["original_measured_rows_retained"]
            or retained["newly_recovered_rows"] != provenance["newly_recovered_rows"]):
        raise ValueError("Score-version projection counts differ")
    coverage = reference_coverage(manifest, photos, measured)
    if (coverage[2]["available_references"], coverage[2]["scheduled_references"]) != (302, 350):
        raise ValueError("Unexpected image/checkpoint reference coverage")
    return manifest, photos, pairs, raw, tv, coverage, retained


def rank_rho(x, y, valid):
    """Spearman correlation with average ties, omitting masked photos."""
    def centered(z):
        r = np.where(valid, rankdata(np.where(valid, z, np.inf), axis=-1), 0.)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(valid, r - r.sum(-1, keepdims=True) / valid.sum(-1, keepdims=True), 0.)
    a, b = centered(x), centered(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a*b).sum(-1) / np.sqrt((a*a).sum(-1)*(b*b).sum(-1))


def resamples(photos, n_draws):
    rng = np.random.default_rng(BOOT_SEED)
    photo_ix = np.concatenate([rng.choice(g.index.to_numpy(), size=(N_BOOT, len(g)), replace=True)
                               for _, g in photos.groupby("class_name", sort=True)], axis=1)
    weights = np.stack([(photo_ix == i).sum(1) for i in range(len(photos))], axis=1)
    sample_draw = rng.integers(0, n_draws, size=(N_BOOT, n_draws))
    return (np.concatenate([np.ones((1, len(photos)), dtype=int), weights], axis=0),
            np.concatenate([np.arange(n_draws)[None, :], sample_draw], axis=0))


def clean_cpu_stats(repo, build, workers, numpy_only):
    """Use the public, tested CPU weighted rank kernel, not acquisition code."""
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("public_clean_stats", repo / "clean" / "reproduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.weighted_stats if numpy_only else mod.make_accelerated_stats(build, workers)


def aggregate_rho(shard_id, eligible_n, rho, draw_ix, n_draws, n_models):
    total = np.zeros((len(eligible_n), N_BOOT+1), dtype=np.float64)
    finite_n = np.zeros_like(total, dtype=np.int32)
    for k in range(len(eligible_n)):
        use = rho[shard_id == k]
        total[k] = np.nansum(use, axis=0, dtype=np.float64)
        finite_n[k] = np.isfinite(use).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = total / finite_n
    # The verified public manifest is sorted draw then checkpoint.
    mean = mean.reshape(n_draws, n_models, N_BOOT+1).transpose(1, 0, 2)
    retained = finite_n.reshape(n_draws, n_models, N_BOOT+1).transpose(1, 0, 2)
    observed = np.broadcast_to(eligible_n.reshape(n_draws, n_models).T[:, :, None], retained.shape)
    ix = draw_ix.T[None, :, :]
    rr = np.take_along_axis(mean, ix, axis=1)
    support = np.take_along_axis(retained, ix, axis=1)
    scheduled = np.take_along_axis(observed, ix, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pooled = np.nansum(rr, axis=(0,1))/np.isfinite(rr).sum((0,1))
        retention = support.sum((0,1))/scheduled.sum((0,1))
    accepted = (retention[1:] >= .95) & np.isfinite(pooled[1:])
    n_valid = int(accepted.sum())
    ci = np.quantile(pooled[1:][accepted], [.025, .975]) if n_valid >= 950 else [np.nan, np.nan]
    return float(pooled[0]), n_valid, ci


def calculate(repo, data, workers, numpy_only):
    manifest, photos, pairs, raw, tv, coverage, retained = load_observations(repo, data)
    n_draws, n_models = manifest.draw.nunique(), manifest.model.nunique()
    weights, draw_ix = resamples(photos, n_draws)
    results = []
    with tempfile.TemporaryDirectory(prefix="clean-target-localization-") as tmp:
        stats = clean_cpu_stats(repo, Path(tmp), workers, numpy_only)
        for j, metric in enumerate(METRICS):
            a, b = pairs.T
            native = raw[:, :, :, j]
            x = np.abs(native[:, a, :] - native[:, b, :])
            valid = np.isfinite(x) & np.isfinite(tv)
            n = valid.sum(-1)
            rho = rank_rho(x, tv, valid)
            eligible = np.isfinite(rho) & (n >= 20)
            if not eligible.any():
                raise ValueError(f"No eligible clean target-class blocks for {metric}")
            shard_id, _ = np.where(eligible)
            rho0 = np.where(eligible, rho, np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                mean = np.nanmean(np.nansum(rho0, axis=1)/eligible.sum(axis=1))
            # The public CPU kernel also returns a weighted median cost. It is
            # unnecessary here; a constant, synthetic vector is discarded.
            xx, yy, vv = x[eligible], tv[eligible], valid[eligible]
            rr, unused = stats(xx, yy, np.ones_like(xx), vv, weights)
            del unused
            np.testing.assert_allclose(rr[:, 0], rho[eligible], rtol=0, atol=2e-6)
            original, n_valid, ci = aggregate_rho(shard_id, eligible.sum(1), rr, draw_ix, n_draws, n_models)
            np.testing.assert_allclose(original, mean, rtol=0, atol=2e-6)
            results.append({"metric": metric, "eligible_pair_blocks": int(eligible.sum()),
                            "scheduled_pair_blocks": int(eligible.size),
                            "min_contributing_photos": int(n[eligible].min()),
                            "max_contributing_photos": int(n[eligible].max()),
                            "mean_spearman_rho": original, "ci95_low": float(ci[0]),
                            "ci95_high": float(ci[1]), "valid_bootstrap": n_valid})
            del rr
            print(f"Recomputed {metric}", flush=True)
    return pd.DataFrame(results), coverage, retained


def verify(result, data):
    expected = pd.read_csv(data / "expected.csv")
    both = result.merge(expected, on="metric", suffixes=("_actual", "_archived"), validate="one_to_one")
    if len(both) != len(result) or len(both) != 5:
        raise ValueError("Unexpected reference metric roster")
    cols = ["eligible_pair_blocks", "scheduled_pair_blocks", "min_contributing_photos",
            "max_contributing_photos", "valid_bootstrap"]
    for c in cols:
        np.testing.assert_array_equal(both[c+"_actual"], both[c+"_archived"])
    numeric = ["mean_spearman_rho", "ci95_low", "ci95_high"]
    for c in numeric:
        np.testing.assert_allclose(both[c+"_actual"], both[c+"_archived"], atol=2e-6, rtol=0)
    return {c: float(np.max(np.abs(both[c+"_actual"] - both[c+"_archived"]))) for c in numeric}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True, help="Fresh clone of the public numerical repository")
    p.add_argument("--output", type=Path, required=True, help="Empty, separate output directory")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--numpy-only", action="store_true", help="Disable the optional public C++ CPU kernel")
    args = p.parse_args()
    repo, out = args.repo.resolve(), args.output.resolve()
    if out.is_relative_to(HERE) or out.is_relative_to(repo) or args.workers < 1:
        p.error("Use a separate output folder and at least one worker")
    if out.exists() and any(out.iterdir()):
        p.error("Output folder must be empty")
    result, (class_coverage, checkpoint_coverage, pooled_coverage), retained = calculate(
        repo, HERE, args.workers, args.numpy_only)
    discrepancy = verify(result, HERE)
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "revised-clean-localization.csv", index=False)
    class_coverage.to_csv(out / "coverage-by-class.csv", index=False)
    checkpoint_coverage.to_csv(out / "coverage-by-checkpoint.csv", index=False)
    report = {"scope": "Revised clean target-class scalar localization only",
              "metrics": 5, "bootstrap_attempts": N_BOOT, "bootstrap_seed": BOOT_SEED,
              "absolute_tolerance": 2e-6, "max_abs_discrepancy": discrepancy,
              "reference_coverage": pooled_coverage, "original_score_projection": retained}
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(result.to_string(index=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
