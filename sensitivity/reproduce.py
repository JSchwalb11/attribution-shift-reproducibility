"""Recompute the clean-only class-omission and bootstrap frontier diagnostics."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd


EXPECTED_FRONTIER = {"Complexity", "EffectiveComplexity"}
BOOTSTRAP_CHUNK = 128


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def pareto_membership(rho, cost):
    """Maximize correlation and minimize cost; axis 0 is the metric roster."""
    rho, cost = np.asarray(rho), np.asarray(cost)
    require(rho.shape == cost.shape, "Correlation and cost shapes differ")
    finite = np.isfinite(rho) & np.isfinite(cost)
    result = np.zeros_like(finite)
    for j in range(len(rho)):
        dominates = finite & (rho >= rho[j]) & (cost <= cost[j]) & (
            (rho > rho[j]) | (cost < cost[j]))
        result[j] = finite[j] & ~dominates.any(axis=0)
    return result


def accepted_draws(retained_fraction, rho, cost):
    """Accept a draw only when shared support and every metric are defined."""
    fraction, rho, cost = map(np.asarray, (retained_fraction, rho, cost))
    require(rho.shape == cost.shape and fraction.shape == rho.shape[1:],
            "Bootstrap retention and metric shapes differ")
    return (fraction >= 0.95) & (np.isfinite(rho) & np.isfinite(cost)).all(axis=0)


def load_clean_module(root):
    spec = importlib.util.spec_from_file_location("clean_statistics", root / "reproduce.py")
    require(spec is not None and spec.loader is not None, "Missing clean reproducer")
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def matched_panel(clean, delta, tv):
    """Re-select eligible structural metrics and their shared photo support."""
    valid = np.isfinite(delta) & np.isfinite(tv[:, :, None, :])
    available = ((valid.sum(-1) >= clean.MIN_PHOTOS) & clean.ranged(delta, valid)
                 & clean.ranged(tv[:, :, None, :], valid))
    panel = available.mean((0, 1)) >= clean.MIN_COVERAGE
    require(panel.any(), "No metrics pass the clean coverage threshold")
    common = valid[:, :, panel].all(2)
    joint = ((common.sum(-1) >= clean.MIN_PHOTOS) & clean.ranged(tv, common)
             & clean.ranged(delta[:, :, panel], common[:, :, None, :]).all(-1))
    return panel, common, joint


def class_omission(clean, manifest, photos, names, delta, tv, times):
    models = manifest.model.to_numpy()
    groups = ["all"] + sorted(set(models))
    full_panel = None
    result = []
    for omit in [None] + sorted(photos.class_name.unique()):
        keep = (photos.class_name != omit).to_numpy() if omit is not None else np.ones(len(photos), bool)
        d, t, distance = delta[..., keep], times[..., keep], tv[..., keep]
        panel, common, joint = matched_panel(clean, d, distance)
        selected_names = [name for name, selected in zip(names, panel) if selected]
        if omit is None:
            full_panel = selected_names
        require(selected_names == full_panel, f"Matched criterion roster changed after omitting {omit}")
        rows = []
        for j, name in zip(np.flatnonzero(panel), selected_names):
            rho, cost = (np.full(joint.shape, np.nan) for _ in range(2))
            rho[joint] = clean.spearman_rows(d[:, :, j][joint], distance[joint], common[joint])
            cost[joint] = np.nanmedian(np.where(common[joint], t[:, :, j][joint], np.nan), axis=-1)
            for model in groups:
                subset = np.ones(len(models), bool) if model == "all" else models == model
                r, c = rho[subset], cost[subset]
                counts = np.isfinite(r).sum(axis=1)
                have = counts > 0
                require(have.any(), f"No eligible blocks for {model} after omitting {omit}")
                rows.append(dict(omitted_class=omit if omit is not None else "none", model=model,
                                 metric=name, n_photos=int(keep.sum()), n_pair_blocks=int(counts.sum()),
                                 mean_rho=float(np.mean(np.nansum(r[have], 1) / counts[have])),
                                 mean_pair_ms=float(np.mean(np.nansum(c[have], 1) / counts[have]))))
        frame = pd.DataFrame(rows)
        frame["nondominated"] = False
        for _, group in frame.groupby("model"):
            frame.loc[group.index, "nondominated"] = pareto_membership(group.mean_rho, group.mean_pair_ms)
        result.append(frame)
        print(f"Class omission: {omit if omit is not None else 'none'} ({len(selected_names)} metrics)",
              flush=True)
    return pd.concat(result, ignore_index=True), full_panel


def bootstrap_frontier(clean, manifest, photos, names, delta, tv, times, stats):
    """Cross resample images within class and shared draws on fixed matched support."""
    nboot = clean.N_BOOT
    panel, common, joint = matched_panel(clean, delta, tv)
    selected_names = [name for name, selected in zip(names, panel) if selected]
    # Use exactly the original clean bootstrap's seed and draw ordering.
    rng = np.random.default_rng(clean.BOOT_SEED)
    photo_ix = np.concatenate([rng.choice(group.index.to_numpy(), size=(nboot, len(group)), replace=True)
                               for _, group in photos.groupby("class_name", sort=True)], axis=1)
    weights = np.stack([(photo_ix == i).sum(1) for i in range(len(photos))], axis=1)
    weights = np.concatenate([np.ones((1, len(photos)), dtype=int), weights], axis=0)
    draws = manifest.draw.drop_duplicates().tolist()
    models = sorted(manifest.model.unique())
    groups = ["all"] + models
    sample_draw = rng.integers(0, len(draws), size=(nboot, len(draws)))
    sample_draw = np.concatenate([np.arange(len(draws))[None, :], sample_draw], axis=0)
    shard_id, _ = np.where(joint)
    blocks = [np.flatnonzero(shard_id == i) for i in range(len(manifest))]
    positions = [(models.index(row.model), draws.index(row.draw)) for row in manifest.itertuples()]
    observed_n = np.zeros((len(models), len(draws)), int)
    for pos, block in zip(positions, blocks):
        observed_n[pos] = len(block)

    x_t = [(delta[:, :, j][joint], times[:, :, j][joint]) for j in np.flatnonzero(panel)]
    distance, mask = tv[joint], common[joint]
    shape = (len(groups), len(selected_names), nboot + 1)
    estimates_rho, estimates_ms = np.full(shape, np.nan), np.full(shape, np.nan)
    retention = np.full((len(groups), nboot + 1), np.nan)

    # Keep only a chunk of block-level bootstrap results in RAM at a time.
    for lo in range(0, nboot + 1, BOOTSTRAP_CHUNK):
        hi = min(lo + BOOTSTRAP_CHUNK, nboot + 1)
        sample = weights[lo:hi]
        boot_ix = sample_draw[lo:hi].T[None, :, :]
        statslist = [stats(x, distance, t, mask, sample) for x, t in x_t]
        common_defined = np.logical_and.reduce([np.isfinite(r) for r, _ in statslist])
        finite_n = np.zeros((*observed_n.shape, hi - lo), int)
        for pos, block in zip(positions, blocks):
            finite_n[pos] = common_defined[block].sum(axis=0)

        def sampled(array, chosen):
            return np.take_along_axis(array[chosen], boot_ix, axis=1)

        choices = [np.arange(len(models))] + [[i] for i in range(len(models))]
        for i, chosen in enumerate(choices):
            numerator = sampled(finite_n, chosen).sum(axis=(0, 1))
            denominator = sampled(np.broadcast_to(observed_n[:, :, None], finite_n.shape), chosen).sum(axis=(0, 1))
            with np.errstate(divide="ignore", invalid="ignore"):
                retention[i, lo:hi] = numerator / denominator

        for j, (rr, mm) in enumerate(statslist):
            require(np.isfinite(mm[common_defined]).all(), "Defined correlations have missing costs")
            shard_rho = np.full(finite_n.shape, np.nan)
            shard_ms = np.full(finite_n.shape, np.nan)
            for pos, block in zip(positions, blocks):
                if len(block) == 0:
                    continue
                defined = common_defined[block]
                with np.errstate(divide="ignore", invalid="ignore"):
                    shard_rho[pos] = np.where(defined, rr[block], 0).sum(0) / finite_n[pos]
                    shard_ms[pos] = np.where(defined, mm[block], 0).sum(0) / finite_n[pos]
            for i, chosen in enumerate(choices):
                r, c = sampled(shard_rho, chosen), sampled(shard_ms, chosen)
                with np.errstate(divide="ignore", invalid="ignore"):
                    estimates_rho[i, j, lo:hi] = np.nansum(r, (0, 1)) / np.isfinite(r).sum((0, 1))
                    estimates_ms[i, j, lo:hi] = np.nansum(c, (0, 1)) / np.isfinite(c).sum((0, 1))
        print(f"Bootstrap frontier: {max(0, hi - 1)}/{nboot} resamples", flush=True)

    rows = []
    for i, model in enumerate(groups):
        rho, cost = estimates_rho[i], estimates_ms[i]
        accepted = accepted_draws(retention[i], rho, cost)
        require(accepted[0], f"Original sample is invalid for {model}")
        passed = accepted[1:]
        valid_bootstrap = int(passed.sum())
        require(valid_bootstrap >= int(np.ceil(0.95 * nboot)), f"Insufficient accepted resamples for {model}")
        nondominated = pareto_membership(rho[:, 1:][:, passed], cost[:, 1:][:, passed])
        for j, name in enumerate(selected_names):
            low, high = np.quantile(rho[j, 1:][passed], [.025, .975])
            tl, th = np.quantile(cost[j, 1:][passed], [.025, .975])
            count = int(nondominated[j].sum())
            rows.append(dict(model=model, metric=name, mean_rho=float(rho[j, 0]),
                             mean_pair_ms=float(cost[j, 0]), rho_low=float(low), rho_high=float(high),
                             time_low_ms=float(tl), time_high_ms=float(th),
                             valid_bootstrap=valid_bootstrap, attempted_bootstrap=nboot,
                             min_retained_block_fraction=float(np.nanmin(retention[i, 1:])),
                             frontier_count=count, frontier_fraction=count / valid_bootstrap))
    return pd.DataFrame(rows), selected_names


def compare_reference(root, omission, bootstrap, names):
    counts = json.loads((root / "expected-counts.json").read_text())
    require(names == counts["matched_metrics"] and len(names) == 16, "Unexpected baseline clean metric roster")
    expected = pd.read_csv(root / "expected-points.csv").query('analysis == "matched"')
    baseline = omission.loc[omission.omitted_class == "none"]
    check = expected.merge(baseline, on=["metric", "model"], validate="one_to_one",
                           suffixes=("_expected", "_actual"))
    require(len(check) == len(expected) == len(baseline) == 128, "Class-omission baseline key mismatch")
    for key in ("n_pair_blocks", "nondominated"):
        np.testing.assert_array_equal(check[key + "_actual"], check[key + "_expected"])
    for key in ("mean_rho", "mean_pair_ms"):
        np.testing.assert_allclose(check[key + "_actual"], check[key + "_expected"], atol=1e-10, rtol=1e-10)

    expected = pd.read_csv(root / "expected-intervals.csv").query('analysis == "matched"')
    check = expected.merge(bootstrap, on=["metric", "model"], validate="one_to_one",
                           suffixes=("_expected", "_actual"))
    require(len(check) == len(expected) == len(bootstrap) == 128, "Bootstrap baseline key mismatch")
    for key in ("mean_rho", "rho_low", "rho_high", "min_retained_block_fraction"):
        np.testing.assert_allclose(check[key + "_actual"], check[key + "_expected"], atol=2e-6, rtol=0)
    for key in ("mean_pair_ms", "time_low_ms", "time_high_ms"):
        np.testing.assert_allclose(check[key + "_actual"], check[key + "_expected"], atol=1e-3, rtol=0)
    np.testing.assert_array_equal(check.valid_bootstrap_actual, check.valid_bootstrap_expected)


def summarize(omission, bootstrap, names):
    trials = omission.loc[omission.omitted_class != "none"]
    groups = trials.groupby(["omitted_class", "model"])
    require(len(groups) == 80 and groups.metric.nunique().eq(16).all(), "Incomplete class-omission design")
    pooled = trials.loc[trials.model == "all"]
    require(all(set(group.loc[group.nondominated, "metric"]) == EXPECTED_FRONTIER
                for _, group in pooled.groupby("omitted_class")), "Pooled frontier changed in class omissions")
    checkpoint = trials.loc[trials.model != "all"]
    pooled_membership, checkpoint_membership = {}, {}
    for name in sorted(EXPECTED_FRONTIER):
        pooled_membership[name] = int(pooled.loc[(pooled.metric == name) & pooled.nondominated].shape[0])
        checkpoint_membership[name] = int(checkpoint.loc[(checkpoint.metric == name) & checkpoint.nondominated].shape[0])
    require(pooled_membership == {"Complexity": 10, "EffectiveComplexity": 10}
            and checkpoint_membership == {"Complexity": 65, "EffectiveComplexity": 70},
            "Class-omission counts differ from verified evidence")
    require(bootstrap.valid_bootstrap.eq(1000).all() and bootstrap.attempted_bootstrap.eq(1000).all(),
            "Unexpected bootstrap acceptance count")
    by_model = {}
    for model, group in bootstrap.groupby("model"):
        by_model[model] = dict(accepted=1000, frontier_counts={r.metric: int(r.frontier_count)
                                         for r in group.itertuples() if r.frontier_count})
    require(by_model["all"]["frontier_counts"] == {"Complexity": 1000, "EffectiveComplexity": 1000},
            "Unexpected pooled bootstrap frontier")
    require(all(value["frontier_counts"].get("EffectiveComplexity") == 1000 for value in by_model.values()),
            "Thresholded support is absent from a verified frontier draw")
    require(by_model["google/mobilenet_v2_1.0_224"]["frontier_counts"].get("Complexity") == 461,
            "MobileNetV2 entropy frequency differs from verified evidence")
    return dict(
        interpretation="Exploratory, fixed-design clean diagnostics; not simultaneous confidence guarantees.",
        matched_metrics=names,
        class_omission=dict(omissions=10, omitted_photos=5, pooled_trials=10, checkpoint_trials=70,
                            pooled_frontier_counts=pooled_membership,
                            checkpoint_frontier_counts=checkpoint_membership,
                            pooled_rho_ranges={name: [float(pooled.loc[pooled.metric == name, "mean_rho"].min()),
                                                      float(pooled.loc[pooled.metric == name, "mean_rho"].max())]
                                               for name in sorted(EXPECTED_FRONTIER)}),
        bootstrap_frontier=dict(attempts=1000, shared_block_retention_minimum=0.95,
                                by_model=by_model),
        reference_checks=dict(baseline_rows=128, bootstrap_interval_rows=128, passed=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True, help="root of the public evidence repository")
    parser.add_argument("--output", type=Path, required=True, help="fresh external directory for generated tables")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--numpy-only", action="store_true", help="use pure NumPy weighted statistics (slower)")
    args = parser.parse_args()
    repository, out = args.repository.resolve(), args.output.resolve()
    require(not out.is_relative_to(repository), "Choose an output directory outside the immutable repository")
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())), "Choose a fresh output directory")
    require(args.workers > 0, "workers must be positive")
    root = repository / "clean"
    clean = load_clean_module(root)
    manifest, metrics, photos, _, cfg, arrays = clean.load_data(root)
    require(cfg["condition"] == "clean" and clean.N_BOOT == 1000, "Unexpected clean design")
    structural = metrics.metric.isin(cfg["structural_metrics"]).to_numpy()
    names = metrics.metric.loc[structural].tolist()
    delta, times = (arrays[key][:, :, structural, :] for key in ("delta", "paired_ms"))
    tv = arrays["tv"]
    del arrays
    omission, omitted_names = class_omission(clean, manifest, photos, names, delta, tv, times)
    with tempfile.TemporaryDirectory(prefix="clean-frontier-") as temp:
        stats = clean.weighted_stats if args.numpy_only else clean.make_accelerated_stats(Path(temp), args.workers)
        bootstrap, matched_names = bootstrap_frontier(clean, manifest, photos, names, delta, tv, times, stats)
    require(matched_names == omitted_names, "Baseline criteria disagree across diagnostics")
    compare_reference(root, omission, bootstrap, matched_names)
    summary = summarize(omission, bootstrap, matched_names)
    out.mkdir(parents=True, exist_ok=True)
    omission.to_csv(out / "class-omission.csv", index=False)
    bootstrap.to_csv(out / "bootstrap-frontier-counts.csv", index=False)
    (out / "sensitivity-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
