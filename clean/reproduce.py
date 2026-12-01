"""Recalculate the clean between-explainer tracking results from scalar evidence.

This program accepts only fixed, previously measured numerical scores, timings,
statuses, and observed total-variation distances. It performs no model loading,
inference, image manipulation, attribution generation, or online access.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parent
MIN_PHOTOS = 20
MIN_COVERAGE = 0.95
BOOT_SEED = 20261122
N_BOOT = 1000


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def reconstruct_pairs(raw, seconds, status, pairs):
    """Recover clean unordered between-explainer score differences and costs."""
    a, b = np.asarray(pairs, dtype=np.int64).T
    measured = status == "measured"
    valid = measured[a] & measured[b]
    delta = np.where(valid, np.abs(raw[a] - raw[b]), np.nan).transpose(0, 2, 1)
    paired_ms = np.where(valid, 1000 * (seconds[a] + seconds[b]), np.nan).transpose(0, 2, 1)
    return delta, paired_ms


def load_data(root):
    manifest = pd.read_csv(root / "manifest.csv").sort_values(["draw", "model"]).reset_index(drop=True)
    metrics = pd.read_csv(root / "metric-roster.csv")
    photos = pd.read_csv(root / "photos.csv")
    pair_table = pd.read_csv(root / "method-pairs.csv")
    cfg = json.loads((root / "design-analysis.json").read_text())
    require(len(manifest) == 294 and not manifest.duplicated(["draw", "model"]).any(),
            "Unexpected original clean shard roster")
    require(manifest.groupby("draw").size().eq(7).all() and manifest.draw.nunique() == 42,
            "Incomplete shared draw roster")
    require(photos.image.nunique() == len(photos) == 50 and photos.groupby("class_name").size().eq(5).all(),
            "Unexpected class-balanced photo roster")
    require(metrics.metric.nunique() == len(metrics) == 31 and len(pair_table) == 78,
            "Unexpected metric or pair roster")
    methods = [pair_table.method_a.iloc[0]] + pair_table.loc[
        pair_table.method_a.eq(pair_table.method_a.iloc[0]), "method_b"].tolist()
    require(len(set(methods)) == 13, "Unexpected explainer roster")
    pairs = [(methods.index(a), methods.index(b)) for a, b in
             pair_table[["method_a", "method_b"]].itertuples(index=False, name=None)]
    require(len(set(pairs)) == 78 and all(a < b for a, b in pairs), "Invalid unordered pair roster")
    arrays = {key: [] for key in ["tv", "delta", "paired_ms"]}
    measured_total = 0
    for row in manifest.itertuples():
        path = (root / row.file).resolve()
        require(path.is_relative_to(root.resolve()) and sha256(path) == row.compact_sha256,
                f"Compact evidence differs from manifest for draw {row.draw}")
        with np.load(path, allow_pickle=False) as n:
            require(set(n.files) == {"tv", "raw", "elapsed_seconds", "status", "reason"},
                    "Unexpected entries in endpoint evidence")
            raw, elapsed, status, reason = [n[k] for k in
                                            ("raw", "elapsed_seconds", "status", "reason")]
            tv = n["tv"]
        require(raw.shape == elapsed.shape == status.shape == reason.shape == (13, 50, 31),
                "Incomplete endpoint array")
        require(tv.shape == (78, 50) and np.isfinite(tv).all() and
                np.all((tv >= 0) & (tv <= 1 + 1e-10)), "Invalid observed distance array")
        measured = status == "measured"
        require(int(measured.sum()) == row.measured and int(measured.size) == row.rows and
                np.isfinite(raw[measured]).all() and np.isfinite(elapsed[measured]).all(),
                "Original clean measured counts differ or score/time missing")
        delta, paired_ms = reconstruct_pairs(raw, elapsed, status, pairs)
        require((paired_ms[np.isfinite(paired_ms)] > 0).all(), "Invalid recorded cost")
        for key, value in zip(arrays, (tv, delta, paired_ms)):
            arrays[key].append(value)
        measured_total += int(measured.sum())
    require(int(manifest.rows.sum()) == cfg["coverage_rows"] == 5_924_100,
            "Original clean scheduled count differs")
    require(measured_total == cfg["coverage_numeric"] == 4_853_114,
            "Original clean measured count differs")
    return manifest, metrics, photos, pair_table, cfg, {k: np.stack(v) for k, v in arrays.items()}


def ranged(v, mask):
    return np.max(np.where(mask, v, -np.inf), axis=-1) > np.min(np.where(mask, v, np.inf), axis=-1)


def spearman_rows(x, y, mask):
    """Average ranks, with noneligible positions omitted identically in both arrays."""
    def center(z):
        ranks = np.where(mask, rankdata(np.where(mask, z, np.inf), axis=-1), 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = ranks.sum(axis=-1) / mask.sum(axis=-1)
        return np.where(mask, ranks - mean[..., None], 0)

    a = center(x)
    b = center(y)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a*b).sum(axis=-1) / np.sqrt((a*a).sum(axis=-1) * (b*b).sum(axis=-1))


def point_estimates(out, manifest, metrics, photos, pairs, cfg, arrays):
    tv, delta, times = (arrays[k] for k in ("tv", "delta", "paired_ms"))
    valid = np.isfinite(delta) & np.isfinite(tv[:, :, None, :])
    rank_support = ranged(delta, valid) & ranged(tv[:, :, None, :], valid)
    available = (valid.sum(-1) >= MIN_PHOTOS) & rank_support
    structural = metrics.metric.isin(cfg["structural_metrics"]).to_numpy()
    panel = structural & (available.mean((0, 1)) >= MIN_COVERAGE)
    common = valid[:, :, panel].all(2)
    joint = ((common.sum(-1) >= MIN_PHOTOS) & ranged(tv, common) &
             ranged(delta[:, :, panel], common[:, :, None, :]).all(-1))
    matched = joint[:, :, None] & panel[None, None, :]
    local_metrics = metrics.metric.isin(["RelevanceMassAccuracy", "AUC", "PointingGame",
                                        "RelevanceRankAccuracy", "TopKIntersection"]).to_numpy()
    local = (valid.sum(-1) >= 8) & rank_support & local_metrics[None, None, :]
    axis_models = manifest.model.to_numpy()
    models = ["all"] + sorted(set(axis_models))
    rows, conditional = [], []
    for mode, support in (("matched", matched), ("available", available), ("localization_min8", local)):
        for j, meta in metrics.iterrows():
            if (mode == "matched" and not panel[j]) or (mode == "localization_min8" and not local_metrics[j]):
                continue
            select = support[:, :, j]
            mask = common if mode == "matched" else valid[:, :, j]
            cor = np.full(select.shape, np.nan)
            tim = cor.copy()
            if select.any():
                cor[select] = spearman_rows(delta[:, :, j][select], tv[select], mask[select])
                tim[select] = np.nanmedian(np.where(mask[select], times[:, :, j][select], np.nan), axis=-1)
            for model in models:
                ix = (axis_models == model) if model != "all" else np.ones(len(axis_models), bool)
                a, b = cor[ix], tim[ix]
                good = np.isfinite(a)
                n = good.sum(axis=-1)
                keep = n > 0
                estimate = lambda v: float(np.mean(np.nansum(v[keep], axis=-1)/n[keep])) if keep.any() else np.nan
                rows.append(dict(analysis=mode, metric=meta.metric, paper_label=meta.paper_label,
                                 category=meta.category, model=model, mean_rho=estimate(a),
                                 mean_pair_ms=estimate(b), n_pair_blocks=int(good.sum()),
                                 n_scheduled_pair_blocks=int(good.size),
                                 n_draws=manifest.loc[ix].loc[keep, "draw"].nunique(),
                                 n_shards=int(keep.sum())))
                if mode == "matched" and model != "all":
                    for method in sorted(set(pairs.method_a) | set(pairs.method_b)):
                        use_method = (pairs.method_a.eq(method) | pairs.method_b.eq(method)).to_numpy()
                        aa, bb = a[:, use_method], b[:, use_method]
                        nobs = np.isfinite(aa).sum(-1)
                        keep_m = nobs > 0
                        conditional.append(dict(metric=meta.metric, model=model, method=method,
                            mean_rho=np.mean(np.nansum(aa[keep_m], -1)/nobs[keep_m]),
                            mean_pair_ms=np.mean(np.nansum(bb[keep_m], -1)/nobs[keep_m]),
                            n_blocks=int(nobs.sum())))
    results = pd.DataFrame(rows)
    results["nondominated"] = False
    for _, group in results[results.analysis.eq("matched")].groupby("model"):
        for i, r in group.iterrows():
            results.loc[i, "nondominated"] = not ((group.mean_pair_ms <= r.mean_pair_ms) &
                (group.mean_rho >= r.mean_rho) & ((group.mean_pair_ms < r.mean_pair_ms) |
                                                 (group.mean_rho > r.mean_rho))).any()
    results.to_csv(out / "metric-summary-points.csv", index=False)
    pd.DataFrame(conditional).to_csv(out / "metric-by-method-points.csv", index=False)
    tv_rows = []
    for model in sorted(set(axis_models)):
        for method in sorted(set(pairs.method_a) | set(pairs.method_b)):
            mask = (pairs.method_a.eq(method) | pairs.method_b.eq(method)).to_numpy()
            sample = tv[axis_models == model][:, mask]
            tv_rows.append(dict(model=model, method=method, mean_tv=float(np.nanmean(sample)),
                                n_map_comparisons=int(np.isfinite(sample).sum())))
    pd.DataFrame(tv_rows).to_csv(out / "tv-by-checkpoint-explainer.csv", index=False)
    info = dict(held_shards=len(manifest), held_draws=int(manifest.draw.nunique()),
                checkpoints=len(set(axis_models)), methods=len(set(pairs.method_a) | set(pairs.method_b)),
                criteria=len(metrics), scheduled_blocks=int(joint.size), matched_blocks=int(joint.sum()),
                min_common_photos=int(common.sum(-1)[joint].min()),
                max_common_photos=int(common.sum(-1)[joint].max()), finite_tv=int(np.isfinite(tv).sum()),
                scheduled_tv=int(tv.size), zero_tv=int((tv == 0).sum()),
                n_primary_estimable=int(available.any((0, 1)).sum()),
                matched_metrics=metrics.metric[panel].tolist(),
                clean_observations=cfg["coverage_rows"], clean_numeric=cfg["coverage_numeric"])
    return results, info, available, matched, common, valid, local


def weighted_stats(x, y, t, mask, weights):
    """Exact weighted midranks and weighted medians via integer rank arithmetic.

    Integer counts are the numbers of repeated sampled photos. The doubled
    midrank uses cumulative count before a tie group plus half its count;
    centering it by total weight gives the same Spearman coefficient as
    explicit replication. Float32 outputs match the frozen summary precision.
    """
    nblock, nphoto = x.shape
    nboot = len(weights)
    out_rho = np.full((nblock, nboot), np.nan, dtype=np.float32)
    out_time = np.full_like(out_rho, np.nan)
    wt = weights.T.astype(np.int32, copy=False)
    index = np.arange(nphoto)[None, :]
    for lo in range(0, nblock, 96):
        hi = min(nblock, lo + 96)
        xx, yy, tt, mm = x[lo:hi], y[lo:hi], t[lo:hi], mask[lo:hi]
        w = mm[:, :, None] * wt[None, :, :]
        n = w.sum(axis=1, dtype=np.int32)

        def centered_doubled_ranks(values):
            order = np.argsort(np.where(mm, values, np.inf), axis=-1, kind="stable")
            sorted_values = np.take_along_axis(np.where(mm, values, np.inf), order, axis=1)
            start_new = np.concatenate([np.ones((hi-lo, 1), bool),
                                         sorted_values[:, 1:] != sorted_values[:, :-1]], axis=1)
            start = np.maximum.accumulate(np.where(start_new, index, 0), axis=1)
            end_new = np.concatenate([start_new[:, 1:], np.ones((hi-lo, 1), bool)], axis=1)
            end = np.minimum.accumulate(np.where(end_new, index + 1, nphoto)[:, ::-1], axis=1)[:, ::-1]
            sorted_w = np.take_along_axis(w, order[:, :, None], axis=1)
            prefix = np.concatenate([np.zeros((hi-lo, 1, nboot), np.int32),
                                     sorted_w.cumsum(axis=1, dtype=np.int32)], axis=1)
            doubled = (np.take_along_axis(prefix, start[:, :, None], axis=1) +
                       np.take_along_axis(prefix, end[:, :, None], axis=1))
            reversed_order = np.argsort(order, axis=1)
            return np.take_along_axis(doubled, reversed_order[:, :, None], axis=1) - n[:, None, :]

        rx, ry = centered_doubled_ranks(xx), centered_doubled_ranks(yy)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = ((w*rx*ry).sum(axis=1) /
                 np.sqrt((w*rx*rx).sum(axis=1).astype(np.float64) *
                         (w*ry*ry).sum(axis=1).astype(np.float64)))
        order = np.argsort(np.where(mm, tt, np.inf), axis=-1)
        sorted_w = np.take_along_axis(w, order[:, :, None], axis=1)
        cum = sorted_w.cumsum(1)
        sorted_times = np.take_along_axis(tt, order, axis=1)
        loix = (cum > ((n-1)//2)[:, None, :]).argmax(1)
        hiix = (cum > (n//2)[:, None, :]).argmax(1)
        med = (np.take_along_axis(sorted_times, loix, axis=1) +
               np.take_along_axis(sorted_times, hiix, axis=1))/2
        med[n == 0] = np.nan
        out_rho[lo:hi] = r
        out_time[lo:hi] = med
    return out_rho, out_time


def make_accelerated_stats(build_dir, workers):
    """Optional local CPU compiler acceleration; pure NumPy remains available."""
    compiler = shutil.which("c++")
    if compiler is None:
        return weighted_stats
    library = build_dir / "clean_stats.so"
    try:
        command = [compiler, "-O3", "-std=c++17", "-shared", "-fPIC",
                   "-fopenmp", str(ROOT / "weighted_stats.cpp"), "-o", str(library)]
        subprocess.run(command, check=True, capture_output=True)
        lib = ctypes.CDLL(str(library))
    except (OSError, subprocess.CalledProcessError):
        return weighted_stats
    fn = lib.clean_weighted_stats
    dbl = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    boolean = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags="C_CONTIGUOUS")
    integer = np.ctypeslib.ndpointer(dtype=np.int32, ndim=2, flags="C_CONTIGUOUS")
    float32 = np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS")
    fn.argtypes = [dbl, dbl, dbl, boolean, integer, ctypes.c_int, ctypes.c_int,
                   ctypes.c_int, ctypes.c_int, float32, float32]
    fn.restype = None

    def compute(x, y, t, mask, weights):
        x, y, t = [np.ascontiguousarray(v, dtype=np.float64) for v in (x, y, t)]
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        counts = np.ascontiguousarray(weights.T, dtype=np.int32)
        rho = np.empty((x.shape[0], weights.shape[0]), np.float32)
        median = np.empty_like(rho)
        fn(x, y, t, mask, counts, x.shape[0], x.shape[1], weights.shape[0],
           workers, rho, median)
        return rho, median

    return compute


def bootstrap_intervals(results, manifest, metrics, photos, arrays, available, matched, common, valid,
                        local, nboot, modes, stats):
    """Cross resample photos within class and shared draws; keep fixed model/pair roster."""
    rng = np.random.default_rng(BOOT_SEED)
    photo_ix = np.concatenate([rng.choice(g.index.to_numpy(), size=(nboot, len(g)), replace=True)
                               for _, g in photos.groupby("class_name", sort=True)], axis=1)
    weights = np.stack([(photo_ix == i).sum(1) for i in range(len(photos))], axis=1)
    draws = manifest.draw.drop_duplicates().tolist()
    models = sorted(manifest.model.unique())
    sample_draw = rng.integers(0, len(draws), size=(nboot, len(draws)))
    sample_draw = np.concatenate([np.arange(len(draws))[None, :], sample_draw], axis=0)
    weights = np.concatenate([np.ones((1, len(photos)), dtype=int), weights], axis=0)
    delta, tv, times = (arrays[k] for k in ("delta", "tv", "paired_ms"))
    common_defined = None
    matched_stats = {}
    for j, meta in metrics.iterrows():
        finite = matched[:, :, j]
        if not finite.any():
            continue
        rr, tt = stats(delta[:, :, j][finite], tv[finite], times[:, :, j][finite], common[finite], weights)
        matched_stats[j] = (rr, tt)
        defined = np.isfinite(rr)
        common_defined = defined if common_defined is None else common_defined & defined
        print(f"Crossed resampling matched criterion {meta.metric}", flush=True)
    rho_boot = {}
    for mode, support in (("matched", matched), ("available", available), ("localization_min8", local)):
        if mode not in modes:
            continue
        for j, meta in metrics.iterrows():
            ix = results.index[(results.analysis == mode) & (results.metric == meta.metric)]
            finite = support[:, :, j]
            if len(ix) == 0 or not finite.any():
                continue
            shard_id, _ = np.where(finite)
            if mode == "matched":
                rr, tt = matched_stats.pop(j)
                rho, ms = np.where(common_defined, rr, np.nan), np.where(common_defined, tt, np.nan)
            else:
                rho, ms = stats(delta[:, :, j][finite], tv[finite], times[:, :, j][finite],
                                valid[:, :, j][finite], weights)
            shard_rho = np.full((len(models), len(draws), nboot+1), np.nan)
            shard_ms = shard_rho.copy()
            observed_n = np.zeros(shard_rho.shape[:2], int)
            finite_n = np.zeros(shard_rho.shape, int)
            for k, shard in manifest.iterrows():
                use = shard_id == k
                if not use.any():
                    continue
                a, b = models.index(shard.model), draws.index(shard.draw)
                defined = np.isfinite(rho[use])
                observed_n[a, b] = int(use.sum())
                finite_n[a, b] = defined.sum(axis=0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    shard_rho[a, b] = np.nansum(rho[use], axis=0)/defined.sum(axis=0)
                    shard_ms[a, b] = np.where(defined, ms[use], 0).sum(axis=0)/defined.sum(axis=0)
            for i in ix:
                model = results.loc[i, "model"]
                chosen = np.arange(len(models)) if model == "all" else [models.index(model)]
                sr, sm = shard_rho[chosen], shard_ms[chosen]
                on, fn = observed_n[chosen], finite_n[chosen]
                boot_ix = sample_draw.T[None, :, :]
                rr = np.take_along_axis(sr, boot_ix, axis=1)
                mm = np.take_along_axis(sm, boot_ix, axis=1)
                ro = np.take_along_axis(np.broadcast_to(on[:, :, None], fn.shape), boot_ix, axis=1)
                rf = np.take_along_axis(fn, boot_ix, axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    rr = np.nansum(rr, axis=(0, 1))/np.isfinite(rr).sum(axis=(0, 1))
                    mm = np.nansum(mm, axis=(0, 1))/np.isfinite(mm).sum(axis=(0, 1))
                    frac = rf.sum(axis=(0, 1))/ro.sum(axis=(0, 1))
                require(abs(rr[0] - results.loc[i, "mean_rho"]) < 2e-6 and
                        abs(mm[0] - results.loc[i, "mean_pair_ms"]) < 1e-3,
                        f"Bootstrap original sample differs for {meta.metric}")
                accepted = (frac >= 0.95) & np.isfinite(rr) & np.isfinite(mm)
                rr[~accepted] = np.nan
                mm[~accepted] = np.nan
                valid_boot = int(accepted[1:].sum())
                if valid_boot >= int(np.ceil(0.95*nboot)):
                    results.loc[i, ["rho_low", "rho_high"]] = np.nanquantile(rr[1:], [.025, .975])
                    results.loc[i, ["time_low_ms", "time_high_ms"]] = np.nanquantile(mm[1:], [.025, .975])
                results.loc[i, "valid_bootstrap"] = valid_boot
                results.loc[i, "min_retained_block_fraction"] = float(np.nanmin(frac[1:]))
                if mode == "matched" and model == "all":
                    rho_boot[meta.metric] = rr
            print(f"Completed {mode} criterion {meta.metric}", flush=True)
    contrast = rho_boot["Complexity"][1:] - rho_boot["Consistency"][1:]
    n = int(np.isfinite(contrast).sum())
    return results, dict(valid=n, entropy_minus_consistency_ci=
        np.nanquantile(contrast, [.025, .975]).tolist() if n >= int(np.ceil(.95*nboot)) else None)


def validate_points(results, info, out):
    expected_info = json.loads((ROOT / "expected-counts.json").read_text())
    for key, expected in expected_info.items():
        require(info[key] == expected, f"Recomputed {key} differs: {info[key]} != {expected}")
    expected = pd.read_csv(ROOT / "expected-points.csv")
    compare = expected.merge(results, on=["metric", "analysis", "model"], validate="one_to_one",
                             suffixes=("_expected", "_actual"))
    require(len(compare) == len(expected) == len(results), "Point estimate key roster mismatch")
    for col in ["n_pair_blocks", "n_scheduled_pair_blocks", "n_draws", "n_shards", "nondominated"]:
        require(compare[col+"_actual"].equals(compare[col+"_expected"]), f"Point field mismatch: {col}")
    for col in ["mean_rho", "mean_pair_ms"]:
        np.testing.assert_allclose(compare[col+"_actual"], compare[col+"_expected"],
                                   rtol=1e-10, atol=1e-10, equal_nan=True, err_msg=col)
    print(f"Verified {len(compare)} point estimates and exact original clean counts.", flush=True)
    for expected_name, actual_name, keys, counts, numeric in (
        ("expected-by-method.csv", "metric-by-method-points.csv",
         ["metric", "model", "method"], ["n_blocks"], ["mean_rho", "mean_pair_ms"]),
        ("expected-tv.csv", "tv-by-checkpoint-explainer.csv",
         ["model", "method"], ["n_map_comparisons"], ["mean_tv"]),
    ):
        expected = pd.read_csv(ROOT / expected_name)
        actual = pd.read_csv(out / actual_name)
        comparison = expected.merge(actual, on=keys, validate="one_to_one",
                                    suffixes=("_expected", "_actual"))
        require(len(comparison) == len(expected) == len(actual),
                f"Unexpected conditional summary keys in {actual_name}")
        for col in counts:
            np.testing.assert_array_equal(comparison[col+"_actual"], comparison[col+"_expected"])
        for col in numeric:
            np.testing.assert_allclose(comparison[col+"_actual"], comparison[col+"_expected"],
                                       atol=1e-10, rtol=1e-10, equal_nan=True, err_msg=col)
        print(f"Verified {len(comparison)} {actual_name} rows.", flush=True)


def validate_intervals(results, modes, info):
    expected = pd.read_csv(ROOT / "expected-intervals.csv")
    expected = expected.loc[expected.analysis.isin(modes)]
    compare = expected.merge(results, on=["metric", "analysis", "model"], validate="one_to_one",
                             suffixes=("_expected", "_actual"))
    require(len(compare) == len(expected), "Interval key roster mismatch")
    np.testing.assert_allclose(compare.valid_bootstrap_actual, compare.valid_bootstrap_expected,
                               rtol=0, atol=0, equal_nan=True)
    for col in ["rho_low", "rho_high", "min_retained_block_fraction"]:
        np.testing.assert_allclose(compare[col+"_actual"], compare[col+"_expected"],
                                   rtol=0, atol=2e-6, equal_nan=True, err_msg=col)
    for col in ["time_low_ms", "time_high_ms"]:
        np.testing.assert_allclose(compare[col+"_actual"], compare[col+"_expected"],
                                   rtol=0, atol=1e-3, equal_nan=True, err_msg=col)
    expect = [0.19342545915131332, 0.2894991512215089]
    require(info["valid"] == 1000, "Entropy-minus-consistency support differs")
    np.testing.assert_allclose(info["entropy_minus_consistency_ci"], expect, rtol=0, atol=2e-6)
    print(f"Verified {len(compare)} interval rows and the entropy–consistency contrast.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="directory for newly calculated results")
    parser.add_argument("--points-only", action="store_true", help="skip the 1,000 crossed bootstrap replicates")
    parser.add_argument("--all-intervals", action="store_true", help="also recompute native available-case intervals")
    parser.add_argument("--numpy-only", action="store_true", help="use pure NumPy even if a local C++ compiler exists")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    out = args.out.resolve()
    require(not out.is_relative_to(ROOT), "Choose an output directory outside the immutable data folder")
    require(args.workers > 0, "workers must be positive")
    out.mkdir(parents=True, exist_ok=True)
    manifest, metrics, photos, pairs, cfg, arrays = load_data(ROOT)
    results, info, available, matched, common, valid, local = point_estimates(out, manifest, metrics, photos, pairs, cfg, arrays)
    validate_points(results, info, out)
    if not args.points_only:
        for col in ["rho_low", "rho_high", "time_low_ms", "time_high_ms",
                    "valid_bootstrap", "min_retained_block_fraction"]:
            results[col] = np.nan
        modes = ("matched", "available", "localization_min8") if args.all_intervals else ("matched",)
        with tempfile.TemporaryDirectory(prefix="clean-statistics-") as temp:
            stats = weighted_stats if args.numpy_only else make_accelerated_stats(Path(temp), args.workers)
            results, contrast = bootstrap_intervals(results, manifest, metrics, photos, arrays,
                available, matched, common, valid, local, N_BOOT, modes, stats)
        validate_intervals(results, modes, contrast)
        info.update(bootstrap_attempts=N_BOOT, interval_minimum_valid=950,
                    interval_modes=list(modes), entropy_minus_consistency=contrast)
        results.to_csv(out / "metric-summary-with-intervals.csv", index=False)
    (out / "clean-results.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
