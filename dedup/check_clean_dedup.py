"""Independently check the manuscript's clean-only duplicate-explainer sensitivity."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


MODES = ("baseline", "drop DeepLift", "drop InputXGradient")
RESNETS = {"resnet18", "microsoft/resnet-50"}
AFFECTED = {
    "facebook/convnextv2-nano-1k-224",
    "facebook/dinov2-small-imagenet1k-1-layer",
    "google/mobilenet_v2_1.0_224",
    "microsoft/swin-tiny-patch4-window7-224",
    "vit_b_16",
}
EXPECTED_FRONTIER = {"Complexity", "EffectiveComplexity"}


def table(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def check(repository: Path, output: Path) -> dict:
    root = repository / "clean"
    manifest = table(root / "manifest.csv")
    pairs = table(root / "method-pairs.csv")
    metrics = table(root / "metric-roster.csv")
    names = [pairs[0]["method_a"]] + [
        pair["method_b"] for pair in pairs if pair["method_a"] == pairs[0]["method_a"]
    ]
    a, b = (np.array([names.index(pair[k]) for pair in pairs]) for k in ("method_a", "method_b"))
    metric_names = [metric["metric"] for metric in metrics]
    require(len(manifest) == 294 and len({(row["model"], row["draw"]) for row in manifest}) == 294,
            "Expected 294 distinct clean checkpoint/draw shards")
    require({row["model"] for row in manifest} == RESNETS | AFFECTED,
            "Unexpected seven-checkpoint roster")
    require(len(pairs) == 78 and len(names) == 13 and len(metrics) == 31,
            "Unexpected pair, explainer, or criterion roster")
    panel = json.loads((root / "expected-counts.json").read_text())["matched_metrics"]
    sel = np.array([i for i, name in enumerate(metric_names) if name in panel])
    structural = set(json.loads((root / "design-analysis.json").read_text())["structural_metrics"])
    equivalent_pair = next(i for i, row in enumerate(pairs)
                           if {row["method_a"], row["method_b"]} == {"DeepLift", "InputXGradient"})
    cover = {mode: np.zeros(len(metrics), dtype=int) for mode in MODES}
    n_sched = dict.fromkeys(MODES, 0)
    n_valid = dict.fromkeys(MODES, 0)
    n_photos = dict.fromkeys(MODES, 0)
    shards = {mode: defaultdict(list) for mode in MODES}
    equivalence = defaultdict(list)
    for row in manifest:
        path = (root / row["file"]).resolve()
        require(path.is_relative_to(root.resolve()), "Unexpected shard path")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == row["compact_sha256"],
                "Clean evidence differs from manifest")
        with np.load(path, allow_pickle=False) as data:
            tv = data["tv"]
            raw = data["raw"]
            valid = data["status"] == "measured"
            times = data["elapsed_seconds"]
        require(tv.shape == (78, 50) and raw.shape == valid.shape == times.shape == (13, 50, 31),
                "Unexpected clean shard shape")
        equivalence[row["model"]].extend(tv[equivalent_pair])
        v = valid[a] & valid[b]
        delta = np.abs(raw[a] - raw[b])
        cost = 1000 * (times[a] + times[b])
        span_metric = (np.max(np.where(v, delta, -np.inf), axis=1) >
                       np.min(np.where(v, delta, np.inf), axis=1))
        span_tv = (np.max(np.where(v, tv[:, :, None], -np.inf), axis=1) >
                   np.min(np.where(v, tv[:, :, None], np.inf), axis=1))
        avail = (v.sum(axis=1) >= 20) & span_metric & span_tv

        # Matched block eligibility is shared across all sixteen criteria.
        d, c = delta[:, :, sel], cost[:, :, sel]
        mask = v[:, :, sel].all(-1)
        eligible = (mask.sum(axis=1) >= 20) & (
            np.max(np.where(mask, tv, -np.inf), axis=-1) >
            np.min(np.where(mask, tv, np.inf), axis=-1))
        eligible &= (np.max(np.where(mask[:, :, None], d, -np.inf), axis=1) >
                     np.min(np.where(mask[:, :, None], d, np.inf), axis=1)).all(-1)
        ind = np.flatnonzero(eligible)
        mm = mask[ind]
        mmm = mm[:, :, None]
        xx, yy, cc = d[ind], tv[ind], c[ind]
        rr = np.where(mmm, rankdata(np.where(mmm, xx, np.inf), axis=1), 0)
        rt = np.where(mm, rankdata(np.where(mm, yy, np.inf), axis=1), 0)
        counts = mm.sum(axis=1)
        aa = np.where(mmm, rr - rr.sum(axis=1, keepdims=True) / counts[:, None, None], 0)
        bb = np.where(mm, rt - rt.sum(axis=1, keepdims=True) / counts[:, None], 0)
        rho = np.full((len(pairs), len(sel)), np.nan)
        tim = rho.copy()
        rho[ind] = (aa * bb[:, :, None]).sum(axis=1) / np.sqrt(
            (aa ** 2).sum(axis=1) * (bb ** 2).sum(axis=1)[:, None])
        tim[ind] = np.nanmedian(np.where(mmm, cc, np.nan), axis=1)

        for mode in MODES:
            keep = np.ones(len(pairs), dtype=bool)
            if mode != "baseline" and row["model"] in AFFECTED:
                drop = names.index(mode[5:])
                keep &= (a != drop) & (b != drop)
            n_sched[mode] += int(keep.sum())
            cover[mode] += avail[keep].sum(axis=0)
            good = keep & eligible
            n_valid[mode] += int(good.sum())
            n_photos[mode] += int(mask[good].sum())
            if good.any():
                shards[mode][row["model"]].append((rho[good].mean(axis=0), tim[good].mean(axis=0)))

    equivalence_summary = {key: {"n": len(values), "min_tv": float(min(values)),
                                 "max_tv": float(max(values))}
                           for key, values in sorted(equivalence.items())}
    require(all(v["n"] == 2100 for v in equivalence_summary.values()),
            "Incomplete clean equivalence comparison")
    require(all(equivalence_summary[key]["max_tv"] < 0.000066 for key in AFFECTED),
            "Clean near-equivalence does not match manuscript")
    require(all(equivalence_summary[key]["min_tv"] > 0.305 for key in RESNETS),
            "Clean ResNet differences do not match manuscript")

    expected = { (row["model"], row["metric"]): row
                 for row in table(root / "expected-intervals.csv") if row["analysis"] == "matched" }
    result = {"result": "pass", "input_scope": "public clean scalar evidence only",
              "verified_clean_shards": 294, "affected_checkpoints": sorted(AFFECTED),
              "clean_pair_tv": equivalence_summary, "matched_panel": panel, "modes": {}}
    csv_rows = []
    max_rho_error = max_time_error = 0.0
    for mode in MODES:
        measured_panel = [metric_names[i] for i, count in enumerate(cover[mode])
                          if metric_names[i] in structural and count / n_sched[mode] >= 0.95]
        require(set(measured_panel) == set(panel), "Deduplicated structural panel changed")
        mode_result = {"scheduled_blocks": n_sched[mode], "eligible_blocks": n_valid[mode],
                       "common_observations": n_photos[mode], "same_matched_panel": True,
                       "frontier_by_group": {}}
        result["modes"][mode] = mode_result
        sections = dict(shards[mode])
        sections["all"] = sum(sections.values(), [])
        for key, rows in sorted(sections.items()):
            rr = np.mean([v[0] for v in rows], axis=0)
            tt = np.mean([v[1] for v in rows], axis=0)
            nd = [i for i, (r, t) in enumerate(zip(rr, tt))
                  if not ((tt <= t) & (rr >= r) & ((tt < t) | (rr > r))).any()]
            frontier = [metric_names[sel[i]] for i in nd]
            require(set(frontier) == EXPECTED_FRONTIER,
                    f"Unexpected clean frontier in {mode}/{key}: {frontier}")
            mode_result["frontier_by_group"][key] = frontier
            for i, j in enumerate(sel):
                metric = metric_names[j]
                if mode == "baseline":
                    old = expected[key, metric]
                    max_rho_error = max(max_rho_error, abs(rr[i] - float(old["mean_rho"])))
                    max_time_error = max(max_time_error, abs(tt[i] - float(old["mean_pair_ms"])))
                csv_rows.append({"mode": mode, "model": key, "metric": metric,
                                 "mean_rho": float(rr[i]), "mean_pair_ms": float(tt[i]),
                                 "nondominated": i in nd})
    require(max_rho_error < 1e-12 and max_time_error < 1e-8,
            "Independent baseline does not match published clean expected rows")
    require(len(csv_rows) == 384, "Unexpected number of sensitivity rows")
    result["baseline_check"] = {"rows": 128, "max_absolute_rho_error": float(max_rho_error),
                                "max_absolute_time_ms_error": float(max_time_error)}
    output.mkdir(parents=True, exist_ok=True)
    (output / "dedup-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    with (output / "dedup-points.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo, out = args.repository.resolve(), args.output.resolve()
    require(not out.is_relative_to(repo), "Output must be outside the public repository")
    require(not out.exists() or not any(out.iterdir()), "Output directory must be empty")
    summary = check(repo, out)
    print(json.dumps(summary, indent=2))
