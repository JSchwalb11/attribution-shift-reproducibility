"""Arithmetic checks of manuscript-level aggregate paired summaries only."""

import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path


HERE = Path(__file__).resolve().parent
D = Decimal
CHECKS = []


def require(condition, description):
    if not condition:
        raise ValueError(description)
    CHECKS.append(description)


def rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def ratio(numerator, denominator):
    return D(numerator) * 100 / D(denominator)


def published_interval(value):
    """Range compatible with a rounded number, not a statistical interval."""
    val = D(value)
    radius = D("0.5") * (D(10) ** val.as_tuple().exponent)
    return val - radius, val + radius


def compatible(a, b):
    return max(a[0], b[0]) <= min(a[1], b[1])


def check_rounded(exact, printed, description):
    lo, hi = published_interval(printed)
    require(lo <= exact <= hi, description)


def check_difference(a, b, difference, description):
    x, y = published_interval(a), published_interval(b)
    require(
        compatible((x[0] - y[1], x[1] - y[0]), published_interval(difference)),
        description,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional output directory")
    args = parser.parse_args()
    CHECKS.clear()

    totals = {row["description"]: row["value"] for row in rows("reported-totals.csv")}
    all_pairs = int(totals["Total paired observations"])
    large = int(totals["Large shifts"])
    check_rounded(ratio(large, all_pairs), totals["Large shifts percentage"], "Reported large-shift prevalence")
    require(
        int(totals["Large shifts excluding fine-grid LIME"])
        + int(totals["Large shifts from fine-grid LIME"])
        == large,
        "Published pooled large-shift partition",
    )
    require(
        int(totals["Matched eight blocks with nonconstant score changes"])
        + int(totals["Matched eight blocks with constant score changes"])
        == int(totals["Total paired tracking blocks"]),
        "Published matched-block partition",
    )

    alerts = {r["metric"]: r for r in rows("alerts.csv")}
    require(set(alerts) == {"Entropy", "Thresholded support"}, "Published alert metrics")
    for name, row in alerts.items():
        n, p, negative, detected, missed, false, n_alerts = [
            int(row[k])
            for k in ("total_pairs", "large_shifts", "other_pairs", "detected", "missed", "false_alerts", "total_alerts")
        ]
        require(
            n == all_pairs and p == large and p + negative == n and detected + missed == p,
            f"{name}: total event counts",
        )
        require(0 <= false <= negative and n_alerts == detected + false, f"{name}: total alert counts")
        check_rounded(ratio(detected, n_alerts), row["precision_percent"], f"{name}: printed precision")
        check_rounded(ratio(detected, p), row["recall_percent"], f"{name}: printed recall")
        check_rounded(ratio(false, negative), row["false_alert_rate_percent"], f"{name}: printed false-alert rate")
        lower = D(row["alternative_partition_miss_min_percent"])
        upper = D(row["alternative_partition_miss_max_percent"])
        require(0 <= lower <= upper <= 100, f"{name}: printed alternative-partition range order")

    reviews = {r["metric"]: r for r in rows("fixed-review.csv")}
    require(set(reviews) == set(alerts), "Fixed-review metric roster")
    for name, row in reviews.items():
        slots, positives = int(row["total_review_slots"]), int(row["large_shifts"])
        require(positives == large and 0 < slots <= all_pairs, f"{name}: printed fixed-review totals")
        yield_range = published_interval(row["review_yield_percent"])
        implied_recall_range = tuple(x * slots / positives for x in yield_range)
        require(
            compatible(implied_recall_range, published_interval(row["recall_percent"])),
            f"{name}: rounded fixed-review yield and recall compatible",
        )

    contrasts = {r["comparison"]: r for r in rows("reported-contrasts.csv")}
    for name, row in contrasts.items():
        estimate, low, high = map(D, (row["estimate"], row["ci_lower"], row["ci_upper"]))
        require(low <= estimate <= high, f"{name}: reported contrast inside published interval")

    check_difference(
        reviews["Entropy"]["review_yield_percent"], reviews["Thresholded support"]["review_yield_percent"],
        contrasts["Entropy minus thresholded support (fixed review yield)"]["estimate"],
        "Published fixed-review yield contrast compatible with rounded rates",
    )
    check_difference(
        reviews["Entropy"]["recall_percent"], reviews["Thresholded support"]["recall_percent"],
        contrasts["Entropy minus thresholded support (fixed review recall)"]["estimate"],
        "Published fixed-review recall contrast compatible with rounded rates",
    )

    sensitivity = {(r["population"], r["metric"]): r for r in rows("sensitivity.csv")}
    require(len(sensitivity) == 10, "Published sensitivity-summary roster")
    for key, row in sensitivity.items():
        count = int(row["large_shifts"])
        require(0 < count <= large, f"{key}: reported event denominator valid")
        require(0 <= D(row["miss_rate_percent"]) <= 100, f"{key}: reported miss rate in range")
        if row["missed"]:
            require(int(row["missed"]) <= count, f"{key}: reported misses within denominator")
            check_rounded(ratio(row["missed"], count), row["miss_rate_percent"], f"{key}: printed miss rate")
    for name, row in alerts.items():
        unchanged = sensitivity[("All pairs with unchanged predicted class", name)]
        changed = sensitivity[("All pairs with changed predicted class", name)]
        c0, c1 = int(unchanged["large_shifts"]), int(changed["large_shifts"])
        require(c0 + c1 == large, f"{name}: pooled prediction-status denominators")
        i0 = published_interval(unchanged["miss_rate_percent"])
        i1 = published_interval(changed["miss_rate_percent"])
        pooled = ratio(row["missed"], large)
        require(
            (i0[0] * c0 + i1[0] * c1) / large <= pooled <= (i0[1] * c0 + i1[1] * c1) / large,
            f"{name}: rounded prediction-status rates compatible with pooled misses",
        )
    check_difference(
        sensitivity[("Excluding both LIME configurations", "Entropy")]["fixed_review_recall_percent"],
        sensitivity[("Excluding both LIME configurations", "Thresholded support")]["fixed_review_recall_percent"],
        contrasts["Entropy minus thresholded support (fixed review recall excluding both LIME configurations)"]["estimate"],
        "Published fixed-review sensitivity contrast compatible with rounded rates",
    )

    panel = {r["metric"]: r for r in rows("paired-panel.csv")}
    require(len(panel) == 30, "Figure 2B: 30 pooled metric rows")
    require(sum(r["reference"] == "reviewed visible object" for r in panel.values()) == 5, "Five visible-object metric rows")
    for name, row in panel.items():
        quantiles = [D(row[k]) for k in ("q025", "q25", "median", "q75", "q975")]
        require(0 < int(row["paired_observations"]) <= all_pairs, f"{name}: plotted pooled count within cohort")
        require(-1 <= quantiles[0] <= quantiles[-1] <= 1 and quantiles == sorted(quantiles), f"{name}: printed quantiles in order")
    check_difference(
        panel["Sparseness"]["reported_mean_spearman_rho"], panel["Complexity"]["reported_mean_spearman_rho"],
        contrasts["Sparseness minus entropy (paired own support)"]["estimate"],
        "Own-support rho contrast compatible with printed means",
    )

    matched = {r["metric"]: r for r in rows("matched-comparison.csv")}
    matched_n = int(totals["Matched eight paired observations"])
    require(len(matched) == 7, "Seven matched-panel metrics with explicitly printed coefficients")
    for name, row in matched.items():
        require(int(row["paired_observations"]) == matched_n, f"{name}: common-panel denominator")
        if row["ci_lower"]:
            require(
                D(row["ci_lower"]) <= D(row["mean_spearman_rho"]) <= D(row["ci_upper"]),
                f"{name}: printed mean within reported interval",
            )
    check_difference(
        matched["Localization AUC"]["mean_spearman_rho"], matched["Sparseness"]["mean_spearman_rho"],
        contrasts["Localization AUC minus sparseness (matched eight)"]["estimate"],
        "Published matched-panel rho contrast compatible with printed means",
    )

    incidence = {r["condition"]: r for r in rows("signed-irof.csv")}
    computed = {}
    for name, row in incidence.items():
        require(int(row["observations"]) == all_pairs, f"{name}: signed IROF denominator")
        computed[name] = ratio(row["negative_scores"], row["observations"])
        check_rounded(computed[name], row["negative_percent"], f"{name}: printed negative IROF percentage")
    check_rounded(
        computed["Paired comparison"] - computed["Clean"],
        contrasts["Negative IROF incidence (paired condition minus clean)"]["estimate"],
        "Published signed IROF incidence contrast",
    )
    for row in rows("irof-tracking.csv"):
        require(
            0 < int(row["paired_observations"]) <= all_pairs
            and D(row["ci_lower"]) <= D(row["mean_spearman_rho"]) <= D(row["ci_upper"]),
            f"{row['population']}: reported tracking denominator and interval",
        )

    result = {
        "scope": "aggregate arithmetic and consistency checks only",
        "independent_measurement_or_statistical_recomputation": False,
        "passed": len(CHECKS),
        "checks": CHECKS,
    }
    serialized = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "paired-checks.json").write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
