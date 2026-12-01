"""Feed released repeatability evidence to the original manuscript Figure 3.

The two manuscript input tables are adapted in a scratch directory. The clean
mean and five bootstrap quantiles come from the supporting CPU analysis; the
paired condition retains the supplied public pooled figure values.
"""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


QUANTILES = ("p025", "q1", "median", "q3", "p975")


def _read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def _write(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def render_paper_shift(repo, results, output, stem="figure-3-numerical-reconstruction"):
    """Render the paper plot from verified CPU output and supplied pooled paired summaries."""
    repo, results, output = map(Path, (repo, results, output))
    archive = repo / "supporting/data"
    summary_fields, summaries = _read(archive / "repeat-summary.csv")
    quantile_fields, quantiles = _read(archive / "repeat-quantiles.csv")
    repeat = json.loads((results / "supporting/supporting-checks.json").read_text(
        encoding="utf-8"))["repeat"]
    methods = set(repeat["methods"])
    assert len(summaries) == len(methods) == 13
    assert {r["method"] for r in summaries} == methods
    assert len(quantiles) == 26
    assert {(r["condition"], r["key"]) for r in quantiles} == {
        (kind, method) for kind in ("baseline", "fgsm") for method in methods
    }
    assert repeat["clean_repeat_pairs_per_method"] == 301350
    assert repeat["paired_pairs_per_method"] == 14700

    for row in summaries:
        measured = repeat["methods"][row["method"]]
        values = (measured["clean_repeat_mean"],
                  measured["clean_repeat_quantiles"][0],
                  measured["clean_repeat_quantiles"][-1])
        fields = ("baseline_mean", "baseline_low", "baseline_high")
        np.testing.assert_allclose(values, [float(row[k]) for k in fields],
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose([measured["archived_paired_mean"],
                                    measured["archived_paired_quantiles"][0],
                                    measured["archived_paired_quantiles"][-1]],
                                   [float(row[k]) for k in ("fgsm_mean", "fgsm_low", "fgsm_high")],
                                   rtol=0, atol=1e-12)
        row.update((k, repr(float(v))) for k, v in zip(fields, values))

    for row in quantiles:
        measured = repeat["methods"][row["key"]]
        kind = ("clean_repeat_quantiles" if row["condition"] == "baseline"
                else "archived_paired_quantiles")
        values = measured[kind]
        np.testing.assert_allclose(values, [float(row[k]) for k in QUANTILES],
                                   rtol=0, atol=1e-12)
        if row["condition"] == "baseline":
            row.update((k, repr(float(v))) for k, v in zip(QUANTILES, values))

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="figure3-inputs-") as scratch:
        data = Path(scratch)
        _write(data / "clean-repeat-vs-fgsm.csv", summary_fields, summaries)
        _write(data / "shift-bootstrap-quantiles.csv", quantile_fields, quantiles)
        with TemporaryDirectory(prefix="paper-shift-mpl-") as cache:
            original_config = os.environ.get("MPLCONFIGDIR")
            os.environ.setdefault("MPLCONFIGDIR", cache)
            try:
                import manuscript_shift
                import matplotlib

                assert methods == set(manuscript_shift.NAMES)
                # The original plot used Matplotlib's standard defaults. Avoid
                # inheriting another plot's global style; SVG retains text.
                defaults = {k: v for k, v in matplotlib.rcParamsDefault.items() if k != "backend"}
                with matplotlib.rc_context(defaults), matplotlib.rc_context({
                    "svg.fonttype": "none", "svg.hashsalt": "manuscript-figure-3",
                }):
                    manuscript_shift.render(data, output / stem)
            finally:
                if original_config is None:
                    del os.environ["MPLCONFIGDIR"]
