"""Read verified percentile geometry and draw compact horizontal bootstrap boxes."""
import csv
from pathlib import Path
import numpy as np
from matplotlib.patches import Rectangle


def read_quantiles(source):
    with Path(source).open(newline="") as f:
        rows=list(csv.DictReader(f))
    out={}
    for row in rows:
        key=(row["condition"],row["key"])
        assert int(row["resamples"])==10000 and key not in out
        values=np.array([float(row[k]) for k in ("p025","q1","median","q3","p975")])
        assert np.isfinite(values).all() and (np.diff(values)>=0).all()
        out[key]=values
    return out

def load_boxes(results,rows):
    measured=read_quantiles(Path(results)/'tracking-bootstrap-quantiles.csv')
    assert set(measured)=={("fgsm",r["metric"]) for r in rows}
    out={}
    for r in rows:
        q=measured["fgsm",r["metric"]]
        np.testing.assert_allclose(q[[0,4]], [float(r["crossed_low"]),float(r["crossed_high"])],atol=1e-14,rtol=0)
        out[r["metric"]]=q
    return out

def draw_box(ax, y, quantiles, height, fill, edge):
    low, q1, median, q3, high = quantiles
    ax.hlines([y, y], [low, q3], [q1, high], color=edge, linewidth=.85, zorder=2)
    cap = .34 * height
    ax.vlines([low, high], y - cap, y + cap, color=edge, linewidth=.85, zorder=2)
    ax.add_patch(Rectangle((q1, y-height/2), q3-q1, height, facecolor=fill, edgecolor=edge, linewidth=.8, zorder=3))
    ax.vlines(median, y-height/2, y+height/2, color="#152129", linewidth=1.05, zorder=4)
