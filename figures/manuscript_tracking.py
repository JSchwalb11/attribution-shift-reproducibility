"""Render the clean tracking–cost frontier and paired FGSM tracking for the full metric roster."""
from pathlib import Path
import csv
import os

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from bootstrap_boxes import draw_box

INK, QUIET, RULE, GRID = "#202a2f", "#47535b", "#c6cdd0", "#e1e5e7"
CMAP = LinearSegmentedColormap.from_list("signed_correlation", ["#27638f", "#949799", "#aa3925"])
NORM = TwoSlopeNorm(vmin=-.4, vcenter=0., vmax=.4)
WIDTH, HEIGHT = 6.50, 3.52 + 5.0*6.50/8.40
NAMES = {
    "AUC": "Localization AUC", "AverageSensitivity": "Average sensitivity",
    "Completeness": "Completeness", "Complexity": "Entropy", "Consistency": "Consistency",
    "Continuity": "Continuity", "EffectiveComplexity": "Thresholded support",
    "FeatureAgreement": "Feature agreement", "IROF": "IROF", "Infidelity": "Infidelity",
    "InputInvariance": "Input invariance", "LocalLipschitzEstimate": "Local Lipschitz estimate",
    "MaxSensitivity": "Max sensitivity", "MonotonicityNguyen": "Monotonicity (Nguyen)",
    "PairwiseRankAgreement": "Pairwise rank agreement", "PointingGame": "Pointing Game",
    "RankAgreement": "Rank agreement", "RankCorrelation": "Rank correlation",
    "RegionPerturbation": "Region perturbation", "RelativeInputStability": "Relative input stability",
    "RelativeOutputStability": "Relative output stability",
    "RelativeRepresentationStability": "Relative representation stability",
    "RelevanceMassAccuracy": "Mass accuracy", "RelevanceRankAccuracy": "Rank accuracy",
    "Sensitivity": "Sensitivity", "SignRankAgreement": "Sign agreement",
    "SignedRankAgreement": "Signed rank agreement", "Sparseness": "Sparseness",
    "Sufficiency": "Sufficiency", "TopKIntersection": "Top-K intersection",
}
QUANTILES = ("q025", "q25", "median", "q75", "q975")


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def label(fig, x, y, text, size=8., bold=False, ha="left", color=INK):
    fig.text(x/WIDTH, y/HEIGHT, text, fontsize=size, weight="bold" if bold else "normal",
             ha=ha, va="center", color=color)


def rule(fig, x1, x2, y):
    fig.add_artist(Line2D([x1/WIDTH, x2/WIDTH], [y/HEIGHT, y/HEIGHT],
                         transform=fig.transFigure, color=RULE, lw=.6))


def axis(fig, x, y, width, height):
    return fig.add_axes([x/WIDTH, y/HEIGHT, width/WIDTH, height/HEIGHT])


GRAY, LINE = "#4e6471", "#dbe3e5"
colors = LinearSegmentedColormap.from_list("cold to hot",["#216599","#b9d3df","#f5f2e9","#e9a878","#a52d2d"])
from matplotlib.colors import Normalize
from matplotlib.ticker import FixedLocator, FixedFormatter

def heading(fig, title, subtitle, sub_y=.867):
    fig.text(.054,.947,title,fontsize=16,fontweight="bold",va="top")
    fig.text(.055,sub_y,subtitle,fontsize=9,color=GRAY,va="top")

def clean_panel(parent, clean):
    rows16 = sorted(clean, key=lambda r:-float(r["mean_rho"]))
    assert len(rows16)==16 and all(int(r["n_pair_blocks"])==22050 for r in rows16)
    frontier=set()
    for a in rows16:
        if not any(float(b["mean_rho"])>float(a["mean_rho"]) and float(b["mean_pair_ms"])<=float(a["mean_pair_ms"])
                   for b in rows16):
            frontier.add(a["metric"])
    assert frontier=={"Complexity","EffectiveComplexity"}
    # Draw panel A in normalized coordinates above the unaltered paired-comparison panel.
    base_y=3.52/HEIGHT
    height=1-base_y
    scale=WIDTH/8.4
    class Panel:
        def text(self,x,y,label,**kwargs):
            if "fontsize" in kwargs:
                kwargs["fontsize"]*=scale
            return parent.text(x,base_y+y*height,label,**kwargs)
        def add_axes(self,rect):
            x,y,w,h=rect
            return parent.add_axes((x,base_y+y*height,w,h*height))
    fig=Panel()
    heading(fig,"A   Tracking and scoring time on clean images",
            "16 of 31 metrics  ·  22,050 matched explainer-pair blocks  ·  50 images  ·  42 seeds")
    yaxis=(.210,.57)
    axnames=fig.add_axes((.053,yaxis[0],.274,yaxis[1]))
    axrho=fig.add_axes((.365,yaxis[0],.245,yaxis[1]))
    axcost=fig.add_axes((.717,yaxis[0],.177,yaxis[1]))
    axnames.set_axis_off()
    labels={"Complexity":"Entropy","EffectiveComplexity":"Thresholded support"}
    for j,r in enumerate(rows16):
        y=15-j
        measure=r["metric"]; rho=float(r["mean_rho"]); cost=float(r["mean_pair_ms"])
        front=measure in frontier; weight="bold" if front else "normal"
        color=colors(Normalize(-.4,.4)(rho)); marker="D" if front else "o"
        axnames.text(0,y,labels.get(measure,NAMES[measure]),fontsize=7.4,fontweight=weight,va="center")
        for ax,val,lo,hi in ((axrho,rho,"rho_low","rho_high"),(axcost,cost,"time_low_ms","time_high_ms")):
            ax.plot([float(r[lo]),float(r[hi])],[y,y],c="#526872",lw=1.0,zorder=2)
            ax.scatter(val,y,marker=marker,s=23 if front else 17,facecolor=color,edgecolor=INK,linewidth=.6,zorder=3)
        axrho.text(1.03,y,f"{rho:.3f}".replace("-","−"),transform=axrho.get_yaxis_transform(),fontsize=7.15,ha="left",va="center",fontweight=weight)
        axcost.text(1.08,y,f"{cost:.3f}",transform=axcost.get_yaxis_transform(),fontsize=7.15,ha="left",va="center",fontweight=weight)
    for a in [axnames,axrho,axcost]: a.set_ylim(-.5,15.65)
    for a in [axrho,axcost]:
        a.set_yticks([]); a.tick_params(axis="x",labelsize=7,length=2.5,pad=4)
        a.spines[["left","right","top"]].set_visible(False);a.grid(axis="x",color=LINE,lw=.65)
        a.set_axisbelow(True)
    axrho.set_xlim(-.22,.50); axrho.set_xticks([-.2,0,.2,.4]);axrho.axvline(0,c="#899da4",lw=.85)
    axcost.set_xscale("log");axcost.set_xlim(.08,1250)
    axcost.xaxis.set_major_locator(FixedLocator([.1,1,10,100,1000]))
    axcost.xaxis.set_major_formatter(FixedFormatter(["0.1","1","10","100","1000"]))
    axcost.tick_params(axis="x",which="minor",bottom=False)
    fig.text(.053,.801,"Metric",fontsize=9,fontweight="bold")
    fig.text(.365,.801,"Spearman ρ",fontsize=9,fontweight="bold")
    fig.text(.717,.801,"Scoring time (ms per pair)",fontsize=9,fontweight="bold")
    fig.text(.055,.110,"Diamonds mark the observed frontier. Lines show pointwise 95% intervals from 1,000 crossed bootstrap resamples.",fontsize=7.4,color=GRAY)
    fig.text(.055,.074,"ConvNeXt V2 Nano, DINOv2-S, MobileNetV2, ResNet-18, ResNet-50, Swin-T, ViT-B/16",fontsize=7.4,color=GRAY)
    fig.text(.055,.039,"Benchmark system  ·  RTX 5090 GPU  ·  Ryzen 9 9950X3D CPU  ·  192 GiB DDR5-5200 memory",fontsize=7.4,color=GRAY)
    for axis in [axnames,axrho,axcost]:
        for label in [*axis.texts,*axis.get_xticklabels()]:
            label.set_fontsize(label.get_fontsize()*scale)
        for line in axis.lines:
            line.set_linewidth(line.get_linewidth()*scale)
        for collection in axis.collections:
            if hasattr(collection,"get_sizes"):
                collection.set_sizes(collection.get_sizes()*scale**2)

def paired_panel(fig, rows, mosaic_pairs):
    assert len(rows) == 31 and {r["metric"] for r in rows} == set(NAMES) | {"Focus"}
    focus, = [r for r in rows if r["metric"] == "Focus"]
    assert not focus["rho"] and int(focus["replicates"]) == 0
    paired = sorted((r for r in rows if r is not focus), key=lambda r: NAMES[r["metric"]].casefold())
    partial = {r["metric"]: (int(r["images"]), int(r["checkpoints"])) for r in paired if int(r["images"]) < 50}
    assert partial == {"Consistency": (29, 5), "RelativeRepresentationStability": (29, 5), "IROF": (48, 7)}
    assert sum(r["reference"] == "reviewed visible object" for r in paired) == 5

    rule(fig, .06, 6.44, 3.50)
    label(fig, .06, 3.31, "B   Perturb the image", 10.1, bold=True)
    label(fig, .06, 3.10, "30 of 31 metrics  ·  clean–FGSM correlations on each metric’s eligible single-image pairs", color=QUIET)
    xlim = (-.105, .405)
    yticks = (14.55, -.55)
    bottom, height = .75, 2.02
    columns = [(.06, 1.76, 3.17), (3.31, 5.02, 6.44)]
    for idx, (left, plot_left, right) in enumerate(columns):
        label(fig, left, 2.90, "Metric", 7.7, bold=True)
        label(fig, plot_left+.47, 2.90, "Spearman ρ", 7.7, bold=True, ha="center")
        label(fig, right, 2.90, "Pairs", 7.7, bold=True, ha="right")
        rule(fig, left, right, 2.79)
        a = axis(fig, plot_left, bottom, .94, height)
        a.set(xlim=xlim, ylim=yticks)
        a.set_xticks([-.1, 0., .2, .4], ["−.1", "0", ".2", ".4"])
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        a.tick_params(axis="x", labelsize=7.1, pad=2.)
        a.grid(axis="x", color=GRID, lw=.55)
        a.axvline(0, color="#90989d", lw=.7)
        for i, row in enumerate(paired[idx*15:(idx+1)*15]):
            quantiles = [float(row[q]) for q in QUANTILES]
            assert int(row["replicates"]) == 10000
            assert xlim[0] < quantiles[0] <= float(row["rho"]) <= quantiles[-1] < xlim[1]
            assert all(a <= b for a, b in zip(quantiles, quantiles[1:]))
            y = bottom + height * (yticks[0] - i) / (yticks[0] - yticks[1])
            label(fig, left, y, NAMES[row["metric"]], 7.15)
            label(fig, right, y, f'{int(row["pairs"]):,}', 7.15, ha="right", color=QUIET)
            draw_box(a, i, quantiles, .58, CMAP(NORM(quantiles[2]), alpha=.70), INK)
    label(fig, .06, .48, "Boxes span the middle 50% of bootstrap estimates. Lines mark medians and whiskers span the central 95%.",
          7.35, color=QUIET)
    label(fig, .06, .30, "27 metrics include all 50 images. IROF includes 48. Consistency and relative representation stability include 29.",
          7.35, color=QUIET)
    label(fig, .06, .10, f"Focus (metric 31) uses 2×2 mosaics. Both conditions yielded scores for {mosaic_pairs:,} mosaic pairs (Supplement, p. 13).",
          7.35, color=INK)


def render(data_dir: Path, output_stem: Path):
    data_dir, output_stem = Path(data_dir), Path(output_stem)
    clean = [r for r in read_csv(data_dir/"native-metric-summary.csv")
             if r["analysis"] == "matched" and r["model"] == "all"]
    paired = read_csv(data_dir/"fgsm-tracking-31.csv")
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 8.,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .55,
                         "axes.edgecolor": QUIET, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "xtick.major.width": .55, "ytick.major.width": .55, "axes.labelsize": 8.1}):
        fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor="white")
        clean_panel(fig, clean)
        # The mosaic protocol uses signed SmoothGrad in place of its magnitude-only control.
        focus_rows = [r for r in read_csv(data_dir/"focus-summary.csv")
                      if r["scope"] == "full" and r["method"] != "SmoothGrad"
                      and r["condition_or_contrast"].endswith(", matched")]
        assert len(focus_rows) == 91 and sum(int(r["scheduled"]) for r in focus_rows) == 191100
        mosaic_pairs = sum(int(r["eligible"]) for r in focus_rows)
        assert mosaic_pairs == 191033
        paired_panel(fig, paired, mosaic_pairs)
        fig.savefig(output_stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(output_stem.with_suffix(".png"), dpi=250)
        plt.close(fig)


if __name__ == "__main__":
    render(HERE/"inputs", HERE/"tracking")
