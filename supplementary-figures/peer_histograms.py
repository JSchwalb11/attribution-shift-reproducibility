"""Original aggregate clean peer histogram panel (former supplement p. 4)."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import coverage
from roster import ROSTER

INK = "#192d38"
MUTED = "#455965"
RULE = "#b7c2c8"
NAMES = {**coverage.METHODS, "SmoothGrad":"SmoothGrad"}
NAMES.pop("SmoothGradSigned")
PALETTE = LinearSegmentedColormap.from_list("redistributed_mass",["#497c9e","#a0abb1","#b65849"])

def histograms(data):
    table=pd.read_csv(data/"tv-peer-summaries.csv")
    table=table.query("scope=='full50x42' and model=='all'").sort_values("mean_tv",ascending=False)
    raw=json.loads((data/"tv-peer-histograms.json").read_text())
    counts={r["method"]:np.asarray(r["counts"]) for r in raw["histograms"] if r["model"]=="all"}
    assert raw["unique_unordered_map_pairs"]==1146600 and set(counts)==set(table.method)==set(NAMES)
    edges=100*np.asarray(raw["bins"])
    assert np.allclose(np.diff(edges),1)
    fig=plt.figure(figsize=(7.60,7.0),facecolor="white")
    def label(x,y,s,size=8.9,bold=False,align="left"):
        fig.text(x,y,s,fontsize=size,color=INK if bold else MUTED,weight="bold" if bold else "normal",ha=align,va="center")
    label(.037,.958,"How far apart are two explainers on clean images?",14,True)
    label(.037,.907,"50 images · 42 seeds · 12 peer comparisons per explainer",9.4)
    label(.037,.861,ROSTER,8.6)
    label(.037,.802,"Explainer",9.5,True)
    label(.365,.802,"Percentage of comparisons per bin",9.5,True)
    label(.962,.802,"Mean TV (%)",9.5,True,align="right")
    fig.add_artist(Line2D([.037,.965],[.775,.775],transform=fig.transFigure,color=RULE,lw=.65))
    top=.765
    pitch=.045
    height=.040
    for i,r in enumerate(table.itertuples()):
        y=top-(i+1)*pitch
        c=counts[r.method]
        assert int(c.sum())==int(r.n_peer_comparisons)==176400
        freq=c/c.sum()*100
        assert max(freq)<=22
        ax=fig.add_axes([.36,y,.463,height])
        ax.set_xlim(0,100)
        ax.set_ylim(0,22)
        ax.bar(edges[:-1],freq,width=1.,align="edge",edgecolor="none",color=PALETTE((edges[:-1]+.5)/100))
        ax.set_axisbelow(True)
        ax.set_xticks([0,25,50,75,100])
        ax.grid(axis="x",linewidth=.35,color="#c4ccd1")
        ax.set_yticks([])
        for side in ("top","right","left"):ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(RULE)
        ax.tick_params(axis="x",length=0,pad=3,labelsize=8,labelbottom=i==len(table)-1)
        label(.037,y+.014,NAMES[r.method],8.8)
        label(.962,y+.014,f"{100*r.mean_tv:.1f}",8.9,align="right")
    label(.583,.116,"Attribution mass redistributed (%)",9.0,True,align="center")
    label(.037,.067,"All rows use 1-percentage-point bins and the same vertical scale (0–22% of comparisons).",8)
    label(.037,.032,"Each of the 1,146,600 unordered pairs contributes to both endpoint explainers.",8)
    return fig
