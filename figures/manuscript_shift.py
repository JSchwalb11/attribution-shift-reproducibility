"""Render the clean-repeat and paired-FGSM bootstrap distributions for the shift panel."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from bootstrap_boxes import draw_box, read_quantiles

NAMES = {"DeepLift":"DeepLIFT", "FeatureAblation4x4":"Feature Ablation (4 × 4)", "GradCAM":"Grad-CAM",
         "GradientShap":"GradientSHAP", "InputXGradient":"Input × Gradient", "IntegratedGradients":"Integrated Gradients",
         "KernelShap":"KernelSHAP (14 × 14)", "KernelShap4x4":"KernelSHAP (4 × 4)", "Lime":"LIME (14 × 14)",
         "Lime4x4":"LIME (4 × 4)", "Saliency":"Saliency", "SmoothGrad":"SmoothGrad",
         "SmoothGradInputXGradient":"SmoothGrad (Input × Gradient)"}
MODELS = "ConvNeXt V2 Nano, DINOv2 Small, MobileNetV2, ResNet-18, ResNet-50, Swin-T, ViT-B/16"
INK, SUB, RULE = "#202a2f", "#47535b", "#c6cdd0"
RAMP=LinearSegmentedColormap.from_list("movement",["#477ca3","#b7bebf","#ad4634"])

def render(data_dir: Path, output_stem: Path):
    data_dir, output_stem = Path(data_dir), Path(output_stem)
    with (data_dir/"clean-repeat-vs-fgsm.csv").open(newline="") as f:
        rows=sorted(csv.DictReader(f),key=lambda r:-float(r["fgsm_mean"]))
    assert len(rows)==13 and {r["method"] for r in rows}==set(NAMES)
    assert all((int(r["images"]),int(r["seeds"]),int(r["checkpoints"]),int(r["bootstrap_replicates"]))==(50,42,7,10000) for r in rows)
    assert all(int(r["clean_pairs_per_method"])==301350 and int(r["fgsm_pairs_per_method"])==14700 for r in rows)
    measured=read_quantiles(data_dir/"shift-bootstrap-quantiles.csv")
    assert set(measured)=={(k,m) for k in ("baseline","fgsm") for m in NAMES}
    quantiles={}
    for r in rows:
        for kind in ("baseline","fgsm"):
            method=r["method"]
            q=100*measured[kind,method]
            np.testing.assert_allclose(q[[0,4]],100*np.array([r[kind+"_low"],r[kind+"_high"]],float),atol=2e-12,rtol=0)
            assert 0<=q[0]<=q[-1]<=100
            quantiles[kind,method]=q
    with plt.rc_context({"font.family":"DejaVu Sans","pdf.fonttype":42,"font.size":8.5,
                         "text.color":INK,"axes.labelcolor":INK,"xtick.color":INK}):
        w,h=7.12,4.46
        fig=plt.figure(figsize=(w,h),facecolor="white")
        def txt(x,down,s,size=8.2,weight="normal",ha="left",color=INK):
            fig.text(x/w,1-down/h,s,fontsize=size,weight=weight,ha=ha,va="center",color=color)
        def rule(y):
            fig.add_artist(Line2D([.06/w,7.05/w],[1-y/h]*2,transform=fig.transFigure,lw=.55,color=RULE))
        txt(.06,.10,"Study cohort",8.4,"semibold")
        txt(1.00,.10,"50 images  ·  42 seeds",8.4,color=SUB)
        txt(.06,.30,"Models",8.4,"semibold")
        txt(1.00,.30,MODELS,8.45,color=SUB)
        rule(.47)
        txt(.06,.68,"Explainer",9.6,"semibold")
        txt(.06,.91,"Mass redistributed (%)",8,color=SUB)
        y0,pitch=1.10,.197
        chart_len=13*pitch
        for panel,kind,x in [(0,"baseline",2.16),(1,"fgsm",4.69)]:
            label = "A   Clean repeat baseline" if panel==0 else "B   Clean → FGSM"
            txt(x,.68,label,9.6,"semibold")
            data_width=1.52
            mean_x=x+2.30
            txt(mean_x,.91,"Mean %",8,ha="right",color=SUB)
            ax=fig.add_axes([x/w,1-(y0+chart_len)/h,data_width/w,chart_len/h])
            ax.set_xlim(-3,101.8);ax.set_ylim(12.5,-.5);ax.set_yticks([])
            ax.set_xticks([0,25,50,75,100],["0","25","50","75","100"])
            ax.set_axisbelow(True);ax.grid(axis="x",lw=.6,color="#dce1e3")
            ax.tick_params(axis="x",length=2,width=.5,labelsize=7.7,pad=2)
            for edge in ax.spines.values(): edge.set_visible(False)
            for i,r in enumerate(rows):
                k=r["method"]; mean=100*float(r[kind+"_mean"]); q=quantiles[kind,k]
                pos=y0+(i+.5)*pitch
                if panel==0: txt(.06,pos,NAMES[k],8.4)
                if q[0]==q[-1]:
                    ax.vlines(q[2],i-.24,i+.24,color=RAMP(mean/100),lw=2,zorder=4)
                else:
                    draw_box(ax,i,q,.53,RAMP(mean/100),INK)
                tint = np.asarray(RAMP(mean/100)[:3])*.40 + .60
                fig.add_artist(Rectangle(((mean_x-.43)/w,1-(pos+.067)/h),.45/w,.134/h,
                                         transform=fig.transFigure,facecolor=tint,edgecolor="none",zorder=1))
                txt(mean_x,pos,f"{mean:.2f}",8.25,ha="right")
        rule(1.035)
        rule(3.99)
        txt(.06,4.15,"Boxes span the middle 50% of 10,000 bootstrap estimates. The line marks the median.",7.7,color=SUB)
        txt(.06,4.34,"Whiskers span the central 95%. A single mark at zero denotes identical clean maps across all 42 seeds.",7.7,color=SUB)
        for ext in ("pdf","png","svg"):
            fig.savefig(output_stem.with_suffix("."+ext),facecolor="white",dpi=245,
                        **({"metadata":{"CreationDate":None,"ModDate":None}} if ext=="pdf" else
                           {"metadata":{"Date":None}} if ext=="svg" else {}))
        plt.close(fig)
