from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib

import matplotlib.pyplot as plt

from matplotlib.colors import TwoSlopeNorm

from matplotlib.cm import ScalarMappable

from matplotlib.patches import Rectangle

from roster import MODELS, MODEL_LABELS, ROSTER

GROUPS=[('Faithfulness',['FeatureAgreement','RankAgreement','SignRankAgreement','SignedRankAgreement','RankCorrelation','PairwiseRankAgreement','MonotonicityNguyen','RegionPerturbation','IROF','Infidelity','Sufficiency']),('Stability',['Sensitivity','RelativeInputStability','RelativeRepresentationStability','RelativeOutputStability','LocalLipschitzEstimate','MaxSensitivity','AverageSensitivity','Continuity','Consistency']),('Localization',['PointingGame','TopKIntersection','RelevanceRankAccuracy','RelevanceMassAccuracy','AUC','Focus']),('Complexity',['Sparseness','Complexity','EffectiveComplexity']),('Axiomatic',['Completeness','InputInvariance'])]

METRICS=[m for _,ms in GROUPS for m in ms]

LABELS=dict(FeatureAgreement='Feature agreement',RankAgreement='Rank agreement',SignRankAgreement='Sign agreement',SignedRankAgreement='Signed rank agreement',RankCorrelation='Rank correlation',PairwiseRankAgreement='Pairwise rank agreement',MonotonicityNguyen='Monotonicity (Nguyen)',RegionPerturbation='Region perturbation',IROF='IROF',Infidelity='Infidelity',Sufficiency='Sufficiency',Sensitivity='Sensitivity',RelativeInputStability='Relative input stability',RelativeRepresentationStability='Relative representation stability',RelativeOutputStability='Relative output stability',LocalLipschitzEstimate='Local Lipschitz estimate',MaxSensitivity='Max sensitivity',AverageSensitivity='Average sensitivity',Continuity='Continuity',Consistency='Consistency',PointingGame='Pointing game',TopKIntersection='Top-K intersection',RelevanceRankAccuracy='Relevance rank accuracy',RelevanceMassAccuracy='Relevance mass accuracy',AUC='AUC',Focus='Focus',Sparseness='Sparseness',Complexity='Entropy',EffectiveComplexity='Thresholded support',Completeness='Completeness',InputInvariance='Input invariance')

METHODS={'DeepLift':'DeepLIFT','GradientShap':'GradientSHAP','IntegratedGradients':'Integrated gradients','Saliency':'Saliency','InputXGradient':'Input × gradient','Lime':'LIME (14 × 14)','KernelShap':'KernelSHAP (14 × 14)','GradCAM':'Grad-CAM','FeatureAblation4x4':'Feature ablation (4 × 4)','SmoothGradInputXGradient':'SmoothGrad input × gradient','Lime4x4':'LIME (4 × 4)','KernelShap4x4':'KernelSHAP (4 × 4)','SmoothGradSigned':'SmoothGrad (signed)'}

REASONS=dict(inapplicable_input='F',inapplicable_representation='R',no_box_for_explained_class='B',outside_registry_domain='D',self_reference='S',undefined_metric='U',target_changed='T')

CMAP=plt.get_cmap('RdBu_r')

NORM=TwoSlopeNorm(vmin=0,vcenter=50,vmax=100)

def ink(v,norm):
    r,g,b,_=CMAP(norm(v));return 'white' if .2126*r+.7152*g+.0722*b<.50 else '#14222d'

def pct(num,den):
    if num==0:return '0'
    if num==den:return '100'
    p=100*num/den
    if p<.05:return '<0.1'
    if p>99.95:return '>99.9'
    if abs(p-round(p))<.05:return str(round(p))
    return f'{p:.1f}'

def coverage_figure(data, focus_summary, dest):
    """Compare the measured primary and supplementary protocols using their own inputs."""
    assert len(data) == 434 and set(data.metric) == set(METRICS)
    counts = data.groupby(["metric", "condition"])[["scheduled", "normalized", "raw", "any_finite"]].sum()
    assert counts.scheduled.eq(191100).all()
    assert counts.drop(index="Focus", level="metric").any_finite.eq(191100).all()
    assert counts.loc["Focus", ["normalized", "raw", "any_finite"]].eq(0).all().all()

    # The full source also carries the magnitude-only SmoothGrad control.
    # The completed Focus roster uses its signed counterpart exactly once.
    focus = focus_summary[focus_summary.scope.eq("full") & focus_summary.method.isin(METHODS)]
    condition_labels = ["clean-tile mosaic", "archived-perturbed-tile mosaic"]
    totals = focus.groupby("condition_or_contrast")[["eligible", "scheduled"]].sum().loc[condition_labels]
    assert list(totals.scheduled) == [191100, 191100] and list(totals.eligible) == [191052, 191048]
    assert len(focus[focus.condition_or_contrast.isin(condition_labels)]) == 2 * 7 * 13

    fig = plt.figure(figsize=(12.3, 8.4), facecolor="white")
    foreground, secondary = "#182d39", "#465864"
    label_width, cell_width, group_gap = .181, .044, .009
    row_height = .025
    cols = ["normalized", "raw", "any_finite"]
    palette = plt.get_cmap("RdBu_r")
    transform = fig.transFigure

    def text(x, y, content, **kwargs):
        defaults = dict(va="center", fontsize=9.8, color=foreground)
        defaults.update(kwargs)
        return fig.text(x, y, content, **defaults)

    def colored_cell(x, y, count, denominator):
        value = 100 * count / denominator
        # Complete cells need no colour; the few smaller values remain directly legible.
        shade = "#e9f2f7" if value < 95 else "white"
        fig.add_artist(Rectangle((x,y-row_height*.46),cell_width-.001,row_height*.92,
                                 ec="none",fc=shade,transform=transform))
        text(x + cell_width/2,y,pct(count,denominator),ha="center",fontsize=9.3,color=foreground)

    def table(x, groups):
        for a, arm in enumerate(["Clean images", "FGSM images"]):
            left = x + label_width + a * (3 * cell_width + group_gap)
            text(left + 1.5 * cell_width, .842, arm, ha="center", weight="bold", fontsize=11)
            fig.add_artist(plt.Line2D([left, left+3*cell_width-.001], [.825,.825],
                                      color="#8a969e", lw=.7, transform=transform))
            for c, name in enumerate(["Norm.", "Raw", "Any"]):
                text(left + (c+.5)*cell_width, .81, name, ha="center", fontsize=9, color=secondary)
        y = .779
        for family, metrics in groups:
            text(x, y, family, weight="bold", fontsize=10.3)
            y -= row_height
            for m in metrics:
                text(x+.004, y, LABELS[m], fontsize=9.3)
                for a, arm in enumerate(["clean", "fgsm"]):
                    record = counts.loc[m,arm]
                    left = x + label_width + a * (3 * cell_width + group_gap)
                    for c, column in enumerate(cols):
                        colored_cell(left + c * cell_width, y, record[column], record.scheduled)
                y -= row_height

    text(.027, .957, "Availability of the 30 individual-image metrics and mosaic Focus",
         fontsize=19, weight="bold")
    text(.027, .91, "191,100 scheduled scores per criterion and condition  ·  "
         "50 images · 42 seeds · 13 explainer configurations", fontsize=10.5, color=secondary)
    text(.027,.879,ROSTER,fontsize=9.2,color=secondary)
    table(.027, GROUPS[:2])
    table(.517, [(family, [m for m in metrics if m != "Focus"]) for family, metrics in GROUPS[2:]])

    x, y = .517, .432
    text(x, y, "Focus requires a separate mosaic benchmark", fontsize=13, weight="bold")
    text(x, y-.035, "50 quartets from the same images, with two target tiles per quartet", fontsize=9.2)
    for i, name in enumerate(["Clean mosaics", "FGSM mosaics"]):
        row = totals.iloc[i]
        xpos = x + i * .222
        text(xpos, y-.099, name, fontsize=9.5, weight="bold")
        text(xpos, y-.144, f"{100*row.eligible/row.scheduled:.3f}%", fontsize=20, weight="bold",
             color="#9a2536")
        text(xpos, y-.183, f"{int(row.eligible):,} / {int(row.scheduled):,} finite", fontsize=10)
    text(x, y-.228, "100 maps had zero positive mass, leaving Focus undefined.", fontsize=9.5)
    text(x, y-.258, "61 Grad-CAM maps and 39 feature-ablation maps (4 × 4) accounted for all 100.",
         fontsize=9, color=secondary)

    text(.027,.178,"Values give availability in percent. Pale blue marks cells below 95%.",fontsize=9.3,color=secondary)
    text(.027,.112,"Norm. counts scores eligible for normalization. Raw includes finite primary values such as negative IROF. "
         "Any counts a finite primary or companion score once per key.", fontsize=8.9)
    text(.027,.076,"Box-based criteria require a region matching the explained class for primary scores. "
         "Companion scores can use the reviewed visible object even when its class differs.", fontsize=8.9)
    text(.027,.041,"Other companions use a signed map, peer reference, fixed target or revised probe budget. "
         "Focus uses labeled tiles and signed SmoothGrad (Appendix B).", fontsize=8.9)
    return fig

def focus_figure(summary,dest):
    s=summary[summary.scope.eq('full')]; by={(r.model,r.method,r.condition_or_contrast):r for r in s.itertuples()}
    conditions=['clean-tile mosaic','archived-perturbed-tile mosaic','archived-perturbed-tiles minus clean, matched']
    order=sorted(METHODS,key=lambda k:np.mean([by[m,k,conditions[0]].mean for m in MODELS]),reverse=True)
    vals=[np.array([[100*by[m,k,c].mean for m in MODELS] for k in order]) for c in conditions]
    ns=[np.array([[by[m,k,c].eligible for m in MODELS] for k in order]) for c in conditions]
    assert all(x.min()>0 and x.max()<=2100 for x in ns)
    lim=max(.5,float(np.ceil(np.abs(vals[2]).max()*2)/2));norms=[NORM,NORM,TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim)]
    fig,axes=plt.subplots(1,3,figsize=(15,8),gridspec_kw={'wspace':.09},sharey=True)
    for j,ax in enumerate(axes):
        a,n,norm=vals[j],ns[j],norms[j]
        ax.imshow(a,cmap=CMAP,norm=norm,aspect='auto',interpolation='nearest')
        ax.set_title(['A  Clean tiles','B  FGSM tiles','C  Paired change'][j],fontweight='bold',fontsize=12,loc='left',pad=10)
        ax.set_xticks(range(7),MODEL_LABELS,rotation=65,ha='left',rotation_mode='anchor');ax.xaxis.tick_top();ax.tick_params(axis='both',length=0,pad=4)
        ax.set_xticks(np.arange(-.5,7,1),minor=True);ax.set_yticks(np.arange(-.5,len(order),1),minor=True);ax.grid(which='minor',color='white',lw=.65);ax.tick_params(which='minor',length=0)
        for i in range(len(order)):
            for k in range(7):
                txt=f'{a[i,k]:.1f}' if j<2 else ('0.00' if abs(a[i,k])<.005 else f'{a[i,k]:+.2f}')
                if n[i,k]<2100:txt+='*'
                ax.text(k,i,txt,ha='center',va='center',fontsize=8.2,color=ink(a[i,k],norm))
        if j>0:ax.tick_params(labelleft=False)
        if j==0:ax.set_yticks(range(len(order)),[METHODS[k] for k in order])
    fig.subplots_adjust(left=.187,right=.987,top=.675,bottom=.20)
    p0,p1,p2=[ax.get_position() for ax in axes]
    cax=fig.add_axes([p0.x0,.153,p1.x1-p0.x0,.018]);cb=fig.colorbar(ScalarMappable(norm=NORM,cmap=CMAP),cax=cax,orientation='horizontal',ticks=[0,25,50,75,100]);cb.set_label('Positive mass on target tiles (%)',labelpad=2,fontsize=10)
    cax=fig.add_axes([p2.x0,.153,p2.x1-p2.x0,.018]);cb=fig.colorbar(ScalarMappable(norm=norms[2],cmap=CMAP),cax=cax,orientation='horizontal',ticks=[-lim,0,lim]);cb.set_label('Perturbed − clean (percentage points)',labelpad=2,fontsize=10)
    fig.text(.03,.966,'Focus across 50 quartets and 42 seeds',fontsize=20,fontweight='bold',va='top')
    fig.text(.03,.923,'Positive attribution on two target tiles in matched clean and FGSM mosaics',fontsize=11.5,va='top')
    fig.text(.03,.88,ROSTER,fontsize=10.2,va='top',color='#465864')
    fig.text(.03,.078,'50 overlapping quartets × 42 seeds give 2,100 slots per method and model. An asterisk marks cells with fewer finite scores.\nPanel C uses jointly finite pairs. The supporting tables report pointwise 95% intervals across seed/layout draws. Signed SmoothGrad replaces magnitude-only SmoothGrad.\nThe target covers half the mosaic. Grid edges align with 4×4 and 14×14 feature groups. Focus measures attribution across tiles.',fontsize=9.2,va='top',linespacing=1.45)
    return fig
