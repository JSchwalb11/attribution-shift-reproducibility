from __future__ import annotations

import base64, io, hashlib, json, math

from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

from matplotlib.cm import ScalarMappable

from matplotlib.colors import AsinhNorm, LinearSegmentedColormap, Normalize, LogNorm, TwoSlopeNorm

from matplotlib.lines import Line2D

from matplotlib.patches import Patch

from scipy.ndimage import gaussian_filter1d

from PIL import Image

from roster import MODELS, MODEL_LABELS as ARCH, ROSTER

LABEL=['Saliency','Input × gradient','Integrated gradients','DeepLIFT','GradientSHAP','Grad-CAM','SmoothGrad','SmoothGrad input × gradient','LIME (14 × 14)','LIME (4 × 4)','KernelSHAP (14 × 14)','KernelSHAP (4 × 4)','Feature ablation (4 × 4)']

TILE_LABEL=['Saliency','Input ×\ngradient','Integrated\ngradients','DeepLIFT','GradientSHAP','Grad-CAM','SmoothGrad','SmoothGrad\ninput × gradient','LIME\n14 × 14','LIME\n4 × 4','KernelSHAP\n14 × 14','KernelSHAP\n4 × 4','Feature ablation\n4 × 4']

LABEL={'SignRankAgreement':'Sign agreement','SignedRankAgreement':'Signed rank agreement','Complexity':'Entropy','EffectiveComplexity':'Thresholded support','RelevanceMassAccuracy':'Relevance mass accuracy','RelevanceRankAccuracy':'Relevance rank accuracy','PointingGame':'Pointing game','TopKIntersection':'Top-K intersection','RelativeRepresentationStability':'Relative representation stability','RelativeInputStability':'Relative input stability','RelativeOutputStability':'Relative output stability'}

CATEGORY={'faithfulness':('#0072B2','o','Faithfulness'),'stability':('#E69F00','s','Stability'),'complexity':('#7B3294','D','Complexity'),'axiomatic':('#D55E00','P','Axiomatic'),'localization':('#009E73','x','Localization')}

INK='#172A34'; SUB='#425866'; RULE='#C4D0D5'; RED='#A53F34'

INK='#172A34'; SUB='#425866'; RULE='#C4D0D5'; RED='#A53F34'

INK='#172A34'; SUB='#425866'; RULE='#C4D0D5'; RED='#A53F34'

INK='#172A34'; SUB='#425866'; RULE='#C4D0D5'; RED='#A53F34'

def init_style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.4,'axes.labelsize':8.7,'axes.titlesize':10,'xtick.labelsize':7.8,'ytick.labelsize':7.8,'axes.unicode_minus':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})

def fig_text(fig,W,H,x,y,text,size=8.4,weight='normal',color=INK,ha='left',**kw):
    return fig.text(x/W,1-y/H,text,fontsize=size,fontweight=weight,color=color,ha=ha,va='center',**kw)

def fig_ax(fig,W,H,x,y,w,h):
    return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])

def native_rows(root):
    df=pd.read_csv(root/'native-metric-summary.csv'); all_rows=df[df.model.eq('all')]; mat=all_rows[all_rows.analysis.eq('matched')]; avail=all_rows[all_rows.analysis.eq('available') & all_rows.n_pair_blocks.gt(0) & ~all_rows.metric.isin(mat.metric) & all_rows.category.ne('localization')]
    assert len(mat)==16 and len(avail)==9
    return pd.concat([mat,avail],ignore_index=True),df

def heatmap(root):
    init_style();rows,df=native_rows(root); roster=pd.read_csv(root/'metric-roster.csv'); methods=roster.metric.tolist()
    ordered=[]
    for cat in ['faithfulness','stability','localization','complexity','axiomatic']:
        ordered+=roster.loc[roster.category.eq(cat),'metric'].tolist()
    assert len(ordered)==31
    corr=np.full((31,7),np.nan);t=corr.copy()
    loc=pd.read_csv(root/'corrected-localization.csv').query('minimum_photos_per_block==20'); maxs=pd.read_csv(root/'corrected-maxsensitivity.csv');
    for i,m in enumerate(ordered):
        for j,a in enumerate(MODELS):
            native=df[(df.metric==m)&(df.model==a)&(df.analysis=='available')].iloc[0]
            corr[i,j]=native.mean_rho;t[i,j]=native.mean_pair_ms
            if m in set(loc.metric):
                corr[i,j]=loc.loc[(loc.checkpoint==a)&(loc.metric==m),'mean_spearman_rho'].iloc[0]
                t[i,j]=np.nan
            elif m=='MaxSensitivity':
                corr[i,j]=maxs.loc[maxs.model.eq(a),'mean_rho'].iloc[0]
    assert np.isnan(corr[ordered.index('Focus')]).all() and np.isnan(t[ordered.index('Focus')]).all()
    W,H=7.40,8.78;fig=plt.figure(figsize=(W,H),facecolor='white');colwidth=2.63;left=1.96; right=4.69; y0=1.67; h=6.15
    fig_text(fig,W,H,.10,.14,'How do metrics track clean attribution shifts across models?',10.6,'bold');fig_text(fig,W,H,.10,.36,'50 clean images · 42 seeds · eligible comparisons for each metric',8.1,color=SUB)
    fig_text(fig,W,H,.10,.54,ROSTER,7.6,color=SUB)
    fig_text(fig,W,H,left,.77,'A  Spearman ρ',9.0,'bold');fig_text(fig,W,H,right,.77,'B  Measured scoring time (ms)',9.0,'bold')
    cm=plt.get_cmap('RdBu_r').copy();cm.set_bad('#edf1f3');rmax=max(.5,math.ceil(np.nanmax(abs(corr))*10)/10)
    rn=TwoSlopeNorm(vmin=-rmax,vcenter=0,vmax=rmax); mn=10**math.floor(math.log10(np.nanmin(t))); mx=10**math.ceil(math.log10(np.nanmax(t)));tn=LogNorm(vmin=mn,vmax=mx)
    for k,(data,x,normx) in enumerate([(corr,left,rn),(t,right,tn)]):
        a=fig_ax(fig,W,H,x,y0,colwidth,h); im=a.imshow(np.ma.masked_invalid(data),cmap=cm,norm=normx,interpolation='nearest',aspect='auto')
        a.set_xticks(range(7),ARCH,rotation=66,ha='left',rotation_mode='anchor',fontsize=6.65);a.xaxis.tick_top();a.tick_params(axis='both',length=0,pad=2.0)
        labels=[LABEL.get(m,roster.loc[roster.metric.eq(m),'paper_label'].iloc[0]) for m in ordered]
        labels=[l+('†' if m in set(loc.metric)|{'MaxSensitivity'} else '') for l,m in zip(labels,ordered)]
        a.set_yticks(range(31),labels if k==0 else [],fontsize=6.55); a.set_ylim(30.5,-.5)
        a.set_xticks(np.arange(-.5,7,1),minor=True);a.set_yticks(np.arange(-.5,31,1),minor=True);a.grid(which='minor',lw=.55,color='white');a.tick_params(which='minor',length=0)
        for side in a.spines.values():side.set_visible(False)
        cat0=None
        for i,m in enumerate(ordered):
            cat=roster.loc[roster.metric.eq(m),'category'].iloc[0]
            if cat!=cat0 and i: a.axhline(i-.5,color='#74858f',lw=.95)
            cat0=cat
            for j,v in enumerate(data[i]):
                c='0.40';lab='·'
                if np.isfinite(v):
                    col=np.array(cm(normx(v))[:3]); lum=(.2126*col[0]+.7152*col[1]+.0722*col[2]);c='white' if lum<.47 else '#172A34';lab=(f'{v:+.2f}' if abs(v)>=.005 else '0.00') if k==0 else (f'{v:.2f}' if v<1 else f'{v:.1f}' if v<10 else f'{v:.0f}')
                elif k==1 and m in set(loc.metric)|{'MaxSensitivity'}:lab='–'
                a.text(j,i,lab,ha='center',va='center',fontsize=6.05,color=c)
        cax=fig_ax(fig,W,H,x+.16,7.95,colwidth-.32,.09); cb=fig.colorbar(ScalarMappable(norm=normx,cmap=cm),cax=cax,orientation='horizontal');cb.ax.tick_params(labelsize=6.4,length=2,pad=1);cb.outline.set_visible(False);cb.minorticks_off()
        if k==0:cb.set_ticks([-rmax,0,rmax]);cb.set_label('Negative ← ρ → positive',size=6.8,labelpad=1)
        else:cb.set_label('Logarithmic scale (ms)',size=6.8,labelpad=1)
    fig_text(fig,W,H,.10,8.48,'† Correlations include verified score corrections. Times use successful acquisition calls. A dash marks unavailable timing.',6.72,color=SUB)
    fig_text(fig,W,H,.10,8.65,'Max Sensitivity rechecks added two scores. A middle dot marks an unavailable estimate. Blocks require ≥20 images and variable ranks.',6.72,color=SUB)
    return fig
